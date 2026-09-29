"""
logistic_regression.py - Baseline Logistic Regression Classifier

Trains a baseline Logistic Regression model within a leak-free pipeline
(incorporating median numerical imputation, standard scaling, most-frequent
categorical imputation, and one-hot encoding). Evaluates comprehensive metrics
including Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix.
"""

from typing import Dict, Any
import warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

from preprocessing import (
    get_train_val_test_split,
    get_preprocessor,
    get_encoded_feature_names
)


def train_logistic_regression(
    max_iter: int = 1000,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Train and evaluate a standard Logistic Regression classification pipeline.
    
    Returns structured results for model evaluation and interactive plotting.
    """
    # 1. Split data cleanly (Train 60%, Val 20%, Test 20%)
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test_split(random_state=random_state)
    
    # 2. Build Pipeline (Preprocessing with StandardScaler + LogisticRegression)
    preprocessor = get_preprocessor(scale_numerical=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(
            C=1e5,  # Unregularized approximation (large C -> minimal penalty)
            max_iter=max_iter,
            random_state=random_state,
            solver="lbfgs"
        )
        
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf)
        ])
        
        # 3. Fit pipeline on training data ONLY
        pipeline.fit(X_train, y_train)
    
    # 4. Predictions on Val and Test
    val_pred = pipeline.predict(X_val)
    val_proba = pipeline.predict_proba(X_val)[:, 1]
    
    test_pred = pipeline.predict(X_test)
    test_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # 5. Metrics calculation
    val_acc = float(accuracy_score(y_val, val_pred))
    test_acc = float(accuracy_score(y_test, test_pred))
    test_prec = float(precision_score(y_test, test_pred, zero_division=0))
    test_rec = float(recall_score(y_test, test_pred, zero_division=0))
    test_f1 = float(f1_score(y_test, test_pred, zero_division=0))
    test_auc = float(roc_auc_score(y_test, test_proba))
    
    # 6. Confusion Matrix
    cm = confusion_matrix(y_test, test_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # 7. ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, test_proba)
    # Downsample points for efficient web transfer
    step = max(1, len(fpr) // 100)
    roc_data = {
        "fpr": fpr[::step].round(4).tolist(),
        "tpr": tpr[::step].round(4).tolist(),
        "auc": round(test_auc, 4)
    }
    
    # 8. Feature Coefficients
    feature_names = get_encoded_feature_names(pipeline.named_steps["preprocessor"])
    coefs = clf.coef_[0]
    coef_df = pd.DataFrame({
        "feature": feature_names[:len(coefs)],
        "coefficient": coefs
    }).sort_values(by="coefficient", key=abs, ascending=False)
    
    top_positive = coef_df[coef_df["coefficient"] > 0].head(8).to_dict(orient="records")
    top_negative = coef_df[coef_df["coefficient"] < 0].head(8).to_dict(orient="records")
    
    # 9. Probability distribution samples for histogram
    placed_probs = test_proba[y_test == 1][:500].round(4).tolist()
    unplaced_probs = test_proba[y_test == 0][:500].round(4).tolist()
    
    # 10. Classification Report dict
    clf_report = classification_report(y_test, test_pred, output_dict=True, zero_division=0)
    
    return {
        "model_name": "Logistic Regression (Unregularized)",
        "pipeline": pipeline,
        "metrics": {
            "validation_accuracy": round(val_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "precision": round(test_prec, 4),
            "recall": round(test_rec, 4),
            "f1_score": round(test_f1, 4),
            "roc_auc": round(test_auc, 4)
        },
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },
        "roc_curve": roc_data,
        "coefficients": {
            "top_positive": top_positive,
            "top_negative": top_negative,
            "all": coef_df.head(25).to_dict(orient="records")
        },
        "probabilities": {
            "placed": placed_probs,
            "unplaced": unplaced_probs
        },
        "classification_report": clf_report
    }


if __name__ == "__main__":
    results = train_logistic_regression()
    print("Logistic Regression Results:")
    print("Metrics:", results["metrics"])
    print("Confusion Matrix:\n", np.array(results["confusion_matrix"]["matrix"]))
