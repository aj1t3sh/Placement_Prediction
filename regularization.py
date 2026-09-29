"""
regularization.py - Ridge, Lasso & Elastic Net Regularization Experiments

Evaluates regularized logistic regression variants across a spectrum of
regularization strengths (C parameter = 1 / lambda):
1. Ridge (L2 Penalty) - Shrinks coefficients toward zero; preserves all features.
2. Lasso (L1 Penalty) - Drives non-essential coefficients exactly to zero; performs feature selection.
3. Elastic Net (L1 + L2 Penalty) - Combines L1 sparsity with L2 stability.

Tracks accuracy, F1, ROC-AUC, and non-zero coefficient counts (sparsity).
"""

from typing import Dict, List, Any
import warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

from preprocessing import (
    get_train_val_test_split,
    get_preprocessor,
    get_encoded_feature_names
)


def run_regularization_experiments(random_state: int = 42) -> Dict[str, Any]:
    """
    Execute hyperparameter sweep over C values for Ridge, Lasso, and Elastic Net.
    
    Returns comprehensive comparison metrics and curve data for UI charts.
    """
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test_split(random_state=random_state)
    
    # Preprocessor with scaling
    preprocessor = get_preprocessor(scale_numerical=True)
    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)
    
    feature_names = get_encoded_feature_names(preprocessor)
    n_total_features = X_train_trans.shape[1]
    
    c_values = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    
    ridge_sweep = []
    lasso_sweep = []
    elastic_sweep = []
    
    # --- 1. Ridge (L2) Sweep ---
    for c in c_values:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(
                penalty="l2",
                C=c,
                solver="lbfgs",
                max_iter=500,
                random_state=random_state
            )
            clf.fit(X_train_trans, y_train)
            
            val_pred = clf.predict(X_val_trans)
            val_proba = clf.predict_proba(X_val_trans)[:, 1]
            non_zero = int(np.sum(np.abs(clf.coef_[0]) > 1e-4))
            
            ridge_sweep.append({
                "c_value": c,
                "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
                "val_f1": round(float(f1_score(y_val, val_pred, zero_division=0)), 4),
                "val_auc": round(float(roc_auc_score(y_val, val_proba)), 4),
                "non_zero_features": non_zero
            })
            
    # --- 2. Lasso (L1) Sweep ---
    for c in c_values:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(
                penalty="l1",
                C=c,
                solver="liblinear",
                max_iter=500,
                random_state=random_state
            )
            clf.fit(X_train_trans, y_train)
            
            val_pred = clf.predict(X_val_trans)
            val_proba = clf.predict_proba(X_val_trans)[:, 1]
            non_zero = int(np.sum(np.abs(clf.coef_[0]) > 1e-4))
            
            lasso_sweep.append({
                "c_value": c,
                "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
                "val_f1": round(float(f1_score(y_val, val_pred, zero_division=0)), 4),
                "val_auc": round(float(roc_auc_score(y_val, val_proba)), 4),
                "non_zero_features": non_zero
            })

    # --- 3. Elastic Net Sweep (C sweep with l1_ratio=0.5) ---
    for c in c_values:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(
                penalty="elasticnet",
                C=c,
                l1_ratio=0.5,
                solver="saga",
                tol=1e-3,
                max_iter=200,
                random_state=random_state
            )
            clf.fit(X_train_trans, y_train)
            
            val_pred = clf.predict(X_val_trans)
            val_proba = clf.predict_proba(X_val_trans)[:, 1]
            non_zero = int(np.sum(np.abs(clf.coef_[0]) > 1e-4))
            
            elastic_sweep.append({
                "c_value": c,
                "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
                "val_f1": round(float(f1_score(y_val, val_pred, zero_division=0)), 4),
                "val_auc": round(float(roc_auc_score(y_val, val_proba)), 4),
                "non_zero_features": non_zero
            })

    # Identify optimal C for each regularizer based on validation accuracy
    best_ridge_c = max(ridge_sweep, key=lambda x: x["val_accuracy"])["c_value"]
    best_lasso_c = max(lasso_sweep, key=lambda x: x["val_accuracy"])["c_value"]
    best_elastic_c = max(elastic_sweep, key=lambda x: x["val_accuracy"])["c_value"]

    # Final evaluation on held-out TEST set for optimal models
    best_models_results = {}
    configs = [
        ("Ridge (L2)", "l2", best_ridge_c, None, "lbfgs"),
        ("Lasso (L1)", "l1", best_lasso_c, None, "liblinear"),
        ("Elastic Net (L1+L2)", "elasticnet", best_elastic_c, 0.5, "saga")
    ]

    for name, pen, c_val, l1_r, solv in configs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kwargs = {
                "penalty": pen,
                "C": c_val,
                "solver": solv,
                "max_iter": 500,
                "random_state": random_state
            }
            if l1_r is not None:
                kwargs["l1_ratio"] = l1_r
                kwargs["tol"] = 1e-3
                kwargs["max_iter"] = 200
                
            clf = LogisticRegression(**kwargs)
            pipe = Pipeline(steps=[
                ("preprocessor", preprocessor),
                ("classifier", clf)
            ])
            pipe.fit(X_train, y_train)
            
            test_pred = pipe.predict(X_test)
            test_proba = pipe.predict_proba(X_test)[:, 1]
            
            non_zero_count = int(np.sum(np.abs(clf.coef_[0]) > 1e-4))
            
            # Extract top eliminated features for Lasso
            coef_series = pd.Series(clf.coef_[0], index=feature_names[:len(clf.coef_[0])])
            zeroed_features = coef_series[abs(coef_series) <= 1e-4].index.tolist()
            top_active = coef_series.abs().sort_values(ascending=False).head(10).to_dict()
            
            best_models_results[name] = {
                "best_c": c_val,
                "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
                "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, test_proba)), 4),
                "non_zero_features": non_zero_count,
                "total_features": n_total_features,
                "zeroed_features_count": len(zeroed_features),
                "zeroed_features": zeroed_features[:10],
                "top_active_features": [
                    {"feature": k, "magnitude": round(float(v), 4)} for k, v in top_active.items()
                ],
                "confusion_matrix": confusion_matrix(y_test, test_pred).tolist()
            }

    return {
        "c_values": c_values,
        "ridge_sweep": ridge_sweep,
        "lasso_sweep": lasso_sweep,
        "elastic_sweep": elastic_sweep,
        "best_models_summary": best_models_results
    }


if __name__ == "__main__":
    print("Running Regularization Sweeps...")
    res = run_regularization_experiments()
    print("\nBest Models Summary on Test Set:")
    for model_name, info in res["best_models_summary"].items():
        print(f"\n{model_name} (Best C = {info['best_c']}):")
        print(f"  Accuracy: {info['test_accuracy']}")
        print(f"  F1-Score: {info['f1_score']}")
        print(f"  ROC-AUC:  {info['roc_auc']}")
        print(f"  Active Features: {info['non_zero_features']}/{info['total_features']}")
        if info["zeroed_features_count"] > 0:
            print(f"  Zeroed Features Sample: {info['zeroed_features'][:5]}")
