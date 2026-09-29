"""
RandomForest.py - Random Forest Ensemble Classifier, OOB Analysis & Permutation Importance

Implements the final major model of the current project phase:
1. Random Forest Classifier with Bagging & Bootstrap Sampling.
2. Out-of-Bag (OOB) error estimation and convergence experiment across tree counts (10 to 200).
3. Feature subsampling comparison (sqrt, log2, None).
4. Direct head-to-head comparison: Single Decision Tree vs Random Forest Ensemble.
5. Permutation Feature Importance (mean & std) evaluated on the held-out test partition.
"""

from typing import Dict, List, Any
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

from preprocessing import (
    get_train_val_test_split,
    get_preprocessor,
    get_encoded_feature_names
)


def run_random_forest_experiments(random_state: int = 42) -> Dict[str, Any]:
    """
    Execute full suite of Random Forest experiments:
    - Baseline 200-tree RF with OOB score
    - OOB convergence curve across n_estimators (10, 25, 50, 100, 150, 200)
    - max_features subsampling comparison (sqrt, log2, None)
    - Permutation feature importance
    - Decision Tree vs Random Forest benchmark
    """
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test_split(random_state=random_state)
    
    # Preprocessor (unscaled numerical features optimal for tree ensembles)
    preprocessor = get_preprocessor(scale_numerical=False)
    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)
    
    feature_names = get_encoded_feature_names(preprocessor)

    # --- 1. Primary Random Forest Model (200 Trees) ---
    rf_primary = RandomForestClassifier(
        n_estimators=200,
        criterion="gini",
        max_features="sqrt",
        oob_score=True,
        random_state=random_state,
        n_jobs=-1
    )
    rf_primary.fit(X_train_trans, y_train)

    val_pred = rf_primary.predict(X_val_trans)
    test_pred = rf_primary.predict(X_test_trans)
    test_proba = rf_primary.predict_proba(X_test_trans)[:, 1]

    oob_score_val = float(rf_primary.oob_score_)
    val_acc = float(accuracy_score(y_val, val_pred))
    test_acc = float(accuracy_score(y_test, test_pred))
    test_prec = float(precision_score(y_test, test_pred, zero_division=0))
    test_rec = float(recall_score(y_test, test_pred, zero_division=0))
    test_f1 = float(f1_score(y_test, test_pred, zero_division=0))
    test_auc = float(roc_auc_score(y_test, test_proba))

    cm = confusion_matrix(y_test, test_pred)
    tn, fp, fn, tp = cm.ravel()

    # ROC Curve coordinates
    fpr, tpr, _ = roc_curve(y_test, test_proba)
    step = max(1, len(fpr) // 100)
    roc_data = {
        "fpr": fpr[::step].round(4).tolist(),
        "tpr": tpr[::step].round(4).tolist(),
        "auc": round(test_auc, 4)
    }

    # --- 2. OOB & Validation Accuracy vs Number of Trees Sweep ---
    tree_counts = [10, 25, 50, 100, 150, 200, 300]
    oob_sweep = []

    for n_trees in tree_counts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rf_step = RandomForestClassifier(
                n_estimators=n_trees,
                max_features="sqrt",
                oob_score=True,
                random_state=random_state,
                n_jobs=-1
            )
            rf_step.fit(X_train_trans, y_train)
            
            va_acc = float(rf_step.score(X_val_trans, y_val))
            te_acc = float(rf_step.score(X_test_trans, y_test))
            oob_acc = float(rf_step.oob_score_)
            
            oob_sweep.append({
                "n_estimators": n_trees,
                "oob_accuracy": round(oob_acc, 4),
                "val_accuracy": round(va_acc, 4),
                "test_accuracy": round(te_acc, 4)
            })

    # --- 3. Feature Subsampling (max_features) Comparison ---
    subsampling_options = [
        ("sqrt (Default: ~7 features)", "sqrt"),
        ("log2 (~6 features)", "log2"),
        ("None (All 49 features / Bagging)", 1.0)
    ]
    subsampling_results = []

    for label, mf in subsampling_options:
        rf_mf = RandomForestClassifier(
            n_estimators=100,
            max_features=mf,
            oob_score=True,
            random_state=random_state,
            n_jobs=-1
        )
        rf_mf.fit(X_train_trans, y_train)
        
        v_pred = rf_mf.predict(X_val_trans)
        t_pred = rf_mf.predict(X_test_trans)
        t_proba = rf_mf.predict_proba(X_test_trans)[:, 1]
        
        subsampling_results.append({
            "setting": label,
            "val_accuracy": round(float(accuracy_score(y_val, v_pred)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, t_pred)), 4),
            "precision": round(float(precision_score(y_test, t_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, t_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, t_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, t_proba)), 4),
            "oob_score": round(float(rf_mf.oob_score_), 4)
        })

    # --- 4. Permutation Feature Importance ---
    # Course handout specifically requires Permutation Importance rather than solely Gini MDI
    perm_result = permutation_importance(
        rf_primary,
        X_test_trans,
        y_test,
        n_repeats=5,
        random_state=random_state,
        n_jobs=-1
    )

    perm_df = pd.DataFrame({
        "feature": feature_names[:len(perm_result.importances_mean)],
        "importance_mean": perm_result.importances_mean,
        "importance_std": perm_result.importances_std
    }).sort_values(by="importance_mean", ascending=False)

    top_perm_features = perm_df.head(15).round(4).to_dict(orient="records")

    # Also compute standard Gini MDI importance for comparison
    mdi_df = pd.DataFrame({
        "feature": feature_names[:len(rf_primary.feature_importances_)],
        "importance": rf_primary.feature_importances_
    }).sort_values(by="importance", ascending=False)
    top_mdi_features = mdi_df.head(15).round(4).to_dict(orient="records")
    plt.figure(figsize=(8, 8))

    top_features = mdi_df.head(15)

    sns.barplot(
        x=top_features["importance"],
        y=top_features["feature"]
    )

    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()

    # --- 5. Decision Tree vs Random Forest Benchmark ---
    # Train tuned single decision tree for fair head-to-head comparison
    dt_tuned = DecisionTreeClassifier(max_depth=9, random_state=random_state)
    dt_tuned.fit(X_train_trans, y_train)
    dt_test_pred = dt_tuned.predict(X_test_trans)
    dt_test_proba = dt_tuned.predict_proba(X_test_trans)[:, 1]

    dt_vs_rf_comparison = [
        {
            "model": "Single Decision Tree (Tuned Depth=9)",
            "accuracy": round(float(accuracy_score(y_test, dt_test_pred)), 4),
            "precision": round(float(precision_score(y_test, dt_test_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, dt_test_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, dt_test_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, dt_test_proba)), 4),
            "oob_score": "N/A (No Bootstrap)",
            "variance": "Higher (Single Split Sensitive)"
        },
        {
            "model": "Random Forest Ensemble (200 Trees)",
            "accuracy": round(test_acc, 4),
            "precision": round(test_prec, 4),
            "recall": round(test_rec, 4),
            "f1_score": round(test_f1, 4),
            "roc_auc": round(test_auc, 4),
            "oob_score": round(oob_score_val, 4),
            "variance": "Lower (Averaged Ensemble)"
        }
    ]

    # Full serializable pipeline for persistence
    rf_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf_primary)
    ])

    return {
        "model_name": "Random Forest Classifier (200 Trees)",
        "metrics": {
            "oob_score": round(oob_score_val, 4),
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
        "oob_sweep": oob_sweep,
        "subsampling_results": subsampling_results,
        "permutation_importance": top_perm_features,
        "mdi_importance": top_mdi_features,
        "dt_vs_rf_comparison": dt_vs_rf_comparison,
        "classification_report": classification_report(y_test, test_pred, output_dict=True, zero_division=0),
        "pipeline": rf_pipeline
    }


if __name__ == "__main__":
    print("Running Random Forest Experiments...")
    res = run_random_forest_experiments()
    print("\nRandom Forest Test Metrics:", res["metrics"])
    print("\nOOB Convergence Sweep:")
    for row in res["oob_sweep"]:
        print(f"  Trees: {row['n_estimators']:>3} | OOB Acc: {row['oob_accuracy']:.4f} | Val Acc: {row['val_accuracy']:.4f} | Test Acc: {row['test_accuracy']:.4f}")
    print("\nTop 5 Permutation Features:")
    for f in res["permutation_importance"][:5]:
        print(f"  {f['feature']}: Mean Drop = {f['importance_mean']:.4f} (+/- {f['importance_std']:.4f})")
    print("\nDecision Tree vs Random Forest:")
    for row in res["dt_vs_rf_comparison"]:
        print(f"  {row['model']:<38} | Acc: {row['accuracy']} | F1: {row['f1_score']} | AUC: {row['roc_auc']} | OOB: {row['oob_score']}")