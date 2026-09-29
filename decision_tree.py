"""
decision_tree.py - Decision Tree Classification, Impurity, Depth Tuning & CCP Pruning

Covers:
1. Criterion comparison: Gini Impurity vs Entropy (Information Gain).
2. Tree depth sweep (1-15): Demonstrating Underfitting -> Optimal Generalization -> Overfitting.
3. Cost-Complexity Pruning (CCP): Finding optimal alpha via validation set to eliminate redundant branches.
4. Comprehensive metrics, tree complexity statistics (depth, leaf count), and feature importances.
"""

from typing import Dict, List, Any
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

from preprocessing import (
    get_train_val_test_split,
    get_preprocessor,
    get_encoded_feature_names
)


def run_decision_tree_experiments(random_state: int = 42) -> Dict[str, Any]:
    """
    Execute full suite of Decision Tree experiments:
    - Gini vs Entropy comparison
    - Max depth sweep (1 to 15)
    - Cost-Complexity Pruning path
    - Optimal model evaluations on test set
    """
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test_split(random_state=random_state)
    
    # Preprocessor without numerical scaling (trees are scale-invariant)
    preprocessor = get_preprocessor(scale_numerical=False)
    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)
    
    feature_names = get_encoded_feature_names(preprocessor)

    # --- 1. Gini vs Entropy Baseline Comparison (Full Trees) ---
    criteria_results = {}
    for crit in ["gini", "entropy"]:
        dt = DecisionTreeClassifier(criterion=crit, random_state=random_state)
        dt.fit(X_train_trans, y_train)
        
        train_acc = dt.score(X_train_trans, y_train)
        val_acc = dt.score(X_val_trans, y_val)
        test_acc = dt.score(X_test_trans, y_test)
        test_proba = dt.predict_proba(X_test_trans)[:, 1]
        
        criteria_results[crit] = {
            "criterion": crit.capitalize(),
            "train_accuracy": round(float(train_acc), 4),
            "val_accuracy": round(float(val_acc), 4),
            "test_accuracy": round(float(test_acc), 4),
            "test_auc": round(float(roc_auc_score(y_test, test_proba)), 4),
            "depth": int(dt.get_depth()),
            "leaves": int(dt.get_n_leaves())
        }

    # --- 2. Max Depth Sweep (1 to 15) ---
    depths = list(range(1, 16))
    depth_sweep = []
    
    for d in depths:
        dt = DecisionTreeClassifier(criterion="gini", max_depth=d, random_state=random_state)
        dt.fit(X_train_trans, y_train)
        
        tr_acc = dt.score(X_train_trans, y_train)
        va_acc = dt.score(X_val_trans, y_val)
        te_acc = dt.score(X_test_trans, y_test)
        
        # Diagnostic categorization
        if d <= 3:
            phase = "Underfitting (High Bias)"
        elif d > 9:
            phase = "Overfitting (High Variance)"
        else:
            phase = "Optimal Balance"
            
        depth_sweep.append({
            "depth": d,
            "train_accuracy": round(float(tr_acc), 4),
            "val_accuracy": round(float(va_acc), 4),
            "test_accuracy": round(float(te_acc), 4),
            "leaves": int(dt.get_n_leaves()),
            "phase": phase
        })

    # Select optimal depth based strictly on validation accuracy
    best_depth_entry = max(depth_sweep, key=lambda x: x["val_accuracy"])
    optimal_depth = best_depth_entry["depth"]

    # --- 3. Cost-Complexity Pruning (CCP) Experiment ---
    full_tree = DecisionTreeClassifier(criterion="gini", random_state=random_state)
    full_tree.fit(X_train_trans, y_train)
    
    path = full_tree.cost_complexity_pruning_path(X_train_trans, y_train)
    ccp_alphas = path.ccp_alphas
    impurities = path.impurities
    
    # Subsample alphas for evaluation if path is very large (sample 25 representative points)
    if len(ccp_alphas) > 25:
        indices = np.linspace(0, len(ccp_alphas) - 1, 25, dtype=int)
        sampled_alphas = ccp_alphas[indices]
    else:
        sampled_alphas = ccp_alphas

    pruning_sweep = []
    for alpha in sampled_alphas:
        if alpha < 0:
            continue
        dt_pruned = DecisionTreeClassifier(criterion="gini", ccp_alpha=alpha, random_state=random_state)
        dt_pruned.fit(X_train_trans, y_train)
        
        tr_acc = dt_pruned.score(X_train_trans, y_train)
        va_acc = dt_pruned.score(X_val_trans, y_val)
        
        pruning_sweep.append({
            "alpha": float(round(alpha, 6)),
            "depth": int(dt_pruned.get_depth()),
            "leaves": int(dt_pruned.get_n_leaves()),
            "train_accuracy": round(float(tr_acc), 4),
            "val_accuracy": round(float(va_acc), 4)
        })

    best_pruning_entry = max(pruning_sweep, key=lambda x: x["val_accuracy"])
    best_alpha = best_pruning_entry["alpha"]

    # --- 4. Final Head-to-Head Comparison Models ---
    # Model A: Full / Unconstrained Tree
    deep_tree = DecisionTreeClassifier(criterion="gini", random_state=random_state)
    deep_tree.fit(X_train_trans, y_train)
    deep_test_pred = deep_tree.predict(X_test_trans)
    deep_test_proba = deep_tree.predict_proba(X_test_trans)[:, 1]

    # Model B: Optimal Depth Constrained Tree
    opt_depth_tree = DecisionTreeClassifier(criterion="gini", max_depth=optimal_depth, random_state=random_state)
    opt_depth_tree.fit(X_train_trans, y_train)
    opt_test_pred = opt_depth_tree.predict(X_test_trans)
    opt_test_proba = opt_depth_tree.predict_proba(X_test_trans)[:, 1]

    # Model C: Optimal CCP Pruned Tree
    pruned_tree = DecisionTreeClassifier(criterion="gini", ccp_alpha=best_alpha, random_state=random_state)
    pruned_tree.fit(X_train_trans, y_train)
    pruned_test_pred = pruned_tree.predict(X_test_trans)
    pruned_test_proba = pruned_tree.predict_proba(X_test_trans)[:, 1]

    # Build final serializable pipeline for the best decision tree
    best_dt_pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", opt_depth_tree)
    ])

    # Top Feature Importances from optimal depth tree
    importances = opt_depth_tree.feature_importances_
    feat_imp_df = pd.DataFrame({
        "feature": feature_names[:len(importances)],
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    
    top_features = feat_imp_df.head(15).to_dict(orient="records")

    comparison_table = [
        {
            "model": "Unconstrained Tree (Deep)",
            "train_accuracy": round(float(deep_tree.score(X_train_trans, y_train)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, deep_test_pred)), 4),
            "precision": round(float(precision_score(y_test, deep_test_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, deep_test_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, deep_test_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, deep_test_proba)), 4),
            "depth": int(deep_tree.get_depth()),
            "leaves": int(deep_tree.get_n_leaves()),
            "status": "Overfitted"
        },
        {
            "model": f"Optimal-Depth Tree (max_depth={optimal_depth})",
            "train_accuracy": round(float(opt_depth_tree.score(X_train_trans, y_train)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, opt_test_pred)), 4),
            "precision": round(float(precision_score(y_test, opt_test_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, opt_test_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, opt_test_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, opt_test_proba)), 4),
            "depth": int(opt_depth_tree.get_depth()),
            "leaves": int(opt_depth_tree.get_n_leaves()),
            "status": "Optimal Generalization"
        },
        {
            "model": f"CCP Pruned Tree (alpha={best_alpha:.5f})",
            "train_accuracy": round(float(pruned_tree.score(X_train_trans, y_train)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, pruned_test_pred)), 4),
            "precision": round(float(precision_score(y_test, pruned_test_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pruned_test_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, pruned_test_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, pruned_test_proba)), 4),
            "depth": int(pruned_tree.get_depth()),
            "leaves": int(pruned_tree.get_n_leaves()),
            "status": "Post-Pruned"
        }
    ]

    return {
        "criteria_comparison": criteria_results,
        "depth_sweep": depth_sweep,
        "optimal_depth": optimal_depth,
        "pruning_sweep": pruning_sweep,
        "best_alpha": best_alpha,
        "comparison_table": comparison_table,
        "top_features": top_features,
        "confusion_matrix": confusion_matrix(y_test, opt_test_pred).tolist(),
        "pipeline": best_dt_pipe
    }


if __name__ == "__main__":
    print("Running Decision Tree Experiments...")
    res = run_decision_tree_experiments()
    print("\nCriteria Comparison:", res["criteria_comparison"])
    print(f"\nOptimal Tree Depth: {res['optimal_depth']}")
    print(f"Optimal CCP Alpha: {res['best_alpha']}")
    print("\nDecision Tree Comparison Table:")
    for row in res["comparison_table"]:
        print(f"  {row['model']:<35} | Train Acc: {row['train_accuracy']} | Test Acc: {row['test_accuracy']} | Depth: {row['depth']} | Leaves: {row['leaves']}")
