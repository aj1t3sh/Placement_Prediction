"""
model_evaluation.py - Master Evaluation Suite, Leaderboard & Model Persistence

Aggregates evaluations across all trained models (Logistic Regression, Ridge,
Lasso, Elastic Net, Decision Tree variants, and Random Forest Ensemble).
Generates unified ROC curves, comparative performance tables, and serializes
complete trained pipelines to the `models/` directory.
"""

import os
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import joblib

from logistic_regression import train_logistic_regression
from regularization import run_regularization_experiments
from decision_tree import run_decision_tree_experiments
from RandomForest import run_random_forest_experiments

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def ensure_models_dir():
    """Ensure models directory exists."""
    os.makedirs(MODELS_DIR, exist_ok=True)


def get_master_evaluation(save_artifacts: bool = True) -> Dict[str, Any]:
    """
    Execute all model pipelines, compute comprehensive multi-model leaderboard,
    and persist pipelines to joblib files.
    """
    ensure_models_dir()
    
    # 1. Train & evaluate Logistic Regression
    lr_res = train_logistic_regression()
    
    # 2. Train & evaluate Regularized variants
    reg_res = run_regularization_experiments()
    
    # 3. Train & evaluate Decision Trees
    dt_res = run_decision_tree_experiments()
    
    # 4. Train & evaluate Random Forest
    rf_res = run_random_forest_experiments()

    # 5. Save model artifacts with joblib
    if save_artifacts:
        joblib.dump(lr_res["pipeline"], os.path.join(MODELS_DIR, "logistic_regression_pipeline.joblib"))
        joblib.dump(dt_res["pipeline"], os.path.join(MODELS_DIR, "decision_tree_pipeline.joblib"))
        joblib.dump(rf_res["pipeline"], os.path.join(MODELS_DIR, "random_forest_pipeline.joblib"))

    # 6. Build Master Leaderboard Table
    leaderboard = []

    # Logistic Regression
    leaderboard.append({
        "model_name": "Logistic Regression (Standard)",
        "family": "Linear Classification",
        "validation_accuracy": lr_res["metrics"]["validation_accuracy"],
        "test_accuracy": lr_res["metrics"]["test_accuracy"],
        "precision": lr_res["metrics"]["precision"],
        "recall": lr_res["metrics"]["recall"],
        "f1_score": lr_res["metrics"]["f1_score"],
        "roc_auc": lr_res["metrics"]["roc_auc"],
        "oob_score": "N/A",
        "complexity": "49 coefficients",
        "best_hyperparameters": "C = infinity (unregularized)"
    })

    # Ridge
    ridge_info = reg_res["best_models_summary"]["Ridge (L2)"]
    leaderboard.append({
        "model_name": "Ridge Logistic Regression (L2)",
        "family": "Regularized Linear",
        "validation_accuracy": max(reg_res["ridge_sweep"], key=lambda x: x["val_accuracy"])["val_accuracy"],
        "test_accuracy": ridge_info["test_accuracy"],
        "precision": ridge_info["precision"],
        "recall": ridge_info["recall"],
        "f1_score": ridge_info["f1_score"],
        "roc_auc": ridge_info["roc_auc"],
        "oob_score": "N/A",
        "complexity": f"{ridge_info['non_zero_features']} active features (L2 weight decay)",
        "best_hyperparameters": f"C = {ridge_info['best_c']}"
    })

    # Lasso
    lasso_info = reg_res["best_models_summary"]["Lasso (L1)"]
    leaderboard.append({
        "model_name": "Lasso Logistic Regression (L1)",
        "family": "Regularized Linear (Sparse)",
        "validation_accuracy": max(reg_res["lasso_sweep"], key=lambda x: x["val_accuracy"])["val_accuracy"],
        "test_accuracy": lasso_info["test_accuracy"],
        "precision": lasso_info["precision"],
        "recall": lasso_info["recall"],
        "f1_score": lasso_info["f1_score"],
        "roc_auc": lasso_info["roc_auc"],
        "oob_score": "N/A",
        "complexity": f"{lasso_info['non_zero_features']} active features ({lasso_info['zeroed_features_count']} zeroed)",
        "best_hyperparameters": f"C = {lasso_info['best_c']}"
    })

    # Elastic Net
    elastic_info = reg_res["best_models_summary"]["Elastic Net (L1+L2)"]
    leaderboard.append({
        "model_name": "Elastic Net (L1 + L2)",
        "family": "Regularized Linear (Hybrid)",
        "validation_accuracy": max(reg_res["elastic_sweep"], key=lambda x: x["val_accuracy"])["val_accuracy"],
        "test_accuracy": elastic_info["test_accuracy"],
        "precision": elastic_info["precision"],
        "recall": elastic_info["recall"],
        "f1_score": elastic_info["f1_score"],
        "roc_auc": elastic_info["roc_auc"],
        "oob_score": "N/A",
        "complexity": f"{elastic_info['non_zero_features']} active features",
        "best_hyperparameters": f"C = {elastic_info['best_c']}, l1_ratio = 0.5"
    })

    # Decision Tree (Optimal Depth)
    dt_opt_row = next(r for r in dt_res["comparison_table"] if "Optimal-Depth" in r["model"])
    leaderboard.append({
        "model_name": "Decision Tree (Depth Tuned)",
        "family": "Single Tree Partitioning",
        "validation_accuracy": max(dt_res["depth_sweep"], key=lambda x: x["val_accuracy"])["val_accuracy"],
        "test_accuracy": dt_opt_row["test_accuracy"],
        "precision": dt_opt_row["precision"],
        "recall": dt_opt_row["recall"],
        "f1_score": dt_opt_row["f1_score"],
        "roc_auc": dt_opt_row["roc_auc"],
        "oob_score": "N/A (No Bootstrap)",
        "complexity": f"Depth = {dt_opt_row['depth']}, Leaves = {dt_opt_row['leaves']}",
        "best_hyperparameters": f"max_depth = {dt_res['optimal_depth']}"
    })

    # Decision Tree (CCP Pruned)
    dt_pruned_row = next(r for r in dt_res["comparison_table"] if "CCP Pruned" in r["model"])
    leaderboard.append({
        "model_name": "Decision Tree (Cost-Complexity Pruned)",
        "family": "Single Tree (Post-Pruned)",
        "validation_accuracy": max(dt_res["pruning_sweep"], key=lambda x: x["val_accuracy"])["val_accuracy"],
        "test_accuracy": dt_pruned_row["test_accuracy"],
        "precision": dt_pruned_row["precision"],
        "recall": dt_pruned_row["recall"],
        "f1_score": dt_pruned_row["f1_score"],
        "roc_auc": dt_pruned_row["roc_auc"],
        "oob_score": "N/A (No Bootstrap)",
        "complexity": f"Depth = {dt_pruned_row['depth']}, Leaves = {dt_pruned_row['leaves']}",
        "best_hyperparameters": f"ccp_alpha = {dt_res['best_alpha']:.6f}"
    })

    # Random Forest Ensemble
    leaderboard.append({
        "model_name": "Random Forest Ensemble (200 Trees)",
        "family": "Bagging & Feature Subsampling Ensemble",
        "validation_accuracy": rf_res["metrics"]["validation_accuracy"],
        "test_accuracy": rf_res["metrics"]["test_accuracy"],
        "precision": rf_res["metrics"]["precision"],
        "recall": rf_res["metrics"]["recall"],
        "f1_score": rf_res["metrics"]["f1_score"],
        "roc_auc": rf_res["metrics"]["roc_auc"],
        "oob_score": rf_res["metrics"]["oob_score"],
        "complexity": "200 Trees (Bootstrap + sqrt subsampling)",
        "best_hyperparameters": "n_estimators = 200, max_features = sqrt"
    })

    # Sort leaderboard by Test Accuracy descending
    leaderboard.sort(key=lambda x: x["test_accuracy"], reverse=True)

    # 7. Combined ROC Curves for Overlay Chart
    combined_roc = {
        "logistic_regression": lr_res["roc_curve"],
        "random_forest": rf_res["roc_curve"]
    }

    # 8. Saved Artifacts Metadata
    saved_artifacts = [
        {
            "name": "Logistic Regression Pipeline",
            "filename": "logistic_regression_pipeline.joblib",
            "path": os.path.join(MODELS_DIR, "logistic_regression_pipeline.joblib"),
            "size_kb": round(os.path.getsize(os.path.join(MODELS_DIR, "logistic_regression_pipeline.joblib")) / 1024, 2) if os.path.exists(os.path.join(MODELS_DIR, "logistic_regression_pipeline.joblib")) else 0,
            "description": "ColumnTransformer (imputer, scaling, one-hot) + LogisticRegression"
        },
        {
            "name": "Decision Tree Pipeline",
            "filename": "decision_tree_pipeline.joblib",
            "path": os.path.join(MODELS_DIR, "decision_tree_pipeline.joblib"),
            "size_kb": round(os.path.getsize(os.path.join(MODELS_DIR, "decision_tree_pipeline.joblib")) / 1024, 2) if os.path.exists(os.path.join(MODELS_DIR, "decision_tree_pipeline.joblib")) else 0,
            "description": f"ColumnTransformer (imputer, one-hot) + DecisionTreeClassifier (max_depth={dt_res['optimal_depth']})"
        },
        {
            "name": "Random Forest Pipeline",
            "filename": "random_forest_pipeline.joblib",
            "path": os.path.join(MODELS_DIR, "random_forest_pipeline.joblib"),
            "size_kb": round(os.path.getsize(os.path.join(MODELS_DIR, "random_forest_pipeline.joblib")) / 1024, 2) if os.path.exists(os.path.join(MODELS_DIR, "random_forest_pipeline.joblib")) else 0,
            "description": "ColumnTransformer (imputer, one-hot) + RandomForestClassifier (200 trees, oob_score=True)"
        }
    ]

    return {
        "leaderboard": leaderboard,
        "combined_roc": combined_roc,
        "saved_artifacts": saved_artifacts,
        "raw_results": {
            "logistic_regression": lr_res,
            "regularization": reg_res,
            "decision_tree": dt_res,
            "random_forest": rf_res
        }
    }


if __name__ == "__main__":
    print("Running Master Model Evaluation & Artifact Persistence...")
    master = get_master_evaluation(save_artifacts=True)
    print("\nMASTER LEADERBOARD (Sorted by Test Accuracy):")
    df_lead = pd.DataFrame(master["leaderboard"])
    print(df_lead[["model_name", "test_accuracy", "f1_score", "roc_auc", "oob_score"]].to_string(index=False))
    print("\nSaved Artifacts:")
    for art in master["saved_artifacts"]:
        print(f"  - {art['name']}: {art['path']} ({art['size_kb']} KB)")
