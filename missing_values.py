"""
missing_values.py - Missing Value Analysis, Strategy Comparison & Selection

Comprehensive missing-value evaluation module covering:
1. Missing-value audit (count, percentage, rows with nulls, feature type separation).
2. Five distinct numerical missing-value strategies:
   - "drop": Drop rows with missing values (aligning y).
   - "mean": SimpleImputer(strategy="mean").
   - "median": SimpleImputer(strategy="median").
   - "knn": KNNImputer(n_neighbors=5).
   - "iterative": IterativeImputer(random_state=42).
3. Categorical missing-value strategy:
   - SimpleImputer(strategy="most_frequent") + OneHotEncoder/OrdinalEncoder.
4. Strict data-leakage safeguards: All imputers are fitted on TRAINING DATA ONLY.
5. Systematic validation-based strategy evaluation using a baseline Decision Tree (max_depth=6).
6. Assertion validation (asserting zero remaining nulls).
"""

from typing import Dict, List, Tuple, Any, Optional
import warnings
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from preprocessing import (
    prepare_data,
    get_train_val_test_split,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN
)


def analyze_missing_values(df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Audit missing values across raw features:
    - Missing count and percentage per column.
    - Count and percentage of rows containing at least one missing value.
    - Separation into numerical and categorical columns.
    """
    if df is None:
        X, _ = prepare_data()
        df = X

    n_total_rows = len(df)
    missing_counts = df.isnull().sum()
    missing_pcts = (missing_counts / n_total_rows * 100).round(2)

    col_audit = []
    for col in df.columns:
        cnt = int(missing_counts[col])
        pct = float(missing_pcts[col])
        is_num = col in NUMERICAL_FEATURES
        col_audit.append({
            "column": col,
            "missing_count": cnt,
            "missing_percentage": pct,
            "feature_type": "Numerical" if is_num else "Categorical",
            "has_missing": cnt > 0
        })

    # Sort so columns with missing values appear on top
    col_audit.sort(key=lambda x: x["missing_count"], reverse=True)

    # Calculate row-level missing statistics
    rows_with_null = int(df.isnull().any(axis=1).sum())
    rows_with_null_pct = round((rows_with_null / n_total_rows) * 100, 2)

    missing_num_cols = [c for c in NUMERICAL_FEATURES if c in df.columns and df[c].isnull().sum() > 0]
    missing_cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns and df[c].isnull().sum() > 0]

    return {
        "total_rows": n_total_rows,
        "total_columns": len(df.columns),
        "rows_with_at_least_one_missing": rows_with_null,
        "rows_with_at_least_one_missing_pct": rows_with_null_pct,
        "column_audit": col_audit,
        "missing_numerical_columns": missing_num_cols,
        "missing_categorical_columns": missing_cat_cols,
        "clean_columns_count": len([c for c in col_audit if not c["has_missing"]])
    }


def build_imputed_sets(
    strategy: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    num_cols: List[str] = NUMERICAL_FEATURES,
    missing_num_cols: Optional[List[str]] = None,
    y_train: Optional[pd.Series] = None,
    y_test: Optional[pd.Series] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.Series], Optional[pd.Series]]:
    """
    Reusable imputation builder for numerical features.
    
    Supported strategies:
    - "drop": Drops rows containing missing values from train and test, aligning y.
    - "mean": SimpleImputer(strategy="mean") fitted on X_train ONLY.
    - "median": SimpleImputer(strategy="median") fitted on X_train ONLY.
    - "knn": KNNImputer(n_neighbors=5) fitted on X_train ONLY.
    - "iterative": IterativeImputer(random_state=42) fitted on X_train ONLY.
    """
    strategy = strategy.lower().strip()
    X_tr = X_train.copy()
    X_te = X_test.copy()
    y_tr = y_train.copy() if y_train is not None else None
    y_te = y_test.copy() if y_test is not None else None

    # Determine numerical columns to operate on
    active_num_cols = [c for c in num_cols if c in X_tr.columns]

    if strategy == "drop":
        # Drop rows with nulls in numerical columns
        train_mask = X_tr[active_num_cols].notnull().all(axis=1)
        test_mask = X_te[active_num_cols].notnull().all(axis=1)

        X_tr = X_tr[train_mask]
        X_te = X_te[test_mask]

        if y_tr is not None:
            y_tr = y_tr[train_mask]
        if y_te is not None:
            y_te = y_te[test_mask]

        return X_tr, X_te, y_tr, y_te

    # Build appropriate numerical imputer
    if strategy == "mean":
        imputer = SimpleImputer(strategy="mean")
    elif strategy == "median":
        imputer = SimpleImputer(strategy="median")
    elif strategy == "knn":
        imputer = KNNImputer(n_neighbors=5)
    elif strategy == "iterative":
        imputer = IterativeImputer(max_iter=10, random_state=42)
    else:
        raise ValueError(f"Unsupported imputation strategy: '{strategy}'. Choose from: 'drop', 'mean', 'median', 'knn', 'iterative'.")

    # CRITICAL LEAKAGE SAFEGUARD: Fit imputer on X_train ONLY
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imputer.fit(X_tr[active_num_cols])
        X_tr[active_num_cols] = imputer.transform(X_tr[active_num_cols])
        X_te[active_num_cols] = imputer.transform(X_te[active_num_cols])

    return X_tr, X_te, y_tr, y_te


def evaluate_imputation_strategies(random_state: int = 42) -> Dict[str, Any]:
    """
    Compare all 5 missing-value strategies using a controlled Decision Tree model (max_depth=6).
    Uses validation performance to dynamically select the winning strategy.
    """
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test_split(random_state=random_state)
    
    missing_info = analyze_missing_values(X_train)
    strategies = ["drop", "mean", "median", "knn", "iterative"]
    results = []

    for strat in strategies:
        # 1. Impute numerical features (fit on train only)
        if strat == "drop":
            # For drop, drop from train and val
            X_tr_imp, X_val_imp, y_tr_aligned, y_val_aligned = build_imputed_sets(
                "drop", X_train, X_val, NUMERICAL_FEATURES, y_train=y_train, y_test=y_val
            )
            # Also drop for test evaluation
            _, X_te_imp, _, y_te_aligned = build_imputed_sets(
                "drop", X_train, X_test, NUMERICAL_FEATURES, y_train=y_train, y_test=y_test
            )
        else:
            X_tr_imp, X_val_imp, y_tr_aligned, y_val_aligned = build_imputed_sets(
                strat, X_train, X_val, NUMERICAL_FEATURES, y_train=y_train, y_test=y_val
            )
            _, X_te_imp, _, y_te_aligned = build_imputed_sets(
                strat, X_train, X_test, NUMERICAL_FEATURES, y_train=y_train, y_test=y_test
            )

        # 2. Categorical preprocessing: most_frequent imputation + OneHotEncoder (fit on train only)
        cat_imputer = SimpleImputer(strategy="most_frequent")
        cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

        cat_tr = cat_imputer.fit_transform(X_tr_imp[CATEGORICAL_FEATURES])
        cat_val = cat_imputer.transform(X_val_imp[CATEGORICAL_FEATURES])
        cat_te = cat_imputer.transform(X_te_imp[CATEGORICAL_FEATURES])

        cat_tr_enc = cat_encoder.fit_transform(cat_tr)
        cat_val_enc = cat_encoder.transform(cat_val)
        cat_te_enc = cat_encoder.transform(cat_te)

        # Combine numerical and encoded categorical arrays
        X_tr_final = np.hstack([X_tr_imp[NUMERICAL_FEATURES].values, cat_tr_enc])
        X_val_final = np.hstack([X_val_imp[NUMERICAL_FEATURES].values, cat_val_enc])
        X_te_final = np.hstack([X_te_imp[NUMERICAL_FEATURES].values, cat_te_enc])

        # 3. Fit controlled baseline Decision Tree
        clf = DecisionTreeClassifier(max_depth=6, random_state=random_state)
        clf.fit(X_tr_final, y_tr_aligned)

        val_pred = clf.predict(X_val_final)
        val_proba = clf.predict_proba(X_val_final)[:, 1]
        
        test_pred = clf.predict(X_te_final)
        test_proba = clf.predict_proba(X_te_final)[:, 1]

        val_acc = float(accuracy_score(y_val_aligned, val_pred))
        test_acc = float(accuracy_score(y_te_aligned, test_pred))
        test_prec = float(precision_score(y_te_aligned, test_pred, zero_division=0))
        test_rec = float(recall_score(y_te_aligned, test_pred, zero_division=0))
        test_f1 = float(f1_score(y_te_aligned, test_pred, zero_division=0))
        test_auc = float(roc_auc_score(y_te_aligned, test_proba))

        results.append({
            "strategy": strat.capitalize(),
            "strategy_key": strat,
            "train_rows": len(X_tr_imp),
            "test_rows": len(X_te_imp),
            "retained_train_pct": round(len(X_tr_imp) / len(X_train) * 100, 1),
            "val_accuracy": round(val_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "precision": round(test_prec, 4),
            "recall": round(test_rec, 4),
            "f1_score": round(test_f1, 4),
            "roc_auc": round(test_auc, 4)
        })

    # Sort by validation accuracy descending
    results.sort(key=lambda x: x["val_accuracy"], reverse=True)
    
    # Determine the winning strategy from the experiment (not hard-coded)
    best_entry = results[0]
    selected_strategy = best_entry["strategy_key"]

    # Rebuild final datasets using the selected winning strategy and assert zero nulls
    X_train_final, X_test_final, _, _ = build_imputed_sets(
        selected_strategy, X_train, X_test, NUMERICAL_FEATURES
    )

    # Categorical imputer for final assertion check
    cat_imp = SimpleImputer(strategy="most_frequent")
    X_train_final[CATEGORICAL_FEATURES] = cat_imp.fit_transform(X_train_final[CATEGORICAL_FEATURES])
    X_test_final[CATEGORICAL_FEATURES] = cat_imp.transform(X_test_final[CATEGORICAL_FEATURES])

    # Assert zero remaining missing values
    train_nulls = int(X_train_final.isnull().sum().sum())
    test_nulls = int(X_test_final.isnull().sum().sum())
    assert train_nulls == 0, f"X_train_final contains {train_nulls} missing values!"
    assert test_nulls == 0, f"X_test_final contains {test_nulls} missing values!"

    print(f"Chosen imputation strategy: {selected_strategy}")
    print("Missing-value handling PASSED")

    return {
        "missing_analysis": missing_info,
        "comparison_table": results,
        "selected_strategy": selected_strategy,
        "selected_strategy_name": best_entry["strategy"],
        "validation_passed": True,
        "remaining_train_nulls": train_nulls,
        "remaining_test_nulls": test_nulls,
        "final_train_rows": len(X_train_final),
        "final_test_rows": len(X_test_final),
        "justification": f"Selected '{best_entry['strategy']}' based on highest validation accuracy ({best_entry['val_accuracy']:.4f}) and zero data loss ({best_entry['retained_train_pct']}% retained rows vs {results[-1]['retained_train_pct']}% for Drop)."
    }


if __name__ == "__main__":
    print("Running Missing-Value Analysis & Strategy Comparison...")
    eval_res = evaluate_imputation_strategies()
    print("\nMissing Values Column Audit:")
    for col_info in eval_res["missing_analysis"]["column_audit"]:
        if col_info["has_missing"]:
            print(f"  {col_info['column']:<20} | Missing: {col_info['missing_count']:>5} ({col_info['missing_percentage']}%) | Type: {col_info['feature_type']}")
    
    print(f"\nRows with at least one missing value: {eval_res['missing_analysis']['rows_with_at_least_one_missing']} ({eval_res['missing_analysis']['rows_with_at_least_one_missing_pct']}%)")
    
    print("\nImputation Strategy Benchmark Table (Sorted by Val Accuracy):")
    df_comp = pd.DataFrame(eval_res["comparison_table"])
    print(df_comp[["strategy", "train_rows", "val_accuracy", "test_accuracy", "f1_score", "roc_auc"]].to_string(index=False))
    
    print(f"\nSelected Strategy: {eval_res['selected_strategy']}")
    print(f"Assertion Check: Remaining Nulls (Train: {eval_res['remaining_train_nulls']}, Test: {eval_res['remaining_test_nulls']})")
    print(f"Justification: {eval_res['justification']}")
