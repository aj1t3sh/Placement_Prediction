"""
preprocessing.py - Data Preprocessing & Leakage-Free Pipeline Builder

This module defines the feature sets, handles missing values, encodes categorical
variables, optionally scales numerical features, and creates leak-free pipelines
for placement classification.

DATA LEAKAGE SAFEGUARDS:
Excluded Columns:
1. 'StudentID': Identifier with no genuine predictive relationship.
2. 'Salary Package': Post-placement outcome variable (0 for unplaced, >0 for placed).
   Using this creates direct target leakage.
3. 'CGPA_Tier': Categorical binning of CGPA ('Low', 'Mid', 'High') - redundant and collinear
   with continuous CGPA.
4. 'IsAnomaly': Synthetic anomaly flag added during synthetic dataset generation.
"""

import os
from typing import Tuple, List, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from load_data import DATA_PATH, load_data

# Target definition
TARGET_COLUMN = "PlacementStatus"

# Columns strictly excluded to prevent data leakage and ID overfitting
EXCLUDED_COLUMNS = [
    "StudentID",        # Unique Identifier
    "Salary Package",   # Target leakage (post-outcome salary)
    "CGPA_Tier",        # Redundant discretization of continuous CGPA
    "IsAnomaly"         # Post-hoc synthetic anomaly flag
]

# Valid predictive features
CATEGORICAL_FEATURES = [
    "Gender",
    "City",
    "CollegeTier",
    "Stream",
    "Specialisation",
    "Hostel",
    "HistoryOfBacklogs"
]

NUMERICAL_FEATURES = [
    "SGPA_Sem1",
    "SGPA_Sem2",
    "SGPA_Sem3",
    "SGPA_Sem4",
    "SGPA_Sem5",
    "SGPA_Sem6",
    "SGPA_Sem7",
    "SGPA_Sem8",
    "CGPA",
    "AttendancePercent",
    "Internships",
    "Projects",
    "Workshops",
    "Certifications",
    "Publications",
    "AptitudeTestScore",
    "SoftSkillsRating",
    "CodingTestScore",
    "MockInterviewScore",
    "ExtraCurricular"
]


def get_feature_metadata() -> Dict[str, Any]:
    """Return dictionary of feature classifications and leakage justifications."""
    return {
        "target": TARGET_COLUMN,
        "categorical_features": CATEGORICAL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "excluded_features": EXCLUDED_COLUMNS,
        "leakage_justifications": {
            "StudentID": "Arbitrary unique identifier without predictive generality.",
            "Salary Package": "Post-placement outcome feature (0.0 for unplaced, >0.0 for placed). Inclusion creates 100% direct target leakage.",
            "CGPA_Tier": "Coarse categorical discretization of continuous CGPA; excluded to avoid synthetic collinearity.",
            "IsAnomaly": "Synthetic anomaly artifact generated post-dataset creation."
        }
    }


def prepare_data(path: str = DATA_PATH) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load dataset, validate columns, drop leakage features, and separate X and y.
    """
    df = load_data(path)
    
    # Ensure target exists
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' missing from dataset.")
    
    y = df[TARGET_COLUMN].astype(int)
    
    # Drop target and excluded leakage columns
    cols_to_drop = [TARGET_COLUMN] + [col for col in EXCLUDED_COLUMNS if col in df.columns]
    X = df.drop(columns=cols_to_drop)
    
    return X, y


def get_preprocessor(
    scale_numerical: bool = True,
    imputation_strategy: str = "median"
) -> ColumnTransformer:
    """
    Build a leak-free ColumnTransformer pipeline.
    
    Parameters:
    - scale_numerical: If True, applies StandardScaler (needed for Logistic/Regularized models).
                       If False, passes imputed numerical features without scaling (optimal for Trees/RF).
    - imputation_strategy: Strategy for numerical imputation ('median', 'mean', 'knn', 'iterative').
    """
    strat = imputation_strategy.lower().strip()
    if strat == "mean":
        num_imputer = SimpleImputer(strategy="mean")
    elif strat == "knn":
        num_imputer = KNNImputer(n_neighbors=5)
    elif strat == "iterative":
        num_imputer = IterativeImputer(max_iter=10, random_state=42)
    else:
        num_imputer = SimpleImputer(strategy="median")

    if scale_numerical:
        num_pipeline = Pipeline(steps=[
            ("imputer", num_imputer),
            ("scaler", StandardScaler())
        ])
    else:
        num_pipeline = Pipeline(steps=[
            ("imputer", num_imputer)
        ])

    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )
    return preprocessor


def get_train_val_test_split(
    test_size: float = 0.20,
    val_size: float = 0.20,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Perform leak-free stratified 3-way split: Train (60%), Validation (20%), Test (20%).
    """
    X, y = prepare_data()
    
    # First split into train_val (80%) and test (20%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Split train_val into train (75% of 80% = 60%) and validation (25% of 80% = 20%)
    val_relative_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_relative_size, random_state=random_state, stratify=y_train_val
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_train_test_split(
    test_size: float = 0.20,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform standard 2-way stratified split: Train (80%), Test (20%).
    """
    X, y = prepare_data()
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def get_encoded_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Extract readable feature names after ColumnTransformer transformation.
    """
    feature_names = []
    # Numerical feature names
    feature_names.extend(NUMERICAL_FEATURES)
    
    # Categorical transformed feature names
    try:
        cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        cat_names = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
        feature_names.extend(cat_names)
    except Exception:
        pass
    
    return feature_names


if __name__ == "__main__":
    X, y = prepare_data()
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Target distribution:\n", y.value_counts(normalize=True))
    
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test_split()
    print(f"Splits -> Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # Test preprocessor fit on train only
    prep = get_preprocessor(scale_numerical=True)
    X_train_trans = prep.fit_transform(X_train)
    X_test_trans = prep.transform(X_test)
    print(f"Transformed shapes -> Train: {X_train_trans.shape}, Test: {X_test_trans.shape}")
    print("Feature names count:", len(get_encoded_feature_names(prep)))
