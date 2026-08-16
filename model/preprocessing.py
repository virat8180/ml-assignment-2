"""
preprocessing.py - Data cleaning, encoding, and scaling utilities
for the Telco Customer Churn classification pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_raw_data(path: str = "data/raw_dataset.csv") -> pd.DataFrame:
    """Load the raw Telco dataset from CSV."""
    return pd.read_csv(path)


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the Telco Customer Churn dataset:
    - Coerce TotalCharges to numeric (handles blank whitespace strings).
    - Impute any resulting TotalCharges NaNs with the median.
    - Drop customerID identifier column.
    """
    df_clean = df.copy()

    # Drop customer ID if present
    if "customerID" in df_clean.columns:
        df_clean = df_clean.drop(columns=["customerID"])

    # TotalCharges contains empty whitespace strings for new customers (tenure=0)
    if "TotalCharges" in df_clean.columns:
        df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
        median_total_charges = df_clean["TotalCharges"].median()
        df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(median_total_charges)

    return df_clean


def load_and_clean_data(path: str = "data/raw_dataset.csv"):
    """
    Loads raw data, cleans columns, encodes target (Churn: Yes->1, No->0),
    one-hot encodes categorical features, and returns X (DataFrame) and y (Series).
    """
    df_raw = load_raw_data(path)
    df_clean = clean_raw_dataframe(df_raw)

    # Encode binary target
    if "Churn" not in df_clean.columns:
        raise ValueError("Target column 'Churn' not found in dataset.")

    churn_str = df_clean["Churn"].astype(str).str.strip().str.lower()
    if churn_str.isin(["yes", "no"]).any():
        y = churn_str.map({"yes": 1, "no": 0}).astype(int)
    else:
        y = pd.to_numeric(df_clean["Churn"], errors="coerce").fillna(0).astype(int)

    X_raw = df_clean.drop(columns=["Churn"])

    # One-hot encode categorical features (drop_first=True to avoid dummy variable trap)
    X = pd.get_dummies(X_raw, drop_first=True)

    return X, y


def split_and_scale(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """
    Performs a stratified train-test split and scales features using StandardScaler.
    The scaler is fitted ONLY on the training set to prevent data leakage.
    
    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, scaler
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Return as DataFrames / arrays
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()


def preprocess_for_inference(
    df: pd.DataFrame,
    feature_names: list,
    scaler: StandardScaler
):
    """
    Preprocess a raw or test DataFrame for inference:
    - Cleans numeric columns and drops customerID.
    - Extracts y true labels if 'Churn' is present.
    - One-hot encodes categoricals.
    - Reindexes columns to match training feature_names exactly (filling missing with 0).
    - Transforms features using the pre-fitted scaler.

    Returns:
        X_scaled (np.ndarray), y (pd.Series or None), X_aligned (pd.DataFrame)
    """
    df_clean = clean_raw_dataframe(df)

    y = None
    if "Churn" in df_clean.columns:
        churn_str = df_clean["Churn"].astype(str).str.strip().str.lower()
        if churn_str.isin(["yes", "no"]).any():
            y = churn_str.map({"yes": 1, "no": 0}).astype(int)
        else:
            y = pd.to_numeric(df_clean["Churn"], errors="coerce").fillna(0).astype(int)
        df_features = df_clean.drop(columns=["Churn"])
    else:
        df_features = df_clean

    # One-hot encode categoricals
    df_encoded = pd.get_dummies(df_features, drop_first=True)

    # Align columns with training feature set
    X_aligned = df_encoded.reindex(columns=feature_names, fill_value=0)

    # Scale with fitted scaler
    X_scaled = scaler.transform(X_aligned)

    return X_scaled, y, X_aligned
