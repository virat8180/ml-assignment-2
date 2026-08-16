"""
train_models.py - Model training, evaluation, and serialization script
for Telco Customer Churn classification.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)

from preprocessing import load_and_clean_data, split_and_scale, load_raw_data


def evaluate_model(model, X_test, y_test):
    """Compute all 6 required evaluation metrics for a binary classifier."""
    y_pred = model.predict(X_test)
    
    # Calculate probability estimates for ROC-AUC
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
    elif hasattr(model, "decision_function"):
        y_scores = model.decision_function(X_test)
        auc = roc_auc_score(y_test, y_scores)
    else:
        auc = roc_auc_score(y_test, y_pred)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_test, y_pred)

    return {
        "Accuracy": round(float(acc), 4),
        "AUC": round(float(auc), 4),
        "Precision": round(float(prec), 4),
        "Recall": round(float(rec), 4),
        "F1": round(float(f1), 4),
        "MCC": round(float(mcc), 4)
    }


def main():
    print("=" * 70)
    print("Training ML Classification Models for Telco Customer Churn")
    print("=" * 70)

    # 1. Load and clean data
    X, y = load_and_clean_data("data/raw_dataset.csv")
    print(f"Features shape: {X.shape}, Target distribution: \n{y.value_counts(normalize=True).to_dict()}\n")

    # 2. Train-test split and scaling
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names = split_and_scale(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Define the 5 classifiers
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "kNN": KNeighborsClassifier(n_neighbors=7),
        "Naive Bayes": GaussianNB(),
        "Random Forest (Ensemble)": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    }

    file_mapping = {
        "Logistic Regression": "logistic_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "kNN": "knn.pkl",
        "Naive Bayes": "naive_bayes.pkl",
        "Random Forest (Ensemble)": "random_forest.pkl"
    }

    metrics_summary = {}

    # 4. Train and evaluate each model
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        metrics = evaluate_model(model, X_test_scaled, y_test)
        metrics_summary[name] = metrics
        
        # Save model
        model_path = os.path.join("model", file_mapping[name])
        joblib.dump(model, model_path)
        print(f"  -> Saved {name} to {model_path}")

    # 5. Save scaler and feature names
    joblib.dump(scaler, "model/scaler.pkl")
    with open("model/feature_names.json", "w") as f:
        json.dump(feature_names, f, indent=2)

    with open("model/metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\n" + "=" * 70)
    print("EVALUATION METRICS COMPARISON TABLE (Held-out Test Set, N=1409)")
    print("=" * 70)
    df_metrics = pd.DataFrame.from_dict(metrics_summary, orient="index")
    print(df_metrics.to_markdown())
    print("=" * 70)

    # 6. Create stratified sample for test_data.csv (original pre-encoding test rows)
    raw_df = load_raw_data("data/raw_dataset.csv")
    
    # We obtain the exact test indices using train_test_split on raw_df
    train_df, test_df = train_test_split(
        raw_df, test_size=0.2, random_state=42, stratify=raw_df["Churn"]
    )
    
    # Extract a compact stratified sample of 120 rows for fast demonstration in Streamlit
    sample_test_df = test_df.groupby("Churn", group_keys=False).apply(
        lambda x: x.sample(n=int(round(120 * len(x) / len(test_df))), random_state=42)
    ).reset_index(drop=True)

    sample_test_df.to_csv("test_data.csv", index=False)
    print(f"Saved sample test data to test_data.csv ({len(sample_test_df)} rows)")


if __name__ == "__main__":
    main()
