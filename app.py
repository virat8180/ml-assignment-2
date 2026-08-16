"""
app.py - Interactive Streamlit Web Application for Telco Customer Churn Classification
Deployment ready for Streamlit Community Cloud.
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

# Ensure local imports work reliably
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "model")))
from preprocessing import preprocess_for_inference, clean_raw_dataframe

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Telco Churn Classifier Hub",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics and clean metric presentation
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 15px 12px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(0,0,0,0.08);
    }
    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 4px;
    }
    .status-box {
        background-color: #EFF6FF;
        border-left: 4px solid #3B82F6;
        padding: 10px 14px;
        border-radius: 4px;
        font-size: 0.9rem;
        color: #1E40AF;
        margin-bottom: 15px;
    }
    .badge-winner {
        background-color: #ECFDF5;
        color: #065F46;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        border: 1px solid #A7F3D0;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Asset & Model Loading (Cached)
# -----------------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest.pkl"
}


def patch_sklearn_model(model):
    """
    Ensure cross-version compatibility for pickled scikit-learn models
    (e.g., handles missing monotonic_cst attribute between scikit-learn 1.3/1.4/1.5).
    """
    if hasattr(model, "estimators_"):
        # For ensemble models like RandomForestClassifier
        for est in model.estimators_:
            if not hasattr(est, "monotonic_cst"):
                setattr(est, "monotonic_cst", None)
    if not hasattr(model, "monotonic_cst"):
        setattr(model, "monotonic_cst", None)
    return model


@st.cache_resource
def load_all_artifacts():
    """Load all pickled models, pre-fitted scaler, and metadata with cross-version compatibility."""
    models = {}
    for name, filename in MODEL_FILES.items():
        filepath = os.path.join(MODEL_DIR, filename)
        if os.path.exists(filepath):
            loaded_model = joblib.load(filepath)
            models[name] = patch_sklearn_model(loaded_model)
        else:
            raise FileNotFoundError(f"Model file not found: {filepath}")

    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    scaler = joblib.load(scaler_path)

    features_path = os.path.join(MODEL_DIR, "feature_names.json")
    with open(features_path, "r") as f:
        feature_names = json.load(f)

    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    with open(metrics_path, "r") as f:
        stored_metrics = json.load(f)

    return models, scaler, feature_names, stored_metrics


@st.cache_data
def load_default_test_data():
    """Load default held-out test data from the repository."""
    default_path = os.path.join(os.path.dirname(__file__), "test_data.csv")
    if os.path.exists(default_path):
        return pd.read_csv(default_path)
    raise FileNotFoundError("Default test_data.csv not found at repo root.")


# -----------------------------------------------------------------------------
# Main Application Flow
# -----------------------------------------------------------------------------
def main():
    # Load core artifacts
    try:
        models, scaler, feature_names, stored_metrics = load_all_artifacts()
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        st.info("Please run `python model/train_models.py` to generate model artifacts first.")
        st.stop()

    # -------------------------------------------------------------------------
    # Sidebar Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/combo-chart.png", width=64)
        st.title("Control Panel")
        st.markdown("---")

        # 1. Model Selector
        st.subheader("1. Model Selection")
        selected_model_name = st.selectbox(
            "Select Classification Model:",
            options=list(MODEL_FILES.keys()),
            index=4,  # Default to Random Forest
            help="Choose a trained classification model to evaluate."
        )

        st.markdown("---")

        # 2. Dataset Uploader
        st.subheader("2. Test Dataset Upload")
        uploaded_file = st.file_uploader(
            "Upload Test CSV (with or without 'Churn' target):",
            type=["csv"],
            help="Upload a held-out test dataset in CSV format. If left empty, default test_data.csv will be used."
        )

        st.markdown("---")
        st.markdown("### 📌 Model Information")
        model_descriptions = {
            "Logistic Regression": "Linear baseline using L2 regularization with balanced probabilities.",
            "Decision Tree": "Non-linear partition tree with max_depth=5 to avoid extreme overfitting.",
            "kNN": "Distance-based instance classifier using k=7 neighbors with Euclidean metric.",
            "Naive Bayes": "Probabilistic Gaussian Naive Bayes assuming conditional feature independence.",
            "Random Forest (Ensemble)": "Bagging ensemble of 100 decision trees (max_depth=8) reducing variance."
        }
        st.caption(model_descriptions.get(selected_model_name, ""))

    # -------------------------------------------------------------------------
    # Main Header
    # -------------------------------------------------------------------------
    st.markdown('<div class="main-header">📊 Telco Customer Churn Classification Hub</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Interactive Machine Learning Evaluation & Inference Platform for Telco Churn Prediction</div>',
        unsafe_allow_html=True
    )

    # -------------------------------------------------------------------------
    # Load and Preprocess Test Data
    # -------------------------------------------------------------------------
    if uploaded_file is not None:
        try:
            raw_eval_df = pd.read_csv(uploaded_file)
            data_source_msg = f"📂 **Custom Dataset Uploaded:** `{uploaded_file.name}` ({len(raw_eval_df)} instances)"
        except Exception as e:
            st.error(f"Failed to parse uploaded CSV: {e}")
            st.stop()
    else:
        raw_eval_df = load_default_test_data()
        data_source_msg = f"📦 **Default Repository Test Data Loaded:** `test_data.csv` ({len(raw_eval_df)} held-out instances)"

    st.markdown(f'<div class="status-box">{data_source_msg}</div>', unsafe_allow_html=True)

    # Preprocess test data
    X_scaled, y_true, X_aligned = preprocess_for_inference(raw_eval_df, feature_names, scaler)
    active_model = models[selected_model_name]

    # Predict
    active_model = patch_sklearn_model(active_model)
    try:
        y_pred = active_model.predict(X_scaled)
    except AttributeError:
        active_model = patch_sklearn_model(active_model)
        y_pred = active_model.predict(X_scaled)

    if hasattr(active_model, "predict_proba"):
        try:
            y_proba = active_model.predict_proba(X_scaled)[:, 1]
        except AttributeError:
            active_model = patch_sklearn_model(active_model)
            y_proba = active_model.predict_proba(X_scaled)[:, 1]
    else:
        y_proba = y_pred.astype(float)

    # -------------------------------------------------------------------------
    # Section 1: Active Model Evaluation Metrics
    # -------------------------------------------------------------------------
    st.markdown(f"### 🎯 Performance Metrics on Active Data: `{selected_model_name}`")

    if y_true is not None and len(np.unique(y_true)) > 1:
        # Calculate dynamic metrics on the evaluated data
        acc = accuracy_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_proba)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_true, y_pred)

        col1, col2, col3, col4, col5, col6 = st.columns(6)

        metrics_display = [
            ("Accuracy", f"{acc * 100:.2f}%", col1, "Proportion of total correct predictions"),
            ("ROC-AUC", f"{auc:.4f}", col2, "Area under the Receiver Operating Characteristic curve"),
            ("Precision", f"{prec * 100:.2f}%", col3, "True Churn / (True Churn + False Churn)"),
            ("Recall", f"{rec * 100:.2f}%", col4, "True Churn / (True Churn + Missed Churn)"),
            ("F1 Score", f"{f1:.4f}", col5, "Harmonic mean of Precision and Recall"),
            ("MCC Score", f"{mcc:.4f}", col6, "Matthews Correlation Coefficient (-1 to +1)")
        ]

        for label, val, col, tooltip in metrics_display:
            with col:
                st.markdown(f"""
                <div class="metric-card" title="{tooltip}">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{val}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # Section 2: Confusion Matrix & Classification Report
        # ---------------------------------------------------------------------
        tab1, tab2, tab3, tab4 = st.tabs([
            "📈 Confusion Matrix & Report",
            "📊 Feature Importance",
            "🔍 Sample Predictions",
            "🏆 Model Benchmark & Comparison"
        ])

        with tab1:
            col_cm, col_cr = st.columns([1, 1])

            with col_cm:
                st.markdown("#### Confusion Matrix")
                cm = confusion_matrix(y_true, y_pred)
                cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

                fig, ax = plt.subplots(figsize=(5, 3.8))
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    cbar=False,
                    xticklabels=["Stay (0)", "Churn (1)"],
                    yticklabels=["Stay (0)", "Churn (1)"],
                    ax=ax,
                    annot_kws={"size": 14, "weight": "bold"}
                )
                ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
                ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
                ax.set_title(f"Confusion Matrix ({selected_model_name})", fontsize=12)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with col_cr:
                st.markdown("#### Detailed Classification Report")
                report_dict = classification_report(
                    y_true, y_pred,
                    target_names=["Retained (No)", "Churned (Yes)"],
                    output_dict=True
                )
                report_df = pd.DataFrame(report_dict).transpose().round(4)
                try:
                    st.dataframe(report_df.style.background_gradient(cmap="Blues", subset=["precision", "recall", "f1-score"]), use_container_width=True)
                except Exception:
                    st.dataframe(report_df, use_container_width=True)

                st.info(
                    f"**Analysis Insight:** Out of {len(y_true)} evaluated test customers, "
                    f"**{cm[1, 1]}** actual churners were successfully identified (True Positives), "
                    f"while **{cm[0, 1]}** customers were falsely flagged as churn (False Positives)."
                )

        with tab2:
            st.markdown(f"#### 📊 Feature Importance & Explainability (`{selected_model_name}`)")

            if hasattr(active_model, "feature_importances_"):
                # Tree-based feature importances
                fi_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": active_model.feature_importances_
                }).sort_values(by="Importance", ascending=False).head(12)

                col_fi_plot, col_fi_info = st.columns([1.3, 1])

                with col_fi_plot:
                    fig_fi, ax_fi = plt.subplots(figsize=(7, 4.5))
                    sns.barplot(data=fi_df, y="Feature", x="Importance", palette="mako", ax=ax_fi)
                    ax_fi.set_title(f"Top 12 Features ({selected_model_name})", fontsize=12, fontweight="bold")
                    ax_fi.set_xlabel("Gini Feature Importance", fontsize=10)
                    plt.tight_layout()
                    st.pyplot(fig_fi)
                    plt.close(fig_fi)

                with col_fi_info:
                    st.markdown("##### 📌 Key Driver Insights")
                    st.dataframe(fi_df.reset_index(drop=True), use_container_width=True)
                    st.caption(
                        "**Interpretation:** Features with higher Gini importance contribute the most to "
                        "reducing impurity across tree splits. Month-to-month contracts, tenure, and monthly "
                        "charges consistently rank as top churn drivers."
                    )

            elif hasattr(active_model, "coef_"):
                # Linear model coefficients (Odds / Directional Impact)
                coef_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Coefficient": active_model.coef_[0]
                }).sort_values(by="Coefficient", ascending=False)

                top_positive = coef_df.head(6)
                top_negative = coef_df.tail(6).iloc[::-1]
                key_coefs = pd.concat([top_positive, top_negative]).reset_index(drop=True)

                col_fi_plot, col_fi_info = st.columns([1.3, 1])

                with col_fi_plot:
                    fig_coef, ax_coef = plt.subplots(figsize=(7, 4.5))
                    colors = ["#EF4444" if c > 0 else "#10B981" for c in key_coefs["Coefficient"]]
                    sns.barplot(data=key_coefs, y="Feature", x="Coefficient", palette=colors, ax=ax_coef)
                    ax_coef.set_title("Logistic Regression Feature Weights", fontsize=12, fontweight="bold")
                    ax_coef.set_xlabel("Log-Odds Impact (Red: Increases Churn, Green: Promotes Retention)", fontsize=9)
                    plt.tight_layout()
                    st.pyplot(fig_coef)
                    plt.close(fig_coef)

                with col_fi_info:
                    st.markdown("##### 📌 Log-Odds Breakdown")
                    st.dataframe(key_coefs, use_container_width=True)
                    st.caption(
                        "**Interpretation:** Positive coefficients (Red) directly increase the log-odds of a customer churning, "
                        "while negative coefficients (Green) indicate protective retention factors (e.g. longer tenure and 2-year contracts)."
                    )

            else:
                st.info(
                    f"**Model Mechanics:** `{selected_model_name}` does not use explicit linear coefficients or Gini tree splits. "
                    f"Instead, it computes class predictions using non-parametric instance distances (kNN) or conditional posterior likelihoods (Naive Bayes) "
                    f"across all {len(feature_names)} standardized feature dimensions."
                )

        with tab3:
            st.markdown("#### Sample Predictions vs Ground Truth")
            df_preview = raw_eval_df.copy()
            df_preview["Actual_Churn"] = df_preview["Churn"] if "Churn" in df_preview.columns else "N/A"
            df_preview["Predicted_Churn"] = ["Yes (1)" if p == 1 else "No (0)" for p in y_pred]
            df_preview["Churn_Probability"] = [f"{prob * 100:.1f}%" for prob in y_proba]
            
            if "Churn" in df_preview.columns:
                df_preview["Result"] = np.where(y_true == y_pred, "✅ Correct", "❌ Misclassified")
            
            display_cols = [c for c in ["customerID", "gender", "tenure", "Contract", "MonthlyCharges", "TotalCharges", "Actual_Churn", "Predicted_Churn", "Churn_Probability", "Result"] if c in df_preview.columns]
            st.dataframe(df_preview[display_cols].head(25), use_container_width=True)

        with tab4:
            st.markdown("### 🏆 Comprehensive 5-Model Benchmark (Training Evaluation)")
            st.markdown("Comparison of all 5 classification models evaluated on the held-out test split (1,409 instances):")

            benchmark_df = pd.DataFrame.from_dict(stored_metrics, orient="index")
            benchmark_df = benchmark_df[["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]]

            # Display benchmark table
            try:
                st.dataframe(
                    benchmark_df.style.highlight_max(axis=0, color="#D1FAE5"),
                    use_container_width=True
                )
            except Exception:
                st.dataframe(benchmark_df, use_container_width=True)

            # Visual Comparison Chart
            st.markdown("#### Visual Metric Comparison")
            fig_bar, ax_bar = plt.subplots(figsize=(10, 4.5))
            benchmark_df.plot(kind="bar", ax=ax_bar, colormap="viridis", width=0.8)
            ax_bar.set_ylabel("Score (0.0 to 1.0)", fontsize=11, fontweight="bold")
            ax_bar.set_title("Cross-Model Performance Comparison across All 6 Metrics", fontsize=13, fontweight="bold")
            ax_bar.set_xticklabels(benchmark_df.index, rotation=15, ha="right", fontsize=10)
            ax_bar.set_ylim(0, 1.0)
            ax_bar.grid(axis="y", linestyle="--", alpha=0.5)
            ax_bar.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=6, frameon=True)
            plt.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

            st.markdown("""
            > **Summary of Model Dynamics:**
            > - **Random Forest (Ensemble)** achieves the highest overall **Accuracy (81.05%)** and **AUC (0.8431)** with top precision, effectively moderating variance across 100 decision trees.
            > - **Logistic Regression** proves to be the strongest linear baseline with highest **F1-Score (0.6092)** and **MCC (0.4843)**.
            > - **Naive Bayes** acts as a high-sensitivity model with **Recall (86.63%)**, ideal for aggressive churn intervention programs.
            """)

    else:
        # Uploaded data has no labels, perform pure inference
        st.warning("Uploaded dataset does not contain a ground truth 'Churn' column. Displaying prediction outputs only.")
        df_preview = raw_eval_df.copy()
        df_preview["Predicted_Churn"] = ["Yes (1)" if p == 1 else "No (0)" for p in y_pred]
        df_preview["Churn_Probability"] = [f"{prob * 100:.1f}%" for prob in y_proba]
        st.dataframe(df_preview.head(50), use_container_width=True)

    # -------------------------------------------------------------------------
    # Footer
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.caption("Developed for BITS Pilani Machine Learning Assignment 2 | End-to-End Classification & Streamlit Cloud Deployment")


if __name__ == "__main__":
    main()
