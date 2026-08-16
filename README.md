# Machine Learning Assignment 2: Telco Customer Churn Classification

---

## a. Problem Statement
Customer churn occurs when customers terminate their relationship with a service provider. In the telecommunications industry, customer acquisition costs often exceed retention costs by a factor of 5 to 7. Predicting churn enables proactive retention strategies, such as offering personalized discounts, loyalty perks, or contract renegotiations to high-risk customers before they cancel.

The objective of this assignment is to develop, evaluate, and compare multiple supervised machine learning classification models to predict whether a telecom customer will churn (`Yes` vs. `No`), and deploy an interactive Streamlit web application for real-time inference and model diagnostics.

---

## b. Dataset Description
- **Dataset Name:** Telco Customer Churn (IBM Analytics / Kaggle)
- **Problem Type:** Binary Classification (`Churn`: `Yes` = 1, `No` = 0)
- **Total Instances:** 7,043 customer records (meets requirement $\ge 500$)
- **Total Features:** 19 predictive features (meets requirement $\ge 12$) + 1 identifier (`customerID`) + 1 target (`Churn`)
- **Class Balance:** 
  - Non-Churn (`No`): 5,174 instances (~73.46%)
  - Churn (`Yes`): 1,869 instances (~26.54%)

### Feature Summary
| Category | Features | Description |
| :--- | :--- | :--- |
| **Demographics** | `gender`, `SeniorCitizen`, `Partner`, `Dependents` | Customer demographic and family status |
| **Account & Services** | `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | Subscribed telecom, internet, and add-on security services |
| **Billing & Contract** | `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` | Contract term (Month-to-month, 1-yr, 2-yr), billing preferences, and expense figures |

### Data Preprocessing
- **Missing Value Handling:** The `TotalCharges` column contained blank whitespace strings for new customers (`tenure = 0`). These were coerced to numeric floats and imputed with the median.
- **Categorical Encoding:** One-hot encoding (`pd.get_dummies(drop_first=True)`) transformed categorical attributes into 30 binary indicator features.
- **Feature Scaling:** `StandardScaler` was fitted strictly on the training partition ($80\%$) and applied to the held-out test partition ($20\%$, 1,409 samples) to prevent data leakage.

---

## c. GitHub Repository Link
- **Repository URL:** `https://github.com/<your-username>/ml-assignment-2` *(Update with your repository URL)*
- **Live Streamlit App:** `https://<your-app-subdomain>.streamlit.app` *(Update with your Streamlit Cloud URL)*

---

## d. Models Used & Evaluation Metrics

All 5 classification models were evaluated on the exact same stratified held-out test split (1,409 instances, 20% split). The calculated metrics are summarized in the comparison table below:

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8070** | **0.8416** | 0.6584 | 0.5668 | **0.6092** | **0.4843** |
| **Decision Tree** | 0.7942 | 0.8284 | 0.6296 | 0.5455 | 0.5845 | 0.4507 |
| **kNN** | 0.7601 | 0.7838 | 0.5511 | 0.5187 | 0.5344 | 0.3734 |
| **Naive Bayes** | 0.6558 | 0.8093 | 0.4269 | **0.8663** | 0.5719 | 0.3951 |
| **Random Forest (Ensemble)** | **0.8105** | **0.8431** | **0.6890** | 0.5214 | 0.5936 | 0.4809 |

---

## e. Observations on Model Performance

| ML Model Name | Observation about model performance |
| :--- | :--- |
| **Logistic Regression** | Performed exceptionally well as a linear baseline, achieving the highest F1-Score (0.6092) and highest MCC (0.4843) alongside a strong AUC (0.8416). Its L2 regularization provided well-calibrated probabilities, proving that the underlying decision boundary has significant linear separability across standardized continuous and dummy-encoded features. |
| **Decision Tree** | Achieved reasonable baseline accuracy (79.42%) and AUC (0.8284) with tree depth constrained to `max_depth=5`. While offering high interpretability and straightforward decision rules, individual decision trees are prone to variance and step-function boundary approximations compared to smooth linear or ensemble boundaries. |
| **kNN** | Yielded the lowest overall accuracy (76.01%), AUC (0.7838), and MCC (0.3734). Distance-based classification with Euclidean metrics suffered from the curse of dimensionality across 30 one-hot encoded features, causing nearest neighbors in high-dimensional sparse space to be less discriminative. |
| **Naive Bayes (GaussianNB)** | Displayed the highest Recall (86.63%) by a wide margin, successfully capturing almost all churners. However, its strong conditional independence assumption caused correlated service features (e.g., streaming services, fiber optics) to compound probability estimates, inflating false positives and lowering precision (42.69%) and accuracy (65.58%). It is well-suited for high-sensitivity screening where missing a churner carries extreme penalty. |
| **Random Forest (Ensemble)** | Achieved the highest overall Accuracy (81.05%), highest AUC (0.8431), and highest Precision (68.90%). By aggregating 100 decorrelated decision trees, it effectively reduced variance, captured non-linear feature interactions (such as tenure $\times$ contract type), and mitigated individual tree overfitting. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** is the overall winner for this dataset. It delivers the best balance of discriminative power (AUC: **0.8431**), top-tier Accuracy (**81.05%**), and the highest Precision (**68.90%**), minimizing costly false-alarm retention incentives while maintaining solid churn detection. |

---

## 🛠️ Repository Architecture

```text
ml-assignment-2/
│-- app.py                          # Streamlit web application
│-- requirements.txt                # Pinned production dependencies
│-- README.md                       # Assignment documentation and comparison tables
│-- test_data.csv                   # Stratified held-out test sample for app testing
│-- data/
│   └-- raw_dataset.csv             # Full raw Telco Customer Churn dataset
│-- model/
│   ├-- preprocessing.py            # Feature transformation & scaling logic
│   ├-- train_models.py             # Script to train 5 models and compute metrics
│   ├-- logistic_regression.pkl     # Serialized Logistic Regression model
│   ├-- decision_tree.pkl           # Serialized Decision Tree model
│   ├-- knn.pkl                     # Serialized kNN model
│   ├-- naive_bayes.pkl             # Serialized Gaussian Naive Bayes model
│   ├-- random_forest.pkl           # Serialized Random Forest model
│   ├-- scaler.pkl                  # Serialized StandardScaler
│   ├-- feature_names.json          # Master feature schema for inference alignment
│   └-- metrics.json                # Summary of evaluation metrics across models
│-- notebooks/
│   └-- eda_and_experiments.ipynb  # Exploratory Data Analysis & experiments
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/ml-assignment-2.git
   cd ml-assignment-2
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Re-train all models:**
   ```bash
   python model/train_models.py
   ```

4. **Launch the Streamlit App:**
   ```bash
   streamlit run app.py
   ```
