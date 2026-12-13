# 🏥 Healthcare Premium Prediction

A machine learning system that predicts **annual health insurance premiums** for customers based on their demographic, lifestyle, and medical profile — built for an insurance underwriting use case and deployed as an interactive **Streamlit** web app.

🔗 **Live App:** [healthcare-premium-prediction1.streamlit.app](https://healthcare-premium-prediction1.streamlit.app/)

---

## 📌 Table of Contents

- [Business Context](#-business-context)
- [Problem Statement](#-problem-statement)
- [Demo](#-demo)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Exploratory Data Analysis & Data Cleaning](#-exploratory-data-analysis--data-cleaning)
- [Feature Engineering](#-feature-engineering)
- [Why Two Separate Models?](#-why-two-separate-models)
- [Model Training & Evaluation](#-model-training--evaluation)
- [Error Analysis](#-error-analysis)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [How to Use the App](#-how-to-use-the-app)
- [How Prediction Works Internally](#-how-prediction-works-internally)
- [Results Summary](#-results-summary)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 💼 Business Context

This project was built as an MVP under a Scope of Work engagement between **AtliQ AI** (service provider) and **Shield Insurance** (client) to develop a predictive health insurance pricing model.

**Objective (from the Scope of Work):**
- Build a high-accuracy predictive model (target: **>97% accuracy**, with at least 95% of predictions within a **10% error margin** of the actual premium).
- Deploy the model to the cloud so underwriters can access it from anywhere.
- Provide an interactive **Streamlit** application for underwriters to input customer details and instantly get a predicted premium.

**Project phases:**
1. **Phase 1 (MVP)** — Build and deploy the predictive model + Streamlit app *(this repo)*.
2. **Phase 2** — Infrastructure for straight-through processing (STP) of insurance quotes *(planned separately)*.

## 🎯 Problem Statement

Given a customer's age, income, BMI category, smoking habits, region, employment type, genetic risk, and medical history, predict the **annual health insurance premium** they should be charged.

This is framed as a **supervised regression problem**:
- **Input (X):** customer demographic, lifestyle, and medical features
- **Output (y):** `annual_premium_amount`

## 🖥️ Demo

App link: https://healthcare-premium-prediction1.streamlit.app/

The app presents a form (built with Streamlit's grid layout) where an underwriter fills in fields like Age, Income, BMI Category, Smoking Status, Medical History, and Insurance Plan, then clicks **Predict** to instantly see the estimated annual premium.

## 📊 Dataset

Two separate Excel datasets were used, one per age segment:

| Dataset | File | Raw Records | After Cleaning |
|---|---|---|---|
| Customers aged > 25 | `premiums_rest.xlsx` | 29,904 rows × 14 cols | 29,822 rows |
| Customers aged ≤ 25 | `premiums_young_with_gr.xlsx` | ~20,090 rows | 20,086 rows |

**Key columns:**

| Feature | Description |
|---|---|
| `age` | Age of the customer |
| `gender` | Male / Female |
| `region` | Northeast / Northwest / Southeast / Southwest |
| `marital_status` | Married / Unmarried |
| `number_of_dependants` | Number of dependants covered |
| `bmi_category` | Normal / Overweight / Obesity / Underweight |
| `smoking_status` | No Smoking / Occasional / Regular |
| `employment_status` | Salaried / Self-Employed / Freelancer |
| `income_level` | Bucketed income category (`<10L`, `10L-25L`, `25L-40L`, `>40L`) |
| `income_lakhs` | Annual income (in lakhs) |
| `medical_history` | Existing conditions (Diabetes, Thyroid, Heart disease, High BP, or combinations, e.g. "Diabetes & Heart disease") |
| `insurance_plan` | Bronze / Silver / Gold |
| `genetical_risk` | Numerical genetic risk score |
| `annual_premium_amount` | **Target variable** — the premium to predict |

## 🔄 Project Workflow

The end-to-end process, as carried out in the training notebooks:

1. **Data Loading** — Loaded `premiums_rest.xlsx` and `premiums_young_with_gr.xlsx` separately (one notebook per age segment).
2. **Column Cleanup** — Standardized column names (lowercase, spaces → underscores).
3. **Missing Values** — Checked `.isna().sum()`; since null counts were negligible relative to dataset size, rows with nulls were dropped.
4. **Duplicates** — Checked and dropped duplicate rows.
5. **Outlier Treatment:**
   - `number_of_dependants`: found negative values (a data-entry/scripting artifact) — converted to positive with `abs()`.
   - `age`: dropped records with `age > 100`.
   - `income_lakhs`: used the IQR method and the 99.9th percentile as a cutoff — records with income above the threshold (a very small number of records) were dropped.
6. **Univariate & Bivariate EDA** — Histograms and boxplots for numeric columns (age, income, dependants, premium); bar plots for categorical distributions (gender, region, smoking status, etc.); scatter plots of each numeric feature vs. `annual_premium_amount`; a crosstab/heatmap of `income_level` vs `insurance_plan`.
7. **Data Consistency Fixes** — `smoking_status` had inconsistent labels (`"Smoking=0"`, `"Does Not Smoke"`, `"Not Smoking"`) — all normalized to `"No Smoking"`.
8. **Feature Engineering** — Built a `normalized_risk_score` from `medical_history`, ordinally encoded `insurance_plan` and `income_level`, and one-hot encoded the remaining categorical columns.
9. **Multicollinearity Check (VIF)** — Computed Variance Inflation Factor for all numeric features; `income_level` was dropped due to a high VIF (redundant with `income_lakhs`).
10. **Train/Test Split** — 70/30 split (`test_size=0.30`, `random_state=10`).
11. **Feature Scaling** — `MinMaxScaler` applied to `age`, `number_of_dependants`, `income_level`, `income_lakhs`, `insurance_plan`, and `genetical_risk`; scaler + scaled-column list saved together as a `.joblib` object.
12. **Model Training & Comparison** — Trained Linear Regression, Ridge Regression, and XGBoost on each age segment; compared R², MSE, and RMSE.
13. **Hyperparameter Tuning** — Used `RandomizedSearchCV` (`cv=3`, `n_iter=10`, scoring=`r2`) to tune XGBoost's `n_estimators`, `learning_rate`, and `max_depth`.
14. **Feature Importance** — Reviewed Linear Regression coefficients and XGBoost feature importances to understand key premium drivers.
15. **Error Analysis** — Calculated residuals and % error per prediction, and specifically checked the proportion of predictions with error > 10%.
16. **Best Model Selection** — Picked the best-performing model *per age segment* (see below).
17. **Model Export** — Saved final models and scalers with `joblib` into the `artifact/` folder.
18. **App Development** — Built the Streamlit front-end (`main.py`) for underwriters to input customer data.
19. **Inference Pipeline** — Built `prediction_helper.py` to replicate the exact preprocessing/encoding/scaling pipeline from training, then route the request to the correct model.
20. **Deployment** — Deployed the Streamlit app to Streamlit Community Cloud so it's accessible from anywhere, per the SOW's cloud deployment requirement.

## 🔬 Exploratory Data Analysis & Data Cleaning

Key EDA findings from the notebooks:
- A few customers reported income far above ₹400 lakhs/year — treated as outliers and removed using a 99.9th-percentile cutoff.
- A handful of records had `age > 100` — dropped as invalid.
- `smoking_status` had several inconsistent string variants for the same category, which were consolidated before encoding.
- Correlation analysis (heatmap) between engineered features and `annual_premium_amount` was used to sanity-check relationships before modeling.

## 🛠️ Feature Engineering

- **Medical Risk Score:** `medical_history` (e.g. `"Diabetes & High blood pressure"`) is split into up to two conditions, each mapped to a manually assigned severity weight — **Heart disease: 8, Diabetes: 6, High Blood Pressure: 6, Thyroid: 5, No Disease: 0** — summed, then **normalized to a 0–1 scale** using 14 (Heart disease + next-highest score) as the maximum possible combined score.
- **Ordinal Encoding:** `insurance_plan` (Bronze=1, Silver=2, Gold=3) and `income_level` (<10L=1, 10L-25L=2, 25L-40L=3, >40L=4) — both have a natural order, so ordinal encoding was used instead of one-hot encoding.
- **One-Hot Encoding:** `gender`, `region`, `marital_status`, `bmi_category`, `smoking_status`, `employment_status` — encoded with `pd.get_dummies(..., drop_first=True)` to avoid the dummy variable trap.
- **Multicollinearity Handling:** After computing VIF scores, `income_level` was dropped from the final feature set (kept `income_lakhs` instead) since it was highly correlated with other features and inflated variance.
- **Consistent Feature Schema:** At inference time, `prediction_helper.py` rebuilds this exact same encoded schema (`expected_columns`) from raw form inputs, so the feature order/format always matches what each trained model expects.

## ⚖️ Why Two Separate Models?

Age was found to have a fundamentally different relationship with premium pricing for very young customers vs. everyone else — younger customers (≤25) have less accumulated health risk, so a single unified model produced much larger errors for this segment. To meet the SOW's accuracy requirement, the dataset was split by age and **two independently trained models** were built:

- `model_young.joblib` + `scaler_young.joblib` → used when `age ≤ 25` (trained on `premiums_young_with_gr.xlsx`, 20,086 records after cleaning)
- `model_rest.joblib` + `scaler_rest.joblib` → used when `age > 25` (trained on `premiums_rest.xlsx`, 29,822 records after cleaning)

At inference time, `predict()` in `prediction_helper.py` routes each request to the correct model/scaler pair based on the customer's age.

## 🤖 Model Training & Evaluation

Three algorithms were trained and compared **separately for each age segment**, using a 70/30 train-test split:

### Segment: Customers aged > 25 (`premiums_rest.xlsx`)

| Model | Test R² | RMSE |
|---|---|---|
| Linear Regression | 0.9538 | 1477.8 |
| Ridge Regression | 0.9538 | 1477.8 |
| XGBoost (default params) | 0.9948 | 493.8 |
| **XGBoost (tuned, `RandomizedSearchCV`)** | **0.9971 (CV R²)** | — |

**Best hyperparameters found:** `n_estimators=50, max_depth=5, learning_rate=0.1`
**✅ Final model chosen: Tuned XGBoost Regressor** — only **0.32%** of test predictions had an error greater than 10%.

### Segment: Customers aged ≤ 25 (`premiums_young_with_gr.xlsx`)

| Model | Test R² | RMSE |
|---|---|---|
| **Linear Regression** | **0.9887** | **292.8** |
| Ridge Regression | 0.9887 | 292.8 |
| XGBoost (default params) | 0.9877 | 305.9 |
| XGBoost (tuned, `RandomizedSearchCV`) | 0.9879 (CV R²) | — |

**✅ Final model chosen: Linear Regression** — for this segment, the simpler linear model matched (and slightly outperformed) XGBoost, so it was selected for both accuracy and interpretability. Only **2.14%** of test predictions had an error greater than 10%.

> Interesting takeaway: the more complex XGBoost model wasn't automatically the winner — for the "young" segment, a simple Linear Regression generalized just as well, which is why each segment's model was chosen independently rather than assuming one algorithm fits both.

## 🧪 Error Analysis

Error analysis was central to this project, directly driven by the SOW's acceptance criterion (**≥95% of predictions within 10% error**):

- **Rest segment:** Only 0.32% of test predictions exceeded a 10% error margin — comfortably inside the SOW requirement.
- **Young segment (before adding `genetical_risk` + segmenting):** Errors of up to ±50% were observed for some customers.
- **Young segment (after adding `genetical_risk` as a feature and isolating this segment):** Extreme errors (>50%) were eliminated entirely, and only 2.14% of predictions exceeded the 10% threshold — a major accuracy improvement directly attributable to the segmented modeling approach.

This before/after comparison is the reason the project settled on **two segment-specific models with a shared `genetical_risk` feature**, rather than one global model.

## 🧰 Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data Handling | Pandas, NumPy |
| EDA / Visualization | Matplotlib, Seaborn |
| Statistics | Statsmodels (VIF for multicollinearity) |
| ML / Modeling | Scikit-learn (Linear/Ridge Regression, MinMaxScaler), XGBoost |
| Model Persistence | Joblib |
| Web App / UI | Streamlit |
| Deployment | Streamlit Community Cloud |
| Version Control | Git & GitHub |

## 📁 Project Structure

```
Healthcare-Premium-Prediction-ML-Project-/
│
├── artifact/                  # Saved trained models & scalers
│   ├── model_young.joblib
│   ├── model_rest.joblib
│   ├── scaler_young.joblib
│   └── scaler_rest.joblib
│
├── main.py                    # Streamlit app — UI & user input handling
├── prediction_helper.py       # Preprocessing, feature engineering & prediction logic
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

> Note: The EDA/training notebooks (one per age segment) that produced the artifacts above are maintained separately from this deployment repo.

## ⚙️ Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/CoderAdi003/Healthcare-Premium-Prediction-ML-Project-.git
cd Healthcare-Premium-Prediction-ML-Project-

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run main.py
```

The app will open automatically in your browser at `http://localhost:8501`.

## 🖱️ How to Use the App

1. Open the app (locally or via the [live link](https://healthcare-premium-prediction1.streamlit.app/)).
2. Fill in the customer details:
   - Age, Number of Dependants, Income (in Lakhs)
   - Genetical Risk, Insurance Plan, Employment Status
   - Gender, Marital Status, BMI Category
   - Smoking Status, Region, Medical History
3. Click **Predict**.
4. The app displays the **predicted annual health insurance premium**.

## 🔍 How Prediction Works Internally

```
User Input (Streamlit form)
        │
        ▼
input_dict created (main.py)
        │
        ▼
preprocess_input() → builds a one-hot/ordinal encoded DataFrame
                      matching the training-time schema
        │
        ▼
calculate_normalized_risk() → derives medical risk score from
                                medical_history
        │
        ▼
handle_scaling() → picks scaler_young or scaler_rest based on age,
                    scales numerical columns (age, income, etc.)
        │
        ▼
predict() → routes to model_young (age ≤ 25) or model_rest (age > 25)
        │
        ▼
Predicted Annual Premium → shown on the Streamlit UI
```

## 📈 Results Summary

| Segment | Final Model | Test R² | % of Predictions with >10% Error |
|---|---|---|---|
| Age > 25 | XGBoost (tuned) | 0.997 (CV) | 0.32% |
| Age ≤ 25 | Linear Regression | 0.989 | 2.14% |

Both segments comfortably clear the SOW's acceptance bar of ≥95% of predictions within a 10% error margin, and both exceed the >97% accuracy target.

## 🚀 Future Improvements

- Add SHAP/feature-importance explanations to the app so underwriters see *why* a premium was predicted.
- Build the Phase 2 straight-through processing (STP) infrastructure for automated insurance quoting, as scoped in the SOW.
- Add automated model retraining as new customer data comes in.
- Add unit tests for `prediction_helper.py`'s preprocessing logic.
- Containerize the app with Docker for more portable deployment.

## 👤 Author

**Aditya (CoderAdi003)**
GitHub: [@CoderAdi003](https://github.com/CoderAdi003)

---

⭐ If you found this project useful, consider giving it a star on GitHub!
