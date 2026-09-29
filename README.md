# Campus Placement Prediction & Diagnostic Machine Learning Platform

An end-to-end, leak-free Machine Learning platform and interactive Flask web dashboard to predict student campus placement outcomes (`PlacementStatus`), diagnose key predictive factors (academic performance, test scores, internships, skills, backlogs), and benchmark classification and regularization algorithms on 50,000 student records.

---

## 📌 Project Objective

The primary objective of this project is to develop a robust, production-grade Machine Learning classification system that:
1. **Predicts Student Placement**: Accurately classifies whether a student will be placed (`PlacementStatus = 1`) or unplaced (`PlacementStatus = 0`).
2. **Guarantees Data Leakage Prevention**: Identifies and strictly excludes post-outcome and collinear columns (`Salary Package`, `CGPA_Tier`, `StudentID`, `IsAnomaly`) that artificially inflate test metrics.
3. **Benchmarks Diverse ML Models**: Systematically explores and compares:
   - Baseline Logistic Regression
   - Regularized Linear Models (Ridge L2, Lasso L1, Elastic Net)
   - Single Decision Trees (Gini vs. Entropy, Depth Sweeps, Cost-Complexity Pruning)
   - Random Forest Ensembles (Bagging, OOB Error Estimation, Permutation Feature Importance)
   - Unsupervised Clustering & PCA (K-Means, DBSCAN, Agglomerative Clustering)
4. **Delivers an Interactive UI**: Provides a modular Flask web application with interactive diagnostics, charts, API endpoints, and real-time model comparisons.

---

## 📊 Dataset & Features

The project is evaluated on a dataset of **50,000 student records** (`Data/PlacementPredict_Cleaned.csv` and `Data/placement_predict_50k Dataset.csv`).

### Target Variable
- `PlacementStatus`: Binary classification target (**1** = Placed, **0** = Not Placed).

### Valid Predictive Features

| Feature Category | Features |
| :--- | :--- |
| **Academic Performance** | `SGPA_Sem1` to `SGPA_Sem8`, `CGPA`, `AttendancePercent`, `HistoryOfBacklogs` |
| **Technical & Behavioral** | `AptitudeTestScore`, `CodingTestScore`, `SoftSkillsRating`, `MockInterviewScore` |
| **Experience & Portfolio** | `Internships`, `Projects`, `Workshops`, `Certifications`, `Publications`, `ExtraCurricular` |
| **Demographics & Profile** | `Gender`, `City`, `CollegeTier`, `Stream`, `Specialisation`, `Hostel` |

### 🛡️ Data Leakage Audit & Excluded Features
To prevent target leakage and artificial metric inflation, the following columns are strictly excluded before any preprocessing:
- `Salary Package`: Post-placement outcome variable (0 for unplaced, >0 for placed). Inclusion introduces **100% direct target leakage**.
- `StudentID`: Arbitrary unique identifier that causes ID overfitting.
- `CGPA_Tier`: Coarse categorical binning of continuous CGPA; causes synthetic collinearity.
- `IsAnomaly`: Post-hoc synthetic anomaly flag.

---

## ⚙️ Data Preprocessing & Pipeline Architecture

All transformations are encapsulated inside `scikit-learn` `Pipeline` and `ColumnTransformer` constructs, ensuring estimators are **fitted strictly on training splits** to prevent data snooping:

1. **Stratified 3-Way Split**:
   - **Training Set (60%)**: Fits transformers and trains candidate estimators.
   - **Validation Set (20%)**: Hyperparameter tuning (regularization strength $C$, tree depth, CCP $\alpha$, tree count).
   - **Held-out Test Set (20%)**: Final unbiased evaluation.
2. **Missing Value Imputation**:
   - Systematic evaluation across 5 numerical strategies (`median`, `mean`, `knn`, `iterative`, `drop`).
   - Categorical features imputed via `SimpleImputer(strategy="most_frequent")`.
3. **Categorical Encoding**:
   - `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
4. **Feature Scaling**:
   - `StandardScaler` applied within the pipeline for distance/linear algorithms (Logistic Regression, Regularization).
   - Left unscaled for tree-based algorithms (Decision Trees, Random Forest).

---

## 🤖 Machine Learning Models & Methodology

### 1. Baseline Logistic Regression
- Solved using `lbfgs` with probability calibration.
- Yields interpretable log-odds feature coefficients highlighting positive and negative drivers of placement.

### 2. Regularization Experiments (Ridge, Lasso, Elastic Net)
- **Ridge ($L_2$)**: Shrinks feature weights toward zero, stabilizing collinear predictors.
- **Lasso ($L_1$)**: Induces feature sparsity by driving non-critical coefficients exactly to zero (automated feature selection).
- **Elastic Net ($L_1 + L_2$)**: Blends sparsity and grouped feature selection ($l_1\text{\_ratio} = 0.5$).
- Evaluated over a wide hyperparameter grid ($C \in [0.001, 10.0]$).

### 3. Decision Trees & Pruning
- **Criterion Comparison**: Gini Impurity vs. Shannon Entropy.
- **Max Depth Sweep ($1 \le \text{depth} \le 15$)**: Maps the bias-variance tradeoff (underfitting $\to$ optimal balance $\to$ overfitting).
- **Cost-Complexity Pruning (CCP)**: Computes pruning path and selects the optimal minimal cost-complexity parameter $\alpha_{\text{ccp}}$ on the validation set.

### 4. Random Forest Ensemble
- 200 bagging estimators with bootstrap aggregation and feature subsampling ($\sqrt{p}$).
- **Out-of-Bag (OOB) Score**: Tracks error convergence across tree counts ($n \in [10, 300]$).
- **Permutation Feature Importance**: Quantifies the mean drop in test score when individual features are randomly permuted.

### 5. Unsupervised Learning & Clustering
- Dimensionality reduction via **Principal Component Analysis (PCA)**.
- Clustering algorithms: **K-Means**, **DBSCAN**, and **Agglomerative Hierarchical Clustering**.
- Evaluation via **Silhouette Score**, **Davies-Bouldin Index**, and **Calinski-Harabasz Index**.

---

## 📈 Evaluation & Master Leaderboard

Models are evaluated across standard classification metrics on the held-out test partition:

| Model | Model Family | Test Accuracy | F1-Score | ROC-AUC | OOB Score | Key Parameters |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Random Forest Ensemble** | Bagging Ensemble | **~90.8%** | **~0.908** | **~0.967** | **~90.4%** | `n_estimators=200`, `max_features='sqrt'` |
| **Decision Tree (CCP Pruned)** | Single Tree (Pruned) | ~86.2% | ~0.862 | ~0.915 | N/A | `ccp_alpha=optimal` |
| **Decision Tree (Tuned Depth)** | Single Tree | ~85.9% | ~0.859 | ~0.910 | N/A | `max_depth=6` |
| **Elastic Net Logistic** | Regularized Linear | ~84.3% | ~0.843 | ~0.916 | N/A | `C=0.5, l1_ratio=0.5` |
| **Ridge Logistic ($L_2$)** | Regularized Linear | ~84.3% | ~0.843 | ~0.916 | N/A | `C=0.1` |
| **Lasso Logistic ($L_1$)** | Regularized Linear | ~84.3% | ~0.843 | ~0.916 | N/A | `C=0.5` (Sparse features) |
| **Logistic Regression** | Linear Classification | ~84.2% | ~0.842 | ~0.916 | N/A | `C=1e5` |

### Persisted Artifacts
Trained pipelines are serialized to the `models/` directory for production deployment:
- `models/logistic_regression_pipeline.joblib`
- `models/decision_tree_pipeline.joblib`
- `models/random_forest_pipeline.joblib`

---

## 💻 Web Application & User Interface

The application is built using **Flask** with modular Jinja2 templates and CSS styling:

- **`/` (Dashboard)**: Central overview of the ML lifecycle, model leaderboard preview, pipeline architecture, and dataset statistics.
- **`/data-loading`**: Dataset dimension summaries, column types, duplicate counts, and memory footprint.
- **`/eda`**: Target class balance, correlation matrices, and dynamic distributions across academic and skill metrics.
- **`/preprocessing`**: Data leakage safeguard breakdown, excluded features justification, and imputation strategy comparison.
- **`/logistic-regression`**: Model metrics, confusion matrix, top positive/negative coefficients, and $L_1/L_2/\text{Elastic Net}$ hyperparameter sweeps.
- **`/decision-tree`**: Gini vs. Entropy comparison, depth sweep curves, leaf node counts, and CCP pruning path.
- **`/random-forest`**: Ensemble metrics, OOB error convergence curve, feature subsampling comparisons, and permutation importances.
- **`/evaluation`**: Master Leaderboard, side-by-side metric tables, unified ROC curve comparison, and saved artifact downloads.

### JSON REST API Endpoints
- `GET /api/plot-data?column=CGPA&chart_type=histogram`: Generates binned histogram or boxplot data.
- `GET /api/models/logistic`: Retrieves Logistic Regression metrics and regularized sweeps.
- `GET /api/models/decision-tree`: Returns Decision Tree depth analysis and optimal pruning alpha.
- `GET /api/models/random-forest`: Retrieves Random Forest metrics, OOB score, and permutation importance.
- `GET /api/evaluation`: Returns the full sorted leaderboard and saved model artifact paths.
- `GET /api/imputation-comparison`: Returns the 5-strategy missing-value audit and benchmark.

---

## 📁 Project Structure

```text
Placement_Prediction/
├── Data/
│   ├── PlacementPredict_Cleaned.csv        # 50,000 cleaned student records
│   └── placement_predict_50k Dataset.csv   # Raw dataset with original columns
├── models/
│   ├── decision_tree_pipeline.joblib       # Serialized Decision Tree pipeline
│   ├── logistic_regression_pipeline.joblib # Serialized Logistic Regression pipeline
│   └── random_forest_pipeline.joblib       # Serialized Random Forest pipeline
├── Static/
│   ├── index.css                           # Baseline reset and typography
│   └── style.css                           # Dashboard styling and layout
├── Templates/
│   ├── base.html                           # Base layout with sidebar navigation
│   ├── header.html                         # Reusable top header component
│   ├── sidebar.html                        # Reusable sidebar navigation
│   ├── dashboard.html                      # Overview dashboard
│   ├── data_loading.html                   # Data inspection view
│   ├── eda.html                            # Exploratory Data Analysis view
│   ├── preprocessing.html                  # Preprocessing & Data Leakage view
│   ├── logistic_regression.html            # Logistic Regression & Regularization view
│   ├── decision_tree.html                  # Decision Tree & CCP Pruning view
│   ├── random_forest.html                  # Random Forest Ensemble view
│   └── evaluation.html                     # Master Evaluation & Leaderboard view
├── 2_multiple_linear_regression_placement_data_leakage.py # Leakage demonstration script
├── app.py                                  # Flask web application & REST API routes
├── decision_tree.py                        # Decision Tree training, sweep & CCP pruning
├── decision__tree_1.py                     # Decision Tree exploratory script
├── Encoding_Models.py                      # Categorical encoding experiments
├── Features_Scaling.py                     # Feature scaling benchmarks
├── load_data.py                            # Data loading, EDA statistics & plotting helpers
├── logistic_regression.py                  # Baseline Logistic Regression pipeline
├── missing_values.py                       # Missing value analysis & imputation selection
├── model_evaluation.py                     # Master evaluation suite & model persistence
├── preprocessing.py                        # Leak-free ColumnTransformer & stratified splitting
├── RandomForest.py                         # Random Forest training, OOB & permutation importance
├── regularization.py                       # Ridge, Lasso & Elastic Net sweeps
├── Unsupervised_learning.py                # Clustering (K-Means, DBSCAN, Agglomerative) & PCA
├── test_app_endpoints.py                   # Automated unittest suite for all routes & APIs
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Git exclusion rules
└── README.md                               # Project documentation
```

---

## 🚀 Installation & How to Run

### 1. Prerequisites
- Python 3.10+
- Recommended: Virtual environment (`venv`)

### 2. Clone Repository & Setup Environment
```bash
# Clone the repository
git clone https://github.com/aj1t3sh/Placement_Prediction.git
cd Placement_Prediction

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

### 3. Launch the Web Application
```bash
python app.py
```
Open your browser and navigate to: `http://127.0.0.1:5000/`

### 4. Run Automated Test Suite
```bash
python -m unittest test_app_endpoints.py
```

---

## 🛠️ Technologies Used

- **Programming Language**: Python 3
- **Web Framework**: Flask (Jinja2 Templates, REST API)
- **Machine Learning**: Scikit-Learn
- **Data Manipulation**: Pandas, NumPy
- **Scientific Computing**: SciPy
- **Model Serialization**: Joblib
- **Data Visualization**: Matplotlib, Seaborn
- **Frontend / Styling**: HTML5, Vanilla CSS3
- **Testing**: Python `unittest` framework
