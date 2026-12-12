# Customer Churn Prediction

### End-to-End Machine Learning and Customer Retention Analytics

![Python](https://img.shields.io/badge/Python-3.14.3-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.10.0-orange?logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-red?logo=streamlit)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-green)
![Model](https://img.shields.io/badge/Model-AdaBoost-purple)
![Version](https://img.shields.io/badge/Version-1.0.0-blue)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 1. Project Overview

An end-to-end Data Science and Machine Learning project
designed to predict customer churn in the telecommunications
industry and support proactive customer retention decisions.

The project demonstrates the complete machine learning
lifecycle, including data understanding, data cleaning,
exploratory data analysis, feature engineering, classification
modeling, hyperparameter optimization, independent model
evaluation, application development and cloud deployment.

The final tuned AdaBoost classifier achieved a test ROC-AUC
of 0.8396 and recall of 71.66% using an optimized
classification threshold of 0.45.

---

## 2. Live Application

### Launch the Interactive Streamlit Application

[![Open Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nbu64ocqihjuk9kowbrhdt.streamlit.app/)

The application allows users to predict customer churn,
analyze customer risk and generate suggested retention actions.

### Application Preview

![Streamlit Application](images/82_streamlit_home_page.png)

---

## 3. Business Problem

Customer churn is a significant challenge for
subscription-based businesses.

Losing existing customers can:

- Reduce recurring revenue.
- Increase customer acquisition costs.
- Affect long-term profitability.
- Reduce customer lifetime value.
- Increase competitive pressure.

The objective of this project is to identify customers
who may be at risk of discontinuing their services and
support proactive, data-driven retention strategies.

---

## 4. Project Objectives

- Understand customer demographics and service behavior.
- Identify factors associated with customer churn.
- Perform comprehensive data cleaning and validation.
- Develop reusable feature engineering pipelines.
- Compare baseline and advanced classification models.
- Optimize machine learning hyperparameters.
- Optimize the classification decision threshold.
- Evaluate the final model using independent test data.
- Develop an interactive prediction application.
- Deploy the application using Streamlit Community Cloud.
- Implement automated testing and model integrity checks.
- Translate analytical findings into business recommendations.

---

## 5. Dataset

### IBM Telco Customer Churn Dataset

**Dataset Source:**

[Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Dataset Overview

| Attribute | Value |
|---|---:|
| Total Customers | 7,043 |
| Retained Customers | 5,174 |
| Churned Customers | 1,869 |
| Overall Churn Rate | 26.54% |
| Customer Retention Rate | 73.46% |
| Original Dataset Columns | 21 |
| Original Input Features | 19 |
| Engineered Features | 10 |
| Combined Features Before Encoding | 29 |
| Training Customers | 5,634 |
| Testing Customers | 1,409 |
| Train-Test Split | 80:20 |
| Target Variable | Churn |
| Problem Type | Binary Classification |

### Feature Categories

The dataset contains information related to:

- Customer demographics
- Household characteristics
- Customer tenure
- Telephone services
- Internet services
- Security services
- Technical support
- Streaming services
- Contract information
- Billing preferences
- Payment methods
- Monthly and total charges

The customerID column is excluded from model training.

---

## 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.14.3 |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Statistical Analysis | SciPy |
| Machine Learning | Scikit-learn |
| Final Classification Model | AdaBoost |
| Hyperparameter Optimization | GridSearchCV, RandomizedSearchCV |
| Model Interpretation | Feature Importance, Permutation Importance |
| Model Serialization | Joblib |
| Application Development | Streamlit |
| Cloud Deployment | Streamlit Community Cloud |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |
| Automated Testing | unittest |
| Documentation | Markdown, Mermaid |

---

## 7. End-to-End Project Architecture

```mermaid
flowchart TD
    A[IBM Telco Customer Churn Dataset]
    A --> B[Data Understanding]
    B --> C[Data Cleaning and Validation]
    C --> D[Exploratory Data Analysis]
    D --> E[Feature Engineering]
    E --> F[Stratified Train-Test Split]
    F --> G[Baseline Classification Models]
    G --> H[Advanced Classification Models]
    H --> I[Hyperparameter Optimization]
    I --> J[Classification Threshold Optimization]
    J --> K[Independent Test Evaluation]
    K --> L[Final Tuned AdaBoost Pipeline]
    L --> M[Model Serialization]
    M --> N[Streamlit Application]
    N --> O[Single Customer Prediction]
    N --> P[Batch Customer Prediction]
    O --> Q[Customer Risk Assessment]
    P --> Q
    Q --> R[Retention Recommendations]
```

---

## 8. Data Understanding and Data Cleaning

The raw customer churn dataset was inspected and
validated using Pandas.

### Data Quality Operations

- Dataset shape and structure inspection
- Data type validation
- Missing value analysis
- Duplicate record detection
- Customer identifier validation
- Text whitespace standardization
- Categorical feature validation
- Numerical feature validation
- Service-related business rule validation
- Outlier analysis
- Binary target encoding

### Key Data Cleaning Results

- Resolved 11 hidden missing values in TotalCharges.
- Converted TotalCharges into numerical format.
- Standardized categorical text values.
- Validated customer identifiers.
- Verified service-related business rules.
- Preserved the original customer population.
- Encoded the churn target into binary values.

### Final Dataset Quality

| Quality Metric | Result |
|---|---:|
| Customer Records | 7,043 |
| Dataset Columns | 21 |
| Missing Values | 0 |
| Duplicate Records | 0 |

![Data Cleaning Comparison](images/02_data_cleaning_comparison.png)

---

## 9. Exploratory Data Analysis

Exploratory data analysis was performed to understand
customer behavior, feature distributions and factors
associated with customer churn.

### Customer Churn Distribution

| Customer Status | Customers | Percentage |
|---|---:|---:|
| Retained | 5,174 | 73.46% |
| Churned | 1,869 | 26.54% |
| Total | 7,043 | 100% |

### Key Business Findings

The exploratory analysis identified higher churn
associations among customers with:

1. Month-to-month contracts.
2. Shorter customer tenure.
3. Fiber optic internet subscriptions.
4. Electronic check payment methods.
5. No technical support services.
6. No online security services.
7. Higher monthly charges.

These findings represent statistical associations
rather than proven causal relationships.

### Churn by Contract Type

![Churn by Contract](images/07_churn_by_contract.png)

Month-to-month customers represent an important
segment for further customer retention analysis.

### Churn by Customer Tenure

![Churn by Tenure](images/18_churn_by_tenure_group.png)

Customers with shorter tenure require additional
investigation into onboarding and early customer experience.

### Feature Correlation Analysis

![Correlation Heatmap](images/23_correlation_heatmap.png)

### High Churn Customer Segments

![High Churn Segments](images/26_high_churn_segments.png)

### Statistical Analysis

The project includes:

- Pearson correlation analysis
- Chi-square independence tests
- Cramer's V association analysis
- Mann-Whitney U tests

Statistical analysis was used to investigate relationships
between customer characteristics and churn outcomes.

---

## 10. Feature Engineering and Preprocessing

Reusable feature engineering and preprocessing
pipelines were developed to ensure consistent
transformations during training and deployment.

### Feature Engineering Summary

| Feature Stage | Count |
|---|---:|
| Original Input Features | 19 |
| Additional Engineered Features | 10 |
| Combined Features Before Encoding | 29 |

Engineered features were derived from customer
subscription, billing, household and account attributes.

### Preprocessing Techniques

- Median imputation for numerical features
- Most frequent imputation for categorical features
- StandardScaler
- OneHotEncoder
- ColumnTransformer
- Reusable Scikit-learn pipelines
- Training-derived categorical validation
- Class imbalance evaluation

### Train-Test Split

| Dataset | Customers |
|---|---:|
| Training Dataset | 5,634 |
| Testing Dataset | 1,409 |
| Total | 7,043 |

**Split Strategy:** Stratified 80:20

**Random State:** 42

![Train Test Distribution](images/27_train_test_distribution.png)

### Numerical Feature Scaling

![Numerical Scaling](images/30_numerical_scaling_comparison.png)

### Feature Transformation

![Feature Transformation](images/32_feature_transformation_comparison.png)

### Data Leakage Prevention

- The training and testing datasets were separated.
- Preprocessing was fitted on training data only.
- Cross-validation used fold-specific preprocessing.
- Hyperparameter selection used development data.
- Threshold selection used development out-of-fold predictions.
- The independent test dataset was reserved for final evaluation.

---

## 11. Machine Learning Model Development

A total of 11 baseline and advanced classification
models were evaluated.

### Baseline Classification Models

| Model | Purpose |
|---|---|
| Dummy Classifier | Minimum performance benchmark |
| Logistic Regression | Standard classification baseline |
| Balanced Logistic Regression | Class imbalance evaluation |

### Advanced Classification Models

| Model | Algorithm Category |
|---|---|
| Decision Tree | Tree-Based Learning |
| Random Forest | Bagging Ensemble |
| Balanced Random Forest | Class-Weighted Ensemble |
| K-Nearest Neighbors | Distance-Based Learning |
| Support Vector Machine | Margin-Based Learning |
| Gradient Boosting | Boosting Ensemble |
| AdaBoost | Adaptive Boosting |
| Extra Trees | Randomized Tree Ensemble |

### Model Evaluation Strategy

- Stratified five-fold cross-validation
- Random state of 42
- Reusable preprocessing pipelines
- Out-of-fold probability predictions
- ROC-AUC based model ranking
- Generalization gap analysis
- Multiple classification metrics

### Baseline Model Comparison

![Baseline Model Performance](images/37_model_performance_comparison.png)

### Combined Model Ranking

![Combined Model Ranking](images/42_combined_model_roc_auc_ranking.png)

### Model Performance Heatmap

![Performance Heatmap](images/48_combined_model_performance_heatmap.png)

### Advanced Model ROC Curves

![ROC Curves](images/46_advanced_model_roc_curves.png)

### Precision-Recall Curves

![Precision Recall Curves](images/47_advanced_model_precision_recall_curves.png)

---

## 12. Hyperparameter Optimization

Four shortlisted classification models were optimized
using cross-validated hyperparameter searches.

### Optimization Techniques

- GridSearchCV
- RandomizedSearchCV
- Stratified five-fold cross-validation
- ROC-AUC based model selection
- Classification threshold optimization

### Tuned Versus Untuned Model Performance

![Tuned Model Comparison](images/54_tuned_vs_untuned_roc_auc.png)

### Hyperparameter Optimization Improvement

![Hyperparameter Improvement](images/55_hyperparameter_tuning_improvement.png)

### Final Model Candidate Ranking

![Final Model Ranking](images/63_final_model_candidate_ranking.png)

---

## 13. Final Selected Model

The tuned AdaBoost classifier was selected as the
final customer churn prediction model.

### Final Model Configuration

| Parameter | Value |
|---|---|
| Model | AdaBoost |
| Configuration | Tuned |
| Number of Estimators | 200 |
| Learning Rate | 0.5 |
| Random State | 42 |
| Cross-Validation | Stratified 5-Fold |
| Default Classification Threshold | 0.50 |
| Optimized Classification Threshold | 0.45 |
| Threshold Selection Metric | F1 Score |
| Development ROC-AUC | 0.8475 |
| Development F1 Score | 0.6372 |
| Training Customers | 5,634 |
| Testing Customers | 1,409 |
| Raw Input Features | 19 |
| Scikit-learn Version | 1.10.0 |
| Python Version | 3.14.3 |

The final model and optimized classification threshold
were frozen before independent test evaluation.

---

## 14. Classification Threshold Optimization

The classification threshold was optimized using
development out-of-fold predictions and F1 Score.

### Selected Classification Threshold

**0.45**

![Threshold Optimization](images/64_classification_threshold_optimization.png)

### Independent Test Threshold Comparison

| Metric | Default (0.50) | Optimized (0.45) |
|---|---:|---:|
| Accuracy | 79.99% | 76.86% |
| Balanced Accuracy | 71.78% | 75.20% |
| Precision | 64.65% | 54.92% |
| Recall | 54.28% | 71.66% |
| F1 Score | 0.5901 | 0.6218 |
| F2 Score | 0.5608 | 0.6754 |
| Specificity | 89.28% | 78.74% |
| ROC-AUC | 0.8396 | 0.8396 |
| True Positives | 203 | 268 |
| True Negatives | 924 | 815 |
| False Positives | 111 | 220 |
| False Negatives | 171 | 106 |
| Flagged Customers | 314 | 488 |

### Threshold Optimization Benefits

- Recall increased by 17.38 percentage points.
- Identified 65 additional actual churners.
- Reduced missed churners from 171 to 106.
- Improved F1 Score from 0.5901 to 0.6218.
- Increased the number of customers flagged for review.
- Increased false positives from 111 to 220.

The optimized threshold prioritizes churn detection
while acknowledging the additional cost of false positives.

![Threshold Comparison](images/69_test_threshold_comparison.png)

---

## 15. Final Model Performance

The final tuned AdaBoost classifier was evaluated using
an independent held-out testing dataset containing
1,409 customers.

### Independent Test Results

| Evaluation Metric | Test Result |
|---|---:|
| Accuracy | 76.86% |
| Balanced Accuracy | 75.20% |
| Precision | 54.92% |
| Recall | 71.66% |
| F1 Score | 0.6218 |
| F2 Score | 0.6754 |
| ROC-AUC | 0.8396 |
| Average Precision | 0.6520 |
| Specificity | 78.74% |
| Brier Score | 0.1667 |
| Log Loss | 0.5142 |
| Matthews Correlation Coefficient | 0.4677 |

### Performance Highlights

- **ROC-AUC:** 0.8396
- **Recall:** 71.66%
- **Accuracy:** 76.86%
- **F1 Score:** 0.6218
- **Optimized Threshold:** 0.45

![Final Model Performance](images/91_final_model_performance_summary.png)

### Confusion Matrix

| Actual / Predicted | Predicted Retained | Predicted Churn |
|---|---:|---:|
| Actual Retained | 815 | 220 |
| Actual Churn | 106 | 268 |

![Final Confusion Matrix](images/68_final_test_confusion_matrix.png)

### ROC Curve

![Final ROC Curve](images/70_final_test_roc_curve.png)

### Precision-Recall Curve

![Precision Recall Curve](images/71_final_test_precision_recall_curve.png)

### Probability Calibration

![Calibration Curve](images/74_final_model_calibration_curve.png)

### Model Feature Importance

![Feature Importance](images/75_final_model_feature_importance.png)

### Customer Churn Lift Analysis

![Lift Chart](images/78_customer_churn_decile_lift.png)

### Cumulative Gains Analysis

![Cumulative Gains](images/79_customer_churn_cumulative_gains.png)

---

## 16. Customer Risk Segmentation

Customer churn probability estimates are translated
into four illustrative customer risk categories.

| Risk Category | Probability Range | Recommended Action |
|---|---|---|
| Low Risk | Below 25% | Maintain regular engagement |
| Medium Risk | 25% to below 50% | Review customer satisfaction |
| High Risk | 50% to below 75% | Investigate service and contract concerns |
| Very High Risk | 75% and above | Prioritize personalized retention review |

![Customer Risk Segmentation](images/76_customer_risk_segment_distribution.png)

The risk segmentation boundaries are separate from
the optimized binary classification threshold of 0.45.

These categories are illustrative business rules and
require operational validation before production use.

---

## 17. Interactive Streamlit Application

An interactive Streamlit application was developed
to make the trained machine learning model accessible
to technical and non-technical users.

### Application Features

- Individual customer churn prediction
- Batch customer prediction using CSV files
- Input validation
- Churn probability estimation
- Optimized binary classification
- Customer risk segmentation
- Suggested retention actions
- Downloadable prediction results
- Model performance visualization
- Reusable prediction functions
- Frozen deployment model pipeline

### Application Home Page

![Home Page](images/82_streamlit_home_page.png)

### Individual Customer Prediction

![Customer Input](images/83_streamlit_customer_input.png)

### Batch Customer Prediction

![Batch Prediction](images/87_streamlit_batch_results.png)

### Model Performance Dashboard

![Model Performance Dashboard](images/88_streamlit_model_performance.png)

### Cloud Deployment

![Cloud Deployment](images/90_streamlit_cloud_deployment.png)

**Deployment Platform:** Streamlit Community Cloud

**Live Application:**

https://nbu64ocqihjuk9kowbrhdt.streamlit.app/

---

## 18. Application Architecture

```mermaid
flowchart TD
    A[Business User] --> B[Streamlit Interface]
    B --> C[Single Customer Input]
    B --> D[Batch CSV Upload]
    C --> E[Input Validation]
    D --> E
    E --> F[Feature Engineering Pipeline]
    F --> G[Preprocessing Pipeline]
    G --> H[Final AdaBoost Classifier]
    H --> I[Churn Probability]
    I --> J[Decision Threshold 0.45]
    I --> K[Customer Risk Segmentation]
    J --> L[Churn Classification]
    K --> M[Retention Recommendations]
    L --> N[Prediction Results]
    M --> N
    N --> O[Downloadable Output]
```

---

## 19. Deployment Validation and Automated Testing

The deployment pipeline was validated for model
integrity, prediction consistency, input schema
compatibility and customer risk segmentation.

### Deployment Validation

| Validation Check | Result |
|---|---|
| Model Integrity | Passed |
| Input Schema Validation | Passed |
| Single Customer Prediction | Passed |
| Batch Customer Prediction | Passed |
| Invalid Input Validation | Passed |
| Risk Boundary Validation | Passed |
| Classification Threshold Preservation | Passed |
| Cloud Deployment | Recorded as Verified |

### Deployment Testing Summary

| Test Category | Count |
|---|---:|
| Batch Test Customers | 20 |
| Invalid Input Tests | 6 |
| Risk Boundary Tests | 8 |
| Day 9 Validation Checks | 12 |

No model retraining or classification threshold
optimization was performed during deployment.

### Automated Tests

Run the automated prediction tests using:

```bash
python -m unittest discover -s tests -v
```

### Model Governance

- Frozen final model pipeline
- SHA-256 model checksum verification
- Dependency compatibility validation
- Input schema validation
- Consistent classification threshold
- Reusable prediction functions
- Independent test-set evaluation

---

## 20. Project Structure

```text
customer-churn-prediction/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── __init__.py
│   ├── prediction.py
│   └── utilities.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── predictions/
│
├── docs/
│   ├── executive_summary.md
│   ├── model_card.md
│   ├── data_dictionary.md
│   ├── project_architecture.md
│   ├── reproducibility.md
│   └── interview_preparation.md
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_logistic_regression.ipynb
│   ├── 06_advanced_classification.ipynb
│   ├── 07_hyperparameter_tuning.ipynb
│   ├── 08_final_model_evaluation.ipynb
│   ├── 09_deployment_validation.ipynb
│   └── 10_final_project_validation.ipynb
│
├── models/
│   ├── final_churn_model.joblib
│   ├── deployment_metadata.json
│   ├── input_schema.json
│   └── batch_prediction_template.csv
│
├── images/
├── reports/
│
├── portfolio/
│   ├── resume_project.md
│   ├── linkedin_post.md
│   └── project_presentation.md
│
├── src/
│   └── feature_engineering.py
│
├── tests/
│   └── test_prediction.py
│
├── app.py
├── CHANGELOG.md
├── README.md
├── requirements.txt
└── .gitignore
```

Raw datasets, intermediate data and local virtual
environments are excluded from version control.

---

## 21. Project Notebooks

| Day | Notebook | Description |
|---|---|---|
| 01 | [Data Understanding](notebooks/01_data_understanding.ipynb) | Dataset inspection and data quality analysis |
| 02 | [Data Cleaning](notebooks/02_data_cleaning.ipynb) | Data cleaning and validation |
| 03 | [Exploratory Data Analysis](notebooks/03_exploratory_data_analysis.ipynb) | Statistical and visual analysis |
| 04 | [Feature Engineering](notebooks/04_feature_engineering.ipynb) | Reusable preprocessing pipelines |
| 05 | [Logistic Regression](notebooks/05_logistic_regression.ipynb) | Baseline classification |
| 06 | [Advanced Classification](notebooks/06_advanced_classification.ipynb) | Advanced models and ensemble learning |
| 07 | [Hyperparameter Tuning](notebooks/07_hyperparameter_tuning.ipynb) | Model and threshold optimization |
| 08 | [Final Model Evaluation](notebooks/08_final_model_evaluation.ipynb) | Independent test evaluation |
| 09 | [Deployment Validation](notebooks/09_deployment_validation.ipynb) | Application and deployment testing |
| 10 | [Final Project Validation](notebooks/10_final_project_validation.ipynb) | Final project audit and portfolio preparation |

---

## 22. Key Analytical Reports

### Baseline Classification

- [Cross-Validation Summary](reports/59_cross_validation_summary.csv)
- [Out-of-Fold Model Evaluation](reports/61_oof_model_evaluation.csv)
- [Baseline Model Ranking](reports/67_baseline_model_ranking.csv)

### Advanced Classification

- [Advanced Cross-Validation Summary](reports/76_advanced_cv_summary.csv)
- [Combined Model Performance](reports/78_combined_model_performance.csv)
- [Combined Model Ranking](reports/86_combined_model_ranking.csv)
- [Hyperparameter Tuning Shortlist](reports/87_hyperparameter_tuning_shortlist.csv)

### Hyperparameter Optimization

- [Best Hyperparameters](reports/96_best_hyperparameters.csv)
- [Tuned Model CV Summary](reports/97_tuned_model_cv_summary.csv)
- [Tuned Versus Untuned Comparison](reports/98_tuned_vs_untuned_comparison.csv)
- [Final Model Candidate Ranking](reports/103_final_model_candidate_ranking.csv)
- [Classification Threshold Analysis](reports/104_classification_threshold_analysis.csv)

### Final Model Evaluation

- [Final Test Performance](reports/110_final_test_model_performance.csv)
- [Final Classification Report](reports/111_final_classification_report.csv)
- [Permutation Feature Importance](reports/114_permutation_feature_importance.csv)
- [Customer Risk Segmentation](reports/115_customer_risk_segmentation.csv)
- [Lift and Gains Analysis](reports/116_customer_lift_gains_analysis.csv)
- [Business Performance Summary](reports/121_business_performance_summary.csv)
- [Business Recommendations](reports/122_business_recommendations.csv)

### Final Project Validation

- [Directory Audit](reports/129_directory_audit.csv)
- [Notebook Inventory](reports/130_notebook_inventory.csv)
- [Notebook Documentation Audit](reports/131_notebook_documentation_audit.csv)
- [Notebook Error Audit](reports/132_notebook_error_audit.csv)
- [Threshold Validation](reports/133_threshold_validation.csv)
- [Final Performance Summary](reports/134_final_performance_summary.csv)
- [Business Recommendations](reports/135_business_recommendations.csv)
- [Prediction Smoke Test](reports/136_final_prediction_smoke_test.csv)
- [Deployment Artifact Audit](reports/137_deployment_artifact_audit.csv)
- [Project Inventory](reports/138_project_inventory.csv)
- [Final Project Validation](reports/139_final_project_validation.csv)
- [Day 10 Project Summary](reports/140_day10_summary.json)

---

## 23. Installation and Local Execution

### Prerequisites

- Python 3.14.3
- Git
- VS Code or another Python development environment

### Step 1 – Clone the Repository

```bash
git clone https://github.com/Sankethks27/customer-churn-prediction.git
```

### Step 2 – Navigate to the Project Directory

```bash
cd customer-churn-prediction
```

### Step 3 – Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4 – Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 5 – Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6 – Verify Dependencies

```bash
python -m pip check
```

### Step 7 – Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

### Step 8 – Launch the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

The saved deployment model can be used without
retraining the classification model.

---

## 24. Model Reproducibility

To reproduce the complete machine learning workflow:

1. Clone the GitHub repository.
2. Create the required Python environment.
3. Install the documented dependencies.
4. Download the original IBM Telco Customer Churn dataset.
5. Place the dataset in the documented raw data directory.
6. Execute notebooks 01 through 08 sequentially.
7. Execute notebook 09 for deployment validation.
8. Execute notebook 10 for the final project audit.
9. Run the automated application tests.
10. Launch the Streamlit application.

### Reproducibility Configuration

| Configuration | Value |
|---|---|
| Python Version | 3.14.3 |
| Scikit-learn Version | 1.10.0 |
| Streamlit Version | 1.68.0 |
| Random State | 42 |
| Cross-Validation Folds | 5 |
| Training Split | 80% |
| Testing Split | 20% |
| Classification Threshold | 0.45 |

Only trusted serialized model artifacts should be loaded.

---

## 25. Business Recommendations

Based on the exploratory analysis and model results,
the following customer retention strategies are proposed.

| Business Area | Recommended Strategy |
|---|---|
| Contract Management | Evaluate personalized contract renewal incentives |
| Customer Onboarding | Strengthen engagement during early customer tenure |
| Internet Services | Investigate fiber optic service satisfaction |
| Technical Support | Evaluate improvements in customer support |
| Online Security | Investigate security service adoption opportunities |
| Billing | Review payment preferences and billing concerns |
| Customer Retention | Prioritize customers with higher predicted churn risk |
| Campaign Evaluation | Measure incremental retention using controlled experiments |
| Model Monitoring | Monitor performance and customer behavior changes |

### Expected Business Value

The solution may help organizations:

- Identify potentially at-risk customers earlier.
- Reduce missed customer retention opportunities.
- Prioritize customer engagement.
- Allocate retention resources more efficiently.
- Support targeted retention campaigns.
- Improve data-driven business decisions.

Actual financial benefits and churn reductions require
controlled business experiments and operational validation.

---

## 26. Project Documentation

Comprehensive technical and business documentation
is available in the following files.

| Documentation | Description |
|---|---|
| [Executive Summary](docs/executive_summary.md) | Business problem, results and recommendations |
| [Model Card](docs/model_card.md) | Model configuration, intended use and limitations |
| [Data Dictionary](docs/data_dictionary.md) | Dataset feature definitions |
| [Project Architecture](docs/project_architecture.md) | End-to-end system architecture |
| [Reproducibility Guide](docs/reproducibility.md) | Environment and execution instructions |
| [Interview Preparation](docs/interview_preparation.md) | Technical interview questions and answers |
| [Changelog](CHANGELOG.md) | Project version history |

### Portfolio Documentation

- [Resume Project Description](portfolio/resume_project.md)
- [LinkedIn Project Post](portfolio/linkedin_post.md)
- [Project Presentation](portfolio/project_presentation.md)

---

## 27. Project Deliverables

The project includes:

- Ten documented Jupyter notebooks
- Reusable Python source code
- Data quality and validation reports
- Exploratory data analysis visualizations
- Statistical analysis reports
- Eleven baseline and advanced classification models
- Hyperparameter optimization reports
- Classification threshold analysis
- Final trained AdaBoost model
- Independent test evaluation reports
- Interactive Streamlit application
- Single and batch prediction functionality
- Automated prediction tests
- Cloud deployment validation
- Technical documentation
- Professional portfolio documentation

![Project Deliverables](images/92_project_deliverables_summary.png)

---

## 28. Model Limitations

- Historical customer data may not represent future behavior.
- Predictions are statistical estimates rather than guarantees.
- Probability estimates may not be perfectly calibrated.
- The optimized threshold increases recall at the expense of precision.
- Customer risk categories are illustrative business rules.
- Historical associations do not establish causation.
- Additional fairness and subgroup evaluation is required.
- Continuous production model monitoring is not implemented.
- Customer retention recommendations require business testing.

---

## 29. Future Enhancements

- SHAP-based model explainability
- Customer lifetime value integration
- Cost-sensitive classification
- Probability calibration improvement
- Customer retention campaign optimization
- Feature drift detection
- Prediction drift monitoring
- Automated model retraining
- Production REST API development
- Fairness and subgroup performance evaluation
- MLOps pipeline integration
- CI/CD automation

---

## 30. Skills Demonstrated

### Data Science

- Data understanding
- Data cleaning
- Data validation
- Exploratory data analysis
- Statistical hypothesis testing
- Feature engineering
- Data visualization
- Business analytics

### Machine Learning

- Supervised learning
- Binary classification
- Logistic Regression
- Decision Trees
- Ensemble learning
- Random Forest
- AdaBoost
- Gradient Boosting
- Cross-validation
- Hyperparameter optimization
- Classification threshold optimization
- Model evaluation
- Model interpretation
- Probability calibration analysis
- Data leakage prevention

### Software Development and Deployment

- Modular Python programming
- Reusable machine learning pipelines
- Model serialization
- Streamlit application development
- Input validation
- Automated testing
- Cloud deployment
- Git version control
- GitHub repository management
- Technical documentation

### Business Analytics

- Customer churn analysis
- Customer risk segmentation
- Customer retention strategies
- Business performance interpretation
- Data-driven decision support

---

## 31. Project Progress

| Day | Project Stage | Status |
|---|---|---|
| Day 1 | Data Understanding | Completed |
| Day 2 | Data Cleaning and Preprocessing | Completed |
| Day 3 | Exploratory Data Analysis | Completed |
| Day 4 | Feature Engineering | Completed |
| Day 5 | Logistic Regression | Completed |
| Day 6 | Advanced Classification | Completed |
| Day 7 | Hyperparameter Tuning | Completed |
| Day 8 | Final Model Evaluation | Completed |
| Day 9 | Streamlit Development and Deployment | Completed |
| Day 10 | Professional Portfolio Preparation | Completed |

### Project Completion: 100%

![Project Completion](images/93_project_completion_dashboard.png)

**Project Status:** Completed

**Project Version:** 1.0.0

---

## 32. Project Conclusion

This project demonstrates the complete end-to-end
Data Science and Machine Learning lifecycle,
from raw customer data to an interactive cloud-deployed
customer churn prediction application.

The final tuned AdaBoost classifier achieved:

- ROC-AUC of 0.8396
- Accuracy of 76.86%
- Recall of 71.66%
- Precision of 54.92%
- F1 Score of 0.6218

The optimized classification threshold of 0.45
identified 65 additional actual churners compared
with the default threshold of 0.50.

The project provides a reproducible framework for
customer churn prediction, customer risk assessment
and data-driven customer retention analysis.

---

## 33. Other Portfolio Projects

### Project 1 – E-Commerce Customer Analytics

An end-to-end customer analytics project covering:

- Python data analysis
- SQL
- Exploratory data analysis
- RFM analysis
- Customer segmentation
- Clustering
- Power BI dashboards
- Business recommendations

[View E-Commerce Customer Analytics Project](https://github.com/Sankethks27/ecommerce-customer-analytics)

---

## 34. Author

### Sanketh

**Data Science | Machine Learning | Data Analytics**

GitHub:

https://github.com/Sankethks27

Project Repository:

https://github.com/Sankethks27/customer-churn-prediction

Live Application:

https://nbu64ocqihjuk9kowbrhdt.streamlit.app/

---

## 35. Acknowledgements

- IBM Telco Customer Churn Dataset
- Kaggle
- Python open-source community
- Pandas and NumPy contributors
- Scikit-learn contributors
- Streamlit Community Cloud
- GitHub

---

## 36. Disclaimer

This project is intended for educational and professional
portfolio demonstration purposes.

The machine learning predictions and suggested retention
actions are not intended for direct production customer
management decisions without additional validation,
fairness assessment, monitoring and business testing.

---

If you find this project useful, consider giving the
repository a star.

**Built as part of my End-to-End Data Science Portfolio.**