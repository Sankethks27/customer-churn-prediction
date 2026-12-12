# Customer Churn Prediction

## Project Overview

An end-to-end machine learning project focused
on predicting customer churn in the
telecommunications industry.

## Objectives

- Analyze customer purchasing and service behaviour.
- Identify factors associated with customer churn.
- Develop and evaluate classification models.
- Explain machine learning predictions.
- Build an interactive Streamlit application.

## Dataset

IBM Telco Customer Churn

Source:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn,
Scikit-learn, XGBoost, SHAP, Streamlit and GitHub.

## Data Cleaning

The raw IBM Telco Customer Churn dataset
was cleaned and validated using Pandas.

Key preprocessing operations:

- Standardized text values.
- Resolved 11 hidden missing TotalCharges values.
- Converted TotalCharges into numerical format.
- Validated customer identifiers and duplicates.
- Validated categorical and numerical features.
- Verified service-related business rules.
- Encoded the target variable into binary values.

The cleaned dataset contains 7,043 customer
records and 21 columns, with no missing values
or duplicate records.

## Exploratory Data Analysis

Exploratory data analysis was performed using
Pandas, Matplotlib, Seaborn and SciPy.

### Key Findings

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Retained Customers | 5,174 |
| Churned Customers | 1,869 |
| Overall Churn Rate | 26.54% |

### Major Churn Associations

- Month-to-month contracts
- Shorter customer tenure
- Fiber optic internet service
- Electronic check payment method
- Lack of technical support
- Lack of online security
- Higher monthly charges

### Statistical Analysis

- Pearson correlation
- Chi-square tests
- Cramer's V
- Mann-Whitney U tests

### Visualizations

![Churn by Contract](images/07_churn_by_contract.png)

![Churn by Tenure](images/18_churn_by_tenure_group.png)

![Correlation Heatmap](images/23_correlation_heatmap.png)

![High Churn Segments](images/26_high_churn_segments.png)

### Business Recommendations

The exploratory findings support further
investigation into customer onboarding,
contract incentives, service experience,
billing preferences and support services.

The findings represent associations rather
than proven causal relationships.

## Feature Engineering and Preprocessing

The cleaned customer churn dataset was prepared
for machine learning using reusable feature
engineering and preprocessing pipelines.

### Dataset Split

| Dataset | Customers |
|---|---:|
| Original Dataset | 7,043 |
| Training Dataset | 5,634 |
| Testing Dataset | 1,409 |

An 80:20 stratified train-test split was used
with a random state of 42.

### Feature Engineering

Ten additional customer features were created
from existing subscription, billing, household
and account attributes.

| Feature Stage | Count |
|---|---:|
| Original Features | 19 |
| Engineered Features | 10 |
| Combined Features | 29 |

### Preprocessing

- Median imputation for numerical features
- Most frequent imputation for categorical features
- StandardScaler
- OneHotEncoder
- ColumnTransformer
- Reusable Scikit-learn pipelines

### Class Imbalance

Balanced class weights were calculated using
the training dataset.

Class imbalance handling will be evaluated
during model training.

### Data Leakage Prevention

Preprocessing was fitted only on training data.
The testing dataset is reserved for final
model evaluation.

### Visualizations

![Train Test Distribution](images/27_train_test_distribution.png)

![Numerical Scaling](images/30_numerical_scaling_comparison.png)

![Feature Transformation](images/32_feature_transformation_comparison.png)

### Reusable Source Code

Feature engineering and preprocessing functions
are maintained in src/feature_engineering.py.

The same transformation logic will be reused
during model training and deployment.

## Baseline Machine Learning Models

Three classification models were developed
to establish baseline customer churn prediction
performance.

### Models

| Model | Purpose |
|---|---|
| Dummy Classifier | Minimum performance benchmark |
| Logistic Regression | Standard classification baseline |
| Balanced Logistic Regression | Class imbalance evaluation |

### Model Training Strategy

- Stratified five-fold cross-validation
- Random state of 42
- Reusable feature engineering pipelines
- Fold-specific preprocessing
- Out-of-fold probability predictions
- Fixed classification threshold of 0.50

### Model Evaluation

The models were evaluated using Accuracy,
Precision, Recall, F1 Score, Balanced Accuracy,
ROC-AUC and Average Precision.

Additional probability-based metrics were
calculated using out-of-fold predictions.

### Model Performance

Detailed model performance results are available in:

- reports/59_cross_validation_summary.csv
- reports/61_oof_model_evaluation.csv
- reports/67_baseline_model_ranking.csv

### Model Comparison

![Model Performance](images/37_model_performance_comparison.png)

### Confusion Matrices

![Confusion Matrices](images/34_confusion_matrix_comparison.png)

### ROC Curve

![ROC Curve](images/35_roc_curve_comparison.png)

### Precision-Recall Curve

![Precision Recall Curve](images/36_precision_recall_comparison.png)

### Model Interpretation

![Logistic Regression Coefficients](images/39_logistic_regression_coefficients.png)

### Customer Risk Segmentation

![Customer Risk Segments](images/41_customer_risk_segments.png)

### Data Leakage Prevention

All preprocessing transformations were fitted
independently within each cross-validation
training fold.

The held-out testing dataset is reserved for
final model evaluation.

### Model Artifacts

Trained model pipelines are generated locally
by executing the Day 5 notebook.

## Advanced Classification and Ensemble Learning

Eight advanced machine learning models were
developed to improve and compare customer
churn prediction performance.

### Advanced Models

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

### Evaluation Strategy

- Stratified five-fold cross-validation
- Random state of 42
- Reusable preprocessing pipelines
- Out-of-fold probability predictions
- ROC-AUC as the primary ranking metric
- Generalization gap analysis

### Combined Model Comparison

Eleven classification models were evaluated,
including three baseline models and eight
advanced classification models.

![Model Ranking](images/42_combined_model_roc_auc_ranking.png)

### Model Performance Heatmap

![Performance Heatmap](images/48_combined_model_performance_heatmap.png)

### ROC Curve Comparison

![ROC Curves](images/46_advanced_model_roc_curves.png)

### Precision-Recall Comparison

![Precision Recall](images/47_advanced_model_precision_recall_curves.png)

### Feature Importance

![Random Forest Importance](images/50_random_forest_feature_importance.png)

![Gradient Boosting Importance](images/51_gradient_boosting_feature_importance.png)

### Customer Risk Segmentation

![Customer Risk Segments](images/53_advanced_model_customer_risk_segments.png)

### Evaluation Reports

- reports/76_advanced_cv_summary.csv
- reports/78_combined_model_performance.csv
- reports/86_combined_model_ranking.csv
- reports/87_hyperparameter_tuning_shortlist.csv

### Hyperparameter Tuning

Three leading advanced classification models
and Logistic Regression were shortlisted
for hyperparameter optimization.

The held-out test dataset remains reserved
for final model evaluation.

## Hyperparameter Tuning and Model Optimization

Four classification models shortlisted during
the advanced classification stage were optimized
using cross-validated hyperparameter searches.

### Optimization Techniques

- GridSearchCV
- RandomizedSearchCV
- Stratified five-fold cross-validation
- ROC-AUC based model selection
- Classification threshold optimization

### Tuned Versus Untuned Performance

![Tuned Model Comparison](images/54_tuned_vs_untuned_roc_auc.png)

### Hyperparameter Optimization Improvement

![Tuning Improvement](images/55_hyperparameter_tuning_improvement.png)

### Optimized Model Performance

![Performance Heatmap](images/58_tuned_model_performance_heatmap.png)

### Final Model Candidate Ranking

![Final Model Ranking](images/63_final_model_candidate_ranking.png)

### Classification Threshold Optimization

The classification threshold was selected using
development out-of-fold predictions and F1 Score.

![Threshold Optimization](images/64_classification_threshold_optimization.png)

### Confusion Matrix Comparison

![Threshold Comparison](images/65_threshold_confusion_matrix_comparison.png)

### Customer Retention Trade-Off

![Retention Trade-Off](images/66_customer_retention_threshold_tradeoff.png)

### Model Optimization Reports

- reports/96_best_hyperparameters.csv
- reports/97_tuned_model_cv_summary.csv
- reports/98_tuned_vs_untuned_comparison.csv
- reports/103_final_model_candidate_ranking.csv
- reports/104_classification_threshold_analysis.csv
- reports/109_day7_summary.json

### Final Model Preparation

The selected model candidate and classification
threshold have been saved for independent
evaluation and future application deployment.

The held-out test dataset remains unused.

## Final Model Evaluation

The selected classification model was evaluated
using an independent held-out testing dataset
containing 1,409 customers.

The classification model and decision threshold
were frozen before independent evaluation.

### Final Classification Performance

![Final Model Performance](images/67_final_model_test_performance.png)

### Confusion Matrix

![Final Confusion Matrix](images/68_final_test_confusion_matrix.png)

### Classification Threshold Comparison

![Threshold Comparison](images/69_test_threshold_comparison.png)

### ROC Curve

![ROC Curve](images/70_final_test_roc_curve.png)

### Precision-Recall Curve

![Precision Recall Curve](images/71_final_test_precision_recall_curve.png)

### Probability Calibration

![Calibration Curve](images/74_final_model_calibration_curve.png)

### Model Feature Importance

![Feature Importance](images/75_final_model_feature_importance.png)

### Customer Risk Segmentation

![Customer Risk Segmentation](images/76_customer_risk_segment_distribution.png)

### Customer Churn Lift Analysis

![Lift Chart](images/78_customer_churn_decile_lift.png)

### Cumulative Gains Analysis

![Gains Chart](images/79_customer_churn_cumulative_gains.png)

### Final Evaluation Reports

- reports/110_final_test_model_performance.csv
- reports/111_final_classification_report.csv
- reports/114_permutation_feature_importance.csv
- reports/115_customer_risk_segmentation.csv
- reports/116_customer_lift_gains_analysis.csv
- reports/121_business_performance_summary.csv
- reports/122_business_recommendations.csv
- reports/124_day8_summary.json

### Deployment Preparation

The final classification pipeline and deployment
metadata have been prepared for an interactive
Streamlit customer churn prediction application.

The independent testing dataset was not used
for model training or threshold optimization.

## Interactive Streamlit Application

An interactive machine learning application
was developed to provide customer churn
predictions using the frozen final model.

### Application Features

- Individual customer churn prediction
- Batch CSV prediction
- Input validation
- Probability-based risk segmentation
- Optimized classification threshold
- Retention recommendations
- Downloadable prediction results
- Independent model performance visualization

### Application Home Page

![Home Page](images/82_streamlit_home_page.png)

### Customer Input Form

![Customer Input](images/83_streamlit_customer_input.png)

### Batch Prediction

![Batch Predictions](images/87_streamlit_batch_results.png)

### Model Performance

![Model Performance](images/88_streamlit_model_performance.png)

### Run Application Locally

Install the project dependencies:

    python -m pip install -r requirements.txt

Launch the application:

    python -m streamlit run app.py

### Automated Testing

    python -m unittest discover -s tests -v

### Deployment Artifacts

- models/final_churn_model.joblib
- models/deployment_metadata.json
- models/input_schema.json
- models/batch_prediction_template.csv

### Deployment Validation

The deployment pipeline was validated for
model integrity, input schema consistency,
prediction consistency and risk segmentation.

No model retraining or classification threshold
optimization was performed during deployment.

### Disclaimer

This application is an educational portfolio
demonstration and is not intended for
production customer management decisions.

## Streamlit application URL

https://nbu64ocqihjuk9kowbrhdt.streamlit.app/

## Project Progress

- [x] Day 1 - Data Understanding
- [x] Day 2 - Data Cleaning
- [x] Day 3 - Exploratory Data Analysis
- [x] Day 4 - Feature Engineering
- [x] Day 5 - Logistic Regression
- [x] Day 6 - Advanced Classification
- [x] Day 7 - Hyperparameter Tuning
- [x] Day 8 - Final Model Evaluation
- [x] Day 9 - Streamlit Deployment
- [ ] Day 10 - Portfolio Preparation

## Status

Project in progress.