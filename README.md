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

## Project Progress

- [x] Day 1 - Data Understanding
- [x] Day 2 - Data Cleaning
- [x] Day 3 - Exploratory Data Analysis
- [ ] Day 4 - Feature Engineering
- [ ] Day 5 - Logistic Regression
- [ ] Day 6 - Advanced Classification
- [ ] Day 7 - Hyperparameter Tuning
- [ ] Day 8 - Model Evaluation
- [ ] Day 9 - Streamlit Deployment
- [ ] Day 10 - Portfolio Preparation

## Status

Project in progress.