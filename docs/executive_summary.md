# Customer Churn Prediction – Executive Summary

## 1. Business Problem

Customer churn represents a significant challenge for subscription-based businesses. Losing existing customers can reduce recurring revenue, affect profitability and increase customer acquisition costs.

Telecommunications companies can benefit from identifying customers who are likely to discontinue their services and implementing proactive customer retention strategies.

## 2. Project Objective

Develop an end-to-end machine learning solution that identifies customers who may be at risk of discontinuing telecommunications services and supports data-driven customer retention decisions.

## 3. Dataset Overview

The project uses the IBM Telco Customer Churn dataset.

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Retained Customers | 5,174 |
| Churned Customers | 1,869 |
| Overall Churn Rate | 26.54% |
| Original Dataset Columns | 21 |
| Original Model Input Features | 19 |
| Additional Engineered Features | 10 |
| Combined Features Before Encoding | 29 |
| Training Customers | 5,634 |
| Testing Customers | 1,409 |
| Train-Test Split | 80:20 |

## 4. Analytical Approach

The project follows a comprehensive end-to-end data science workflow covering:

- Data understanding and quality assessment
- Data cleaning and preprocessing
- Exploratory data analysis
- Statistical analysis
- Feature engineering
- Baseline classification modeling
- Advanced classification and ensemble learning
- Hyperparameter optimization
- Classification threshold optimization
- Independent model evaluation
- Streamlit application development
- Cloud deployment and automated testing

A total of 11 baseline and advanced classification models were evaluated, with four shortlisted for hyperparameter optimization.

## 5. Key Business Findings

Exploratory data analysis identified several characteristics associated with higher customer churn:

- Month-to-month contracts
- Shorter customer tenure
- Fiber optic internet subscriptions
- Electronic check payment methods
- Lack of technical support
- Lack of online security services
- Higher monthly charges

These findings provide opportunities for further investigation into customer onboarding, contract incentives, billing preferences and service satisfaction.

The identified relationships represent statistical associations rather than proven causal relationships.

## 6. Final Selected Model

The tuned AdaBoost classifier was selected as the final customer churn prediction model.

| Model Configuration | Value |
|---|---|
| Selected Model | AdaBoost |
| Configuration | Tuned |
| Number of Estimators | 200 |
| Learning Rate | 0.5 |
| Cross-Validation Strategy | Stratified 5-Fold |
| Random State | 42 |
| Default Classification Threshold | 0.50 |
| Optimized Classification Threshold | 0.45 |
| Threshold Selection Metric | F1 Score |
| Development ROC-AUC | 0.8475 |
| Development F1 Score | 0.6372 |

## 7. Final Model Performance

The final model was evaluated using an independent held-out testing dataset containing 1,409 customers.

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

The model demonstrates useful discriminatory performance, achieving a test ROC-AUC of 0.8396 and identifying approximately 71.66% of actual churners.

## 8. Confusion Matrix Analysis

| Classification Outcome | Customers |
|---|---:|
| True Positives | 268 |
| True Negatives | 815 |
| False Positives | 220 |
| False Negatives | 106 |
| Total Test Customers | 1,409 |
| Total Customers Flagged for Retention Review | 488 |

The model correctly identified 268 customers who churned and 815 customers who remained with the company.

## 9. Classification Threshold Optimization

The classification threshold was optimized from 0.50 to 0.45 using development out-of-fold predictions.

| Metric | Default Threshold (0.50) | Optimized Threshold (0.45) |
|---|---:|---:|
| Accuracy | 79.99% | 76.86% |
| Precision | 64.65% | 54.92% |
| Recall | 54.28% | 71.66% |
| F1 Score | 0.5901 | 0.6218 |
| ROC-AUC | 0.8396 | 0.8396 |
| Correctly Identified Churners | 203 | 268 |
| Missed Churners | 171 | 106 |
| Customers Flagged | 314 | 488 |

The optimized classification threshold:

- Increased recall by 17.38 percentage points.
- Identified 65 additional actual churners.
- Reduced the number of missed churners from 171 to 106.
- Improved the F1 Score from 0.5901 to 0.6218.
- Increased false positives from 111 to 220.

This approach prioritizes identifying potentially at-risk customers while acknowledging the additional cost of reviewing false-positive predictions.

## 10. Business Solution

An interactive Streamlit application was developed to make the machine learning solution accessible to business users.

The application supports:

- Individual customer churn prediction
- Batch customer prediction using CSV files
- Customer input validation
- Churn probability estimation
- Optimized binary classification
- Customer risk segmentation
- Suggested retention actions
- Downloadable prediction results
- Model performance visualization

The application uses the frozen final AdaBoost model without additional retraining or threshold optimization.

## 11. Customer Risk Segmentation

| Risk Segment | Churn Probability | Recommended Action |
|---|---|---|
| Low Risk | Below 25% | Maintain regular customer engagement |
| Medium Risk | 25% to below 50% | Review customer satisfaction |
| High Risk | 50% to below 75% | Investigate service and contract concerns |
| Very High Risk | 75% and above | Prioritize personalized retention reviews |

The risk categories are illustrative business rules and are separate from the optimized binary classification threshold of 0.45.

## 12. Business Recommendations

1. Prioritize customers with higher predicted churn probabilities for retention reviews.
2. Investigate customer satisfaction among month-to-month contract customers.
3. Strengthen onboarding and engagement for customers with shorter tenure.
4. Evaluate personalized contract renewal incentives.
5. Investigate service quality concerns among fiber optic customers.
6. Evaluate opportunities to improve technical support and online security adoption.
7. Monitor customer billing preferences and payment-related concerns.
8. Measure retention campaign effectiveness through controlled business experiments.
9. Continuously monitor model performance and customer behavior changes.

## 13. Expected Business Value

The customer churn prediction solution may help organizations:

- Identify potentially at-risk customers earlier.
- Allocate customer retention resources more efficiently.
- Support proactive customer engagement.
- Reduce missed retention opportunities.
- Improve data-driven business decision-making.
- Evaluate targeted customer retention campaigns.

Actual financial benefits and churn reductions must be measured through controlled operational testing.

## 14. Model Limitations

- Historical customer data may not represent future customer behavior.
- Predicted churn probabilities are statistical estimates rather than guaranteed outcomes.
- The optimized threshold increases recall at the expense of precision.
- Predicted probabilities may not be perfectly calibrated.
- Customer risk categories are illustrative.
- Historical associations do not establish causation.
- Additional fairness evaluation is required.
- Continuous production model monitoring has not been implemented.
- Retention recommendations require experimental business validation.

## 15. Future Enhancements

- SHAP-based model explainability
- Customer lifetime value integration
- Cost-sensitive classification
- Probability calibration improvement
- Customer retention campaign optimization
- Model monitoring and data drift detection
- Automated model retraining
- Production API development
- Fairness and subgroup performance evaluation

## 16. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Statistical Analysis | SciPy |
| Machine Learning | Scikit-learn |
| Final Classification Model | AdaBoost |
| Model Serialization | Joblib |
| Application Development | Streamlit |
| Cloud Deployment | Streamlit Community Cloud |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |
| Automated Testing | unittest |

## 17. Project Conclusion

The Customer Churn Prediction project demonstrates the complete end-to-end data science and machine learning lifecycle, from business problem definition and data preparation to model evaluation and interactive application deployment.

The final tuned AdaBoost classifier achieved a test ROC-AUC of 0.8396, recall of 71.66% and F1 Score of 0.6218.

The optimized classification threshold of 0.45 enabled the model to identify 65 additional actual churners compared with the default threshold of 0.50.

The solution provides a reproducible framework for customer churn prediction, customer risk assessment and data-driven retention analysis.

## 18. Project Information

| Attribute | Details |
|---|---|
| Project Name | Customer Churn Prediction |
| Project Number | 2 |
| Project Category | End-to-End Data Science and Machine Learning |
| Problem Type | Supervised Binary Classification |
| Industry | Telecommunications |
| Final Model | Tuned AdaBoost |
| Version | 1.0.0 |
| Author | Sanketh |

## Disclaimer

This project is intended for educational and professional portfolio demonstration purposes. It is not intended for direct production customer management decisions without additional validation, monitoring and business testing.