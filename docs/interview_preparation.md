| No. | Interview question | Suggested answer |
|---:|---|---|
| 1 | What is customer churn? | Customers discontinuing a company's products or services. |
| 2 | What business problem did you solve? | Identifying potentially high-risk customers to support retention reviews. |
| 3 | What type of ML problem is this? | Supervised binary classification. |
| 4 | What is the target variable? | `Churn`. |
| 5 | Why did you remove customerID? | It is an identifier rather than a meaningful predictive feature. |
| 6 | Why perform data cleaning? | To address invalid values, missing data and inconsistent data types. |
| 7 | Why use exploratory data analysis? | To understand distributions, relationships and potential churn-associated patterns. |
| 8 | What is data leakage? | Information unavailable at prediction time influencing model training or selection. |
| 9 | How did you prevent data leakage? | By separating training and testing data and fitting preprocessing and model selection on training data. |
| 10 | Why use a preprocessing pipeline? | To ensure consistent transformations during training and prediction. |
| 11 | Why start with Logistic Regression? | It provides an interpretable classification baseline. |
| 12 | Why compare multiple models? | Different algorithms capture different patterns and have different performance trade-offs. |
| 13 | What is class imbalance? | Unequal representation of target classes. |
| 14 | Why is accuracy insufficient? | A model may achieve high accuracy while missing many minority-class customers. |
| 15 | What is precision? | The proportion of predicted churners who actually churned. |
| 16 | What is recall? | The proportion of actual churners correctly identified. |
| 17 | What is F1 Score? | The harmonic mean of precision and recall. |
| 18 | What is ROC-AUC? | A measure of the model's ability to rank positive examples above negative examples. |
| 19 | What is Average Precision? | A summary of precision-recall performance across classification thresholds. |
| 20 | What is hyperparameter tuning? | Searching for suitable model configurations using validation results. |
| 21 | Why optimize the decision threshold? | To adjust the trade-off between detecting churners and generating false positives. |
| 22 | Why use an independent test dataset? | To estimate generalization performance on unseen data. |
| 23 | What is probability calibration? | Agreement between predicted probabilities and observed outcome frequencies. |
| 24 | What is Brier Score? | Mean squared error between predicted probabilities and actual binary outcomes. |
| 25 | Why use Joblib? | To serialize and reuse the trained Python model pipeline. |
| 26 | Why use Streamlit? | To make the model accessible through an interactive web interface. |
| 27 | What is batch prediction? | Generating predictions for multiple customer records in one operation. |
| 28 | What is model drift? | Changes in model behavior or performance as underlying data relationships evolve. |
| 29 | How would you improve the project? | Add explainability, fairness evaluation, monitoring and cost-sensitive decision analysis. |
| 30 | How would you measure business success? | Through controlled retention experiments measuring incremental retention and net financial benefit. |

My second end-to-end Data Science project focuses on customer churn prediction in the telecommunications industry.

The business objective was to identify customers who may be at risk of leaving the company and support proactive customer retention decisions.

I started by understanding the dataset, performing data cleaning and exploratory data analysis, and investigating customer characteristics, subscription information and billing behavior.

I then implemented feature preprocessing and developed a Logistic Regression baseline, followed by advanced classification models. I used cross-validation and hyperparameter optimization to compare model performance and selected a classification threshold before evaluating the final model on an independent test dataset.

My final selected model was [actual model], which achieved a test ROC-AUC of [actual value] and recall of [actual value].

To make the solution accessible to non-technical users, I developed a Streamlit application supporting individual and batch customer predictions, risk segmentation and suggested retention actions.

I also implemented input validation, automated tests, model integrity checks and reproducibility documentation.

This project demonstrates my understanding of the complete machine learning lifecycle, from business problem definition and data preparation to model evaluation, deployment and technical communication.