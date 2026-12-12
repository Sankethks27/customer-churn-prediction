# Model Card – Customer Churn Prediction

## Model Information

| Attribute | Description |
|---|---|
| Model name | [Actual selected model] |
| Version | 1.0.0 |
| Problem type | Binary classification |
| Framework | Scikit-learn-compatible classification pipeline |
| Input features | 19 |
| Positive class | Customer churn |
| Negative class | Customer retention |
| Decision threshold | [Actual threshold] |
| Deployment | Streamlit |
| Model artifact | final_churn_model.joblib |

## Intended Use

The model is intended for educational demonstrations and customer retention analysis.

It estimates the likelihood of customer churn using historical customer attributes, subscription information and billing characteristics.

## Training Methodology

The project includes preprocessing, feature engineering, baseline model development, advanced classification, cross-validation and hyperparameter optimization.

The final model was evaluated using an independent held-out test dataset.

## Evaluation Metrics

Insert the actual independent test-set performance table generated in the final validation notebook.

## Model Outputs

- Churn probability
- Binary classification
- Customer risk category
- Suggested retention action

## Limitations

- Model performance may decline as customer behavior changes.
- Predictions are statistical estimates rather than guaranteed outcomes.
- Probability estimates may not be perfectly calibrated.
- Risk segmentation boundaries are illustrative business rules.
- Historical associations do not establish causation.

## Fairness Considerations

The model includes demographic characteristics. Additional subgroup evaluation is required to identify potential differences in model performance and customer treatment.

## Security and Privacy

Only trusted model artifacts should be loaded. Public demonstration applications should use synthetic or appropriately anonymized customer data.

## Monitoring Recommendations

Future production implementations should monitor feature drift, prediction drift, classification performance, probability calibration and subgroup performance.

## Version History

Version 1.0.0 represents the initial portfolio release.