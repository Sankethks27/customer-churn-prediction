# Data Dictionary

## Dataset

Telco Customer Churn Dataset

## Feature Definitions

| Feature | Data type | Description |
|---|---|---|
| `customerID` | String | Unique customer identifier; excluded from model inputs |
| `gender` | Categorical | Customer gender |
| `SeniorCitizen` | Binary | Senior citizen indicator |
| `Partner` | Categorical | Whether the customer has a partner |
| `Dependents` | Categorical | Whether the customer has dependents |
| `tenure` | Integer | Number of months as a customer |
| `PhoneService` | Categorical | Phone service subscription |
| `MultipleLines` | Categorical | Multiple telephone lines |
| `InternetService` | Categorical | Internet service type |
| `OnlineSecurity` | Categorical | Online security subscription |
| `OnlineBackup` | Categorical | Online backup subscription |
| `DeviceProtection` | Categorical | Device protection subscription |
| `TechSupport` | Categorical | Technical support subscription |
| `StreamingTV` | Categorical | Television streaming subscription |
| `StreamingMovies` | Categorical | Movie streaming subscription |
| `Contract` | Categorical | Customer contract type |
| `PaperlessBilling` | Categorical | Paperless billing indicator |
| `PaymentMethod` | Categorical | Customer payment method |
| `MonthlyCharges` | Float | Monthly customer charges |
| `TotalCharges` | Float | Total customer charges |
| `Churn` | Binary target | Whether the customer discontinued service |

## Modeling Notes

- customerID is excluded from model training.
- Churn is the target variable.
- The deployment model expects 19 input features.
- Categorical values are validated against the
  training-derived input schema.
- Numerical inputs must contain valid finite values.
- Preprocessing is handled by the saved model pipeline.

## Deployment Schema

Refer to models/input_schema.json for the actual
supported input categories and numerical defaults.