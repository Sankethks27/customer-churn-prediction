"""
Feature engineering utilities for the Customer Churn Prediction project.

This module creates reusable customer features and preprocessing
pipelines for model training, evaluation and deployment.
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


# Original numerical features
ORIGINAL_NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# Original categorical features
ORIGINAL_CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]


# Internet-related subscription services
INTERNET_SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]


# Engineered numerical features
ENGINEERED_NUMERICAL_FEATURES = [
    "TotalServices",
    "AverageMonthlySpend",
    "MonthlyChargeDifference"
]


# Engineered categorical features
ENGINEERED_CATEGORICAL_FEATURES = [
    "TenureGroup",
    "MonthlyChargeGroup",
    "HasFamily",
    "HasSupportServices",
    "HasStreamingServices",
    "IsAutomaticPayment",
    "IsLongTermContract"
]


def create_features(data):
    """
    Create customer-level features using existing input columns.

    The transformations use fixed business rules and do not
    calculate statistics across customers or use churn labels.
    """

    df = data.copy()

    # Count subscribed internet services
    internet_service_count = (
        df[INTERNET_SERVICES].eq("Yes").sum(axis=1)
    )

    # Count phone, additional lines and internet subscriptions
    df["TotalServices"] = (
        df["PhoneService"].eq("Yes").astype(int)
        + df["MultipleLines"].eq("Yes").astype(int)
        + df["InternetService"].ne("No").astype(int)
        + internet_service_count
    )

    # Calculate historical average monthly spending
    # Avoid division by zero for new customers
    safe_tenure = df["tenure"].replace(0, np.nan)

    df["AverageMonthlySpend"] = (
        df["TotalCharges"] / safe_tenure
    ).fillna(df["MonthlyCharges"])

    # Compare current monthly charges with historical average
    df["MonthlyChargeDifference"] = (
        df["MonthlyCharges"]
        - df["AverageMonthlySpend"]
    )

    # Create customer tenure groups
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 36, 48, 60, np.inf],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-36 Months",
            "37-48 Months",
            "49-60 Months",
            "61+ Months"
        ]
    ).astype(object)

    # Create monthly billing groups
    df["MonthlyChargeGroup"] = pd.cut(
        df["MonthlyCharges"],
        bins=[0, 35, 70, 100, np.inf],
        labels=[
            "Low",
            "Medium",
            "High",
            "Very High"
        ],
        include_lowest=True
    ).astype(object)

    # Identify customers with partners or dependents
    df["HasFamily"] = np.where(
        df["Partner"].eq("Yes")
        | df["Dependents"].eq("Yes"),
        "Yes",
        "No"
    )

    # Identify customers with support or security services
    df["HasSupportServices"] = np.where(
        df["TechSupport"].eq("Yes")
        | df["OnlineSecurity"].eq("Yes"),
        "Yes",
        "No"
    )

    # Identify streaming service subscribers
    df["HasStreamingServices"] = np.where(
        df["StreamingTV"].eq("Yes")
        | df["StreamingMovies"].eq("Yes"),
        "Yes",
        "No"
    )

    # Identify automatic payment methods
    df["IsAutomaticPayment"] = np.where(
        df["PaymentMethod"].isin([
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]),
        "Yes",
        "No"
    )

    # Identify customers with longer-term contracts
    df["IsLongTermContract"] = np.where(
        df["Contract"].isin([
            "One year",
            "Two year"
        ]),
        "Yes",
        "No"
    )

    return df


def build_preprocessor():
    """
    Build an unfitted preprocessing pipeline.

    Numerical features are imputed and scaled.
    Categorical features are imputed and one-hot encoded.
    """

    numerical_features = (
        ORIGINAL_NUMERICAL_FEATURES
        + ENGINEERED_NUMERICAL_FEATURES
    )

    categorical_features = (
        ORIGINAL_CATEGORICAL_FEATURES
        + ENGINEERED_CATEGORICAL_FEATURES
    )

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    # Apply different transformations to feature groups
    column_transformer = ColumnTransformer([
        (
            "num",
            numerical_pipeline,
            numerical_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        )
    ], remainder="drop")

    # Combine feature engineering and preprocessing
    preprocessor = Pipeline([
        (
            "feature_engineering",
            FunctionTransformer(
                create_features,
                validate=False
            )
        ),
        (
            "column_transformer",
            column_transformer
        )
    ])

    return preprocessor