"""
Customer churn prediction engine.

Responsibilities:
- Load the frozen classification pipeline
- Validate customer input
- Generate churn probabilities
- Apply the optimized decision threshold
- Generate single and batch predictions
"""

import hashlib

import joblib
import numpy as np
import pandas as pd
import sklearn

from app.utilities import (
    MODELS_DIR,
    load_metadata,
    load_input_schema,
    get_risk_segment,
    get_recommendation
)


def load_model():
    """Load and validate the trusted deployment model."""

    metadata = load_metadata()

    model_path = (
        MODELS_DIR / metadata["model_filename"]
    )

    if not model_path.exists():
        raise FileNotFoundError(
            "Deployment model was not found."
        )

    # Verify Scikit-learn compatibility
    if sklearn.__version__ != metadata["sklearn_version"]:

        raise RuntimeError(
            "Scikit-learn version does not match "
            "the training environment."
        )

    # Verify model integrity
    model_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    if model_hash != metadata["model_sha256"]:

        raise ValueError(
            "Model checksum validation failed."
        )

    # Load only the trusted, locally generated artifact
    model = joblib.load(model_path)

    if not hasattr(model, "predict_proba"):

        raise TypeError(
            "Model does not support probability prediction."
        )

    if set(model.classes_) != {0, 1}:

        raise ValueError(
            "Unexpected model classification labels."
        )

    return model


def validate_input(data):
    """Validate and arrange customer input features."""

    metadata = load_metadata()
    schema = load_input_schema()

    expected_features = metadata["feature_names"]

    if data.empty:
        raise ValueError("Customer input is empty.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate columns detected.")

    # Identify missing features
    missing_features = [

        feature
        for feature in expected_features
        if feature not in data.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Reject unexpected columns
    unexpected_features = [

        feature
        for feature in data.columns
        if feature not in expected_features
    ]

    if unexpected_features:

        raise ValueError(
            f"Unexpected features: {unexpected_features}"
        )

    # Preserve training feature order
    validated = data[expected_features].copy()

    for feature in expected_features:

        feature_schema = schema[feature]

        if feature_schema["type"] == "numeric":

            # Convert numeric values
            validated[feature] = pd.to_numeric(

                validated[feature],

                errors="raise"
            )

            values = validated[feature].to_numpy(
                dtype=float
            )

            if not np.isfinite(values).all():

                raise ValueError(
                    f"Invalid numeric values in {feature}."
                )

            if (values < 0).any():

                raise ValueError(
                    f"{feature} cannot contain negative values."
                )

            if feature_schema["integer"]:

                if not np.equal(
                    values, np.floor(values)
                ).all():

                    raise ValueError(
                        f"{feature} must contain whole numbers."
                    )

                validated[feature] = (
                    validated[feature].astype(int)
                )

            if feature == "SeniorCitizen":

                if not validated[feature].isin([0, 1]).all():

                    raise ValueError(
                        "SeniorCitizen must be 0 or 1."
                    )

        else:

            # Normalize categorical values
            validated[feature] = (
                validated[feature]
                .astype("string")
                .str.strip()
            )

            allowed_values = feature_schema["options"]

            invalid = ~validated[feature].isin(
                allowed_values
            )

            if invalid.any():

                raise ValueError(
                    f"Invalid category in {feature}."
                )

            validated[feature] = (
                validated[feature].astype(str)
            )

    if validated.isna().any().any():

        raise ValueError(
            "Missing customer feature values detected."
        )

    return validated


def predict_batch(model, data):
    """Generate predictions for multiple customers."""

    metadata = load_metadata()

    validated_data = validate_input(data)

    threshold = float(
        metadata["classification_threshold"]
    )

    if not 0 < threshold < 1:

        raise ValueError(
            "Invalid classification threshold."
        )

    # Identify positive class
    positive_class_index = list(
        model.classes_
    ).index(1)

    # Generate churn probabilities
    probabilities = model.predict_proba(

        validated_data

    )[:, positive_class_index]

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid model probabilities."
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():

        raise ValueError(
            "Probabilities outside valid range."
        )

    # Apply frozen optimized threshold
    predictions = (

        probabilities >= threshold

    ).astype(int)

    results = validated_data.reset_index(
        drop=True
    ).copy()

    results["Churn_Probability"] = probabilities

    results["Churn_Prediction"] = predictions

    results["Prediction_Label"] = np.where(

        predictions == 1,

        "Likely to Churn",

        "Likely to Stay"
    )

    results["Risk_Segment"] = [

        get_risk_segment(probability)

        for probability in probabilities
    ]

    results["Recommendation"] = (

        results["Risk_Segment"]
        .map(get_recommendation)
    )

    return results


def predict_single(model, customer_data):
    """Generate a prediction for one customer."""

    customer_df = pd.DataFrame(
        [customer_data]
    )

    result = predict_batch(
        model,
        customer_df
    )

    return result.iloc[0].to_dict()