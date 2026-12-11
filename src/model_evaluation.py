"""
Reusable model evaluation utilities.

Customer Churn Prediction Project

This module provides classification metrics,
confusion matrix statistics and probability validation
for machine learning model evaluation.
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    brier_score_loss
)


def evaluate_classifier(
    y_true,
    y_pred,
    y_probability
):
    """
    Calculate binary classification metrics.

    Positive class:
        1 = Churned customer

    Negative class:
        0 = Retained customer
    """

    # Extract confusion matrix values
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Calculate specificity
    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    # Calculate classification metrics
    metrics = {
        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "Precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred,
            zero_division=0
        ),

        "F1_Score": f1_score(
            y_true, y_pred,
            zero_division=0
        ),

        "Specificity": specificity,

        "ROC_AUC": roc_auc_score(
            y_true, y_probability
        ),

        "Average_Precision": average_precision_score(
            y_true, y_probability
        ),

        "Log_Loss": log_loss(
            y_true,
            y_probability,
            labels=[0, 1]
        ),

        "Brier_Score": brier_score_loss(
            y_true,
            y_probability
        ),

        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp)
    }

    return metrics


def validate_probabilities(probabilities):
    """
    Validate binary classification probabilities.
    """

    probabilities = np.asarray(probabilities)

    assert probabilities.ndim == 1, (
        "Expected one-dimensional probabilities."
    )

    assert np.isfinite(probabilities).all(), (
        "Non-finite probabilities detected."
    )

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all(), "Probabilities must be between 0 and 1."

    return True