"""
Final model evaluation utilities.

Customer Churn Prediction Project.

This module provides reusable functions for:

- Binary classification evaluation
- Probability validation
- Customer risk segmentation
- Lift and cumulative gains analysis
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    confusion_matrix
)


def validate_churn_probabilities(probabilities):
    """
    Validate binary classification probabilities.
    """

    probabilities = np.asarray(probabilities)

    assert probabilities.ndim == 1
    assert len(probabilities) > 0
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    return True


def evaluate_final_classifier(
    y_true,
    y_probability,
    threshold=0.50
):
    """
    Calculate classification and probability metrics
    using a specified decision threshold.
    """

    y_true = np.asarray(y_true)
    y_probability = np.asarray(y_probability)

    validate_churn_probabilities(y_probability)

    assert len(y_true) == len(y_probability)
    assert set(np.unique(y_true)) == {0, 1}
    assert 0 < threshold < 1

    # Convert probabilities into binary predictions
    y_pred = (
        y_probability >= threshold
    ).astype(int)

    # Extract confusion matrix components
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    return {

        "Threshold": float(threshold),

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

        "F2_Score": fbeta_score(
            y_true, y_pred,
            beta=2,
            zero_division=0
        ),

        "Specificity": specificity,

        "ROC_AUC": roc_auc_score(
            y_true, y_probability
        ),

        "Average_Precision": average_precision_score(
            y_true, y_probability
        ),

        "Brier_Score": brier_score_loss(
            y_true, y_probability
        ),

        "Log_Loss": log_loss(
            y_true,
            y_probability,
            labels=[0, 1]
        ),

        "Matthews_Correlation": matthews_corrcoef(
            y_true, y_pred
        ),

        "True_Negatives": int(tn),

        "False_Positives": int(fp),

        "False_Negatives": int(fn),

        "True_Positives": int(tp),

        "Flagged_Customers": int(y_pred.sum())
    }


def assign_risk_segments(probabilities):
    """
    Assign illustrative customer risk categories.

    These categories are separate from the
    optimized binary classification threshold.
    """

    probabilities = np.asarray(probabilities)

    validate_churn_probabilities(probabilities)

    return pd.cut(
        probabilities,
        bins=[
            -np.inf,
            0.25,
            0.50,
            0.75,
            np.inf
        ],
        labels=[
            "Low Risk",
            "Medium Risk",
            "High Risk",
            "Very High Risk"
        ],
        right=False,
        ordered=True
    )


def build_lift_gains_table(
    y_true,
    probabilities,
    n_groups=10
):
    """
    Rank customers by predicted churn probability
    and calculate lift and cumulative gains.
    """

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    validate_churn_probabilities(probabilities)

    assert len(y_true) == len(probabilities)
    assert set(np.unique(y_true)) == {0, 1}
    assert 1 <= n_groups <= len(y_true)

    ranked = pd.DataFrame({

        "Actual_Churn": y_true,

        "Churn_Probability": probabilities
    })

    # Rank highest-risk customers first
    ranked = ranked.sort_values(
        "Churn_Probability",
        ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    # Divide customers into approximately equal groups
    ranked["Decile"] = (
        np.arange(len(ranked))
        * n_groups
        // len(ranked)
    ) + 1

    report = ranked.groupby(
        "Decile",
        as_index=False
    ).agg(

        Customers=("Actual_Churn", "size"),

        Actual_Churners=("Actual_Churn", "sum"),

        Average_Probability=(
            "Churn_Probability", "mean"
        )
    )

    overall_churn_rate = y_true.mean()

    report["Churn_Rate"] = (
        report["Actual_Churn"]
        / report["Customers"]
    ) if "Actual_Churn" in report.columns else (
        report["Actual_Churners"]
        / report["Customers"]
    )

    report["Lift"] = (
        report["Churn_Rate"]
        / overall_churn_rate
    )

    report["Cumulative_Customers"] = (
        report["Customers"].cumsum()
    )

    report["Cumulative_Churners"] = (
        report["Actual_Churners"].cumsum()
    )

    report["Cumulative_Customer_Share"] = (
        report["Cumulative_Customers"]
        / len(y_true)
    )

    report["Cumulative_Gains"] = (
        report["Cumulative_Churners"]
        / y_true.sum()
    )

    report["Cumulative_Lift"] = (
        report["Cumulative_Gains"]
        / report["Cumulative_Customer_Share"]
    )

    return report