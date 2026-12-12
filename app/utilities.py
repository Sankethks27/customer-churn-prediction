"""
Application utility functions.

Responsibilities:
- Configure project paths
- Load deployment metadata
- Load customer input schema
- Assign customer risk categories
- Generate retention recommendations
"""

import json
from pathlib import Path


# Locate project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
IMAGES_DIR = PROJECT_ROOT / "images"


def load_json(path):
    """Load a JSON file."""

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_metadata():
    """Load final deployment metadata."""

    return load_json(
        MODELS_DIR / "deployment_metadata.json"
    )


def load_input_schema():
    """Load expected customer input schema."""

    return load_json(
        MODELS_DIR / "input_schema.json"
    )


def get_risk_segment(probability):
    """Assign an illustrative churn risk category."""

    probability = float(probability)

    if not 0 <= probability <= 1:
        raise ValueError("Invalid churn probability.")

    if probability < 0.25:
        return "Low Risk"

    elif probability < 0.50:
        return "Medium Risk"

    elif probability < 0.75:
        return "High Risk"

    return "Very High Risk"


def get_recommendation(risk_segment):
    """Return a suggested retention action."""

    recommendations = {

        "Low Risk": (
            "Maintain standard customer monitoring."
        ),

        "Medium Risk": (
            "Provide proactive customer engagement "
            "and review service satisfaction."
        ),

        "High Risk": (
            "Review customer concerns, contract "
            "options and service quality."
        ),

        "Very High Risk": (
            "Prioritize the customer for a "
            "retention review."
        )
    }

    return recommendations.get(
        risk_segment,
        "Review customer information."
    )


def get_risk_color(risk_segment):
    """Return a display color for each risk category."""

    colors = {

        "Low Risk": "#16A34A",

        "Medium Risk": "#CA8A04",

        "High Risk": "#EA580C",

        "Very High Risk": "#DC2626"
    }

    return colors.get(
        risk_segment,
        "#64748B"
    )