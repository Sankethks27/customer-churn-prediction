"""
Reusable hyperparameter optimization utilities.

Customer Churn Prediction Project.

This module defines model-specific hyperparameter
search spaces and reusable search configurations.
"""

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    ParameterGrid
)

RANDOM_STATE = 42


def get_parameter_spaces():
    """
    Return hyperparameter search spaces for all
    supported classification algorithms.
    """

    return {

        "Logistic Regression": {
            "classifier__C": [
                0.001, 0.01, 0.1, 1, 10, 100
            ],
            "classifier__class_weight": [
                None, "balanced"
            ]
        },

        "Decision Tree": {
            "classifier__max_depth": [
                3, 5, 7, 10, None
            ],
            "classifier__min_samples_split": [
                5, 10, 20
            ],
            "classifier__min_samples_leaf": [
                2, 5, 10
            ],
            "classifier__criterion": [
                "gini", "entropy"
            ]
        },

        "Random Forest": {
            "classifier__n_estimators": [
                100, 200, 300
            ],
            "classifier__max_depth": [
                5, 10, 15, None
            ],
            "classifier__min_samples_split": [
                2, 5, 10
            ],
            "classifier__min_samples_leaf": [
                1, 2, 5
            ],
            "classifier__max_features": [
                "sqrt", "log2", 0.5
            ]
        },

        "Balanced Random Forest": {
            "classifier__n_estimators": [
                100, 200, 300
            ],
            "classifier__max_depth": [
                5, 10, 15, None
            ],
            "classifier__min_samples_split": [
                2, 5, 10
            ],
            "classifier__min_samples_leaf": [
                1, 2, 5
            ],
            "classifier__max_features": [
                "sqrt", "log2", 0.5
            ]
        },

        "K-Nearest Neighbors": {
            "classifier__n_neighbors": [
                5, 7, 11, 15, 21, 31
            ],
            "classifier__weights": [
                "uniform", "distance"
            ],
            "classifier__p": [1, 2]
        },

        "Support Vector Machine": {
            "estimator__classifier__C": [
                0.1, 0.5, 1, 5, 10
            ],
            "estimator__classifier__gamma": [
                "scale", "auto", 0.01, 0.1
            ],
            "estimator__classifier__class_weight": [
                None, "balanced"
            ]
        },

        "Gradient Boosting": {
            "classifier__n_estimators": [
                50, 100, 150, 200
            ],
            "classifier__learning_rate": [
                0.01, 0.05, 0.1, 0.2
            ],
            "classifier__max_depth": [
                2, 3, 4, 5
            ],
            "classifier__min_samples_leaf": [
                1, 5, 10
            ],
            "classifier__subsample": [
                0.7, 0.9, 1.0
            ]
        },

        "AdaBoost": {
            "classifier__n_estimators": [
                50, 100, 150, 200
            ],
            "classifier__learning_rate": [
                0.01, 0.1, 0.5, 1.0
            ]
        },

        "Extra Trees": {
            "classifier__n_estimators": [
                100, 200, 300
            ],
            "classifier__max_depth": [
                5, 10, 15, None
            ],
            "classifier__min_samples_split": [
                2, 5, 10
            ],
            "classifier__min_samples_leaf": [
                1, 2, 5
            ],
            "classifier__max_features": [
                "sqrt", "log2", 0.5
            ]
        }
    }


def validate_search_space(estimator, parameter_space):
    """
    Validate that every search parameter exists
    in the supplied estimator.
    """

    available_parameters = estimator.get_params(
        deep=True
    )

    invalid_parameters = [
        parameter
        for parameter in parameter_space
        if parameter not in available_parameters
    ]

    if invalid_parameters:
        raise ValueError(
            f"Invalid parameters: {invalid_parameters}"
        )

    return True


def build_search(
    model_name,
    estimator,
    cv,
    scoring,
    n_iter=12,
    random_state=RANDOM_STATE
):
    """
    Create a model-specific hyperparameter search.
    """

    parameter_spaces = get_parameter_spaces()

    parameter_space = parameter_spaces[model_name]

    validate_search_space(
        estimator,
        parameter_space
    )

    common_settings = {
        "estimator": estimator,
        "scoring": scoring,
        "refit": "ROC_AUC",
        "cv": cv,
        "n_jobs": 1,
        "verbose": 1,
        "return_train_score": True,
        "error_score": "raise"
    }

    # Exhaustive search for Logistic Regression
    if model_name == "Logistic Regression":

        return GridSearchCV(
            param_grid=parameter_space,
            **common_settings
        )

    # Control computational cost for advanced models
    total_combinations = len(
        ParameterGrid(parameter_space)
    )

    return RandomizedSearchCV(
        param_distributions=parameter_space,
        n_iter=min(n_iter, total_combinations),
        random_state=random_state,
        **common_settings
    )