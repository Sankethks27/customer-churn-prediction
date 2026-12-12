"""
Reusable machine learning model training utilities.

Customer Churn Prediction Project.

This module defines advanced classification models
and reusable preprocessing pipelines for model
training, evaluation and hyperparameter tuning.
"""

from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

from src.feature_engineering import build_preprocessor


RANDOM_STATE = 42


def build_model_pipeline(classifier):
    """
    Combine feature engineering, preprocessing
    and a classification algorithm.
    """

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor()
        ),
        (
            "classifier",
            classifier
        )
    ])


def build_advanced_models(random_state=RANDOM_STATE):
    """
    Return a registry of advanced classification
    pipelines with initial model configurations.
    """

    classifiers = {

        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=random_state
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1
        ),

        "Balanced Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1
        ),

        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=11,
            weights="uniform",
            metric="minkowski",
            p=2,
            n_jobs=1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=random_state
        ),

        "AdaBoost": AdaBoostClassifier(
            n_estimators=100,
            learning_rate=0.5,
            random_state=random_state
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1
        )
    }

    # Build independent preprocessing pipelines
    models = {
        name: build_model_pipeline(classifier)
        for name, classifier in classifiers.items()
    }

    # Create a complete SVM pipeline
    svm_pipeline = build_model_pipeline(
        SVC(
            C=1.0,
            kernel="rbf",
            gamma="scale",
            random_state=random_state
        )
    )

    # Fit calibration using internal training folds
    calibration_cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=random_state
    )

    models["Support Vector Machine"] = (
        CalibratedClassifierCV(
            estimator=svm_pipeline,
            method="sigmoid",
            cv=calibration_cv,
            n_jobs=1
        )
    )

    return models