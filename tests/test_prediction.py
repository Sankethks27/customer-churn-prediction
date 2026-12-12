"""
Automated deployment prediction tests.

Run from the project root using:

python -m unittest discover -s tests -v
"""

import unittest

import numpy as np
import pandas as pd

from app.prediction import (

    load_model,

    validate_input,

    predict_single,

    predict_batch
)

from app.utilities import (

    MODELS_DIR,

    load_metadata,

    get_risk_segment
)


class TestChurnPrediction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        """Load reusable testing resources."""

        cls.model = load_model()

        cls.metadata = load_metadata()

        cls.sample = pd.read_csv(

            MODELS_DIR / "batch_prediction_template.csv"
        )

    def test_model_loaded(self):

        self.assertTrue(

            hasattr(self.model, "predict_proba")
        )

    def test_valid_input(self):

        result = validate_input(self.sample)

        self.assertEqual(

            result.shape[1],

            len(self.metadata["feature_names"])
        )

    def test_single_prediction(self):

        result = predict_single(

            self.model,

            self.sample.iloc[0].to_dict()
        )

        self.assertGreaterEqual(

            result["Churn_Probability"],

            0
        )

        self.assertLessEqual(

            result["Churn_Probability"],

            1
        )

    def test_batch_prediction(self):

        batch = pd.concat(

            [self.sample] * 5,

            ignore_index=True
        )

        result = predict_batch(

            self.model,

            batch
        )

        self.assertEqual(len(result), 5)

    def test_threshold_consistency(self):

        result = predict_batch(

            self.model,

            self.sample
        )

        expected = (

            result["Churn_Probability"]

            >= self.metadata["classification_threshold"]

        ).astype(int)

        np.testing.assert_array_equal(

            result["Churn_Prediction"],

            expected
        )

    def test_missing_feature(self):

        invalid = self.sample.drop(

            columns=[self.sample.columns[0]]
        )

        with self.assertRaises(ValueError):

            validate_input(invalid)

    def test_negative_charge(self):

        invalid = self.sample.copy()

        invalid["MonthlyCharges"] = -10

        with self.assertRaises(ValueError):

            validate_input(invalid)

    def test_invalid_category(self):

        invalid = self.sample.copy()

        invalid["Contract"] = "Unknown"

        with self.assertRaises(ValueError):

            validate_input(invalid)

    def test_risk_boundaries(self):

        self.assertEqual(

            get_risk_segment(0.25),

            "Medium Risk"
        )

        self.assertEqual(

            get_risk_segment(0.50),

            "High Risk"
        )

        self.assertEqual(

            get_risk_segment(0.75),

            "Very High Risk"
        )


if __name__ == "__main__":

    unittest.main()