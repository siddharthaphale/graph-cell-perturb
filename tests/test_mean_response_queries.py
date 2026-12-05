"""Qualify new outer prediction while keeping saved fitting identities strict."""

import unittest

import numpy as np
import test_mean_response_training as training_fixture

from graphperturb.data_loaders.drug_response import PreparedMeanResponseData
from graphperturb.training import mean_response as fitting
from graphperturb.training.mean_response_workflow import predict_released_mean_response


class MeanResponseQueryTests(unittest.TestCase):
    """Check immutable development restoration and outcome-blind appended-row prediction."""

    def setUp(self):
        """Separate an independent fixture into sealed development and released copies.

        Returns:
            None: Store aligned inputs whose first rows are unchanged development data.
        """
        self.fixture = training_fixture.MeanResponseTrainingTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        original = self.fixture._inputs()
        data = original.data
        development = np.flatnonzero(data.rows["split"].to_numpy() != "outer")
        outer = np.flatnonzero(data.rows["split"].to_numpy() == "outer")
        ordered = np.concatenate([development, outer])
        self.inputs = []
        for indices, status in ((development, "sealed"), (ordered, "included")):
            values = {
                **data.model_dump(),
                "rows": data.rows[indices.tolist()],
                "outer_response_status": status,
            }
            for name in ("target_change", "treated_mean", "fitting_weights"):
                values[name] = getattr(data, name)[indices].copy()
            self.inputs.append(
                fitting.MeanResponseFitInputs.model_validate(
                    {
                        **original.model_dump(),
                        "data": PreparedMeanResponseData.model_validate(values),
                    }
                )
            )
        self.fitted, self.query = self.inputs
        self.indices = np.arange(len(development), len(ordered))

    def test_saved_ridge_and_neural_models_predict_released_rows_without_target_access(self):
        """Keep predictions fixed when only newly released outcomes change."""
        settings = training_fixture._fit_settings(steps=4)
        for method in ("ridge", "mlp"):
            output = self.fixture.root / method
            if method == "ridge":
                fitting.fit_mean_response_ridge(self.fitted, settings, output, annotations=True)
            else:
                fitting.fit_mean_response(self.fitted, "mlp", settings, output, device="cpu")
            prediction = predict_released_mean_response(
                output, self.fitted, self.query, self.indices, device="cpu"
            )
            values = self.query.data.model_dump()
            for name in ("target_change", "treated_mean"):
                values[name] = values[name].copy()
                values[name][self.indices] += 10
            changed = fitting.MeanResponseFitInputs.model_validate(
                {**self.query.model_dump(), "data": PreparedMeanResponseData.model_validate(values)}
            )
            repeated = predict_released_mean_response(
                output, self.fitted, changed, self.indices, device="cpu"
            )
            np.testing.assert_array_equal(prediction, repeated)
            self.assertEqual(prediction.shape, (len(self.indices), 2))
            if method == "ridge":
                with self.assertRaisesRegex(ValueError, "inputs differ"):
                    fitting.predict_mean_response_ridge(output, self.query, self.indices)
            else:
                with self.assertRaisesRegex(ValueError, "inputs or graph identity differ"):
                    fitting.restore_mean_response_model(output, self.query, device="cpu")

    def test_query_cannot_change_fitted_measurements_transforms_or_row_order(self):
        """Reject changes that could silently refit preprocessing or replace training data."""
        for field in ("target_change", "control_mean_center", "selection_scale"):
            values = self.query.data.model_dump()
            values[field] = values[field].copy() + 0.1
            if field == "target_change":
                values["treated_mean"] = values["treated_mean"].copy() + 0.1
            changed = fitting.MeanResponseFitInputs.model_validate(
                {**self.query.model_dump(), "data": PreparedMeanResponseData.model_validate(values)}
            )
            with self.assertRaisesRegex(ValueError, "Query changed"):
                fitting.validate_mean_response_query(self.fitted, changed)
        with self.assertRaisesRegex(ValueError, "newly appended outer"):
            predict_released_mean_response(
                self.fixture.root / "unused", self.fitted, self.query, np.array([0]), device="cpu"
            )


if __name__ == "__main__":
    unittest.main()
