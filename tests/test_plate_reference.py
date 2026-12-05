"""Qualify source-trained plate references using synthetic typed inputs only."""

import unittest
from unittest import mock

import numpy as np
import polars as pl
import test_mean_response_training as training_fixtures

from graphperturb.data_loaders.drug_response import mean_response_population_weights
from graphperturb.workflows import plate_evaluation as evaluation


def append_target_queries(inputs):
    """Append held queries on another plate without adding any fitting responses.

    Args:
        inputs (MeanResponseFitInputs): Unequal-well, single-source synthetic task.

    Returns:
        tuple: Typed two-plate inputs and the source indices duplicated as target queries.
    """
    rows = inputs.data.rows
    query = np.flatnonzero(rows["split"].to_numpy() != "fitting")
    target = rows[query.tolist()].with_columns(
        pl.lit("target_plate").alias("plate"),
        pl.lit("outer").alias("split"),
        pl.concat_str(pl.col("sample"), pl.lit("-target")).alias("sample"),
    )
    values = np.concatenate([inputs.data.target_change, inputs.data.target_change[query] + 1e7])
    combined = pl.concat([rows, target])
    result = training_fixtures._replace_data(
        inputs,
        rows=combined,
        target_change=values,
        fitting_weights=mean_response_population_weights(
            combined, combined["split"].to_numpy() == "fitting"
        ),
    )
    return result, query


class SourcePlateReferenceTests(unittest.TestCase):
    """Check original weighting, source eligibility and frozen cross-plate predictions."""

    def setUp(self):
        """Create only the existing generated count/graph fixture, without fitting.

        Returns:
            None: Register the disposable fixture cleanup.
        """
        self.fixture = training_fixtures.MeanResponseTrainingTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def inputs(self, task):
        """Reuse the independently hand-calculated unequal-reference fixture.

        Args:
            task (str): Unseen-compound or held-origin task.

        Returns:
            MeanResponseFitInputs: Single-source typed synthetic inputs.
        """
        return self.fixture._unequal_reference_inputs(task)

    def test_exact_source_domain_parity_for_both_tasks(self):
        """Every source prediction exactly equals the unchanged public helper.

        Returns:
            None: Compare every reference and retain original inputs unchanged.
        """
        for task in ("unseen_compound", "unseen_line"):
            with self.subTest(task=task):
                inputs = self.inputs(task)
                rows = inputs.data.rows.clone()
                expected = evaluation.simple_mean_response_predictions(inputs)
                actual = evaluation.branch_reference_predictions(inputs, "p1")
                self.assertEqual(set(expected), set(actual))
                for method in expected:
                    np.testing.assert_array_equal(actual[method], expected[method])
                self.assertTrue(rows.equals(inputs.data.rows))

    def test_transfer_applies_identical_source_reference_on_both_query_plates(self):
        """Target predictions equal paired source predictions, despite extreme target responses.

        Returns:
            None: Check both tasks and preserve physical plate identities for scoring.
        """
        for task in ("unseen_compound", "unseen_line"):
            with self.subTest(task=task):
                source = self.inputs(task)
                inputs, query = append_target_queries(source)
                rows = inputs.data.rows.clone()
                expected = evaluation.simple_mean_response_predictions(source)
                with self.assertRaisesRegex(ValueError, "coverage"):
                    evaluation.simple_mean_response_predictions(inputs)
                actual = evaluation.branch_reference_predictions(inputs, "p1")
                count = source.data.rows.height
                for method in expected:
                    np.testing.assert_array_equal(actual[method][:count], expected[method])
                    np.testing.assert_array_equal(actual[method][count:], expected[method][query])
                self.assertTrue(rows.equals(inputs.data.rows))
                self.assertEqual(set(inputs.data.rows["plate"]), {"p1", "target_plate"})

    def test_condition_then_line_weighting_and_held_origin_known_drug(self):
        """Unequal wells/conditions yield shared56.5, drugA53 and drugB20 on held origins.

        Returns:
            None: Reject implicit pooled-well, pooled-condition or query-line weighting.
        """
        inputs, _ = append_target_queries(self.inputs("unseen_line"))
        actual = evaluation.branch_reference_predictions(inputs, "p1")
        fitting_lines = set(inputs.data.rows.filter(pl.col("split") == "fitting")["cell_line"])
        held = inputs.data.rows.filter(~pl.col("cell_line").is_in(fitting_lines))
        self.assertGreater(held.height, 0)
        np.testing.assert_array_equal(
            actual["shared_shift"], np.tile([56.5, 113], (inputs.data.rows.height, 1))
        )
        for index, row in enumerate(inputs.data.rows.iter_rows(named=True)):
            expected = [53, 106] if row["drug"] == "A" else [20, 40]
            np.testing.assert_array_equal(actual["known_drug"][index], expected)
        compound, _ = append_target_queries(self.inputs("unseen_compound"))
        actual = evaluation.branch_reference_predictions(compound, "p1")
        self.assertNotIn("known_drug", actual)
        for index, row in enumerate(compound.data.rows.iter_rows(named=True)):
            value = {"L1": 13, "L2": 100}.get(row["cell_line"], 10000)
            expected = [value, 2 * value]
            np.testing.assert_array_equal(actual["shared_shift"][index], expected)

    def test_validation_and_outer_responses_never_change_references(self):
        """Changing every nonfitting response cannot alter any predicted reference.

        Returns:
            None: Check both tasks with independent target and validation perturbations.
        """
        for task in ("unseen_compound", "unseen_line"):
            with self.subTest(task=task):
                inputs, _ = append_target_queries(self.inputs(task))
                expected = evaluation.branch_reference_predictions(inputs, "p1")
                values = inputs.data.target_change.copy()
                selected = inputs.data.rows["split"].to_numpy() != "fitting"
                values[selected] = -values[selected] * 9.0 - 3e8
                changed = training_fixtures._replace_data(inputs, target_change=values)
                actual = evaluation.branch_reference_predictions(changed, "p1")
                for method in expected:
                    np.testing.assert_array_equal(actual[method], expected[method])

    def test_missing_source_drug_or_line_coverage_is_not_imputed(self):
        """Available held drug/line outcomes never fill missing source-fitting support.

        Returns:
            None: Require explicit failures for both task-specific coverage rules.
        """
        inputs, _ = append_target_queries(self.inputs("unseen_line"))
        keep = ~(
            (inputs.data.rows["split"] == "fitting") & (inputs.data.rows["drug"] == "B")
        ).to_numpy()
        rows = inputs.data.rows.filter(pl.Series(keep))
        changed = training_fixtures._replace_data(
            inputs,
            rows=rows,
            target_change=inputs.data.target_change[keep],
            fitting_weights=mean_response_population_weights(
                rows, rows["split"].to_numpy() == "fitting"
            ),
        )
        with self.assertRaisesRegex(ValueError, "coverage"):
            evaluation.branch_reference_predictions(changed, "p1")
        inputs, _ = append_target_queries(self.inputs("unseen_compound"))
        changed = training_fixtures._replace_data(
            inputs,
            rows=inputs.data.rows.with_columns(
                pl.when(pl.col("plate") == "target_plate")
                .then(pl.lit("source_uncovered_line"))
                .otherwise(pl.col("cell_line"))
                .alias("cell_line")
            ),
        )
        with self.assertRaisesRegex(ValueError, "coverage"):
            evaluation.branch_reference_predictions(changed, "p1")

    def test_absent_source_and_cross_plate_development_fail_before_reference_use(self):
        """No silent filtering of fitting/selection contamination or absent source rows.

        Returns:
            None: Require the declared source to supply all fitting and validation rows.
        """
        inputs, _ = append_target_queries(self.inputs("unseen_line"))
        with self.assertRaisesRegex(ValueError, "declared source plate"):
            evaluation.branch_reference_predictions(inputs, "absent_plate")
        for split in ("fitting", "validation"):
            with self.subTest(split=split):
                changed = training_fixtures._replace_data(
                    inputs,
                    rows=inputs.data.rows.with_columns(
                        pl.when(pl.col("split") == split)
                        .then(pl.lit("target_plate"))
                        .otherwise(pl.col("plate"))
                        .alias("plate")
                    ),
                )
                with mock.patch.object(evaluation, "simple_mean_response_predictions") as helper:
                    with self.assertRaisesRegex(ValueError, "source plate"):
                        evaluation.branch_reference_predictions(changed, "p1")
                    helper.assert_not_called()

    def test_control_design_delegates_original_inputs_unchanged(self):
        """None source leaves ordinary same-plate control reference behavior untouched.

        Returns:
            None: Verify exact delegation and real supported-fixture parity.
        """
        inputs = self.inputs("unseen_line")
        sentinel = {"no_change": np.ones((1, 1))}
        with mock.patch.object(
            evaluation, "simple_mean_response_predictions", return_value=sentinel
        ) as helper:
            self.assertIs(evaluation.branch_reference_predictions(inputs, None), sentinel)
            helper.assert_called_once_with(inputs)
        expected = evaluation.simple_mean_response_predictions(inputs)
        actual = evaluation.branch_reference_predictions(inputs, None)
        for method in expected:
            np.testing.assert_array_equal(actual[method], expected[method])


if __name__ == "__main__":
    unittest.main()
