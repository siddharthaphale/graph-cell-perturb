"""Qualify mean-change error, directional agreement, retrieval, and paired reporting."""

import itertools
import math
import unittest

import numpy as np
import polars as pl
from pydantic import ValidationError

from graphperturb.data_loaders.wells import WELL_COLUMNS, build_well_mean_frame
from graphperturb.metrics.drug_response import (
    MeanResponseShuffleSettings,
    aggregate_equal_line_scores,
    build_prediction_shuffle_mappings,
    compare_mean_response_scores,
    score_mean_change_predictions,
    score_prediction_shuffles,
)

GENES = ["g0", "g1", "g2"]
OBSERVED = np.asarray([[33.0, 10.0, -10.0], [30.0, 13.0, -10.0], [30.0, 10.0, -7.0]])


def identity(drug: str, well: str, line: str = "a", plate: str = "p", split: str = "test") -> dict:
    """Construct one population identity with a shared physical sample encoded separately.

    Args:
        drug (str): Compound identity.
        well (str): Physical sample identity.
        line (str): Cell-line identity.
        plate (str): Plate identity.
        split (str): Scored partition.

    Returns:
        dict: Ordered metadata compatible with the existing well-profile schema.
    """
    return {
        "well_id": f"{well}|{line}",
        "cell_line": line,
        "lineage": "x" if line != "c" else "y",
        "split": split,
        "plate": plate,
        "drug": drug,
        "dose_um": 5.0,
        "exposure_hours": 24.0,
    }


def frames(
    values: np.ndarray, predictions: dict[str, np.ndarray], identities: list[dict] | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Attach explicit well identities to synthetic mean-change arrays.

    Args:
        values (np.ndarray): Observed mean changes.
        predictions (dict[str, np.ndarray]): Matching changes indexed by method.
        identities (list[dict] | None): Explicit populations, or one well for each drug.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame]: Predicted and observed profiles.
    """
    if identities is None:
        identities = [identity(f"d{i}", f"w{i}") for i in range(len(values))]
    observed = build_well_mean_frame(identities, values, GENES)
    predicted = pl.concat(
        [
            build_well_mean_frame([{**row, "method": method} for row in identities], value, GENES)
            for method, value in predictions.items()
        ]
    )
    return predicted, observed


def metadata(observed: pl.DataFrame) -> pl.DataFrame:
    """Keep physical samples and related origins outside the gene-profile schema.

    Args:
        observed (pl.DataFrame): Synthetic observed profiles.

    Returns:
        pl.DataFrame: Separate population reporting metadata.
    """
    return observed.select(
        "well_id",
        pl.col("well_id").str.split("|").list.first().alias("sample"),
        pl.col("cell_line").alias("related_group"),
    )


class TestMeanResponseEvaluation(unittest.TestCase):
    """Check the declared scientific definitions with independent numerical expectations."""

    def test_exact_no_change_shared_and_shuffled_fixtures(self):
        """Separate small errors and high correlations from compound discrimination.

        Returns:
            None: Assert analytic metrics, tie ranks, and undefined-score support.
        """
        predicted, observed = frames(
            OBSERVED,
            {
                "exact": OBSERVED,
                "no_change": np.zeros_like(OBSERVED),
                "shared": np.tile([31.0, 11.0, -9.0], (3, 1)),
                "shuffled": np.roll(OBSERVED, -1, axis=0),
            },
        )
        result = score_mean_change_predictions(predicted, observed)
        overall = {row["method"]: row for row in result["overall"].iter_rows(named=True)}
        for metric in ("pearson", "mrr"):
            self.assertAlmostEqual(overall["exact"][metric], 1)
        self.assertEqual(overall["exact"]["rmse"], 0)
        self.assertIsNone(overall["no_change"]["pearson"])
        self.assertEqual(overall["no_change"]["pearson_defined"], 0)
        self.assertEqual(overall["no_change"]["pearson_defined_lines"], 0)
        self.assertAlmostEqual(overall["no_change"]["mrr"], 11 / 18)
        self.assertAlmostEqual(overall["shared"]["rmse"], math.sqrt(2))
        self.assertAlmostEqual(overall["shared"]["pearson"], 0.9981222688478266)
        self.assertAlmostEqual(overall["shared"]["mrr"], 0.5)
        self.assertAlmostEqual(overall["shuffled"]["rmse"], math.sqrt(6))
        self.assertAlmostEqual(overall["shuffled"]["pearson"], 0.9943721839269223)
        self.assertAlmostEqual(overall["shuffled"]["mrr"], 0.4)
        self.assertEqual(result["candidate_groups"]["candidate_count"].to_list(), [3])

    def test_retrieval_averages_repeats_but_rmse_scores_each_well(self):
        """An exact population prediction can retrieve another compound's repeat mean.

        Returns:
            None: Assert distinct within-condition and candidate averaging rules.
        """
        values = np.asarray([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        ids = [identity("a", "w0"), identity("a", "w1"), identity("b", "w2")]
        result = score_mean_change_predictions(*frames(values, {"exact": values}, ids))
        np.testing.assert_allclose(result["wells"]["rmse"], 0)
        np.testing.assert_allclose(result["wells"]["reciprocal_rank"], [1, 0.5, 1])
        self.assertAlmostEqual(result["overall"]["mrr"].item(), 0.875)
        self.assertEqual(result["overall"]["pearson_defined"].item(), 2)

    def test_equal_well_compound_line_hierarchy_ignores_lineage_sizes(self):
        """Unequal wells and lineage membership must not change the declared line weights.

        Returns:
            None: Compare with a hand-computed aggregate and per-line scores.
        """
        ids = [
            identity("x", "w0"),
            identity("x", "w1"),
            identity("y", "w2"),
            identity("x", "w3", "b"),
            identity("x", "w4", "c"),
        ]
        changes = np.asarray([0, 4, 6, 10, 16], dtype=float)
        values = np.tile([1.0, 2.0, 3.0], (5, 1))
        result = score_mean_change_predictions(
            *frames(values, {"model": values + changes[:, None]}, ids)
        )
        self.assertEqual(result["lines"]["rmse"].to_list(), [4.0, 10.0, 16.0])
        self.assertEqual(result["overall"]["rmse"].item(), 10)
        self.assertEqual(result["overall"]["populations"].item(), 5)

    def test_candidates_are_partition_and_plate_specific(self):
        """A singleton partition remains unassessable despite compounds elsewhere.

        Returns:
            None: Assert candidate counts and null retrieval support.
        """
        ids = [
            identity("a", "w0"),
            identity("b", "w1"),
            identity("c", "w2", split="validation"),
            identity("d", "w3", plate="q"),
        ]
        values = np.asarray([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [9.0, 1.0, 4.0], [8.0, 3.0, 5.0]])
        result = score_mean_change_predictions(*frames(values, {"exact": values}, ids))
        self.assertEqual(result["wells"]["candidate_count"].to_list(), [2, 2, 1, 1])
        self.assertEqual(result["wells"]["reciprocal_rank"].to_list(), [1.0, 1.0, None, None])
        validation = result["overall"].filter(pl.col("split") == "validation")
        self.assertIsNone(validation["mrr"].item())
        self.assertEqual(validation["ranked_populations"].item(), 0)

    def test_wells_across_plates_keep_equal_weights(self):
        """An extra repeat well contributes its well weight without a separate plate average.

        Returns:
            None: Distinguish equal-well aggregation from equal-plate aggregation.
        """
        ids = [
            identity("x", "w0"),
            identity("x", "w1"),
            identity("x", "w2", plate="q"),
            identity("y", "w3"),
        ]
        observed = np.tile([1.0, 2.0, 3.0], (4, 1))
        predictions = observed + np.asarray([0.0, 4.0, 8.0, 10.0])[:, None]
        result = score_mean_change_predictions(*frames(observed, {"model": predictions}, ids))
        self.assertEqual(result["overall"]["rmse"].item(), 7)

    def test_axes_and_complete_predictions_are_validated(self):
        """Reject partial or inconsistent model axes rather than silently changing support.

        Returns:
            None: Check finite values, metadata, gene order, duplicates, and coverage.
        """
        predicted, observed = frames(OBSERVED, {"exact": OBSERVED})
        cases = [
            (predicted.head(2), observed),
            (pl.concat([predicted, predicted.head(1)]), observed),
            (predicted.with_columns(pl.lit("different").alias("plate")), observed),
            (predicted.select(*WELL_COLUMNS, "method", "g1", "g0", "g2"), observed),
            (predicted.with_columns(pl.lit(float("nan")).alias("g0")), observed),
            (predicted, observed.select("drug", *[c for c in observed.columns if c != "drug"])),
            (predicted, observed.with_columns(pl.lit(None).alias("plate"))),
        ]
        for p, o in cases:
            with self.subTest(columns=p.columns), self.assertRaises((ValueError, ValidationError)):
                score_mean_change_predictions(p, o)
        original = score_mean_change_predictions(predicted, observed)
        reordered = score_mean_change_predictions(predicted.reverse(), observed.reverse())
        for name in original:
            self.assertTrue(original[name].equals(reordered[name]), name)

    def test_identical_control_addition_preserves_rmse(self):
        """A common control reference leaves the numerical prediction error unchanged.

        Returns:
            None: Check mean-change and reconstructed-treated RMSE equivalence.
        """
        prediction = np.roll(OBSERVED, 1, axis=0)
        controls = np.asarray([[100.0, 200.0, 300.0], [20.0, 40.0, 50.0], [10.0, 90.0, 30.0]])
        changes = score_mean_change_predictions(*frames(OBSERVED, {"model": prediction}))
        treated = score_mean_change_predictions(
            *frames(OBSERVED + controls, {"model": prediction + controls})
        )
        np.testing.assert_array_equal(changes["wells"]["rmse"], treated["wells"]["rmse"])

    def test_paired_reporting_uses_common_defined_rows_and_physical_metadata(self):
        """Null Pearson rows are paired before averaging and shared wells remain visible.

        Returns:
            None: Verify positive improvement conventions, group values, and sample counts.
        """
        ids = [identity("a", "shared", "a"), identity("a", "shared", "b")]
        observed = np.asarray([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
        reference = np.asarray([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]])
        predicted, target = frames(observed, {"exact": observed, "reference": reference}, ids)
        scores = score_mean_change_predictions(predicted, target)["wells"]
        contrasts = pl.DataFrame(
            {"contrast": ["gain"], "reference_method": ["reference"], "model_method": ["exact"]}
        )
        result = compare_mean_response_scores(scores, contrasts, metadata(target))
        pearson = result["overall"].filter(pl.col("metric") == "pearson")
        self.assertAlmostEqual(pearson["improvement"].item(), 2)
        self.assertEqual(pearson["paired_defined"].item(), 1)
        self.assertEqual(result["wells"]["sample"].n_unique(), 1)
        self.assertEqual(result["wells"]["well_id"].n_unique(), 2)
        self.assertEqual(
            set(result["groups"]["group_type"]), {"cell_line", "related_group", "drug"}
        )
        rmse = result["overall"].filter(pl.col("metric") == "rmse")["improvement"].item()
        expected = (
            aggregate_equal_line_scores(scores)["overall"]
            .filter(pl.col("method") == "reference")["rmse"]
            .item()
        )
        self.assertAlmostEqual(rmse, expected)
        with self.assertRaises(ValueError):
            compare_mean_response_scores(scores, contrasts, metadata(target).head(1))


class TestMeanResponseShuffles(unittest.TestCase):
    """Check frozen label permutations independently of model fitting."""

    def test_strict_settings_and_synchronized_reproducible_mappings(self):
        """Matched physical panels share permutations, including occasional fixed points.

        Returns:
            None: Assert strict settings, block mapping, and row-order invariance.
        """
        for value in (True, 2.5, "3", 0):
            with self.assertRaises(ValidationError):
                MeanResponseShuffleSettings(permutations=value, seed=42)
        ids = [identity(f"d{i}", f"w{i}", line) for line in ("a", "b") for i in range(3)]
        ids.append(identity("d0", "repeat", "a"))
        identities = pl.DataFrame(ids).with_columns(pl.lit("unseen_line").alias("task"))
        settings = MeanResponseShuffleSettings(permutations=1000, seed=20261129)
        mappings = build_prediction_shuffle_mappings(identities, settings)
        reversed_mappings = build_prediction_shuffle_mappings(identities.reverse(), settings)
        self.assertTrue(mappings.equals(reversed_mappings))
        a = mappings.filter(pl.col("cell_line") == "a").drop("cell_line")
        b = mappings.filter(pl.col("cell_line") == "b").drop("cell_line")
        self.assertTrue(a.equals(b))
        self.assertEqual(len(a), 3000)
        self.assertTrue((a["recipient_drug"] == a["donor_drug"]).any())

    def test_cached_shuffles_match_direct_scoring_for_every_permutation(self):
        """Cached scoring reproduces direct shuffled predictions for all three-drug mappings.

        Returns:
            None: Compare each metric, undefined count, and average against explicit scoring.
        """
        ids = [identity(f"d{i}", f"w{i}") for i in range(3)] + [identity("d0", "repeat")]
        values = np.concatenate([OBSERVED, OBSERVED[:1] + [1, 0, 0]])
        exact_conditions = np.concatenate([OBSERVED, OBSERVED[:1]])
        shared = np.tile([31.0, 11.0, -9.0], (4, 1))
        predicted, observed = frames(
            values,
            {"exact": exact_conditions, "shared": shared, "zero": np.zeros_like(values)},
            ids,
        )
        rows = []
        for permutation, order in enumerate(itertools.permutations(range(3))):
            rows.extend(
                {
                    "task": "unseen_compound",
                    "permutation": permutation,
                    "split": "test",
                    "cell_line": "a",
                    "plate": "p",
                    "recipient_drug": f"d{i}",
                    "donor_drug": f"d{donor}",
                    "candidate_count": 3,
                }
                for i, donor in enumerate(order)
            )
        mappings = pl.DataFrame(rows)
        actual = score_prediction_shuffles(predicted, observed, mappings)
        for permutation, order in enumerate(itertools.permutations(range(3))):
            direct = np.asarray([OBSERVED[order[i]] for i in (0, 1, 2, 0)])
            direct_scores = score_mean_change_predictions(
                *frames(
                    values, {"exact": direct, "shared": shared, "zero": np.zeros_like(values)}, ids
                )
            )["overall"]
            saved = (
                actual["permutations"].filter(pl.col("permutation") == permutation).sort("method")
            )
            np.testing.assert_allclose(
                saved.select("rmse", "pearson", "mrr").to_numpy(),
                direct_scores.select("rmse", "pearson", "mrr").to_numpy(),
                equal_nan=True,
            )
            np.testing.assert_array_equal(
                saved["pearson_defined"], direct_scores["pearson_defined"]
            )
        reordered = score_prediction_shuffles(
            predicted.reverse(), observed.reverse(), mappings.reverse()
        )
        for name in actual:
            self.assertTrue(actual[name].equals(reordered[name]))

    def test_invalid_permutations_and_heterogeneous_repeat_predictions_fail(self):
        """Reject changed axes and invented averaging of heterogeneous repeated predictions.

        Returns:
            None: Assert invalid frozen maps and repeat blocks cannot be scored.
        """
        ids = [identity(f"d{i}", f"w{i}") for i in range(3)] + [identity("d0", "repeat")]
        values = np.concatenate([OBSERVED, OBSERVED[:1]])
        predicted, observed = frames(values, {"model": values}, ids)
        identities = observed.select(WELL_COLUMNS).with_columns(pl.lit("task").alias("task"))
        mappings = build_prediction_shuffle_mappings(
            identities, MeanResponseShuffleSettings(permutations=2, seed=42)
        )
        for bad in (
            mappings.head(len(mappings) - 1),
            mappings.with_columns(pl.lit("d0").alias("donor_drug")),
            mappings.with_columns(pl.lit("other").alias("plate")),
        ):
            with self.assertRaises(ValueError):
                score_prediction_shuffles(predicted, observed, bad)
        changed = predicted.with_columns(
            pl.when(pl.col("well_id") == "repeat|a")
            .then(pl.col("g0") + 1)
            .otherwise(pl.col("g0"))
            .alias("g0")
        )
        with self.assertRaisesRegex(ValueError, "Repeated predictions"):
            score_prediction_shuffles(changed, observed, mappings)

    def test_singleton_shuffle_groups_are_explicitly_unassessable(self):
        """Exclude singleton groups from both original and shuffled comparisons.

        Returns:
            None: Assert common support and null summaries when no groups are assessable.
        """
        ids = [identity("d0", "w0"), identity("d1", "w1"), identity("d2", "w2", plate="q")]
        predicted, observed = frames(OBSERVED, {"exact": OBSERVED}, ids)
        identities = observed.select(WELL_COLUMNS).with_columns(pl.lit("task").alias("task"))
        settings = MeanResponseShuffleSettings(permutations=4, seed=42)
        mappings = build_prediction_shuffle_mappings(identities, settings)
        result = score_prediction_shuffles(predicted, observed, mappings)
        self.assertEqual(result["original"]["populations"].item(), 2)
        self.assertEqual(result["overall"]["rmse_defined_min"].item(), 2)
        self.assertEqual(result["overall"]["populations"].item(), 3)
        singleton_observed = observed.tail(1)
        singleton_predicted = predicted.tail(1)
        empty_mappings = build_prediction_shuffle_mappings(identities.tail(1), settings)
        empty = score_prediction_shuffles(singleton_predicted, singleton_observed, empty_mappings)
        self.assertTrue(empty["permutations"].is_empty())
        self.assertFalse(empty["overall"]["assessable"].item())
        self.assertIsNone(empty["overall"]["rmse"].item())
        self.assertEqual(empty["overall"]["permutations"].item(), 0)

    def test_desynchronized_physical_panel_mappings_fail(self):
        """Reject independently altered line mappings for a shared physical-well panel.

        Returns:
            None: Assert mappings preserve the prespecified shared-panel dependence.
        """
        ids = [identity(f"d{i}", f"w{i}", line) for line in ("a", "b") for i in range(3)]
        values = np.concatenate([OBSERVED, OBSERVED])
        predicted, observed = frames(values, {"model": values}, ids)
        identities = observed.select(WELL_COLUMNS).with_columns(pl.lit("task").alias("task"))
        mappings = build_prediction_shuffle_mappings(
            identities, MeanResponseShuffleSettings(permutations=2, seed=42)
        )
        mappings = mappings.with_columns(
            pl.when(pl.col("cell_line") == "b")
            .then(pl.col("donor_drug").replace({"d0": "d1", "d1": "d2", "d2": "d0"}))
            .otherwise(pl.col("donor_drug"))
            .alias("donor_drug")
        )
        with self.assertRaisesRegex(ValueError, "synchronized permutations"):
            score_prediction_shuffles(predicted, observed, mappings)


if __name__ == "__main__":
    unittest.main()
