"""Qualify signed response ranks, saved permutations and sparse target distances."""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import ValidationError
from test_mean_response_evaluation import frames, identity

from graphperturb.metrics.drug_response import (
    MeanResponseShuffleSettings,
    build_prediction_shuffle_mappings,
)
from graphperturb.metrics.tahoe_response_diagnostics import (
    MeanResponseDiagnosticInputs,
    MeanResponseDiagnosticSettings,
    MeanResponseDiagnosticSource,
    aggregate_response_diagnostics,
    observed_across_plate_profiles,
    score_discrimination_shuffles,
    score_response_diagnostics,
    summarize_fresh_diagnostics,
    summarize_repeated_diagnostics,
    target_neighbour_distances,
)
from graphperturb.workflows.tahoe_response_diagnostics import (
    run_across_plate_discrimination,
    run_mean_response_diagnostics,
)


def settings() -> MeanResponseDiagnosticSettings:
    """Return independent small-fixture diagnostic controls.

    Returns:
        MeanResponseDiagnosticSettings: Explicit deterministic fixture settings.
    """
    return MeanResponseDiagnosticSettings(
        top_genes=2,
        confidence_level=0.95,
        expected_repetitions=2,
        bootstrap_draws=100,
        bootstrap_seed=91,
    )


class TestMeanResponseDiagnostics(unittest.TestCase):
    """Check useful scientific invariants independently of research artifacts."""

    def test_exact_signed_rank_and_ties(self):
        """Perfect predictions rank first; identical predictions average to chance.

        Returns:
            None: Assert normalized ranks and singleton missingness.
        """
        truth = np.asarray([[2.0, -2.0, 0.0], [-2.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
        predicted, observed = frames(truth, {"exact": truth, "shared": np.zeros_like(truth)})
        scores = score_response_diagnostics(predicted, observed, settings())
        self.assertEqual(
            scores.filter(pl.col("method") == "exact")["discrimination"].to_list(), [1.0, 1.0, 1.0]
        )
        # Two targets tie at distance four; the third is closer. Average rank is still chance.
        self.assertAlmostEqual(
            scores.filter(pl.col("method") == "shared")["discrimination"].mean(), 0.5
        )
        self.assertEqual(
            scores.filter(pl.col("method") == "exact")["response_overlap"].to_list(),
            [1.0, 1.0, 1.0],
        )
        singleton = score_response_diagnostics(
            predicted.filter(pl.col("drug") == "d0"),
            observed.filter(pl.col("drug") == "d0"),
            settings(),
        )
        self.assertEqual(singleton["discrimination"].null_count(), 2)

    def test_l1_rank_differs_from_l2_and_preserves_sign(self):
        """L1 uses the prescribed signed vector and differs from Euclidean rank.

        Returns:
            None: Assert a candidate fixture whose two distances order differently.
        """
        truth = np.asarray([[3.0, 0.0, 0.0], [2.0, 2.0, 0.0]])
        predicted, observed = frames(truth, {"zero": np.zeros_like(truth)})
        scores = score_response_diagnostics(predicted, observed, settings()).sort("drug")
        self.assertEqual(scores["discrimination"].to_list(), [1.0, 0.0])
        predicted, observed = frames(truth, {"negated": -truth})
        score = score_response_diagnostics(predicted, observed, settings())
        self.assertTrue((score["response_direction"] < 1).all())

    def test_frozen_all_permutations_have_chance_mean(self):
        """Every frozen permutation is reused and exhaustive uniform ranks average to chance.

        Returns:
            None: Assert specificity and reject malformed donor permutations.
        """
        truth = np.asarray([[2.0, -2.0, 0.0], [-2.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
        predicted, observed = frames(truth, {"exact": truth})
        rows = [
            {
                "task": "unseen_compound",
                "permutation": p,
                "split": "test",
                "cell_line": "a",
                "plate": "p",
                "recipient_drug": f"d{i}",
                "donor_drug": donor,
                "candidate_count": 3,
            }
            for p, donors in enumerate(itertools.permutations(["d0", "d1", "d2"]))
            for i, donor in enumerate(donors)
        ]
        mappings = pl.DataFrame(rows)
        scored = score_discrimination_shuffles(predicted, observed, mappings)
        self.assertAlmostEqual(scored["discrimination"].mean(), 0.5)
        self.assertAlmostEqual(scored["specificity"].mean(), 0.5)
        with self.assertRaises(ValueError):
            score_discrimination_shuffles(
                predicted, observed, mappings.with_columns(pl.lit("d0").alias("donor_drug"))
            )

    def test_equal_line_hierarchy_does_not_weight_populous_line(self):
        """Duplicated wells and extra compounds do not change the line-level estimand.

        Returns:
            None: Assert equal-line rather than pooled-population averaging.
        """
        truth = np.asarray([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])
        identities = [
            identity("d0", "w0"),
            identity("d0", "w1"),
            identity("d1", "w2"),
            identity("d0", "w3", line="b"),
        ]
        predicted, observed = frames(truth, {"zero": np.zeros_like(truth)}, identities)
        scores = score_response_diagnostics(predicted, observed, settings())
        self.assertAlmostEqual(
            aggregate_response_diagnostics(scores, ["method", "split"])["overall"]["rmse"][0], 2.0
        )

    def test_sparse_distance_missing_disconnected_and_shared_targets(self):
        """A multi-source graph search preserves disconnected and unannotated compounds.

        Returns:
            None: Assert independent hand-computed shortest-path distances.
        """
        drugs = ["train", "near", "far", "isolated", "missing", "shared"]
        targets = np.zeros((6, 5), dtype=np.int64)
        for row, node in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 0)):
            targets[row, node] = 1
        scores = target_neighbour_distances(
            list("abcde"),
            np.array([[0, 1, 2], [1, 2, 3]]),
            drugs,
            targets,
            ["train"],
            drugs[1:],
            pl.DataFrame({"drug": drugs, "targets": ["a", "b", "c", "e", "", "a"]}),
        )
        result = {row["drug"]: row for row in scores.to_dicts()}
        self.assertEqual(result["far"]["nearest_training_target_distance"], 2)
        self.assertEqual(result["shared"]["nearest_training_target_distance"], 0)
        self.assertEqual(result["isolated"]["status"], "disconnected")
        self.assertEqual(result["missing"]["status"], "missing_annotation")
        self.assertIsNone(result["isolated"]["nearest_training_target_distance"])

    def test_strict_settings_and_gene_count(self):
        """Strict controls reject bool counts and an unavailable top-gene panel.

        Returns:
            None: Assert explicit invalid-settings failures.
        """
        with self.assertRaises(ValidationError):
            MeanResponseDiagnosticSettings(**{**settings().model_dump(), "top_genes": True})
        predicted, observed = frames(np.ones((2, 3)), {"zero": np.zeros((2, 3))})
        with self.assertRaises(ValueError):
            score_response_diagnostics(
                predicted, observed, settings().model_copy(update={"top_genes": 4})
            )

    def test_fresh_parent_weights_and_fixed_factors(self):
        """Parent weighting averages scores across seeds and orientations without ensembling.

        Returns:
            None: Assert hand-calculated equal-parent estimates and missing-factor rejection.
        """
        rows = []
        for method, seeds in (("graph/correct", [1, 2]), ("ridge/annotations", [1])):
            for orientation in (0, 1):
                for seed in seeds:
                    for parent, line, value in (
                        ("p0", "a", 0.0),
                        ("p1", "a", 2.0),
                        ("p1", "b", 4.0),
                    ):
                        score = value + seed - 1 if method == "graph/correct" else 4.0
                        rows.append(
                            {
                                "well_id": f"{parent}|{line}",
                                "task": "unseen_compound",
                                "method": method,
                                "orientation": orientation,
                                "seed_index": seed,
                                "chemical_parent_id": parent,
                                "cell_line": line,
                                "drug": parent,
                                "dose_um": 5.0,
                                "exposure_hours": 24.0,
                                "rmse": score,
                                "mse": score**2,
                                "pearson_delta": 0.0,
                                "discrimination": 0.5,
                                "response_overlap": 0.5,
                                "response_direction": 0.5,
                                "response_spearman": 0.0,
                                "ranking_eligible": True,
                            }
                        )
        frame = pl.DataFrame(rows)
        result, _ = summarize_fresh_diagnostics(frame, settings())
        task = result["unseen_compound"]
        self.assertAlmostEqual(task["absolute"]["graph/correct"]["rmse"]["mean"], 2.0)
        self.assertAlmostEqual(
            task["paired"]["graph/correct_vs_ridge/annotations"]["rmse"]["mean"], 2.0
        )
        with self.assertRaises(ValueError):
            summarize_fresh_diagnostics(frame.filter(pl.col("orientation") == 0), settings())
        missing_parent = frame.filter(
            ~(
                (pl.col("method") == "graph/correct")
                & (pl.col("chemical_parent_id") == "p0")
                & (pl.col("orientation") == 0)
                & (pl.col("seed_index") == 1)
            )
        )
        with self.assertRaises(ValueError):
            summarize_fresh_diagnostics(missing_parent, settings())
        partial_null = frame.with_columns(
            pl.when(
                (pl.col("method") == "graph/correct")
                & (pl.col("chemical_parent_id") == "p1")
                & (pl.col("cell_line") == "a")
                & (pl.col("orientation") == 0)
                & (pl.col("seed_index") == 1)
            )
            .then(None)
            .otherwise(pl.col("pearson_delta"))
            .alias("pearson_delta")
        )
        nullable_result, _ = summarize_fresh_diagnostics(partial_null, settings())
        self.assertIsNone(
            nullable_result["unseen_compound"]["absolute"]["graph/correct"]["pearson_delta"]["mean"]
        )
        restricted = frame.with_columns(
            (pl.col("cell_line") == "a").alias("ranking_eligible"),
            pl.when(pl.col("cell_line") == "a")
            .then(pl.col("discrimination"))
            .otherwise(None)
            .alias("discrimination"),
        )
        restricted_result, _ = summarize_fresh_diagnostics(restricted, settings())
        self.assertAlmostEqual(
            restricted_result["unseen_compound"]["absolute"]["graph/correct"]["discrimination"][
                "mean"
            ],
            0.5,
        )

    def test_saved_workflow_retains_sources_and_paired_repetitions(self):
        """A small saved workflow writes paired summaries and refuses to replace outputs.

        Returns:
            None: Assert source checksums and conditional complete-partition effects.
        """
        truth = np.asarray([[2.0, -2.0, 0.0], [-2.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
        predicted, observed = frames(truth, {"graph": truth, "ridge": truth + 1.0})
        mappings = build_prediction_shuffle_mappings(
            observed.select(observed.columns[:8]).with_columns(
                pl.lit("unseen_compound").alias("task")
            ),
            MeanResponseShuffleSettings(permutations=6, seed=91),
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            predicted.write_parquet(root / "predictions.parquet")
            observed.write_parquet(root / "observed.parquet")
            mappings.write_parquet(root / "shuffles.parquet")
            sources = [
                MeanResponseDiagnosticSource(
                    name=f"r{i}",
                    cohort="repeated",
                    task="unseen_compound",
                    predictions=root / "predictions.parquet",
                    observed=root / "observed.parquet",
                    shuffle_mappings=root / "shuffles.parquet",
                    metadata=None,
                    repetition=f"r{i}",
                    orientation=None,
                    seed_index=None,
                    method=None,
                    eligible_ranking_lines=None,
                )
                for i in range(2)
            ]
            inputs = MeanResponseDiagnosticInputs(sources=sources, target_distances=[])
            result = run_mean_response_diagnostics(inputs, settings(), root / "scores")
            paired = result["repeated"]["unseen_compound"]["paired"]["graph_vs_ridge"]["rmse"]
            self.assertAlmostEqual(paired["mean"], 1.0)
            self.assertEqual(paired["n"], 2)
            self.assertEqual(len(result["sha256"]), 3)
            self.assertTrue((root / "scores/r0/wells.parquet").is_file())
            with self.assertRaises(FileExistsError):
                run_mean_response_diagnostics(inputs, settings(), root / "scores")

    def test_repeat_contrasts_use_common_defined_populations(self):
        """Undefined graph correlations cannot select a different comparison support.

        Returns:
            None: Assert paired correlation effects use only shared defined populations.
        """
        truth = np.asarray([[2.0, -2.0, 0.0], [-2.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
        graph, ridge = truth.copy(), truth.copy()
        graph[0] = 0.0
        ridge[0] *= -1.0
        predicted, observed = frames(truth, {"graph": graph, "ridge": ridge})
        raw = score_response_diagnostics(predicted, observed, settings())
        wells, overall = [], []
        for repetition in ("r0", "r1"):
            factors = [
                pl.lit(repetition).alias("repetition"),
                pl.lit("repeated").alias("cohort"),
                pl.lit("unseen_compound").alias("task"),
            ]
            wells.append(raw.with_columns(factors))
            overall.append(
                aggregate_response_diagnostics(raw, ["method", "split"])["overall"].with_columns(
                    factors
                )
            )
        summary = summarize_repeated_diagnostics(
            pl.concat(overall), pl.DataFrame(), pl.concat(wells), settings()
        )
        effect = summary["unseen_compound"]["paired"]["graph_vs_ridge"]["pearson_delta"]
        self.assertAlmostEqual(effect["mean"], 0.0)
        self.assertEqual(effect["paired_defined_populations"], [2, 2])

    def test_across_plate_keeps_own_controls_both_directions_and_saved_shuffles(self):
        """Opposite-plate empirical vectors preserve identities and equal source-well means.

        Returns:
            None: Assert normalized rank, complete source coverage and permutation specificity.
        """
        truth = np.asarray(
            [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
        )
        identities = [
            identity("d0", "w0", plate="a"),
            identity("d0", "w1", plate="a"),
            identity("d1", "w2", plate="a"),
            identity("d0", "w3", plate="b"),
            identity("d1", "w4", plate="b"),
        ]
        _, observed = frames(truth, {"unused": truth}, identities)
        profiles = observed_across_plate_profiles(observed).sort("well_id")
        np.testing.assert_array_equal(
            profiles.select("g0", "g1", "g2").to_numpy(),
            [[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        rows = [
            {
                "task": "unseen_compound",
                "permutation": p,
                "split": "test",
                "cell_line": "a",
                "plate": plate,
                "recipient_drug": f"d{i}",
                "donor_drug": donor,
                "candidate_count": 2,
            }
            for plate in ("a", "b")
            for p, donors in enumerate(itertools.permutations(["d0", "d1"]))
            for i, donor in enumerate(donors)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observed.write_parquet(root / "observed.parquet")
            pl.DataFrame(rows).write_parquet(root / "mappings.parquet")
            sources = [
                MeanResponseDiagnosticSource(
                    name=f"r{i}",
                    cohort="repeated",
                    task="unseen_compound",
                    predictions=root / "unused.parquet",
                    observed=root / "observed.parquet",
                    shuffle_mappings=root / "mappings.parquet",
                    metadata=None,
                    repetition=f"r{i}",
                    orientation=None,
                    seed_index=None,
                    method=None,
                    eligible_ranking_lines=None,
                )
                for i in (0, 1)
            ]
            report = run_across_plate_discrimination(
                MeanResponseDiagnosticInputs(sources=sources, target_distances=[]),
                settings(),
                root / "scores",
            )
            task = report["tasks"]["unseen_compound"]
            self.assertAlmostEqual(task["intact_discrimination"]["mean"], 1.0)
            self.assertAlmostEqual(task["shuffled_discrimination"]["mean"], 0.5)
            self.assertAlmostEqual(task["specificity"]["mean"], 0.5)
            self.assertEqual(len(report["directions"]), 4)
        with self.assertRaises(ValueError):
            observed_across_plate_profiles(observed.filter(pl.col("well_id") != "w4|a"))


if __name__ == "__main__":
    unittest.main()
