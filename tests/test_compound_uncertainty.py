"""Check paired response evaluation against analytic synthetic effects."""

import unittest
from pathlib import Path

import numpy as np
import polars as pl

from graphperturb.data_loaders.wells import WELL_COLUMNS, build_well_mean_frame
from graphperturb.utils.configuration_io import read_experiment_configuration
from graphperturb.workflows import fresh_evaluation as scorer


class FreshScoringTests(unittest.TestCase):
    """Use independent known effects to verify aggregation, uncertainty and undefined values."""

    def setUp(self):
        """Declare a fixed 17-parent population with deliberately unequal well counts.

        Returns:
            None: Create only synthetic scalar scores and metadata references.
        """
        self.directory = Path(__file__).resolve().parent
        self.matrix = {
            "evaluation": {
                "outer_parents": [f"p{i:02}" for i in range(17)],
                "bootstrap": {
                    "seed": 1234,
                    "draws": 10000,
                    "interval": [0.025, 0.975],
                    "quantile_method": "linear",
                },
            }
        }
        self.specification = scorer.contrast_specifications(repeats=3)[0]

    def _scores(self):
        """Construct effects that require equal-origin rather than pooled-well averaging.

        Returns:
            DataFrame: Correct/null paired scores across three seeds and both controls.
        """
        records = []
        for orientation in (0, 1):
            for seed in (1, 2, 3):
                for parent in self.matrix["evaluation"]["outer_parents"]:
                    for origin, count, effect in (("a", 1, 1.0), ("b", 3, 3.0)):
                        for well in range(count):
                            for arm in ("state_present_targets_present", "target_null"):
                                correct = arm != "target_null"
                                records.append(
                                    {
                                        "well_id": f"{parent}-{origin}-{well}",
                                        "chemical_parent_id": parent,
                                        "cell_line": origin,
                                        "sample": f"{parent}-{well}",
                                        "mrr_eligible": True,
                                        "origin_in_fitting": origin == "a",
                                        "job": f"swap_{orientation}/primary/mlp/{arm}/seed_{seed}",
                                        "rmse": 10.0 - effect if correct else 10.0,
                                        "pearson": 0.8 if correct else 0.6,
                                        "mrr": 1.0 if correct else 0.5,
                                    }
                                )
        return pl.DataFrame(records)

    def test_known_effect_parent_bootstrap_seed_orientation_and_equal_origin_weighting(self):
        """Recover a constant two-unit parent improvement despite unequal origin well counts.

        Returns:
            None: Verify exact paired intervals, relative effect and raw replication support.
        """
        raw = scorer.paired_well_effects(self._scores(), [self.specification])
        tables = scorer.summarize_parent_effects(raw, self.matrix)
        result = tables["effect_summary"].filter(pl.col("metric") == "rmse").row(0, named=True)
        for name in ("improvement", "lower", "upper"):
            self.assertEqual(result[name], 2.0)
        self.assertEqual(result["relative_rmse_improvement_percent"], 20.0)
        self.assertEqual(result["optimization_seed_sd"], 0.0)
        self.assertEqual(result["defined_parents"], 17)
        self.assertTrue(result["confirmatory_benefit_supported"])
        self.assertEqual(tables["parent_seed_orientation_effects"].height, 17 * 6 * 3)
        self.assertEqual(tables["seed_effects"].height, 3 * 3)
        self.assertEqual(tables["orientation_effects"].height, 2 * 3)

    def test_undefined_support_is_nullable_and_missing_replication_is_rejected(self):
        """Retain undefined Pearson without allowing favorable available-case intervals.

        Returns:
            None: Preserve primary RMSE and reject a missing declared seed/control component.
        """
        scores = self._scores().with_columns(
            pl.when(pl.col("chemical_parent_id") == "p00")
            .then(None)
            .otherwise(pl.col("pearson"))
            .alias("pearson")
        )
        raw = scorer.paired_well_effects(scores, [self.specification])
        tables = scorer.summarize_parent_effects(raw, self.matrix)
        pearson = tables["effect_summary"].filter(pl.col("metric") == "pearson").row(0, named=True)
        self.assertEqual(pearson["defined_parents"], 16)
        self.assertIsNone(pearson["improvement"])
        self.assertIsNone(pearson["lower"])
        self.assertAlmostEqual(pearson["available_parent_mean"], 0.2)
        incomplete = raw.filter(~((pl.col("seed_index") == 3) & (pl.col("orientation") == 1)))
        with self.assertRaisesRegex(ValueError, "every declared seed"):
            scorer.summarize_parent_effects(incomplete, self.matrix)

    def test_varying_parent_bootstrap_matches_independent_fixed_seed_resampling(self):
        """Check actual percentile resampling on heterogeneous known parent effects.

        Returns:
            None: Recover the independently calculated whole-parent bootstrap distribution.
        """
        scores = self._scores().with_columns(
            (
                pl.lit(30.0)
                - pl.when(pl.col("job").str.contains("target_null"))
                .then(0.0)
                .otherwise(pl.col("chemical_parent_id").str.slice(1).cast(pl.Float64))
            ).alias("rmse")
        )
        raw = scorer.paired_well_effects(scores, [self.specification])
        result = (
            scorer.summarize_parent_effects(raw, self.matrix)["effect_summary"]
            .filter(pl.col("metric") == "rmse")
            .row(0, named=True)
        )
        samples = np.random.default_rng(1234).integers(0, 17, size=(10000, 17))
        (lower, upper) = np.quantile(samples.mean(axis=1), [0.025, 0.975], method="linear")
        self.assertEqual(result["improvement"], 8.0)
        self.assertEqual(result["lower"], lower)
        self.assertEqual(result["upper"], upper)

    def test_fixed_seventeen_candidate_retrieval_uses_only_twenty_complete_origins(self):
        """Use real frozen metadata and exact synthetic vectors to qualify fixed retrieval.

        Returns:
            None: Retain all392 RMSE wells and precisely360 fixed-panel MRR wells.
        """
        cohort = self.directory.parent / "data/compound_generalisation"
        matrix = read_experiment_configuration(
            self.directory.parent / "config/training_coverage.yaml", "training_coverage"
        )
        rows = (
            pl.read_csv(cohort / "treatment_conditions.csv")
            .filter((pl.col("split") == "outer") & (pl.col("cells") >= 128))
            .with_columns(pl.format("{}|{}", "sample", "cell_line").alias("well_id"))
        )
        indices = {drug: i + 1 for (i, drug) in enumerate(sorted(rows["drug"].unique()))}
        (identities, values) = ([], [])
        for row in rows.iter_rows(named=True):
            identities.append(
                {key: row[key] for key in ("well_id", "cell_line", "plate", "drug", "split")}
                | {"lineage": "synthetic", "dose_um": 5.0, "exposure_hours": 24.0}
            )
            index = indices[row["drug"]]
            values.append([float(index), float(index * index), -float(index)])
        identities = [{key: row[key] for key in WELL_COLUMNS} for row in identities]
        observed = build_well_mean_frame(identities, np.asarray(values), ["g0", "g1", "g2"])
        predicted = build_well_mean_frame(
            [{**row, "method": "synthetic"} for row in identities],
            np.asarray(values),
            ["g0", "g1", "g2"],
        )
        result = scorer.score_profiles(
            predicted,
            observed,
            rows,
            matrix,
            "swap_0/primary/mlp/state_present_targets_present/seed_1",
            set(rows["cell_line"]),
            123,
        )
        self.assertEqual(result.height, 392)
        self.assertEqual(result["mrr"].count(), 360)
        self.assertEqual(result.filter(pl.col("mrr_eligible"))["cell_line"].n_unique(), 20)
        self.assertEqual(set(result["candidate_count"]), {15, 16, 17})
        np.testing.assert_array_equal(result["rmse"].to_numpy(), np.zeros(392))
        self.assertEqual(set(result["mrr"].drop_nulls()), {1.0})

    def test_graph_rewires_average_scores_and_origin_strata_are_explicit(self):
        """Check graph null averaging and retained omitted-origin descriptive strata.

        Returns:
            None: Verify paired score contrast coefficients without prediction ensembling.
        """
        graph = next(
            s
            for s in scorer.contrast_specifications(repeats=3)
            if s["contrast"] == "graph_correct_versus_mean_rewires"
        )
        graph["primary"] = True
        base = self._scores().filter(pl.col("job").str.contains("target_null"))
        tables = []
        for arm, rmse in (
            ("correct", 1.0),
            ("rewire_1", 2.0),
            ("rewire_2", 3.0),
            ("rewire_3", 4.0),
        ):
            tables.append(
                base.with_columns(
                    pl.col("job").str.replace("/mlp/target_null/", f"/graph/{arm}/").alias("job"),
                    pl.lit(rmse).alias("rmse"),
                )
            )
        raw = scorer.paired_well_effects(pl.concat(tables), [graph])
        result = scorer.summarize_parent_effects(raw, self.matrix)["effect_summary"]
        self.assertAlmostEqual(result.filter(pl.col("metric") == "rmse")["improvement"][0], 2)
        specification = {**self.specification, "origin_term": 0}
        raw = scorer.paired_well_effects(self._scores(), [specification])
        result = scorer.summarize_parent_effects(raw, self.matrix)["effect_summary"]
        rmse = result.filter(pl.col("metric") == "rmse")
        expected = {
            "all": 2.0,
            "trained_by_smaller_origin_subset": 1.0,
            "omitted_by_smaller_origin_subset": 3.0,
        }
        self.assertEqual(dict(rmse.select("stratum", "improvement").iter_rows()), expected)
