"""Qualify conditional repetition intervals and independent-well retrieval controls."""

import copy
import math
import unittest

import numpy as np
import polars as pl
from pydantic import ValidationError
from test_mean_response_evaluation import GENES, identity

from graphperturb.data_loaders.wells import WELL_COLUMNS, build_well_mean_frame
from graphperturb.metrics.drug_response import (
    MeanResponseShuffleSettings,
    build_prediction_shuffle_mappings,
)
from graphperturb.metrics.repeated_holdouts import (
    MeanResponseRepetitionSummarySettings,
    score_across_plate_retrieval,
    summarize_mean_response_repetitions,
)

SUMMARY_SETTINGS = MeanResponseRepetitionSummarySettings(
    expected_repetitions=10, confidence_level=0.95
)


def reports_fixture() -> tuple[dict, dict]:
    """Build analytically specified reports without fitting or reading research outcomes.

    Returns:
        tuple[dict, dict]: Ten complete reports and their empirical diagnostic summaries.
    """
    reports, diagnostics = {}, {}
    for repetition in range(10):
        name = f"rep_{repetition:02d}"
        reports[name] = {
            "schema_version": "mean_response_report_1",
            "complete": True,
            "choices_sha256": f"{repetition:064x}",
            "tasks": {},
            "shuffle_settings": {"permutations": 1000, "seed": repetition},
        }
        diagnostics[name] = {}
        for task in ("unseen_compound", "unseen_line"):
            methods = [
                "no_change",
                "shared_shift",
                "ridge",
                "ridge_annotations",
                "mlp",
                "mlp_annotations",
                "graph",
                "nodewise",
                "rewired",
            ]
            if task == "unseen_line":
                methods.append("known_drug")
            selected = "shared_shift" if repetition % 2 == 0 else "ridge"
            overall = []
            for i, method in enumerate(methods):
                overall.append(
                    {
                        "method": method,
                        "split": "outer",
                        "rmse": float(repetition) if (method == "graph") else 20.0 + i,
                        "pearson": None if method == "no_change" else 0.4,
                        "mrr": 0.2 + repetition / 100 if method == "graph" else 0.5,
                        "populations": 2,
                        "pearson_defined": 0 if method == "no_change" else 2,
                        "ranked_populations": 2,
                    }
                )
            scores = {row["method"]: row for row in overall}
            comparisons = {
                "graph_vs_nodewise": ("nodewise", "graph"),
                "graph_vs_rewired": ("rewired", "graph"),
                "mlp_annotation_increment": ("mlp", "mlp_annotations"),
                "ridge_annotation_increment": ("ridge", "ridge_annotations"),
                **{
                    f"{method}_vs_strongest_simple": (selected, method)
                    for method in methods
                    if method != selected
                },
            }
            paired = []
            for contrast, (reference, method) in comparisons.items():
                for metric in ("rmse", "pearson", "mrr"):
                    left, right = scores[reference][metric], scores[method][metric]
                    delta = (
                        None
                        if left is None or right is None
                        else (left - right if metric == "rmse" else right - left)
                    )
                    paired.append(
                        {
                            "contrast": contrast,
                            "reference_method": reference,
                            "model_method": method,
                            "metric": metric,
                            "split": "outer",
                            "improvement": delta,
                            "populations": 2,
                            "paired_defined": 0 if delta is None else 2,
                        }
                    )
            reports[name]["tasks"][task] = {
                "task": task,
                "strongest_simple": selected,
                "validation_rmse": {
                    method: 0.0 if method == selected else 1.0 for method in methods
                },
                "overall": overall,
                "paired_overall": paired,
                "shuffle_mean": [
                    {
                        **row,
                        "mrr": 0.4,
                        "permutations": 1000,
                        "assessable": True,
                        "ranked_populations_min": 2,
                        "ranked_populations_max": 2,
                    }
                    for row in overall
                ],
                "shuffle_original": copy.deepcopy(overall),
                "candidate_groups": [
                    {"candidate_count": 5 if task == "unseen_compound" else 24, "assessable": True}
                ],
            }
            diagnostics[name][task] = {
                "schema_version": "mean_response_across_plate_1",
                "task": task,
                "permutations": 1000,
                "complete": True,
                "intact_mrr": 0.9,
                "shuffled_mrr": 0.6,
                "specificity": 0.3,
            }
    return reports, diagnostics


def diagnostic_fixture(
    rows: list[dict], values: list[list[float]]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Freeze an exhaustive identity/swap null for two-compound synthetic panels.

    Args:
        rows (list[dict]): Well identities with plates and lines.
        values (list[list[float]]): Already control-subtracted profiles.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame]: Observations and shared two-draw mappings.
    """
    observed = build_well_mean_frame(rows, np.asarray(values), GENES)
    mappings = build_prediction_shuffle_mappings(
        observed.select(WELL_COLUMNS).with_columns(pl.lit("unseen_compound").alias("task")),
        MeanResponseShuffleSettings(permutations=2, seed=3),
    ).with_columns(
        pl.when(pl.col("permutation") == 0)
        .then(pl.col("recipient_drug"))
        .otherwise(
            pl.when(pl.col("recipient_drug") == "a").then(pl.lit("b")).otherwise(pl.lit("a"))
        )
        .alias("donor_drug")
    )
    return observed, mappings


class TestMeanResponseRepetitions(unittest.TestCase):
    """Check mean intervals, paired selection and refusal of incomplete comparisons."""

    def setUp(self):
        """Create independent lightweight report mappings for every test."""
        self.reports, self.diagnostics = reports_fixture()

    def test_ten_repetition_interval_and_sample_standard_deviation(self):
        """Match independent arithmetic for 0..9 with the df-nine t critical value."""
        result = summarize_mean_response_repetitions(
            self.reports, self.diagnostics, SUMMARY_SETTINGS
        )
        task = result["tasks"]["unseen_compound"]
        estimate = task["overview"]["graph"]["rmse"]
        self.assertEqual(estimate["values"], list(range(10)))
        self.assertEqual(estimate["mean"], 4.5)
        self.assertAlmostEqual(estimate["sd"], math.sqrt(55 / 6))
        width = 2.2621571628540993 * math.sqrt(11 / 12)
        self.assertAlmostEqual(estimate["ci_lower"], 4.5 - width)
        self.assertAlmostEqual(estimate["ci_upper"], 4.5 + width)
        paired = task["contrasts"]["graph_vs_nodewise"]
        self.assertEqual(paired["mean"], 22.5)
        self.assertAlmostEqual(paired["sd"], estimate["sd"])
        self.assertAlmostEqual(task["specificity"]["graph"]["mean"], -0.155)
        self.assertAlmostEqual(task["empirical_specificity"]["mean"], 0.3)
        self.assertFalse(result["interval"]["biological_generalization"])

    def test_one_or_two_repetitions_preserve_pairing_and_supported_uncertainty(self):
        """A single paired run has a mean; a second run permits an across-run interval."""
        for count in (1, 2):
            with self.subTest(repetitions=count):
                names = sorted(self.reports)[:count]
                summary = summarize_mean_response_repetitions(
                    {name: self.reports[name] for name in names},
                    {name: self.diagnostics[name] for name in names},
                    MeanResponseRepetitionSummarySettings(
                        expected_repetitions=count, confidence_level=0.95
                    ),
                )
                task = summary["tasks"]["unseen_compound"]
                estimate = task["overview"]["graph"]["rmse"]
                self.assertEqual(estimate["values"], list(range(count)))
                self.assertEqual(estimate["mean"], (count - 1) / 2)
                self.assertEqual(len(task["contrasts"]["graph_vs_nodewise"]["values"]), count)
                if count == 1:
                    for field in ("sd", "ci_lower", "ci_upper"):
                        self.assertIsNone(estimate[field])
                    self.assertIsNone(summary["interval"]["degrees_of_freedom"])
                else:
                    self.assertAlmostEqual(estimate["sd"], math.sqrt(0.5))
                    self.assertLess(estimate["ci_lower"], estimate["mean"])
                    self.assertGreater(estimate["ci_upper"], estimate["mean"])

    def test_selected_reference_changes_and_self_contrasts_are_zero(self):
        """Retain the validation-selection procedure rather than the original winner."""
        task = summarize_mean_response_repetitions(
            self.reports, self.diagnostics, SUMMARY_SETTINGS
        )["tasks"]["unseen_compound"]
        self.assertEqual(task["selected_simple"]["frequencies"]["ridge"], 5)
        self.assertEqual(task["selected_simple"]["frequencies"]["shared_shift"], 5)
        self.assertEqual(task["overview"]["shared_shift"]["rmse_improvement"]["values"], [0, 1] * 5)

    def test_undefined_correlation_never_selects_complete_repetitions(self):
        """Withhold the ten-repetition Pearson interval after a single partial population."""
        record = self.reports["rep_00"]["tasks"]["unseen_compound"]
        for row in record["overall"]:
            if row["method"] == "graph":
                row["pearson_defined"] = 1
        for row in record["paired_overall"]:
            if row["metric"] == "pearson" and row["model_method"] == "graph":
                row["paired_defined"] = 1
        task = summarize_mean_response_repetitions(
            self.reports, self.diagnostics, SUMMARY_SETTINGS
        )["tasks"]["unseen_compound"]
        self.assertEqual(task["overview"]["graph"]["pearson"]["n"], 9)
        self.assertIsNone(task["overview"]["graph"]["pearson"]["mean"])
        self.assertIsNone(task["overview"]["graph"]["pearson"]["ci_lower"])
        self.assertEqual(task["overview"]["no_change"]["pearson"]["n"], 0)
        self.assertIsNotNone(task["overview"]["graph"]["rmse"]["ci_lower"])

    def test_incomplete_duplicate_or_wrong_selection_reports_fail(self):
        """Reject missing fits, duplicate freezes and reference selection from survivors."""
        mutations = [
            lambda x: x.pop("rep_00"),
            lambda x: x["rep_00"].update(complete=False),
            lambda x: x["rep_00"].update(choices_sha256=x["rep_01"]["choices_sha256"]),
            lambda x: x["rep_00"]["tasks"]["unseen_compound"]["overall"].pop(),
            lambda x: x["rep_00"]["tasks"]["unseen_compound"]["validation_rmse"].pop("mlp"),
            lambda x: x["rep_00"]["tasks"]["unseen_compound"].update(strongest_simple="graph"),
            lambda x: x["rep_00"]["tasks"]["unseen_compound"]["paired_overall"][0].update(
                improvement=123
            ),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                changed = copy.deepcopy(self.reports)
                mutation(changed)
                with self.assertRaises(ValueError):
                    summarize_mean_response_repetitions(changed, self.diagnostics, SUMMARY_SETTINGS)

    def test_task_specific_shuffle_settings_and_finite_metrics(self):
        """Accept separate frozen task seeds and reject nonfinite saved output values."""
        for report in self.reports.values():
            report["shuffle_settings"] = {
                "unseen_compound": {"permutations": 1000, "seed": 100},
                "unseen_line": {"permutations": 1000, "seed": 200},
            }
        summarize_mean_response_repetitions(self.reports, self.diagnostics, SUMMARY_SETTINGS)
        self.reports["rep_00"]["tasks"]["unseen_compound"]["overall"][0]["rmse"] = float("nan")
        with self.assertRaises(ValueError):
            summarize_mean_response_repetitions(self.reports, self.diagnostics, SUMMARY_SETTINGS)

    def test_explicit_summary_settings_control_count_and_coverage(self):
        """Reject coerced settings and derive interval width from the declared coverage."""
        for count, level in ((True, 0.95), ("10", 0.95), (10, 1.0), (10, "0.95")):
            with self.subTest(count=count, level=level), self.assertRaises(ValidationError):
                MeanResponseRepetitionSummarySettings(
                    expected_repetitions=count, confidence_level=level
                )
        narrow = summarize_mean_response_repetitions(
            self.reports,
            self.diagnostics,
            MeanResponseRepetitionSummarySettings(expected_repetitions=10, confidence_level=0.8),
        )
        regular = summarize_mean_response_repetitions(
            self.reports, self.diagnostics, SUMMARY_SETTINGS
        )
        self.assertEqual(narrow["interval"]["level"], 0.8)
        self.assertGreater(
            narrow["tasks"]["unseen_compound"]["overview"]["graph"]["rmse"]["ci_lower"],
            regular["tasks"]["unseen_compound"]["overview"]["graph"]["rmse"]["ci_lower"],
        )
        with self.assertRaises(ValueError):
            summarize_mean_response_repetitions(
                self.reports,
                self.diagnostics,
                MeanResponseRepetitionSummarySettings(
                    expected_repetitions=9, confidence_level=0.95
                ),
            )

    def test_reference_ties_and_incomplete_empirical_metrics(self):
        """Use the frozen reference tie order and never omit a missing diagnostic repetition."""
        self.diagnostics["rep_00"]["unseen_compound"].update(
            complete=False, intact_mrr=None, shuffled_mrr=None, specificity=None
        )
        result = summarize_mean_response_repetitions(
            self.reports, self.diagnostics, SUMMARY_SETTINGS
        )
        estimate = result["tasks"]["unseen_compound"]["empirical_specificity"]
        self.assertEqual(estimate["n"], 9)
        self.assertIsNone(estimate["ci_upper"])
        self.reports["rep_01"]["tasks"]["unseen_compound"]["validation_rmse"]["shared_shift"] = 0
        with self.assertRaisesRegex(ValueError, "tie order"):
            summarize_mean_response_repetitions(self.reports, self.diagnostics, SUMMARY_SETTINGS)


class TestAcrossPlateRetrieval(unittest.TestCase):
    """Check empirical retrieval independently of fitted model scores."""

    def test_exact_changes_own_controls_and_exhaustive_shuffle(self):
        """Match across plates after distinct control subtraction and an exact two-drug null."""
        rows, changes = [], []
        for plate, control in (("p0", np.array([100, 0, 0])), ("p1", np.array([0, 100, 0]))):
            for drug, delta in (("a", np.array([0, 1, 2])), ("b", np.array([2, 1, 0]))):
                rows.append(identity(drug, plate + drug, plate=plate))
                changes.append(((control + delta) - control).tolist())
        observed, mappings = diagnostic_fixture(rows, changes)
        result = score_across_plate_retrieval(observed, mappings, shuffle_range_level=0.95)
        self.assertEqual(result["summary"]["intact_mrr"], 1)
        self.assertEqual(result["summary"]["shuffled_mrr"], 0.75)
        self.assertEqual(result["summary"]["specificity"], 0.25)
        self.assertEqual(result["permutations"]["mrr"].to_list(), [1, 0.5])
        self.assertEqual(result["directions"]["mean_defined_mrr"].to_list(), [1, 1])
        self.assertEqual(result["summary"]["source_missing_populations"], 0)
        np.testing.assert_allclose(result["summary"]["shuffle_range"], [0.5125, 0.9875])

    def test_exact_ties_use_average_ranks(self):
        """Constant observed profiles yield reciprocal average rank, not arbitrary tie breaks."""
        rows = [
            identity(drug, plate + drug, plate=plate)
            for plate in ("p0", "p1")
            for drug in ("a", "b")
        ]
        observed, mappings = diagnostic_fixture(rows, [[1, 1, 1]] * 4)
        summary = score_across_plate_retrieval(observed, mappings, shuffle_range_level=0.95)[
            "summary"
        ]
        self.assertAlmostEqual(summary["intact_mrr"], 2 / 3)
        self.assertEqual(summary["specificity"], 0)

    def test_source_repeats_are_averaged_before_retrieval(self):
        """Use a source-condition average, rather than a convenient source well."""
        rows = [
            identity("a", "p0a0", plate="p0"),
            identity("a", "p0a1", plate="p0"),
            identity("b", "p0b", plate="p0"),
            identity("a", "p1a", plate="p1"),
            identity("b", "p1b", plate="p1"),
        ]
        observed, mappings = diagnostic_fixture(
            rows, [[0, 0, 0], [4, 0, 0], [4, 0, 0], [2, 0, 0], [4, 0, 0]]
        )
        self.assertEqual(
            score_across_plate_retrieval(observed, mappings, shuffle_range_level=0.95)["summary"][
                "intact_mrr"
            ],
            1,
        )

    def test_equal_line_weighting_and_synchronized_panels(self):
        """Repeated wells in one line cannot dominate the other line's reversed responses."""
        rows, changes = [], []
        for line in ("x", "y"):
            for plate in ("p0", "p1"):
                for drug in ("a", "b"):
                    value = int(drug == "b")
                    if line == "y" and plate == "p1":
                        value = 1 - value
                    for repeat in range(3 if line == "x" else 1):
                        rows.append(
                            identity(drug, f"{plate}{drug}{repeat}", line=line, plate=plate)
                        )
                        changes.append([value, 0, 0])
        observed, mappings = diagnostic_fixture(rows, changes)
        self.assertEqual(
            score_across_plate_retrieval(observed, mappings, shuffle_range_level=0.95)["summary"][
                "intact_mrr"
            ],
            0.75,
        )
        bad = mappings.with_columns(
            pl.when((pl.col("cell_line") == "y") & (pl.col("permutation") == 1))
            .then(pl.col("recipient_drug"))
            .otherwise(pl.col("donor_drug"))
            .alias("donor_drug")
        )
        with self.assertRaisesRegex(ValueError, "synchronized"):
            score_across_plate_retrieval(observed, bad, shuffle_range_level=0.95)

    def test_unequal_wells_do_not_reweight_compounds(self):
        """Average the wrong compound and correct compound equally despite fivefold well counts."""
        rows, values = [], []
        for plate in ("p0", "p1"):
            for drug in ("a", "b"):
                value = 2.0 if drug == "b" else (0.0 if plate == "p0" else 2.1)
                for repeat in range(5 if drug == "a" else 1):
                    rows.append(identity(drug, f"{plate}{drug}{repeat}", plate=plate))
                    values.append([value, 0, 0])
        observed, mappings = diagnostic_fixture(rows, values)
        summary = score_across_plate_retrieval(observed, mappings, shuffle_range_level=0.95)[
            "summary"
        ]
        self.assertEqual(summary["intact_mrr"], 0.75)

    def test_missing_source_retains_full_candidates_and_withholds_summary(self):
        """Keep an unavailable donor visible rather than making the target retrieval easier."""
        rows = [
            identity("a", "p0a", plate="p0"),
            identity("a", "p1a", plate="p1"),
            identity("b", "p1b", plate="p1"),
        ]
        observed, mappings = diagnostic_fixture(rows, [[1, 1, 1]] * 3)
        result = score_across_plate_retrieval(observed, mappings, shuffle_range_level=0.95)
        target = result["wells"].filter(pl.col("well_id") == "p1a|a")
        self.assertEqual(target["candidate_count"].item(), 2)
        self.assertAlmostEqual(target["reciprocal_rank"].item(), 2 / 3)
        self.assertIsNone(result["summary"]["specificity"])
        self.assertEqual(result["summary"]["source_missing_populations"], 1)

    def test_axes_and_incomplete_mappings_fail(self):
        """Reject reordered identity columns, extra plates and incomplete recipient maps."""
        rows = [
            identity(drug, plate + drug, plate=plate)
            for plate in ("p0", "p1")
            for drug in ("a", "b")
        ]
        observed, mappings = diagnostic_fixture(rows, [[1, 2, 3]] * 4)
        for frame, mapping in [
            (observed.select("g0", *WELL_COLUMNS, "g1", "g2"), mappings),
            (observed, mappings.head(len(mappings) - 1)),
            (observed.filter(pl.col("plate") == "p0"), mappings),
        ]:
            with (
                self.subTest(frame=frame.shape, mapping=mapping.shape),
                self.assertRaises(ValueError),
            ):
                score_across_plate_retrieval(frame, mapping, shuffle_range_level=0.95)


if __name__ == "__main__":
    unittest.main()
