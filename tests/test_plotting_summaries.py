"""Verify saved-score aggregation units and completeness before displaying results."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from statistics import mean

from graphperturb.analysis.synthetic_response_laws import summarize_scores
from graphperturb.analysis.tahoe_control_and_plate_transfer import effect_table
from graphperturb.analysis.tahoe_scaffold_transfer import (
    fresh_absolute,
    fresh_effects,
    summarize_experiment,
)


def compound_rows(repeats: int = 3):
    """Construct uneven well counts with known origin and parent averages.

    Returns:
        tuple: Score rows, fixed matrix and validation-selected reference identities.
    """
    matrix = {
        "repeats": repeats,
        "evaluation": {
            "outer_parents": ["A", "B"],
            "outer_rows": 6,
            "supporting_metrics": {
                "all_origin_candidate_counts": [
                    {"cell_line": line, "parents": 2} for line in ("one", "two")
                ],
                "mrr_origins": ["one", "two"],
            },
        },
        "preparations": {f"swap_{orientation}/primary": {} for orientation in (0, 1)},
        "jobs": [],
        "unfitted_references": ["no_change"],
    }
    choices, rows = {"selections": {}}, []
    for orientation in (0, 1):
        preparation = f"swap_{orientation}/primary"
        source = f"{preparation}/reference/no_change/seed_0"
        choices["selections"][preparation] = {
            "selected": "no_change",
            "candidates": [{"id": "no_change", "family": "reference", "arm": "no_change"}],
        }
        for family, arm, seeds in (
            ("reference", "no_change", (0,)),
            ("ridge", "base", (1,)),
            ("graph", "correct", tuple(range(1, repeats + 1))),
            ("selected_simple", "validation_selected", tuple(range(1, repeats + 1))),
        ):
            for seed in seeds:
                job = f"{preparation}/{family}/{arm}/seed_{seed}"
                if family in {"ridge", "graph"}:
                    matrix["jobs"].append({"id": job, "settings": {"seed": seed + 100}})
                for parent, values in (("A", (0, 2, 9)), ("B", (4, 6, 15))):
                    for well, (line, value) in enumerate(
                        zip(("one", "one", "two"), values, strict=True)
                    ):
                        offset = orientation + (seed if family == "graph" else 0)
                        rows.append(
                            {
                                "job": job,
                                "well_id": f"{parent}{well}",
                                "chemical_parent_id": parent,
                                "cell_line": line,
                                "sample": f"sample{well}",
                                "mrr_eligible": True,
                                "orientation": orientation,
                                "curve": "primary",
                                "family": family,
                                "arm": arm,
                                "seed_index": seed,
                                "optimization_seed": seed + 100
                                if family in {"ridge", "graph"}
                                else None,
                                "reference_source_job": source,
                                "reference_reused_across_graph_seeds": True,
                                "paired_graph_job": f"{preparation}/graph/correct/seed_{seed}",
                                **{metric: value + offset for metric in ("rmse", "pearson", "mrr")},
                            }
                        )
    return rows, matrix, choices


def effect_tables():
    """Create complete paired-parent support for a single registered contrast.

    Returns:
        tuple: Contrast specification and all supporting scalar tables.
    """
    specification = {"contrast": "primary", "seeds": 1, "primary": True, "origin_term": None}
    tables = {
        name: []
        for name in ("effect_summary", "parent_effects", "seed_effects", "orientation_effects")
    }
    for metric in ("rmse", "pearson", "mrr"):
        keys = {"contrast": "primary", "metric": metric, "stratum": "all"}
        tables["effect_summary"].append(
            {
                **keys,
                "primary": True,
                "improvement": 2,
                "lower": 1,
                "upper": 3,
                "optimization_seed_sd": None,
                "parents": 2,
                "defined_parents": 2,
                "optimization_seeds": 1,
            }
        )
        for parent, value in (("A", 1), ("B", 3)):
            tables["parent_effects"].append(
                {
                    **keys,
                    "chemical_parent_id": parent,
                    "improvement": value,
                    "replicates": 2,
                    "defined_replicates": 2,
                    "expected_replicates": 2,
                }
            )
        tables["seed_effects"].append({**keys, "seed_index": 1, "improvement": 2})
        for orientation in (0, 1):
            tables["orientation_effects"].append(
                {**keys, "orientation": orientation, "improvement": 2}
            )
    return [specification], tables


class PlotSummaryTests(unittest.TestCase):
    """Preserve scientific aggregation and missing-value semantics."""

    def test_control_effects_preserve_complete_repeat_support(self):
        """Retain undefined control effects instead of averaging available optimizer seeds.

        Returns:
            None: Reject inconsistent means and duplicate scientific contrasts.
        """
        row = {
            "family": "mlp",
            "comparison": "state_benefit",
            "metric": "rmse",
            "values": [1, None, 3],
            "expected_n": 3,
            "n": 2,
            "mean": None,
            "sd": None,
        }
        result = {"paired_reports": {"unseen_compound/control/swap_0": {"seed_summaries": [row]}}}
        self.assertIsNone(effect_table(result)["mean"][0])
        row["mean"] = 2
        with self.assertRaisesRegex(ValueError, "complete optimisation support"):
            effect_table(result)
        row["mean"] = None
        result["paired_reports"]["unseen_compound/control/swap_0"]["seed_summaries"].append(
            row.copy()
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            effect_table(result)

    def test_absolute_scores_weight_origins_and_parents_equally(self):
        """Do not let unequal numbers of wells determine origin weights.

        Returns:
            None: Compare the independently known nested means and seed spread.
        """
        wells, matrix, choices = compound_rows()
        absolute, aliases = fresh_absolute(wells, matrix, choices)
        graph = next(
            row for row in absolute if row["family"] == "graph" and row["metric"] == "rmse"
        )
        # Parent means are 5 and 10; orientations add 0.5, optimisation seeds add 2.
        self.assertEqual(graph["value"], 10)
        self.assertEqual(graph["optimization_values"], [9, 10, 11])
        self.assertEqual(graph["optimization_sd"], 1)
        self.assertEqual(len(aliases), 6)
        self.assertNotEqual(graph["value"], mean((0, 2, 9, 4, 6, 15)) + 2.5)

    def test_declared_small_repeat_budgets_preserve_complete_plot_support(self):
        """A smaller explicit plan keeps paired aliases and declines single-fit variance."""
        for repeats in (1, 2):
            with self.subTest(repeats=repeats):
                wells, matrix, choices = compound_rows(repeats)
                absolute, aliases = fresh_absolute(wells, matrix, choices)
                graph = next(
                    row for row in absolute if row["family"] == "graph" and row["metric"] == "rmse"
                )
                self.assertEqual(graph["seed_indices"], list(range(1, repeats + 1)))
                self.assertEqual(len(aliases), 2 * repeats)
                self.assertEqual(graph["optimization_sd"] is None, repeats == 1)
                matrix["repeats"] = repeats + 1
                with self.assertRaisesRegex(ValueError, "differ from frozen matrix"):
                    fresh_absolute(wells, matrix, choices)

    def test_control_plot_accepts_declared_two_repeat_summary(self):
        """Two fit values retain sample SD but no inferential seed interval."""
        row = {
            "family": "mlp", "comparison": "state_benefit", "metric": "rmse",
            "values": [1.0, 3.0], "expected_n": 2, "n": 2,
            "mean": 2.0, "sd": 2**0.5,
        }
        table = effect_table({"paired_reports": {"design": {"seed_summaries": [row]}}})
        self.assertEqual(table["expected_n"][0], 2)

    def test_alias_change_and_missing_well_are_rejected(self):
        """Keep selected-reference reuse and identical query support explicit.

        Returns:
            None: Reject altered scores and incomplete wells.
        """
        wells, matrix, choices = compound_rows()
        changed = deepcopy(wells)
        next(row for row in changed if row["family"] == "selected_simple")["rmse"] += 1
        with self.assertRaisesRegex(ValueError, "alias scores"):
            fresh_absolute(changed, matrix, choices)
        with self.assertRaisesRegex(ValueError, "identical frozen"):
            fresh_absolute(wells[1:], matrix, choices)

    def test_undefined_parent_is_not_silently_excluded(self):
        """Propagate one undefined parent to the complete-panel absolute metric.

        Returns:
            None: Keep incomplete support visible instead of averaging available values.
        """
        wells, matrix, choices = compound_rows()
        next(row for row in wells if row["family"] == "graph")["rmse"] = None
        absolute, _ = fresh_absolute(wells, matrix, choices)
        graph = next(
            row for row in absolute if row["family"] == "graph" and row["metric"] == "rmse"
        )
        self.assertIsNone(graph["value"])
        self.assertEqual(graph["defined_parents"], 1)
        self.assertIsNone(graph["optimization_sd"])

    def test_saved_parent_intervals_and_primary_identity_are_preserved(self):
        """Check saved scalar means against their exact independent units.

        Returns:
            None: Preserve bounds, designate one primary and reject partial replicates.
        """
        specs, tables = effect_tables()
        rows = fresh_effects(specs, tables, ["A", "B"])
        self.assertEqual(sum(row["primary_inference"] for row in rows), 1)
        self.assertTrue(all((row["lower"], row["upper"]) == (1, 3) for row in rows))
        tables["parent_effects"][0]["replicates"] = 1
        with self.assertRaisesRegex(ValueError, "optimizer/control"):
            fresh_effects(specs, tables, ["A", "B"])

    def test_synthetic_means_use_eight_systems_and_two_seeds(self):
        """Average optimizer repeats within systems before estimating uncertainty.

        Returns:
            None: Verify known normalized means and reject duplicate combinations.
        """
        arms = (
            "correct_graph",
            "rewired_graph",
            "nodewise_graph",
            "target_local_mlp",
            "graph_summary_mlp",
            "target_conditioned_mlp",
        )
        rows = [
            {
                "law": law,
                "arm": arm,
                "system": system,
                "seed": seed,
                "rmse": 2 * (system + seed),
                "reference": 2,
            }
            for law in ("neighbour", "interaction", "local")
            for arm in arms
            for system in range(8)
            for seed in (0, 1)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "scores.json"
            path.write_text(json.dumps({"rows": rows}))
            summary = summarize_scores(path)["local"]["correct_graph"]
            self.assertEqual(summary["values"], [system + 0.5 for system in range(8)])
            self.assertEqual(summary["mean"], 4)
            self.assertEqual(summary["degrees_of_freedom"], 7)
            rows[-1] = rows[0]
            path.write_text(json.dumps({"rows": rows}))
            with self.assertRaisesRegex(ValueError, "Duplicate score"):
                summarize_scores(path)

    def test_missing_summary_input_is_reported(self):
        """Fail explicitly when a requested experiment summary is absent.

        Returns:
            None: Preserve the missing-input error.
        """
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                summarize_experiment(base / "missing_run")


if __name__ == "__main__":
    unittest.main()
