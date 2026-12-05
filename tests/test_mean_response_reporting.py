"""Qualify common choice freezing and saved reporting without real outer responses."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np
import polars as pl
import test_mean_response_workflow as preparation_fixture
from test_mean_response_training import _fit_settings

from graphperturb.data_loaders.wells import WELL_COLUMNS, build_well_mean_frame
from graphperturb.metrics.drug_response import (
    MeanResponseShuffleSettings,
    score_mean_change_predictions,
)
from graphperturb.models.mean_response import mlp_input_transform_definition
from graphperturb.utils.artifacts import compute_file_sha256, write_json
from graphperturb.workflows import drug_response_scoring as reporting


def _profiles(method: str, split: str = "validation") -> tuple[pl.DataFrame, pl.DataFrame]:
    """Make independent exact identity-axis validation predictions.

    Args:
        method (str): Saved method identity.
        split (str): Partition label.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame]: Two-gene predicted and observed changes.
    """
    rows = [
        {
            "well_id": f"s{i}|line",
            "cell_line": "line",
            "lineage": "lineage",
            "split": split,
            "plate": "plate",
            "drug": drug,
            "dose_um": 5.0,
            "exposure_hours": 24.0,
        }
        for i, drug in enumerate(("a", "b"))
    ]
    observed = build_well_mean_frame(rows, np.asarray([[0.0, 2.0], [2.0, 0.0]]), ["g0", "g1"])
    predicted = build_well_mean_frame(
        [{**row, "method": method} for row in rows],
        np.asarray([[1.0, 3.0], [3.0, 1.0]]),
        ["g0", "g1"],
    )
    return predicted, observed


class MeanResponseReportingTests(unittest.TestCase):
    """Exercise artifact gates separately from prediction, pairing and physical-well reporting."""

    def setUp(self):
        """Create tiny complete saved artifacts, with no actual prepared response arrays.

        Returns:
            None: Store a reusable isolated two-task freeze fixture.
        """
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        helper = preparation_fixture.MeanResponseWorkflowTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        self.preparation = helper.settings.model_dump(mode="json")
        self.fitting = _fit_settings().model_dump(mode="json")
        self.input_transform = mlp_input_transform_definition(self.fitting["feature_scale_floor"])
        self.shuffle = MeanResponseShuffleSettings(permutations=7, seed=20261129)
        self.recipe = self.root / "recipe_freeze.json"
        write_json(
            self.recipe,
            {
                "fit_settings": self.fitting,
                "mlp_input_transform": self.input_transform,
                "preparation_settings": self.preparation,
                "shuffle_settings": self.shuffle.model_dump(),
                "design_manifest_sha256": "1" * 64,
                "source_manifest_sha256": "2" * 64,
            },
        )
        self.prepared, self.fits = {}, {}
        for task in reporting.TASKS:
            self.prepared[task] = self.root / task / "prepared"
            self.fits[task] = self.root / task / "fits"
            self._prepared(task)
            for method in (*reporting.NEURAL_METHODS, *reporting.RIDGE_METHODS):
                self._fit(task, method)
            references = {}
            methods = (
                ("no_change", "shared_shift", "known_drug")
                if task == "unseen_line"
                else ("no_change", "shared_shift")
            )
            for method in methods:
                references[method] = self._validation(
                    self.fits[task] / "references" / method, method
                )
            write_json(self.fits[task] / "references/selection_scores.json", references)
        self.frozen = self.root / "frozen"

    def _prepared(self, task):
        """Write metadata and opaque payloads that the freeze may hash but never load.

        Args:
            task (str): Transfer task whose metadata are written.

        Returns:
            None: Persist a complete tiny preparation manifest.
        """
        root = self.prepared[task]
        for child in ("data", "graph", "rewired"):
            (root / child).mkdir(parents=True)
        write_json(
            root / "settings.json",
            {
                "schema_version": "mean_response_workflow_1",
                "task": task,
                "qualification": False,
                "settings": self.preparation,
            },
        )
        write_json(
            root / "data/settings.json",
            {
                "task": task,
                "settings": self.preparation["preparation"],
                "output_gene_ids": ["g0", "g1"],
                "source_identity": {"fixture": "immutable"},
            },
        )
        query = self.root / task / "query.csv"
        pl.DataFrame(
            [
                {
                    "BARCODE_SUB_LIB_ID": f"c-{line}-{plate}-{well}-{cell}",
                    "cell_line": line,
                    "plate": plate,
                    "sample": f"ctrl-{plate}-{well}",
                }
                for line in ("a", "b")
                for plate in ("p0", "p1")
                for well in range(2)
                for cell in range(2)
            ]
        ).write_csv(query)
        write_json(
            root / "input_identities.json",
            {
                "query_controls": {"path": str(query), "sha256": compute_file_sha256(query)},
            },
        )
        write_json(root / "rewire_verification.json", {"changed_fraction": 0.5})
        write_json(root / "timing.json", {"model_fitting_seconds": 0})
        for name in (
            "fingerprints.npz",
            "data/arrays.npz",
            "data/contexts.parquet",
            "graph/graph.npz",
            "rewired/graph.npz",
        ):
            (root / name).write_bytes(f"opaque fixture {task} {name}".encode())
        identities = []
        for split in ("fitting", "validation", "outer"):
            _, observed = _profiles("fixture", split)
            rows = observed.select(WELL_COLUMNS)
            if split != "validation":
                rows = rows.with_columns((pl.col("well_id") + f"-{split}").alias("well_id"))
            identities.append(rows)
        pl.concat(identities).write_parquet(root / "data/rows.parquet")
        for name in ("data/manifest.json", "graph/manifest.json", "rewired/manifest.json"):
            write_json(root / name, {"fixture": name})
        write_json(
            root / "manifest.json",
            {
                "sha256": {
                    str(path.relative_to(root)): compute_file_sha256(path)
                    for path in root.rglob("*")
                    if path.is_file()
                }
            },
        )

    def _validation(self, root, method):
        """Save independently scored tiny validation predictions with RMSE exactly one.

        Args:
            root (Path): Synthetic arm directory.
            method (str): Required method label.

        Returns:
            float: Equal-line primary score.
        """
        root.mkdir(parents=True, exist_ok=True)
        predicted, observed = _profiles(method)
        predicted.write_parquet(root / "validation_predictions.parquet")
        tables = score_mean_change_predictions(predicted, observed)
        for name, table in tables.items():
            table.write_parquet(root / f"validation_{name}.parquet")
        return tables["overall"]["rmse"][0]

    def _fit(self, task, method):
        """Record selected synthetic checkpoint bytes and restored validation evidence.

        Args:
            task (str): Transfer task.
            method (str): Required neural or ridge arm.

        Returns:
            None: Persist one complete synthetic arm.
        """
        root = self.fits[task] / method
        score = self._validation(root, method)
        prepared = self.prepared[task]
        source_paths = {
            "workflow_manifest": "manifest.json",
            "data_manifest": "data/manifest.json",
            "graph_arrays": "rewired/graph.npz" if method == "rewired" else "graph/graph.npz",
            "fingerprints": "fingerprints.npz",
        }
        identity = {
            "task": task,
            "sources": {
                name: compute_file_sha256(prepared / path) for name, path in source_paths.items()
            },
            "prepared_source": {"fixture": "immutable"},
            "output_genes": ["g0", "g1"],
        }
        saved = {"settings": self.fitting, "inputs": identity}
        if method in ("mlp", "mlp_annotations"):
            saved["mlp_input_transform"] = self.input_transform
        if method in reporting.NEURAL_METHODS:
            saved["method"] = method
        else:
            saved["annotations"] = method == "ridge_annotations"
        write_json(root / "settings.json", saved)
        summary = {
            "best_validation_rmse": score,
            "restored_validation_rmse": score,
            "outer_inspected": False,
            "settings_sha256": compute_file_sha256(root / "settings.json"),
        }
        if method in reporting.NEURAL_METHODS:
            (root / "best.pt").write_bytes(b"synthetic selected checkpoint")
            pl.DataFrame({"step": [1, 2, 3]}).write_parquet(root / "training.parquet")
            summary.update(
                {
                    "task": task,
                    "method": method,
                    "best_step": 1,
                    "completed_steps": 3,
                    "stopping_reason": "budget",
                    "best_checkpoint_sha256": compute_file_sha256(root / "best.pt"),
                }
            )
        else:
            (root / "model.npz").write_bytes(b"synthetic selected ridge")
            summary.update(
                {
                    "grid": [
                        {"penalty": penalty, "validation_rmse": score}
                        for penalty in self.fitting["ridge_penalties"]
                    ],
                    "selected_penalty": self.fitting["ridge_penalties"][0],
                    "model_sha256": compute_file_sha256(root / "model.npz"),
                }
            )
        write_json(root / "summary.json", summary)

    def _freeze(self):
        """Invoke the real common gate on the complete synthetic artifact tree.

        Returns:
            dict: Frozen choices and checksums.
        """
        return reporting.freeze_mean_response_choices(
            self.prepared, self.fits, self.recipe, self.frozen
        )

    def test_complete_freeze_uses_fixed_tie_order_and_never_loads_response_arrays(self):
        """Select exact ties by declared order while only hashing opaque response bytes."""
        with mock.patch.object(reporting, "load_mean_response_fitting_inputs") as loader:
            frozen = self._freeze()
        loader.assert_not_called()
        self.assertEqual(frozen["tasks"]["unseen_compound"]["strongest_simple"], "no_change")
        self.assertEqual(frozen["tasks"]["unseen_line"]["strongest_simple"], "no_change")
        self.assertNotIn("known_drug", frozen["tasks"]["unseen_compound"]["methods"])
        self.assertIn("known_drug", frozen["tasks"]["unseen_line"]["methods"])
        self.assertFalse(frozen["outer_scored"])
        self.assertEqual(frozen["sha256"][str(self.recipe)], compute_file_sha256(self.recipe))
        self.assertIn(str(self.prepared["unseen_line"] / "data/arrays.npz"), frozen["sha256"])
        self.assertTrue((self.frozen / "choices.json").is_file())

    def test_incomplete_second_task_blocks_common_freeze_without_output(self):
        """Require both completed tasks before publishing any choices marker."""
        (self.fits["unseen_line"] / "rewired/best.pt").unlink()
        with self.assertRaises(FileNotFoundError):
            self._freeze()
        self.assertFalse(self.frozen.exists())

    def test_corrected_transform_definition_is_required_in_recipe(self):
        """Reject missing or unsupported transform definitions before accepting any fit."""
        original = json.loads(self.recipe.read_text())
        for replacement in (None, {}, {"version": "legacy_raw_inputs"}):
            with self.subTest(replacement=replacement):
                recipe = dict(original)
                if replacement is None:
                    del recipe["mlp_input_transform"]
                else:
                    recipe["mlp_input_transform"] = replacement
                write_json(self.recipe, recipe)
                with self.assertRaisesRegex(ValueError, "exact corrected MLP input transform"):
                    self._freeze()
                self.assertFalse(self.frozen.exists())

    def test_each_mlp_requires_the_corrected_transform_without_legacy_fallback(self):
        """Reject legacy or changed transform metadata despite valid updated file hashes."""
        for task in reporting.TASKS:
            for method in ("mlp", "mlp_annotations"):
                root = self.fits[task] / method
                original = json.loads((root / "settings.json").read_text())
                summary = json.loads((root / "summary.json").read_text())
                for replacement in (None, {"version": "legacy_raw_inputs"}):
                    with self.subTest(task=task, method=method, replacement=replacement):
                        saved = dict(original)
                        if replacement is None:
                            del saved["mlp_input_transform"]
                        else:
                            saved["mlp_input_transform"] = replacement
                        write_json(root / "settings.json", saved)
                        write_json(
                            root / "summary.json",
                            {
                                **summary,
                                "settings_sha256": compute_file_sha256(root / "settings.json"),
                            },
                        )
                        with self.assertRaisesRegex(
                            ValueError, "exact corrected MLP input transform"
                        ):
                            self._freeze()
                        self.assertFalse(self.frozen.exists())
                write_json(root / "settings.json", original)
                write_json(root / "summary.json", summary)

    def test_fresh_fit_roots_can_reuse_unchanged_prepared_roots_and_artifact_bytes(self):
        """Bind copied fits independently of their unchanged preparation directory location."""
        original_prepared = dict(self.prepared)
        original_fits = dict(self.fits)
        for task in reporting.TASKS:
            self.fits[task] = self.root / "replacement" / task / "fits"
            shutil.copytree(original_fits[task], self.fits[task])
        choices = self._freeze()
        for task in reporting.TASKS:
            self.assertEqual(
                choices["tasks"][task]["prepared"]["root"], str(original_prepared[task])
            )
            self.assertEqual(choices["tasks"][task]["fit_root"], str(self.fits[task]))
            for method in ("graph", "nodewise", "rewired", *reporting.RIDGE_METHODS):
                settings = self.fits[task] / method / "settings.json"
                self.assertNotIn("mlp_input_transform", json.loads(settings.read_text()))
                self.assertEqual(
                    compute_file_sha256(settings),
                    compute_file_sha256(original_fits[task] / method / "settings.json"),
                )

    def test_missing_restoration_and_outer_inspection_are_rejected(self):
        """Reject missing restoration, score mismatch and already released fitting evidence."""
        path = self.fits["unseen_compound"] / "graph/summary.json"
        original = json.loads(path.read_text())
        for change in ({"restored_validation_rmse": 2.0}, {"outer_inspected": True}):
            with self.subTest(change=change):
                write_json(path, {**original, **change})
                with self.assertRaises(ValueError):
                    self._freeze()
                self.assertFalse(self.frozen.exists())
        missing = dict(original)
        del missing["restored_validation_rmse"]
        write_json(path, missing)
        with self.assertRaises(KeyError):
            self._freeze()

    def test_inconsistent_saved_validation_hierarchy_is_rejected(self):
        """Independently reconstruct validation weighting before trusting its summary."""
        path = self.fits["unseen_compound"] / "ridge/validation_overall.parquet"
        pl.read_parquet(path).with_columns(pl.lit(0.0).alias("rmse")).write_parquet(path)
        with self.assertRaisesRegex(ValueError, "hierarchical"):
            self._freeze()

    def test_consistently_truncated_or_relabelled_arms_fail_prepared_validation_axis(self):
        """Reject shared selection support errors even when all methods agree exactly."""
        task = "unseen_line"
        roots = {
            method: self.fits[task] / method
            for method in (*reporting.NEURAL_METHODS, *reporting.RIDGE_METHODS)
        }
        roots.update(
            {
                method: self.fits[task] / "references" / method
                for method in ("no_change", "shared_shift", "known_drug")
            }
        )
        for alteration in ("truncate", "relabel"):
            with self.subTest(alteration=alteration):
                for method, root in roots.items():
                    predicted, observed = _profiles(method)
                    if alteration == "truncate":
                        predicted, observed = predicted.head(1), observed.head(1)
                    else:
                        change = (pl.col("well_id") + "-incorrect").alias("well_id")
                        predicted, observed = (
                            predicted.with_columns(change),
                            observed.with_columns(change),
                        )
                    predicted.write_parquet(root / "validation_predictions.parquet")
                    for name, table in score_mean_change_predictions(predicted, observed).items():
                        table.write_parquet(root / f"validation_{name}.parquet")
                with (
                    mock.patch.object(reporting, "load_mean_response_fitting_inputs") as loader,
                    self.assertRaisesRegex(ValueError, "exact prepared validation axis"),
                ):
                    self._freeze()
                loader.assert_not_called()
                self.assertFalse(self.frozen.exists())

    def test_validation_gene_order_and_recorded_fit_settings_are_exact(self):
        """Reject reordered response genes and independently rehashed recipe changes."""
        root = self.fits["unseen_compound"] / "mlp"
        path = root / "validation_predictions.parquet"
        predictions = pl.read_parquet(path)
        predictions.select(*WELL_COLUMNS, "method", "g1", "g0").write_parquet(path)
        with self.assertRaisesRegex(ValueError, "identities"):
            self._freeze()
        predictions.write_parquet(path)
        settings = json.loads((root / "settings.json").read_text())
        settings["settings"]["seed"] += 1
        write_json(root / "settings.json", settings)
        summary = json.loads((root / "summary.json").read_text())
        summary["settings_sha256"] = compute_file_sha256(root / "settings.json")
        write_json(root / "summary.json", summary)
        with self.assertRaisesRegex(ValueError, "recipe"):
            self._freeze()

    def test_lowest_eligible_reference_is_chosen_from_validation_only(self):
        """Permit known-drug selection only for the line task when it wins validation."""
        root = self.fits["unseen_line"] / "references/known_drug"
        _, observed = _profiles("known_drug")
        predicted = observed.select(*WELL_COLUMNS, pl.lit("known_drug").alias("method"), "g0", "g1")
        predicted.write_parquet(root / "validation_predictions.parquet")
        for name, table in score_mean_change_predictions(predicted, observed).items():
            table.write_parquet(root / f"validation_{name}.parquet")
        selection = self.fits["unseen_line"] / "references/selection_scores.json"
        values = json.loads(selection.read_text())
        values["known_drug"] = 0.0
        write_json(selection, values)
        choices = self._freeze()
        self.assertEqual(choices["tasks"]["unseen_line"]["strongest_simple"], "known_drug")
        self.assertEqual(choices["tasks"]["unseen_compound"]["strongest_simple"], "no_change")

    def test_invalid_fit_or_missing_evaluation_settings_cannot_freeze(self):
        """Require valid fitting settings and complete evaluation controls."""
        original = json.loads(self.recipe.read_text())
        invalid_fit = {**original["fit_settings"], "steps": 0}
        write_json(self.recipe, {**original, "fit_settings": invalid_fit})
        with self.assertRaisesRegex(ValueError, "steps"):
            self._freeze()
        missing = dict(original)
        del missing["shuffle_settings"]
        write_json(self.recipe, missing)
        with self.assertRaises(KeyError):
            self._freeze()
        self.assertFalse(self.frozen.exists())

    def test_changed_second_task_checkpoint_fails_before_any_outer_loader(self):
        """Check all second-task hashes before loading the first outer partition."""
        self._freeze()
        (self.fits["unseen_line"] / "mlp/best.pt").write_bytes(b"changed after freezing")
        with (
            mock.patch.object(reporting, "load_mean_response_fitting_inputs") as loader,
            self.assertRaisesRegex(ValueError, "checksum"),
        ):
            reporting.evaluate_mean_response_choices(
                self.frozen, self.root / "report", "cpu", self.shuffle
            )
        loader.assert_not_called()
        self.assertFalse((self.root / "report").exists())

    def test_missing_hash_or_changed_shuffle_fails_before_outer_loading(self):
        """Reject truncated integrity coverage and changed saved-result controls."""
        self._freeze()
        with mock.patch.object(reporting, "load_mean_response_fitting_inputs") as loader:
            with self.assertRaisesRegex(ValueError, "controls"):
                reporting.evaluate_mean_response_choices(
                    self.frozen,
                    self.root / "report",
                    "cpu",
                    MeanResponseShuffleSettings(permutations=8, seed=self.shuffle.seed),
                )
            choices = json.loads((self.frozen / "choices.json").read_text())
            del choices["sha256"][str(self.fits["unseen_line"] / "ridge/model.npz")]
            write_json(self.frozen / "choices.json", choices)
            with self.assertRaisesRegex(ValueError, "exactly every"):
                reporting.evaluate_mean_response_choices(
                    self.frozen, self.root / "report", "cpu", self.shuffle
                )
        loader.assert_not_called()
        self.assertFalse((self.root / "report").exists())

    def _outer_inputs(self):
        """Build a tiny two-plate panel with shared physical wells and condition repeats.

        Returns:
            SimpleNamespace: Synthetic row metadata and observed change arrays.
        """
        rows, values = [], []
        for line_index, line in enumerate(("a", "b")):
            for plate_index, plate in enumerate(("p0", "p1")):
                for drug_index, drug in enumerate(("x", "y")):
                    for repeat in range(2):
                        sample = f"{plate}-{drug}-{repeat}"
                        rows.append(
                            {
                                "well_id": f"{sample}|{line}",
                                "cell_line": line,
                                "lineage": "lineage",
                                "split": "outer",
                                "plate": plate,
                                "drug": drug,
                                "dose_um": 5.0,
                                "exposure_hours": 24.0,
                                "sample": sample,
                                "related_group": "shared-origin",
                                "context_index": 2 * line_index + plate_index,
                                "stored_treated_cells": 2,
                            }
                        )
                        values.append([2.0 * drug_index + repeat, 2.0 * (1 - drug_index) + repeat])
        return SimpleNamespace(
            data=SimpleNamespace(
                rows=pl.DataFrame(rows),
                target_change=np.asarray(values),
                output_gene_ids=["g0", "g1"],
            ),
            graph=SimpleNamespace(audit={"fixture": True}),
        )

    def test_task_specific_shuffle_streams_are_bound_and_dispatched(self):
        """Preserve distinct task streams and reject an altered stream before scoring."""
        streams = {
            task: MeanResponseShuffleSettings(permutations=7, seed=index + 20)
            for index, task in enumerate(reporting.TASKS)
        }
        recipe = json.loads(self.recipe.read_text())
        recipe["shuffle_settings"] = {
            task: settings.model_dump() for task, settings in streams.items()
        }
        write_json(self.recipe, recipe)
        self._freeze()
        with mock.patch.object(
            reporting, "_evaluate_task", return_value={"support": {"plates": ["p0", "p1"]}}
        ) as score:
            report = reporting.evaluate_mean_response_choices(
                self.frozen, self.root / "report", "cpu", streams
            )
            self.assertEqual(report["shuffle_settings"], recipe["shuffle_settings"])
            self.assertEqual([call.args[-1].seed for call in score.call_args_list], [20, 21])
            score.reset_mock()
            altered = {
                **streams,
                "unseen_line": MeanResponseShuffleSettings(permutations=7, seed=22),
            }
            with self.assertRaisesRegex(ValueError, "controls"):
                reporting.evaluate_mean_response_choices(
                    self.frozen, self.root / "bad_report", "cpu", altered
                )
            score.assert_not_called()

    def test_saved_result_report_preserves_support_broadcasting_pairing_and_limits(self):
        """Exercise the complete reporting path using raw synthetic predictor substitutes."""
        self._freeze()
        inputs = self._outer_inputs()
        recorded_indices = []

        def predict(model, data, method, indices, **kwargs):
            recorded_indices.append(indices.tolist())
            return data.data.target_change[indices]

        def ridge(root, data, indices):
            recorded_indices.append(indices.tolist())
            return data.data.target_change[indices]

        def frames(data, indices, values, method):
            rows = data.data.rows[indices.tolist()].select(WELL_COLUMNS).to_dicts()
            return (
                build_well_mean_frame(
                    [{**row, "method": method} for row in rows], values, ["g0", "g1"]
                ),
                build_well_mean_frame(rows, data.data.target_change[indices], ["g0", "g1"]),
            )

        reference = {
            "no_change": np.zeros_like(inputs.data.target_change),
            "shared_shift": np.ones_like(inputs.data.target_change),
            "known_drug": inputs.data.target_change.copy(),
        }
        with (
            mock.patch.object(reporting, "load_mean_response_fitting_inputs", return_value=inputs),
            mock.patch.object(
                reporting,
                "restore_mean_response_model",
                side_effect=lambda root, data, device: (object(), root.name, _fit_settings()),
            ),
            mock.patch.object(reporting, "predict_mean_response", side_effect=predict),
            mock.patch.object(reporting, "predict_mean_response_ridge", side_effect=ridge),
            mock.patch.object(
                reporting, "simple_mean_response_predictions", return_value=reference
            ),
            mock.patch.object(reporting, "mean_response_profile_frames", side_effect=frames),
        ):
            summary = reporting.evaluate_mean_response_choices(
                self.frozen, self.root / "report", "cpu", self.shuffle
            )
        self.assertTrue(summary["complete"])
        self.assertEqual(len(recorded_indices), 14)
        self.assertTrue(all(indices == list(range(0, 16, 2)) for indices in recorded_indices))
        self.assertTrue(summary["limitations"]["previously_inspected"])
        self.assertIsNone(summary["limitations"]["confidence_intervals"])
        self.assertFalse(summary["limitations"]["cell_bootstrap"])
        self.assertEqual(summary["limitations"]["physical_plate_count"], 2)
        task = summary["tasks"]["unseen_line"]
        self.assertEqual(task["support"]["populations"], 16)
        self.assertEqual(task["support"]["physical_treated_wells"], 8)
        self.assertEqual(task["support"]["physical_control_wells"], 4)
        self.assertEqual(task["support"]["query_control_cells"], 16)
        self.assertEqual(task["repeat_agreement"]["pairs"], 24)
        self.assertEqual(task["repeat_agreement"]["within_plate_pairs"], 8)
        self.assertEqual(task["repeat_agreement"]["across_plate_pairs"], 16)
        self.assertEqual(task["repeat_agreement"]["shared_control_reference_pairs"], 8)
        zero = next(row for row in task["overall"] if row["method"] == "no_change")
        self.assertIsNone(zero["pearson"])
        self.assertEqual(zero["pearson_defined"], 0)
        self.assertTrue(
            any(row["contrast"] == "graph_vs_nodewise" for row in task["paired_overall"])
        )
        root = self.root / "report/unseen_line"
        observed = pl.read_parquet(root / "observed.parquet")
        self.assertEqual(observed.columns, [*WELL_COLUMNS, "g0", "g1"])
        prediction = pl.read_parquet(root / "predictions.parquet")
        self.assertEqual(
            prediction.filter(pl.col("method") == "graph")["g0"][:2].to_list(), [0.0, 0.0]
        )
        mappings = pl.read_parquet(root / "shuffle_mappings.parquet")
        left = mappings.filter(pl.col("cell_line") == "a").drop("cell_line")
        right = mappings.filter(pl.col("cell_line") == "b").drop("cell_line")
        self.assertTrue(left.equals(right))
        self.assertEqual(pl.read_parquet(root / "shuffle_permutations.parquet").height, 10 * 7)
        self.assertEqual(
            json.loads((self.root / "report/summary.json").read_text())["tasks"]["unseen_line"][
                "support"
            ]["populations"],
            16,
        )

    def test_repeat_reporting_handles_missing_repeats_and_undefined_correlations(self):
        """Retain empty repeat support and constant-profile nulls without cell resampling."""
        inputs = self._outer_inputs()
        rows = inputs.data.rows.head(2)
        observed = build_well_mean_frame(
            rows.select(WELL_COLUMNS).to_dicts(), np.ones((2, 2)), ["g0", "g1"]
        )
        pairs, summary = reporting._repeat_agreement(observed, rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(summary["pearson_defined_pairs"], 0)
        self.assertIsNone(summary["mean_pair_pearson"])
        self.assertEqual(summary["mean_pair_rmse"], 0.0)
        pairs, summary = reporting._repeat_agreement(observed.head(1), rows.head(1))
        self.assertEqual(len(pairs), 0)
        self.assertEqual(summary["pairs"], 0)
        self.assertIsNone(summary["mean_pair_rmse"])


if __name__ == "__main__":
    unittest.main()
