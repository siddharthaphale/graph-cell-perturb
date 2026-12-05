"""Check seed routing, frozen data receipts and staged benchmark orchestration."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from test_mean_response_training import _fit_settings

from graphperturb.data_loaders.source_files import TAHOE_REVISION
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.workflows import generalisation_benchmark as benchmark


class GeneralisationWorkflowTests(unittest.TestCase):
    """Exercise control flow with tiny metadata and replace only expensive workflows."""

    def setUp(self):
        """Create an independent output directory for each correctness check.

        Returns:
            None: Initialize local paths and a minimal command context.
        """
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        registry = self.root / "registry.json"
        registry.write_text("{}")
        self.context = SimpleNamespace(
            output=self.root / "run",
            device="cuda:0",
            stage="run",
            seed=None,
            settings={
                "paths": {
                    "registry": str(registry),
                    "prepared": str(self.root / "prepared"),
                    "original_design": str(self.root / "original"),
                }
            },
            path=Path,
        )
        self.context.begin = lambda: self.context.output.mkdir(parents=True)

    def test_check_verifies_temporary_splits_without_creating_persistent_outputs(self):
        """Keep configuration checking read-only while validating the frozen holdout design.

        Returns:
            None: Verify seed overrides do not become shared split-cache settings.
        """
        paths = self.context.settings["paths"]
        paths["frozen_design"] = str(self.root / "repeated_holdouts.json")
        paths["membership_cache"] = str(self.root / "membership_cache")
        repetition_settings = {
            "repetitions": 2,
            "master_seed": 31,
            "compound_groups": {"fitting": 2, "validation": 1, "outer": 1},
            "origin_groups": {"fitting": 2, "validation": 1, "outer": 1},
            "query_cells_per_well": 2,
            "control_wells_per_context": 2,
            "prediction_permutations": 5,
        }
        self.context.settings.update(
            repetitions=repetition_settings,
            preparation={},
            fit=_fit_settings().model_dump(),
            summary={"expected_repetitions": 2, "confidence_level": 0.95},
        )
        self.context.stage = "check"
        self.context.seed = 42
        with (
            mock.patch.object(
                benchmark.MeanResponsePreparationWorkflowSettings,
                "model_validate",
                return_value=object(),
            ),
            mock.patch.object(
                benchmark,
                "materialize_frozen_mean_response_repetitions",
                return_value={"settings": repetition_settings},
            ) as materialize,
            redirect_stdout(io.StringIO()) as printed,
        ):
            benchmark.run(self.context)
        materialize.assert_called_once_with(
            Path(paths["original_design"]), Path(paths["frozen_design"])
        )
        self.assertEqual(json.loads(printed.getvalue())["optimization_seed_override"], 42)
        self.assertFalse(self.context.output.exists())
        self.assertFalse(Path(paths["membership_cache"]).exists())
        self.assertNotIn("optimization_seed", repetition_settings)

    def test_fitting_creates_recipes_and_routes_identical_seed_to_all_arms(self):
        """Each task and method receives its repetition's fixed optimisation seed.

        Returns:
            None: Verify recipe creation precedes fitting and ridge uses CPU.
        """
        design = {"settings": {"prediction_permutations": 7}, "repetitions": []}
        for number in range(2):
            design["repetitions"].append(
                {
                    "directory": f"repetition_{number + 1:03}",
                    "seeds": {
                        "optimization": {"seed": 101 + number},
                        "prediction_permutations": {
                            task: {"seed": 201 + number} for task in benchmark.TASKS
                        },
                    },
                    "artifact_sha256": {"split_assignments.json": "a" * 64},
                }
            )
        fitting = _fit_settings()
        preparation = SimpleNamespace(model_dump=lambda **_: {"fixture": True})
        calls = []

        def fit(prepared, output, method, settings, *, device):
            """Inspect the saved recipe at the exact model-allocation boundary.

            Args:
                prepared (Path): Prepared task directory.
                output (Path): Model destination.
                method (str): Predictor identity.
                settings (MeanResponseFitSettings): Shared numerical settings.
                device (str): Selected backend.

            Returns:
                None: Record the workflow invocation.
            """
            repetition = output.parent.parent.name
            recipe = json.loads(
                (self.context.output / "recipes" / f"{repetition}.json").read_text()
            )
            self.assertEqual(recipe["fit_settings"]["seed"], settings.seed)
            calls.append((repetition, prepared.name, method, settings.seed, device))

        with (
            mock.patch.object(benchmark, "run_mean_response_fit", side_effect=fit),
            mock.patch.object(benchmark, "run_mean_response_references") as references,
        ):
            benchmark._fit(self.context, design, preparation, fitting)
        self.assertEqual(references.call_count, 4)
        methods = (*benchmark.RIDGE_METHODS, *benchmark.NEURAL_METHODS)
        self.assertEqual(len(calls), 4 * len(methods))
        for repetition, task, method, seed, device in calls:
            self.assertIn(task, benchmark.TASKS)
            self.assertEqual(seed, 100 + int(repetition.rsplit("_", 1)[1]))
            self.assertEqual(device, "cpu" if method in benchmark.RIDGE_METHODS else "cuda:0")
        self.assertEqual(fitting, _fit_settings())

    def test_outer_evaluation_follows_complete_freeze_and_stops_on_failure(self):
        """No outer evaluation or summary is attempted after a failed common freeze.

        Returns:
            None: Assert stage ordering on successful and failed frozen selection.
        """
        for fail in (False, True):
            with self.subTest(failed_freeze=fail):
                self.context.output = self.root / str(fail)
                events = []

                def freeze(*_, recorded=events, should_fail=fail):
                    """Record the release boundary and optionally reject it.

                    Args:
                        *_ (object): Workflow context and design arguments.
                        recorded (list): Stage records for this fixture.
                        should_fail (bool): Whether to reject frozen choices.

                    Returns:
                        None: Complete the fixture release or raise a mismatch.
                    """
                    recorded.append("freeze")
                    if should_fail:
                        raise ValueError("incomplete frozen choices")

                summary = SimpleNamespace(model_dump=lambda **_: {"expected_repetitions": 2})
                with (
                    mock.patch.object(
                        benchmark, "validate", return_value=(object(), object(), object(), summary)
                    ),
                    mock.patch.object(
                        benchmark, "freeze_mean_response_repetitions", return_value={}
                    ),
                    mock.patch.object(
                        benchmark,
                        "_prepare",
                        side_effect=lambda *_, recorded=events: recorded.append("prepare"),
                    ),
                    mock.patch.object(
                        benchmark,
                        "_fit",
                        side_effect=lambda *_, recorded=events: recorded.append("fit"),
                    ),
                    mock.patch.object(benchmark, "_freeze", side_effect=freeze),
                    mock.patch.object(
                        benchmark,
                        "evaluate_mean_response_repetition_choices",
                        side_effect=lambda *_, recorded=events: recorded.append("evaluate"),
                    ),
                    mock.patch.object(
                        benchmark,
                        "summarize",
                        side_effect=lambda *_, recorded=events: recorded.append("summarize"),
                    ),
                ):
                    if fail:
                        with self.assertRaisesRegex(ValueError, "incomplete"):
                            benchmark.run(self.context)
                    else:
                        benchmark.run(self.context)
                self.assertEqual(
                    events,
                    ["prepare", "fit", "freeze"] + ([] if fail else ["evaluate", "summarize"]),
                )

    def test_extraction_receipt_binds_semantic_source_and_output_bytes(self):
        """Reject either a substituted source revision or altered expression bytes.

        Returns:
            None: Check the receipt before any preparation function can read expression.
        """
        cohort = self.root / "original"
        cohort.mkdir()
        paths = self.context.settings["paths"]
        for name in ("selected_cells", "gene_metadata", "shard_index", "extraction"):
            path = self.root / f"{name}.parquet"
            path.write_bytes(name.encode())
            paths[name] = str(path)
        frozen = {
            "source_revision": TAHOE_REVISION,
            "artifact_sha256": {
                "selected_cells.parquet": compute_file_sha256(paths["selected_cells"])
            },
            "source_file_sha256": {
                f"{name}.parquet": compute_file_sha256(paths[name])
                for name in ("gene_metadata", "shard_index")
            },
        }
        frozen_path = cohort / "cohort.json"
        frozen_path.write_text(json.dumps(frozen))
        receipt = {
            "schema_version": "frozen_development_extraction_1",
            "frozen_manifest_sha256": compute_file_sha256(frozen_path),
            "source_provenance": {"revision": TAHOE_REVISION},
            "cells_sha256": compute_file_sha256(paths["extraction"]),
            **{
                f"{name}_sha256": compute_file_sha256(paths[name])
                for name in ("selected_cells", "gene_metadata", "shard_index")
            },
        }
        receipt_path = self.root / "extraction_manifest.json"
        paths["extraction_manifest"] = str(receipt_path)
        receipt_path.write_text(json.dumps(receipt))
        self.assertEqual(benchmark._extraction_digest(self.context), receipt["cells_sha256"])
        wrong = {**receipt, "source_provenance": {"revision": "different-release"}}
        receipt_path.write_text(json.dumps(wrong))
        with self.assertRaisesRegex(ValueError, "source release"):
            benchmark._extraction_digest(self.context)
        receipt_path.write_text(json.dumps(receipt))
        Path(paths["extraction"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed after"):
            benchmark._extraction_digest(self.context)
