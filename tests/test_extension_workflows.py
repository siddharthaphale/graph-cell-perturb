"""Check portable experiment matrices and validation-only selection boundaries."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from graphperturb.data_loaders.compound_generalisation import ExtensionReleasePlan
from graphperturb.utils.experiment import ExperimentContext, load_comparison, load_experiment
from graphperturb.workflows import compound_generalisation, fresh_evaluation, paired_evaluation
from graphperturb.workflows.extension_fitting import jobs_from_settings
from graphperturb.workflows.reference_selection import ReferenceSelectionSettings, candidate_records


class ExtensionWorkflowTests(unittest.TestCase):
    """Protect matrix completeness, independent randomness and reference selection."""

    def test_seed_override_preserves_information_controls_and_paired_design(self):
        """CLI optimization overrides preserve every non-optimization random stream."""
        baseline = load_experiment("training_coverage", [])
        original = jobs_from_settings(baseline)
        configured = deepcopy(baseline.settings)
        overridden = load_experiment("training_coverage", ["--seed", "77"])
        changed = jobs_from_settings(overridden)
        self.assertEqual(len(original), 126)
        self.assertEqual(len(changed), len(original))
        self.assertEqual(baseline.settings, configured)
        seed_mapping = {}
        for first, second in zip(original, changed, strict=True):
            self.assertEqual(first["id"], second["id"])
            self.assertEqual(first["information"], second["information"])
            old, new = first["settings"]["seed"], second["settings"]["seed"]
            if old in seed_mapping:
                self.assertEqual(seed_mapping[old], new)
            seed_mapping[old] = new
            self.assertEqual(
                {k: v for k, v in first["settings"].items() if k != "seed"},
                {k: v for k, v in second["settings"].items() if k != "seed"},
            )
        self.assertEqual(seed_mapping, {42: 77})
        self.assertEqual(jobs_from_settings(overridden), changed)

    def test_repeat_budget_expands_neural_fits_but_not_deterministic_ridge(self):
        """One and two repeats retain complete paired interventions and eligible references."""
        for repeats, expected in ((1, 36), (2, 60)):
            with self.subTest(repeats=repeats):
                context = load_experiment("compound_generalisation", ["--repeats", str(repeats)])
                jobs = jobs_from_settings(context)
                self.assertEqual(len(jobs), expected)
                self.assertEqual(sum(job["family"] == "ridge" for job in jobs), 12)
                for candidate in context.settings["reference_selection"]["eligible_primary"]:
                    if candidate["family"] == "mlp":
                        self.assertEqual(candidate["seed_indices"], list(range(1, repeats + 1)))

    def test_repeat_count_preserves_control_streams_and_uses_configured_optimizer_seed(self):
        """An added paired fit changes initialization without resampling the interventions."""
        from graphperturb.configuration.tahoe_extensions import resolve_settings

        single = resolve_settings("information_ablation", {"seed": 42})
        double = resolve_settings("information_ablation", {"seed": 42, "repeats": 2})
        self.assertEqual(single["evaluation"], double["evaluation"])
        jobs = {job["id"]: job for job in double["jobs"]}
        for first in single["jobs"]:
            self.assertEqual(first, jobs[first["id"]])
            self.assertEqual(first["settings"]["seed"], 42)
            if first["family"] != "ridge":
                second = jobs[first["id"].removesuffix("seed_1") + "seed_2"]
                self.assertEqual(second["settings"]["seed"], 43)
                self.assertEqual(first["information"], second["information"])

    def test_single_repeat_has_no_estimated_optimizer_spread(self):
        """A single fit has no sample SD; two fits retain descriptive paired variation."""
        single = paired_evaluation.summarize_values([2.0], 1)
        double = paired_evaluation.summarize_values([1.0, 3.0], 2)
        self.assertIsNone(single["sd"])
        self.assertEqual(single["mean"], 2.0)
        self.assertAlmostEqual(double["sd"], 2**0.5)
        self.assertNotIn("ci", double)
        with self.assertRaises(ValueError):
            paired_evaluation.summarize_values([2.0], 2)

    def test_every_fresh_contrast_resolves_configured_jobs(self):
        """All covariance-preserving contrasts have every paired source model available."""
        for experiment in ("compound_generalisation", "training_coverage"):
            context = load_experiment(experiment, [])
            jobs = {job["id"] for job in jobs_from_settings(context)}
            curves = {key.split("/")[1] for key in context.settings["preparations"]}
            specifications = [
                spec
                for spec in fresh_evaluation.contrast_specifications(context.settings["repeats"])
                if all(term[0] in curves for term in spec["terms"])
            ]
            self.assertEqual(sum(spec["primary"] for spec in specifications), 1)
            for spec in specifications:
                for orientation in (0, 1):
                    for seed in range(1, spec["seeds"] + 1):
                        for curve, family, arm, _ in spec["terms"]:
                            self.assertIn(
                                f"swap_{orientation}/{curve}/{family}/{arm}/seed_{seed}", jobs
                            )

    def test_inspected_information_matrix_covers_every_declared_paired_contrast(self):
        """Two paired fits cover every configured information and graph intervention."""
        context = load_experiment("information_ablation", ["--repeats", "2"])
        jobs = jobs_from_settings(context)
        self.assertEqual(len(jobs), 68)
        identities = {job["id"] for job in jobs}
        for task in ("unseen_compound", "unseen_line"):
            references = {
                f"{task}/reference/{name}" for name in ("no_change", "shared_shift", "known_drug")
            }
            choices = [{"selected": f"{task}/reference/no_change"} for _ in range(2)]
            for specification in paired_evaluation.contrast_specs(task, choices):
                for component in specification["components"]:
                    self.assertIn(component["method"], identities | references)

    def test_reference_selection_averages_all_mlp_seeds_and_retains_fixed_ties(self):
        """A fortunate single seed cannot beat a lower mean validation reference."""
        context = load_experiment("compound_generalisation", ["--repeats", "2"])
        jobs = jobs_from_settings(context)
        plan = ExtensionReleasePlan(
            schema_version="extension_release_plan_1",
            status="frozen_before_fitting",
            cohort_manifest_sha256="0" * 64,
            sealed_outer_sha256="0" * 64,
            source_sha256={"source.py": "0" * 64},
            preparation_manifest_sha256={key: "0" * 64 for key in context.settings["preparations"]},
            jobs=[
                {key: job[key] for key in ("id", "prepared", "method", "settings", "information")}
                for job in jobs
            ],
            evaluation=context.settings["evaluation"],
        )
        settings = ReferenceSelectionSettings.model_validate(
            context.settings["reference_selection"]
        )
        scores = {job.id: 2.0 for job in plan.jobs}
        tied = candidate_records(
            plan,
            "swap_0/primary",
            settings,
            scores,
            {"no_change": 2.0, "pooled_training_mean": 2.0},
        )
        self.assertEqual(
            min(tied, key=lambda row: row["mean_validation_rmse"])["id"], "reference/no_change"
        )
        for seed, value in enumerate((0.1, 4.1), 1):
            scores[f"swap_0/primary/mlp/state_present_targets_present/seed_{seed}"] = value
        records = candidate_records(
            plan,
            "swap_0/primary",
            settings,
            scores,
            {"no_change": 2.0, "pooled_training_mean": 2.0},
        )
        winner = min(records, key=lambda row: row["mean_validation_rmse"])
        self.assertEqual(winner["id"], "reference/no_change")
        self.assertFalse(any("null" in row["id"] for row in records))

    def test_evaluation_cannot_open_queries_before_complete_fit_verification(self):
        """An absent or altered release fails before any held preparation is loaded."""
        context = load_experiment("compound_generalisation", [])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            context.output = root
            (root / "reference_selection.json").write_text("{}\n")
            from graphperturb.utils.artifacts import compute_file_sha256

            envelope = {
                "plan_sha256": "0" * 64,
                "release_sha256": "0" * 64,
                "reference_selection_sha256": compute_file_sha256(
                    root / "reference_selection.json"
                ),
                "queries": {},
            }
            (root / "release_complete.json").write_text(json.dumps(envelope))
            with (
                patch.object(
                    compound_generalisation,
                    "verify_extension_release",
                    side_effect=ValueError("incomplete"),
                ),
                patch.object(compound_generalisation, "load_mean_response_fitting_inputs") as load,
            ):
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    compound_generalisation.evaluate(context, jobs_from_settings(context))
                load.assert_not_called()
                self.assertFalse((root / "evaluation").exists())

    def test_existing_output_rejects_settings_changes(self):
        """Output continuation requires an exact matching experiment and configuration."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            context = ExperimentContext(
                "example",
                root / "example.yaml",
                {"runtime": {"device": "cpu"}},
                None,
                "fit",
                root / "result",
            )
            context.begin()
            context.settings["changed"] = True
            with self.assertRaises(FileExistsError):
                context.begin()


class ExperimentCommandTests(unittest.TestCase):
    """Check predictable paths and artifact-free command-line validation."""

    def test_default_and_override_outputs_resolve_beside_configuration(self):
        """Legacy resolved settings retain configuration-relative path semantics."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = root / "settings" / "custom.yaml"
            config.parent.mkdir()
            config.write_text("runtime:\n  output_root: ../outputs\n  device: cpu\n")
            with patch(
                "graphperturb.utils.configuration_io.read_experiment_configuration",
                side_effect=lambda *args, **kwargs: {
                    "runtime": {"output_root": "../outputs", "device": "cpu"}
                },
            ):
                configured = load_experiment("example", ["--config", str(config)])
                seeded = load_experiment("example", ["--config", str(config), "--seed", "42"])
            self.assertIsNone(configured.seed)
            self.assertEqual(configured.output, root / "outputs" / "custom" / "configured")
            self.assertEqual(seeded.output, root / "outputs" / "custom" / "seed42")
            self.assertEqual(seeded.path("../input.parquet"), root / "input.parquet")
            self.assertFalse((root / "outputs").exists())

    def test_help_and_rejected_flags_do_not_load_configuration(self):
        """Help documents supported overrides and invalid argument combinations fail early."""
        import contextlib
        import io

        with patch("graphperturb.utils.configuration_io.read_configuration") as read:
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), self.assertRaises(SystemExit) as raised:
                load_experiment("example", ["--help"], allow_resume=False)
            self.assertEqual(raised.exception.code, 0)
            for flag in ("--device", "--output", "--repeats"):
                self.assertIn(flag, stream.getvalue())
            for flag in ("--model", "--resume"):
                self.assertNotIn(flag, stream.getvalue())
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    load_experiment("example", [flag, "unused"], allow_resume=False)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                load_experiment("example", ["--seed", "-1"])
            for arguments in (
                ["--repeats", "0"],
                ["--repeats", "-1"],
            ):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    load_experiment("example", arguments)
            read.assert_not_called()

    def test_copied_compact_yaml_keeps_repository_inputs_and_explicit_runtime(self):
        """Moving an editable YAML cannot silently move its frozen cohort inputs."""
        from graphperturb.utils.paths import PROJECT_ROOT

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = root / "custom.yaml"
            config.write_text("seed: 42\nrepeats: 1\n")
            context = load_experiment(
                "information_ablation",
                ["--config", str(config), "--device", "cpu", "--output", str(root / "output")],
            )
            self.assertEqual(context.output, root / "output")
            self.assertEqual(context.settings["runtime"]["device"], "cpu")
            self.assertEqual(
                Path(context.settings["paths"]["prepared"]["unseen_compound"]),
                PROJECT_ROOT / "data/prepared/repeated_holdouts/repetition_001/unseen_compound",
            )
            self.assertFalse(context.output.exists())

    def test_grouped_commands_preserve_each_experiments_configuration_and_seed(self):
        """A family command selects the original experiment without changing its settings.

        Returns:
            None: Check equivalent paths, settings, randomness and stage selection.
        """
        comparisons = {
            "generalisation_benchmark": ("run", "check", "fit"),
            "optimisation": ("run", "check"),
            "information_ablation": ("run", "check", "fit"),
        }
        for name, stages in comparisons.items():
            with self.subTest(comparison=name):
                grouped = load_comparison(
                    comparisons,
                    [name, "check", "--seed", "77"],
                    no_resume=("generalisation_benchmark",),
                )
                original = load_experiment(name, ["check", "--seed", "77"], stages=stages)
                self.assertEqual(grouped, original)

    def test_grouped_commands_reject_unsupported_stages_and_continuation(self):
        """Family routing cannot enable stages or continuation rejected by a comparison.

        Returns:
            None: Reject invalid combinations before reading a configuration.
        """
        import contextlib
        import io

        comparisons = {
            "generalisation_benchmark": ("run", "check", "fit"),
            "optimisation": ("run", "check"),
        }
        arguments = (
            [],
            ["unknown", "check"],
            ["optimisation", "fit"],
            ["generalisation_benchmark", "--resume"],
            ["optimisation", "--seed", "-1"],
            ["optimisation", "--repeats", "0"],
        )
        with patch("graphperturb.utils.configuration_io.read_configuration") as read:
            for argv in arguments:
                with (
                    self.subTest(arguments=argv),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    load_comparison(
                        comparisons, list(argv), no_resume=("generalisation_benchmark",)
                    )
            read.assert_not_called()

    def test_all_extension_checks_validate_without_touching_input_or_output_files(self):
        """Matrix checks neither claim output directories nor enter preparation or fitting."""
        import contextlib
        import io

        from graphperturb.workflows import control_reference, information_ablation, optimisation

        workflows = (
            ("compound_generalisation", compound_generalisation, 36),
            ("training_coverage", compound_generalisation, 126),
            ("control_reference", control_reference, 32),
            ("plate_transfer", control_reference, 52),
            ("information_ablation", information_ablation, 40),
            ("optimisation", optimisation, 12),
        )
        for name, workflow, expected in workflows:
            with self.subTest(experiment=name):
                context = load_experiment(name, ["check"], stages=("run", "check"))
                with (
                    patch.object(context, "begin", side_effect=AssertionError("claimed output")),
                    patch.object(context, "path", side_effect=AssertionError("resolved data")),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    result = workflow.run(context)
                self.assertEqual(result["fits"], expected)

    def test_control_and_plate_prepare_restore_frozen_splits_before_reading_expression(self):
        """Restore omitted split tables before touching unavailable research expression.

        Returns:
            None: Check both entry points regenerate the exact first-holdout inputs.
        """
        from graphperturb.data_loaders.splits import (
            verify_mean_response_repetitions,
        )
        from graphperturb.workflows import control_reference

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ("control_reference", "plate_transfer"):
                with self.subTest(experiment=name):
                    context = load_experiment(name, ["prepare"], stages=("prepare",))
                    context.output = root / name / "output"
                    cache = root / name / "splits"
                    context.settings["paths"]["membership_cache"] = str(cache)
                    context.settings["paths"]["extraction"] = str(root / "missing_expression")
                    frozen = json.loads(
                        context.path(context.settings["paths"]["frozen_design"]).read_text()
                    )
                    self.assertFalse(cache.exists())
                    with self.assertRaisesRegex(FileNotFoundError, "missing_expression"):
                        control_reference.prepare(context)
                    self.assertEqual(
                        verify_mean_response_repetitions(cache / "manifest.json"), frozen
                    )
                    self.assertFalse(context.output.exists())

    def test_repeat_run_requires_resume_and_device_failure_leaves_no_output(self):
        """A matching run is still protected and invalid devices fail before artifact creation."""
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            context = ExperimentContext(
                "example",
                root / "example.yaml",
                {"runtime": {"device": "cpu"}},
                None,
                "run",
                root / "result",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                context.begin()
            with self.assertRaises(FileExistsError):
                context.begin()
            context.resume = True
            with contextlib.redirect_stdout(io.StringIO()):
                context.begin()
            context = ExperimentContext(
                "example",
                root / "example.yaml",
                {"runtime": {"device": "unavailable"}},
                None,
                "run",
                root / "bad-device",
            )
            with self.assertRaises(ValueError):
                context.begin()
            self.assertFalse(context.output.exists())


class ValidationFreezeTests(unittest.TestCase):
    """Exercise complete selected-model verification on tiny generated inputs."""

    def test_freeze_replays_tables_and_rejects_incomplete_neural_budget(self):
        """A valid predictor must also carry a complete consistent selection trajectory."""
        from test_mean_response_training import _fit_settings
        from test_mean_response_workflow import MeanResponseWorkflowTests

        from graphperturb.training.mean_response_information import MeanResponseInformationSettings
        from graphperturb.training.mean_response_workflow import run_mean_response_fit

        fixture = MeanResponseWorkflowTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        prepared = Path(fixture._prepare("verified_preparation")["output"])
        context = load_experiment("information_ablation", [])
        policy = MeanResponseInformationSettings.model_validate(
            context.settings["jobs"][0]["information"]
        )
        settings = _fit_settings()
        for method, family in (("ridge", "ridge"), ("mlp", "mlp")):
            output = fixture.root / method
            run_mean_response_fit(
                prepared, output, method, settings, device="cpu", information=policy
            )
            job = {
                "id": f"unseen_compound/{family}/test/seed_1",
                "method": method,
                "family": family,
                "task": "unseen_compound",
                "settings": settings.model_dump(mode="json"),
                "information": policy.model_dump(mode="json"),
            }
            verified, hashes = paired_evaluation.verify_job(
                job, prepared, output, context.settings["evaluation"], "cpu"
            )
            self.assertGreaterEqual(verified["validation_rmse"], 0)
            self.assertIn(str(output / "validation_predictions.parquet"), hashes)
        summary = json.loads((output / "summary.json").read_text())
        summary["completed_steps"] -= 1
        (output / "summary.json").write_text(json.dumps(summary))
        with self.assertRaises(ValueError):
            paired_evaluation.verify_job(
                job, prepared, output, context.settings["evaluation"], "cpu"
            )


class ReleasedQueryIdentityTests(unittest.TestCase):
    """Require query artifacts to belong to the frozen predictor release being evaluated."""

    def test_matching_manifest_cannot_authorize_a_query_from_another_release(self):
        """Query provenance is checked before prediction even when its file hash is intact."""
        from types import SimpleNamespace

        from graphperturb.utils.artifacts import compute_file_sha256

        context = load_experiment("compound_generalisation", [])
        with tempfile.TemporaryDirectory() as directory:
            context.output = Path(directory).resolve()
            selection = context.output / "reference_selection.json"
            selection.write_text("{}\n")
            queries = {}
            for key in context.settings["preparations"]:
                path = context.output / "query" / key / "manifest.json"
                path.parent.mkdir(parents=True)
                path.write_text("{}\n")
                queries[key] = compute_file_sha256(path)
            envelope = {
                "queries": queries,
                "plan_sha256": "0" * 64,
                "release_sha256": "1" * 64,
                "reference_selection_sha256": compute_file_sha256(selection),
            }
            (context.output / "release_complete.json").write_text(json.dumps(envelope))
            wrong_query = SimpleNamespace(
                data=SimpleNamespace(
                    source_identity={
                        "outer_release": {"plan_sha256": "0" * 64, "release_sha256": "2" * 64}
                    }
                )
            )
            with (
                patch.object(compound_generalisation, "verify_extension_release"),
                patch.object(
                    compound_generalisation,
                    "load_mean_response_fitting_inputs",
                    side_effect=[object(), wrong_query],
                ),
                patch.object(compound_generalisation, "validate_mean_response_query"),
                patch.object(compound_generalisation, "predict_released_mean_response") as predict,
            ):
                with self.assertRaisesRegex(ValueError, "another model release"):
                    compound_generalisation.evaluate(context, jobs_from_settings(context))
                predict.assert_not_called()
