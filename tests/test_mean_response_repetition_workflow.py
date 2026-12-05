"""Verify the all-repetition outer-release boundary independently of fitting."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from graphperturb.utils.artifacts import write_json
from graphperturb.workflows import drug_response_scoring as workflow
from graphperturb.workflows import repeated_evaluation


class MeanResponseRepetitionReleaseTests(unittest.TestCase):
    """Exercise global completeness, immutable identities and no premature outer access."""

    def setUp(self):
        """Build tiny opaque choices and independently qualified design substitutes.

        Returns:
            None: Create isolated metadata without loading biological observations.
        """
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.design = self.root / "design.json"
        self.manifest = {"settings": {"prediction_permutations": 7}, "repetitions": []}
        self.choices = {}
        for index in range(2):
            name = f"repetition_{index + 1:03}"
            directory = self.root / name
            directory.mkdir()
            seeds = {
                "optimization": {"seed": 10 + index},
                "prediction_permutations": {
                    task: {"seed": 20 + 2 * index + number}
                    for number, task in enumerate(workflow.TASKS)
                },
            }
            hashes = {
                filename: str(index + number + 1) * 64
                for number, filename in enumerate(
                    (
                        "split_assignments.json",
                        "treatment_conditions.csv",
                        "compound_groups.csv",
                        "cell_line_groups.csv",
                        "query_control_cells.csv",
                    )
                )
            }
            self.manifest["repetitions"].append(
                {"directory": name, "seeds": seeds, "artifact_sha256": hashes}
            )
            tasks = {}
            for task in workflow.TASKS:
                prepared = directory / task
                prepared.mkdir()
                write_json(
                    prepared / "input_identities.json",
                    {
                        field: {"sha256": hashes[filename]}
                        for field, filename in (
                            ("populations", "treatment_conditions.csv"),
                            ("compound_memberships", "compound_groups.csv"),
                            ("origin_memberships", "cell_line_groups.csv"),
                            ("query_controls", "query_control_cells.csv"),
                        )
                    },
                )
                tasks[task] = {"prepared": {"root": str(prepared)}}
            path = directory / "choices.json"
            write_json(
                path,
                {
                    "recipe": {
                        "fit_settings": {"seed": seeds["optimization"]["seed"]},
                        "preparation_settings": {"fixture": True},
                        "mlp_input_transform": {"fixture": True},
                        "source_manifest_sha256": "a" * 64,
                        "shuffle_settings": {
                            task: {"permutations": 7, "seed": value["seed"]}
                            for task, value in seeds["prediction_permutations"].items()
                        },
                        "design_manifest_sha256": hashes["split_assignments.json"],
                    },
                    "tasks": tasks,
                },
            )
            self.choices[name] = path
        write_json(self.design, self.manifest)
        self.freeze = self.root / "release.json"
        design_check = mock.patch.object(
            workflow, "verify_mean_response_repetitions", return_value=self.manifest
        )
        choice_check = mock.patch.object(
            workflow,
            "verify_mean_response_choices",
            side_effect=lambda path: json.loads(path.read_text()),
        )
        self.verify_design = design_check.start()
        self.verify_choice = choice_check.start()
        self.addCleanup(design_check.stop)
        self.addCleanup(choice_check.stop)

    def test_missing_repetition_or_last_seed_failure_publishes_no_release(self):
        """Keep the global release absent for missing or inconsistent final work."""
        with self.assertRaisesRegex(ValueError, "exactly every"):
            workflow.freeze_mean_response_repetition_choices(
                self.design, {"repetition_001": self.choices["repetition_001"]}, self.freeze
            )
        last = self.choices["repetition_002"]
        value = json.loads(last.read_text())
        value["recipe"]["fit_settings"]["seed"] += 1
        write_json(last, value)
        with self.assertRaisesRegex(ValueError, "Optimization seed"):
            workflow.freeze_mean_response_repetition_choices(self.design, self.choices, self.freeze)
        self.assertFalse(self.freeze.exists())

    def test_changed_final_choice_or_final_partition_blocks_first_outer_score(self):
        """Check the last repetition before releasing any earlier prediction."""
        workflow.freeze_mean_response_repetition_choices(self.design, self.choices, self.freeze)
        last = self.choices["repetition_002"]
        original = last.read_bytes()
        last.write_bytes(original + b" ")
        with mock.patch.object(workflow, "evaluate_mean_response_choices") as score:
            with self.assertRaisesRegex(ValueError, "choices changed"):
                workflow.evaluate_mean_response_repetition_choices(
                    self.freeze, self.root / "evaluation", "cpu"
                )
            score.assert_not_called()
            last.write_bytes(original)
            identity = last.parent / "unseen_line/input_identities.json"
            values = json.loads(identity.read_text())
            values["query_controls"]["sha256"] = "0" * 64
            write_json(identity, values)
            with self.assertRaisesRegex(ValueError, "query_controls"):
                workflow.evaluate_mean_response_repetition_choices(
                    self.freeze, self.root / "evaluation", "cpu"
                )
            score.assert_not_called()

    def test_changed_final_choice_blocks_summary_before_output(self):
        """Revalidate all fitted choices before reading or summarizing saved outer data.

        Returns:
            None: Reject changed release evidence without creating summary output.
        """
        design = self.root / "design/manifest.json"
        design.parent.mkdir()
        design.write_bytes(self.design.read_bytes())
        release = self.root / "choices/global_release.json"
        release.parent.mkdir()
        workflow.freeze_mean_response_repetition_choices(design, self.choices, release)
        last = self.choices["repetition_002"]
        last.write_bytes(last.read_bytes() + b" ")
        output = self.root / "summary"
        with mock.patch.object(
            repeated_evaluation, "verify_mean_response_repetitions", return_value=self.manifest
        ):
            with self.assertRaisesRegex(ValueError, "choices changed"):
                repeated_evaluation.summarize(self.root, output)
        self.assertFalse(output.exists())

    def test_all_choices_are_reverified_before_first_outer_call(self):
        """Release complete repetitions only after the last required validation check."""
        workflow.freeze_mean_response_repetition_choices(self.design, self.choices, self.freeze)
        self.verify_choice.reset_mock()

        def score(path, output, device, shuffle):
            """Check the pre-release count at the first outer-operation substitute.

            Args:
                path (Path): Frozen choices path.
                output (Path): Saved-result location.
                device (str): Explicit inference device.
                shuffle (dict): Task-specific controls.

            Returns:
                dict: Minimal completed report marker.
            """
            self.assertEqual(self.verify_choice.call_count, 2)
            self.assertEqual(set(shuffle), set(workflow.TASKS))
            return {"complete": True}

        with mock.patch.object(workflow, "evaluate_mean_response_choices", side_effect=score):
            reports = workflow.evaluate_mean_response_repetition_choices(
                self.freeze, self.root / "evaluation", "cpu"
            )
        self.assertEqual(set(reports), set(self.choices))


if __name__ == "__main__":
    unittest.main()
