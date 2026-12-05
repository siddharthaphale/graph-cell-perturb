"""Check that released response tables qualify before any checkpoint is replayed."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch

SPEC = importlib.util.spec_from_file_location(
    "adapert_checkpoint_replay",
    Path(__file__).resolve().parents[1] / "scripts/adapert_inference.py",
)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


class ResponseTableQualificationTests(unittest.TestCase):
    """Exercise numerical agreement, identities and failure before prediction output."""

    def setUp(self):
        """Create tiny checkpoint inputs with a nontrivial training-node row order."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.lookup = np.array([-1, 1, -1, 0], dtype=np.int64)
        self.table = np.array([[2.0, 3.0], [0.0, 1.0]])
        self.expected = {1: np.array([0.0, 1.0]), 3: np.array([2.0, 3.0])}

    def _checkpoint(self, name, *, lookup=None, table=None):
        """Save one small released-format checkpoint for qualification.

        Args:
            name (str): Checkpoint file stem.
            lookup (np.ndarray | None): Optional replacement node-to-row lookup.
            table (np.ndarray | None): Optional replacement response table.

        Returns:
            Path: Saved checkpoint path.
        """
        path = self.root / f"{name}.ckpt"
        torch.save(
            {
                "hyper_parameters": {"data_args": {"task_type": "fixture"}},
                "state_dict": {
                    "model.effect_row": torch.from_numpy(self.lookup if lookup is None else lookup),
                    "model.effect_table": torch.from_numpy(self.table if table is None else table),
                },
            },
            path,
        )
        return path

    def test_identical_tables_pass_at_inclusive_tolerance(self):
        """Accept a finite boundary discrepancy after aligning node identities."""
        table = self.table.copy()
        table[0, 0] += 0.125
        paths = [self._checkpoint(name, table=table) for name in ("seed1", "seed2")]
        records = replay._qualify_response_tables(paths, self.expected, {1, 3}, 0.125)
        for path in paths:
            self.assertEqual(records[path]["response_table_rows"], 2)
            self.assertEqual(
                records[path]["response_table_max_abs_difference_from_recomputation"], 0.125
            )
            self.assertEqual(records[path]["response_table_tolerance"], 0.125)
            self.assertEqual(records[path]["checkpoint_sha256"], replay._sha256(path))

    def test_numeric_disagreement_is_rejected(self):
        """Reject a complete correctly indexed table that exceeds the tolerance."""
        bad = self.table.copy()
        bad[1, 0] += 0.25
        path = self._checkpoint("bad", table=bad)
        with self.assertRaisesRegex(ValueError, "exceeding tolerance"):
            replay._qualify_response_tables([path], self.expected, {1, 3}, 0.125)

    def test_nonfinite_values_and_invalid_shape_are_rejected(self):
        """Prevent NaN comparisons and broadcasting from silently passing."""
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                table = self.table.copy()
                table[0, 0] = value
                path = self._checkpoint("bad", table=table)
                with self.assertRaisesRegex(ValueError, "invalid shape or nonfinite"):
                    replay._qualify_response_tables([path], self.expected, {1, 3}, 0.125)
        path = self._checkpoint("bad_shape", table=self.table[:, :1])
        with self.assertRaisesRegex(ValueError, "invalid shape or nonfinite"):
            replay._qualify_response_tables([path], self.expected, {1, 3}, 0.125)

    def test_training_membership_and_bijective_row_lookup_are_required(self):
        """Reject a held-out node and duplicate row assignments separately."""
        for lookup, message in (
            (np.array([1, -1, -1, 0]), "exactly the training set"),
            (np.array([-1, 0, -1, 0]), "bijectively"),
        ):
            with self.subTest(lookup=lookup):
                path = self._checkpoint("bad", lookup=lookup)
                with self.assertRaisesRegex(ValueError, message):
                    replay._qualify_response_tables([path], self.expected, {1, 3}, 0.125)

    def test_cross_checkpoint_values_must_be_identical_even_within_tolerance(self):
        """Agreement to recomputation alone does not establish a common response table."""
        table = self.table.copy()
        table[0, 0] += 0.0625
        first = self._checkpoint("seed1")
        second = self._checkpoint("seed2", table=table)
        with self.assertRaisesRegex(ValueError, "differ across checkpoints"):
            replay._qualify_response_tables([first, second], self.expected, {1, 3}, 0.125)

    def test_cross_checkpoint_row_identities_must_be_identical(self):
        """Reject different stored row order even when the aligned values agree."""
        first = self._checkpoint("seed1")
        second = self._checkpoint(
            "seed2", lookup=np.array([-1, 0, -1, 1]), table=self.table[::-1].copy()
        )
        with self.assertRaisesRegex(ValueError, "differ across checkpoints"):
            replay._qualify_response_tables([first, second], self.expected, {1, 3}, 0.125)

    def test_invalid_tolerance_is_rejected(self):
        """Nonfinite or negative tolerances cannot disable the numerical check."""
        path = self._checkpoint("seed1")
        for tolerance in (-1.0, float("nan"), float("inf")):
            with (
                self.subTest(tolerance=tolerance),
                self.assertRaisesRegex(ValueError, "finite and nonnegative"),
            ):
                replay._qualify_response_tables([path], self.expected, {1, 3}, tolerance)

    def test_later_checkpoint_failure_prevents_all_inference_and_output(self):
        """The entry point qualifies all checkpoints before replaying even the first."""
        first = self._checkpoint("seed1")
        second = self._checkpoint("seed2", table=self.table + 1.0)
        prepared = self.root / "prepared"
        prepared.mkdir()
        pd.DataFrame(
            {"condition": ["G1+ctrl", "G3+ctrl"], "split": ["train", "train"], "node_id": [1, 3]}
        ).to_parquet(prepared / "perturbations.parquet")
        pd.DataFrame({"perturbation_index": [0, 1]}).to_parquet(prepared / "groups.parquet")
        np.save(prepared / "perturbation_controls.npy", np.zeros((2, 2)))
        (prepared / "genes.json").write_text(json.dumps(["G1", "G3"]))
        datamodule = SimpleNamespace(
            prepare_data=mock.Mock(),
            setup=mock.Mock(),
            adata=SimpleNamespace(var_names=pd.Index(["G1", "G3"])),
            gene2id={"G1": 1, "G3": 3},
        )
        predictor = SimpleNamespace(load_from_checkpoint=mock.Mock())
        modules = {
            "src.data.datamodule": SimpleNamespace(
                PertDataModule=mock.Mock(return_value=datamodule), collate_fn=mock.Mock()
            ),
            "src.data.graphmodule": SimpleNamespace(GSPGraph=mock.Mock()),
            "src.evaluation": SimpleNamespace(evaluate=mock.Mock()),
            "src.metrics": SimpleNamespace(compute_metrics=mock.Mock()),
            "src.models.adapert": SimpleNamespace(
                compute_effects=mock.Mock(
                    return_value=(torch.tensor([1, 3]), torch.tensor([[0.0, 1.0], [2.0, 3.0]]))
                )
            ),
            "src.predictor": SimpleNamespace(PertPredictor=predictor),
        }
        output = self.root / "predictions"
        settings = self.root / "settings.json"
        settings.write_text(
            json.dumps(
                {
                    "device": "cpu",
                    "checkpoints": [str(first), str(second)],
                    "prepared": str(prepared),
                    "output": str(output),
                    "tolerance": 0.125,
                    "training_check_cells": 1,
                    "seed": 7,
                }
            )
        )
        argv = ["replay", "--settings", str(settings)]
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(sys, "path", sys.path.copy()),
            self.assertRaisesRegex(ValueError, "exceeding tolerance"),
        ):
            replay.main()
        predictor.load_from_checkpoint.assert_not_called()
        modules["src.evaluation"].evaluate.assert_not_called()
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
