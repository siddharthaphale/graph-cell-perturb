"""Check synthetic comparison input access, qualification and exact optimizer restoration."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from graphperturb.training.synthetic_graph_comparison import (
    ARMS,
    ResidualResponseMLP,
    SyntheticComparisonJob,
    SyntheticComparisonSettings,
    comparison_inputs,
    fit_resumable,
    make_jobs,
    phase_systems,
    qualify,
)


def fixture_settings() -> SyntheticComparisonSettings:
    """Construct independent tiny settings without reading research configuration.

    Returns:
        SyntheticComparisonSettings: Two-world, two-size qualification fixture.
    """
    return SyntheticComparisonSettings.model_validate(
        {
            "systems": {
                "seeds": {
                    "master_seed": 75,
                    "system_stream": 4,
                    "rewire_stream": 5,
                    "optimizer_stream": 6,
                    "development_systems": 2,
                    "evaluation_systems": 2,
                    "optimizer_seeds_per_system": 2,
                },
                "generator": {
                    "nodes": 4,
                    "in_out_degree": 1,
                    "output_genes": 2,
                    "topology_attempts_per_edge": 10,
                    "rewire_attempts_per_edge": 10,
                    "amplitude_low": 0.5,
                    "amplitude_high": 1.5,
                    "neighbour_local_weight": 0.25,
                    "mechanism_scale": 0.8,
                    "linear_scale": 0.2,
                    "constant_spread": 0.2,
                    "training_rows": 16,
                    "nested_training_rows": [8],
                    "validation_rows": 8,
                    "held_rows": 8,
                },
                "architecture": {
                    "graph": {"hidden": 4, "layers": 1, "context_dim": 4},
                    "response_hidden_dim": 4,
                    "max_parameter_gap": 0.05,
                },
                "fitting": {
                    "learning_rates": [0.001, 0.0001],
                    "weight_decay": 0.0001,
                    "batch_size": 4,
                    "gradient_clip": 5.0,
                    "validation_every": 2,
                    "update_caps": [4, 8],
                    "resume_every": 2,
                },
                "max_workers": 2,
            },
            "evaluation_streams": [14, 15, 16],
            "dense_width": 4,
            "development_rows": [8, 16],
            "evaluation_rows": 8,
            "laws": ["neighbour", "interaction", "local"],
            "qualification_threshold": 0.1,
            "confidence": 0.95,
        }
    )


class TestSyntheticComparison(unittest.TestCase):
    """Preserve meaningful scientific exclusions and checkpoint continuity."""

    def test_evaluation_stream_schema(self):
        """Accept serialized stream lists while enforcing length and strict integers."""
        payload = fixture_settings().model_dump(mode="json")
        self.assertEqual(
            SyntheticComparisonSettings.model_validate(payload).evaluation_streams, [14, 15, 16]
        )
        for streams in ([14, 15], [14, 15, 16, 17], [True, 15, 16], [14.5, 15, 16], ["14", 15, 16]):
            with self.subTest(streams=streams), self.assertRaises(ValueError):
                SyntheticComparisonSettings.model_validate(
                    {**payload, "evaluation_streams": streams}
                )

    def test_information_paths(self):
        """Give only the summary arm neighbour information and preserve amplitude."""
        state = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32)
        ids = np.array([2, 0])
        target = np.eye(4, dtype=np.float32)[ids]
        arrays = {
            "mean": state,
            "target": target,
            "target_index": ids,
            "fingerprint": np.column_stack([target, [0.7, 1.3]]).astype(np.float32),
            "summary": np.array([[30, 90], [40, 80]], dtype=np.float32),
        }
        local = comparison_inputs(arrays, "target_local_mlp")[1].numpy()
        summary = comparison_inputs(arrays, "graph_summary_mlp")[1].numpy()
        dense = comparison_inputs(arrays, "target_conditioned_mlp")[1].numpy()
        np.testing.assert_array_equal(local[:, 0], [3, 5])
        np.testing.assert_array_equal(summary[:, :2], local)
        np.testing.assert_array_equal(summary[:, 2], [90, 80])
        np.testing.assert_array_equal(dense[:, :4], state)
        np.testing.assert_array_equal(dense[:, 4:8], target)
        np.testing.assert_array_equal(dense[:, -1], local[:, 0])
        self.assertEqual(dense.shape[1], 10)

    def test_gate_requires_every_world_size_and_arm(self):
        """Reject one failing world-size group despite a good pooled average."""
        settings = fixture_settings()
        records = [
            {
                "job": j.model_dump(mode="json"),
                "reference": 1.0,
                "caps": {"4": {"validation_rmse": 0.01}, "8": {"validation_rmse": 0.01}},
            }
            for j in make_jobs(settings, "development", Path("fixture"))
        ]
        self.assertTrue(qualify(settings, records)["qualified"])
        self.assertEqual(qualify(settings, records)["cap"], 4)
        for r in records:
            if (
                r["job"]["system_index"] == 1
                and r["job"]["training_rows"] == 8
                and r["job"]["arm"] == ARMS[-1]
            ):
                r["caps"] = {"4": {"validation_rmse": 0.2}, "8": {"validation_rmse": 0.2}}
        self.assertFalse(qualify(settings, records)["qualified"])
        with self.assertRaises(ValueError):
            qualify(settings, records[:-1])

    def test_streams_and_blocked_evaluation(self):
        """Use fresh evaluation streams and refuse an unqualified procedure."""
        settings = fixture_settings()
        self.assertEqual(phase_systems(settings, "development").seeds.system_stream, 4)
        self.assertEqual(phase_systems(settings, "evaluation").seeds.system_stream, 14)
        with self.assertRaises(ValueError):
            make_jobs(settings, "evaluation", Path("fixture"), {"qualified": False})
        payload = settings.model_dump(mode="json")
        payload["evaluation_streams"] = [4, 15, 16]
        with self.assertRaises(ValueError):
            SyntheticComparisonSettings.model_validate(payload)

    def test_optimizer_and_rng_resume(self):
        """Match uninterrupted fixture fitting after an optimizer-state restoration."""
        settings = fixture_settings()
        torch.set_num_threads(1)
        rng = np.random.default_rng(9)
        x = torch.tensor(rng.normal(size=(8, 4)), dtype=torch.float32)
        f = x[:, :2]
        y = rng.normal(size=(8, 2))
        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory) / name for name in ("full", "resumed")]
            jobs = [
                SyntheticComparisonJob(
                    settings=settings,
                    phase="development",
                    system_index=0,
                    law="local",
                    training_rows=8,
                    arm="target_local_mlp",
                    learning_rate=0.001,
                    seed_index=0,
                    caps=[4, 8],
                    output=root,
                )
                for root in roots
            ]
            torch.manual_seed(8)
            base = ResidualResponseMLP(4, 2, 2, 4)
            inputs = {"training": (x, f), "validation": (x, f)}
            responses = {"training": y, "validation": y}
            fit_resumable(deepcopy(base), inputs, responses, jobs[0], 12)
            self.assertIsNone(
                fit_resumable(deepcopy(base), inputs, responses, jobs[1], 12, stop_after=4)
            )
            fit_resumable(deepcopy(base), inputs, responses, jobs[1], 12)
            for cap in (4, 8):
                a = torch.load(roots[0] / f"best_{cap}.pt", weights_only=True)
                b = torch.load(roots[1] / f"best_{cap}.pt", weights_only=True)
                for key in a:
                    self.assertTrue(torch.equal(a[key], b[key]))
            final = torch.load(roots[1] / "resume.pt", weights_only=False)
            self.assertEqual(final["step"], 8)
            self.assertIn("optimizer", final)
            self.assertIn("batch_rng", final)


if __name__ == "__main__":
    unittest.main()
