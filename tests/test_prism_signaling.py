"""Protect frozen axes, score definitions and PyG parity with synthetic inputs."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.features.prism_expression import drug_means
from graphperturb.metrics.prism_graph_metrics import metrics
from graphperturb.training.prism_elastic_net import run_reference
from graphperturb.training.prism_signaling import run_study
from graphperturb.utils.array_io import load_arrays, sha256, write_csv, write_json
from graphperturb.utils.configuration_io import read_experiment_configuration
from graphperturb.utils.paths import PROJECT_ROOT


def synthetic_fixture(
    root: Path | str, n_drugs: int = 5, missing_fitting_pair: bool = True
) -> None:
    """Write a small PRISM-shaped bundle with missing responses and a reserved split.

    Args:
        root (Path | str): Temporary fixture directory.
        n_drugs (int): Total treatment columns, including one ineligible column.
        missing_fitting_pair (bool): Mask one training pair for missingness checks.

    Returns:
        None: Write synthetic arrays, metadata, and their integrity manifest.
    """
    root = Path(root)
    (root / "data").mkdir(parents=True)
    rng = np.random.default_rng(19)
    fit, validation, holdout = list(range(2, 8)), [8, 9, 10], [0, 1]
    cells = []
    for i in range(11):
        role = "held_out_glioma" if i in holdout else "training_domain"
        tissue = (
            "holdout"
            if i in holdout
            else f"fit{(i - 2) // 2}"
            if i in fit
            else f"validation{(i - 8) // 2}"
        )
        cells.append(
            {
                "cell_index": i,
                "depmap_id": f"SYNTHETIC-{i:03d}",
                "role": role,
                "primary_tissue": tissue,
            }
        )
    drugs = [
        {
            "drug_index": i,
            "broad_id": f"SYNTHETIC-DRUG-{i}",
            "fingerprint_valid": "True",
            "graph_eligible": str(i != 1),
            "chemistry_status": "synthetic",
        }
        for i in range(n_drugs)
    ]
    write_csv(root / "data/cells.csv", cells)
    write_csv(root / "data/drugs.csv", drugs)
    write_csv(root / "data/nodes.csv", [{"node_index": i, "expression_index": i} for i in range(4)])
    write_json(
        root / "data/split_references.json",
        {
            "fit_indices": fit,
            "validation_indices": validation,
            "holdout_indices": holdout,
            "status": "explicitly synthetic test fixture",
        },
    )
    expression = rng.normal(size=(11, 12))
    np.savez_compressed(
        root / "data/cell_features.npz",
        expression_all=expression,
        graph_expression=expression[:, :4],
    )
    y = expression[:, :1] * rng.normal(size=(1, n_drugs)) + rng.normal(size=(11, n_drugs))
    if missing_fitting_pair:
        y[2, 0] = np.nan
    y[8, 2] = np.nan
    eligible = np.arange(n_drugs) != 1
    np.savez_compressed(
        root / "data/responses.npz",
        y=y,
        full_observation_mask=np.isfinite(y),
        common_graph_evaluation_mask=np.isfinite(y) & eligible[None],
    )
    np.savez_compressed(
        root / "data/drug_features.npz",
        fingerprints=rng.integers(0, 2, (n_drugs, 32), dtype=np.uint8),
        fingerprint_valid=np.ones(n_drugs, bool),
        graph_eligible=eligible,
        target_ptr=np.arange(n_drugs + 1),
        target_indices=np.resize([0, 1, 2, 3, 1], n_drugs),
    )
    edges = np.asarray([[0, 1, 2, 1, 2, 3], [1, 2, 3, 0, 1, 2]], dtype=np.int64)
    relations = np.asarray([0, 1, 0, 4, 5, 4], dtype=np.int64)
    np.savez_compressed(root / "data/graph.npz", edge_index=edges, edge_type=relations)
    write_json(
        root / "manifest.json",
        {
            "dataset_id": "SYNTHETIC_FIXTURE_NOT_PRISM",
            "outputs": {
                str(p.relative_to(root)): {"sha256": sha256(p)}
                for p in root.rglob("*")
                if p.is_file()
            },
        },
    )


class PRISMSignalingTests(unittest.TestCase):
    """Check the portable benchmark in a disposable CPU fixture."""

    def test_loaded_axes_mask_and_reserve(self) -> None:
        """Keep the ineligible compound on the original axis and exclude reserve labels.

        Returns:
            None: Check mask alignment, target order and integrity validation.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic_fixture(root)
            data = Benchmark(root)
            raw = load_arrays(root / "data/responses.npz")
            np.testing.assert_array_equal(data.drug_indices, [0, 2, 3, 4])
            np.testing.assert_array_equal(
                data.labels("validation")[1],
                raw["common_graph_evaluation_mask"][np.ix_(data.validation, data.drug_indices)],
            )
            self.assertTrue(np.isnan(data.y[data.holdout]).all())
            self.assertFalse(data.mask[data.holdout].any())
            with self.assertRaises(ValueError):
                data.labels("holdout")
            np.testing.assert_allclose(data.target_pool().sum(axis=1), 1)
            with (root / "data/cells.csv").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                Benchmark(root)

    def test_metric_units(self) -> None:
        """Give tied predictions half credit and average treatments equally.

        Returns:
            None: Check MSE and within-drug concordance on a hand-computable example.
        """
        y = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, np.nan]])
        mask = np.isfinite(y)
        means = drug_means(y, mask)
        prediction = np.array([[0.0, 2.0], [0.0, 2.0], [4.0, 2.0]])
        summary, _, drugs = metrics(y, prediction, mask, means, ["A", "B"])
        self.assertAlmostEqual(summary["mean_per_drug_mse"], (4 / 3 + 4) / 2)
        self.assertAlmostEqual(summary["mean_within_drug_pair_concordance"], 2.5 / 3)
        self.assertIsNone(drugs[1]["pair_concordance"])

    def test_small_calibration_fit_and_mask(self) -> None:
        """Exercise saved calibration, an inner search, and validation artifact writing.

        Returns:
            None: Confirm all model variants use identical validation observations.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic_fixture(root / "bundle")
            data = Benchmark(root / "bundle")
            settings = read_experiment_configuration("prism_signaling.yaml", "prism_signaling")["common"]
            settings.update(
                context_genes=6,
                context_components=3,
                hidden=4,
                gene_embedding=3,
                context_width=4,
                drug_width=4,
                gate_hidden=3,
                batch_cells=2,
                threads=1,
            )
            plan = read_experiment_configuration("prism_signaling.yaml", "prism_signaling")["selection"]
            plan.update(
                epochs=1,
                evaluation_epochs=[0, 1],
                calibration_epochs=1,
                learning_rates=[0.001],
                dataset_manifest_sha256=sha256(data.root / "manifest.json"),
            )
            calibration = root / "calibration"
            output = root / "fit"
            run_study(data, plan, settings, calibration, calibration_mode=True)
            run_study(data, plan, settings, output, calibration)
            for arm in plan["arms"]:
                artifact = load_arrays(output / f"outer/{arm}/validation_predictions.npz")
                np.testing.assert_array_equal(artifact["cell_indices"], data.validation)
                np.testing.assert_array_equal(artifact["mask"], data.labels("validation")[1])
            selection = json.loads((output / "selection_lock.json").read_text())
            self.assertFalse(selection["outer_labels_requested_before_lock"])

    def test_small_elastic_reference_uses_the_same_mask(self) -> None:
        """Fit the elastic-net reference with a reduced search on the synthetic fixture.

        Returns:
            None: Check predictions, score metadata and observation axes.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic_fixture(root / "bundle")
            bundle = root / "bundle"
            data = Benchmark(bundle)
            settings = read_experiment_configuration("prism_signaling.yaml", "prism_signaling")["common"]
            settings.update(
                context_genes=6,
                context_components=3,
                threads=1,
                expected_counts={
                    "cells": 11,
                    "fit": 6,
                    "validation": 3,
                    "holdout": 2,
                    "drugs": 5,
                    "eligible_drugs": 4,
                },
            )
            plan = read_experiment_configuration("prism_elastic_net.yaml", "prism_elastic_net")["reference"]
            plan["dataset_manifest_sha256"] = sha256(bundle / "manifest.json")
            plan["elastic_net"].update(
                preferred_genes=6,
                fallback_genes=6,
                alphas=[0.3],
                l1_ratios=[0.8],
                calibration_drugs=2,
            )
            out = root / "elastic"
            run_reference(bundle, out, plan, settings)
            result = out / "expanded_reference"
            saved = load_arrays(result / "validation_predictions.npz")
            np.testing.assert_array_equal(saved["mask"], data.labels("validation")[1])
            np.testing.assert_array_equal(saved["drug_indices"], data.drug_indices)
            self.assertFalse(json.loads((out / "status.json").read_text())["holdout_scored"])

    @unittest.skipUnless(importlib.util.find_spec("torch_geometric"), "Requires PyTorch Geometric")
    def test_demo_notebook_executes(self) -> None:
        """Run every Python cell and check all toy graph variants.

        Returns:
            None: Exercise forward/backward parity and the displayed walkthrough code.
        """
        path = PROJECT_ROOT / "notebooks/walkthroughs/prism_relational_message_passing.ipynb"
        namespace = {}
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
        self.assertEqual(tuple(namespace["prediction"].shape), (1, 2))
