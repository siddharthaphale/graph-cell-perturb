"""Protect training exclusions, unreachable queries and paired graph-error summaries."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import ValidationError

from experiments.genetic_perturbation import main
from graphperturb.metrics.k562_neighbour_diagnostics import (
    K562NeighbourData,
    K562NeighbourInputs,
    K562NeighbourSettings,
    graph_neighbour_features,
    summarize_neighbour_diagnostics,
)
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.workflows.k562_neighbour_diagnostics import load_k562_neighbour_data


def diagnostic_settings() -> K562NeighbourSettings:
    """Build independent small bootstrap settings for fixture-only checks.

    Returns:
        K562NeighbourSettings: Explicit settings unrelated to research presets.
    """
    return K562NeighbourSettings(
        bootstrap_draws=80,
        bootstrap_seed=19,
        interval_level=0.95,
        count_bin_starts=[0, 1, 2, 5],
        focal_method="graph",
        reference_methods=["mean"],
        reported_metrics=["rmse", "discrimination"],
        split="test",
    )


def diagnostic_data() -> K562NeighbourData:
    """Create two training nodes and query nodes with distinct topology and errors.

    Returns:
        K562NeighbourData: A small graph including disconnected and missing queries.
    """
    rows = []
    for method, difference in (("graph", 0.0), ("mean", 0.2)):
        for level in ("method", "unit"):
            for index in range(5):
                rows.append(
                    {
                        "level": level,
                        "method": method,
                        "unit": method if level == "method" else f"{method}/fixed",
                        "perturbation_index": index + 3,
                        "gene": f"q{index}",
                        "rmse": index * 0.1 + difference,
                        "discrimination": index / 4,
                    }
                )
    return K562NeighbourData(
        graph_nodes=[f"node{i}" for i in range(7)],
        graph_edges=np.array([[2, 2, 3, 5, 2, 0, 2], [0, 1, 2, 3, 0, 2, 2]]),
        training_nodes=np.array([0, 1]),
        training_responses=np.array([[0.0, 0.0], [2.0, 4.0]]),
        query_nodes=np.array([2, 3, 4, 5, -1]),
        query_indices=np.arange(3, 8),
        query_genes=[f"q{i}" for i in range(5)],
        scores=pl.DataFrame(rows),
    )


def write_diagnostic_sources(root: Path) -> K562NeighbourInputs:
    """Write lean frozen source fixtures without any held-out expression files.

    Args:
        root (Path): Disposable fixture directory.

    Returns:
        K562NeighbourInputs: Paths to the minimal source artifact files.
    """
    data = diagnostic_data()
    prepared, scores = root / "prepared", root / "scores"
    prepared.mkdir()
    scores.mkdir()
    (prepared / "graph_nodes.json").write_text(json.dumps(data.graph_nodes))
    np.save(prepared / "graph_edges.npy", data.graph_edges)
    perturbations = pl.DataFrame(
        {
            "gene": ["train0", "train1", "excluded", *data.query_genes],
            "split": ["train"] * 3 + ["test"] * 5,
            "genept_available": [True, True, False] + [True] * 5,
            "node_id": [0, 1, 6, *data.query_nodes.tolist()],
        }
    )
    perturbations.write_parquet(prepared / "perturbations.parquet")
    np.savez(
        prepared / "adapert_effect_table.npz",
        node_ids=np.array([6, 1, 0]),
        table=np.array([[999.0, 999.0], [2.0, 4.0], [0.0, 0.0]]),
    )
    selection = {
        "prepared_sha256": {file.name: compute_file_sha256(file) for file in prepared.iterdir()},
        "units": {name: [f"{name}/fixed"] for name in ("graph", "mean")},
    }
    selection_path = root / "selection.json"
    selection_path.write_text(json.dumps(selection))
    data.scores.write_parquet(scores / "per_perturbation_scores.parquet")
    summary = {
        "selection_sha256": compute_file_sha256(selection_path),
        "methods": {
            method: {
                metric: {
                    "mean": data.scores.filter(
                        (pl.col("method") == method) & (pl.col("level") == "method")
                    )[metric].mean()
                }
                for metric in diagnostic_settings().reported_metrics
            }
            for method in ("graph", "mean")
        },
    }
    (scores / "summary.json").write_text(json.dumps(summary))
    (scores / "status.json").write_text(json.dumps({"status": "complete"}))
    return K562NeighbourInputs(prepared=prepared, selection=selection_path, scores=scores)


class K562NeighbourDiagnosticsTests(unittest.TestCase):
    """Check scientific exclusions, fixed bins and saved-source identity checks."""

    def test_neighborhoods_and_undefined_dispersion(self):
        """Count unique training neighbours and keep disconnected and absent nodes."""
        features = graph_neighbour_features(diagnostic_data())
        self.assertEqual(features["training_neighbors_1hop"].to_list(), [2, 0, 0, 0, 0])
        self.assertEqual(features["training_neighbors_2hop"].to_list(), [2, 2, 0, 0, 0])
        self.assertEqual(features["nearest_training_distance"].to_list(), [1, 2, None, 3, None])
        self.assertEqual(features["graph_degree"].to_list(), [3, 2, 0, 1, 0])
        self.assertAlmostEqual(features["response_dispersion_1hop"][0], np.sqrt(5))
        self.assertIsNone(features["response_dispersion_1hop"][1])
        self.assertEqual(features["graph_present"].to_list(), [True, True, True, True, False])

    def test_one_neighbor_has_no_dispersion(self):
        """A single measured neighbour cannot estimate response disagreement."""
        values = diagnostic_data().model_dump()
        values["training_nodes"] = np.array([0])
        values["training_responses"] = np.array([[0.0, 0.0]])
        features = graph_neighbour_features(K562NeighbourData.model_validate(values))
        self.assertEqual(features["training_neighbors_1hop"][0], 1)
        self.assertIsNone(features["response_dispersion_1hop"][0])

    def test_pairing_and_fixed_bins_preserve_zero_coverage(self):
        """Constant paired gains have zero-width intervals despite varying query errors."""
        data, settings = diagnostic_data(), diagnostic_settings()
        table, summary = summarize_neighbour_diagnostics(
            data, graph_neighbour_features(data), settings
        )
        self.assertEqual(table["coverage_bin_1hop"].to_list(), ["2-4", "0", "0", "0", "0"])
        np.testing.assert_allclose(summary["paired_gains"]["gain_vs_mean"]["interval"], 0.2)
        bins = summary["coverage_bins"]["training_neighbors_1hop"]
        self.assertEqual(bins["0"]["gain_vs_mean"]["n"], 4)
        self.assertEqual(bins["1"]["gain_vs_mean"]["n"], 0)
        self.assertEqual(bins["5+"]["gain_vs_mean"]["interval"], [None, None])
        self.assertEqual(summary["unreachable_queries"], 2)
        association = summary["associations"]["nearest_training_distance"]["focal_rmse"]
        self.assertEqual(association["n"], 3)
        self.assertAlmostEqual(association["spearman_rho"], 1.0)

    def test_exclusions_and_array_validation(self):
        """Reject training leakage, malformed topology and nonfinite response values."""
        for changes in (
            {"query_nodes": np.array([0, 3, 4, 5, -1])},
            {"graph_edges": np.array([[2, 99], [0, 1]])},
            {"training_responses": np.array([[np.nan, 0], [2, 4]])},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                K562NeighbourData.model_validate({**diagnostic_data().model_dump(), **changes})

    def test_strict_settings(self):
        """Reject coerced bootstrap counts, invalid bins and self comparisons."""
        for changes in (
            {"bootstrap_draws": True},
            {"bootstrap_draws": 2.5},
            {"bootstrap_draws": "20"},
            {"count_bin_starts": [1, 2, 5]},
            {"count_bin_starts": [0, 2, 2]},
            {"reference_methods": ["graph"]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                K562NeighbourSettings.model_validate(
                    {**diagnostic_settings().model_dump(), **changes}
                )

    def test_saved_inputs_exclude_ineligible_training_rows(self):
        """Align released training rows by node identity and exclude unavailable embeddings."""
        with tempfile.TemporaryDirectory() as directory:
            inputs = write_diagnostic_sources(Path(directory))
            data, _ = load_k562_neighbour_data(inputs, diagnostic_settings())
            np.testing.assert_array_equal(data.training_nodes, [0, 1])
            np.testing.assert_array_equal(data.training_responses, [[0, 0], [2, 4]])
            self.assertFalse((inputs.prepared / "responses_test.npz").exists())
            (inputs.prepared / "graph_nodes.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "changed after model selection"):
                load_k562_neighbour_data(inputs, diagnostic_settings())

    def test_selected_unit_scores_must_match_method_average(self):
        """Reject a modified selected unit even when method rows match the old summary."""
        with tempfile.TemporaryDirectory() as directory:
            inputs = write_diagnostic_sources(Path(directory))
            path = inputs.scores / "per_perturbation_scores.parquet"
            table = pl.read_parquet(path).with_columns(
                pl.when(pl.col("level") == "unit")
                .then(pl.col("rmse") + 0.1)
                .otherwise(pl.col("rmse"))
                .alias("rmse")
            )
            table.write_parquet(path)
            with self.assertRaisesRegex(ValueError, "selected-unit average"):
                load_k562_neighbour_data(inputs, diagnostic_settings())

    def test_cli_reads_preset_and_writes_fresh_artifact(self):
        """Exercise real YAML-preset loading and save results without test expression."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inputs = write_diagnostic_sources(root)
            config = root / "settings.yaml"
            settings = diagnostic_settings().model_dump()
            settings["seed"] = settings.pop("bootstrap_seed")
            config.write_text(json.dumps({"fixture": settings}))
            arguments = [
                "diagnose-neighbours",
                "--config",
                f"{config}#fixture",
                "--prepared",
                str(inputs.prepared),
                "--selection",
                str(inputs.selection),
                "--scores",
                str(inputs.scores),
                "--output",
                str(root / "output"),
            ]
            main(arguments)
            summary = json.loads((root / "output" / "summary.json").read_text())
            self.assertEqual(summary["eligible_training_count"], 2)
            self.assertEqual(summary["query_count"], 5)
            self.assertEqual(summary["settings"]["count_bin_starts"], [0, 1, 2, 5])
            with self.assertRaises(FileExistsError):
                main(arguments)


if __name__ == "__main__":
    unittest.main()
