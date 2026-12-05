"""Check training-only Norman selection, response exclusions and frozen-graph integrity."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml
from pydantic import ValidationError
from scipy import sparse
from sklearn.linear_model import Ridge
from test_norman_preparation import fixture_settings, write_fixture

from experiments.norman_response import main
from graphperturb.data_loaders.norman import prepare_norman, save_norman
from graphperturb.data_loaders.norman_response import load_genept_rows, load_response_graphs
from graphperturb.training import norman_response
from graphperturb.training.norman_response import (
    NormanResponseSettings,
    _target_responses,
    ridge_grid_predictions,
    select_training_variants,
    transfer_candidates,
)
from graphperturb.utils.artifacts import compute_file_sha256


def response_settings() -> NormanResponseSettings:
    """Supply a small independent selection grid and reporting budget.

    Returns:
        NormanResponseSettings: Fixture-only scientific settings.
    """
    return NormanResponseSettings(
        shrinkage=[0.0, 0.5, 1.0],
        genept_neighbours=[1, 2],
        ridge_penalties=[0.1, 1.0],
        zero_scale_tolerance=1e-12,
        bootstrap_draws=30,
        confidence_level=0.95,
        bootstrap_seed=12,
        shuffle_draws=20,
        shuffle_seed=13,
        top_genes=3,
    )


def response_arrays() -> tuple[np.ndarray, np.ndarray, dict]:
    """Create training responses and additional response-free validation target inputs.

    Returns:
        tuple[np.ndarray, np.ndarray, dict]: Embeddings, training responses and graph.
    """
    embeddings = np.array([[1, 0], [0, 1], [1, 1], [2, 1], [1, 2]], dtype=float)
    responses = np.array([[1, 2, 3], [4, 1, 0], [2, 3, 1]], dtype=float)
    adjacency = sparse.csr_matrix(np.ones((5, 5)) - np.eye(5))
    return embeddings, responses, {"graph_retrieval": adjacency}


class NormanResponseTests(unittest.TestCase):
    """Protect target-level averaging and selection without validation-response access."""

    def test_leave_one_target_out_excludes_its_response(self):
        """Each training target is queried once and omitted from its entire response pool."""
        embeddings, responses, graphs = response_arrays()
        with patch.object(
            norman_response, "transfer_candidates", wraps=transfer_candidates
        ) as candidates:
            select_training_variants(embeddings, responses, graphs, response_settings())
        self.assertEqual(candidates.call_count, len(responses))
        for held, call in enumerate(candidates.call_args_list):
            pool, queries = call.args[:2]
            np.testing.assert_array_equal(queries, [held])
            np.testing.assert_array_equal(pool, np.delete(np.arange(len(responses)), held))
        with self.assertRaisesRegex(ValueError, "cannot occur"):
            transfer_candidates(
                np.array([0, 1]), np.array([1]), embeddings, responses, graphs, response_settings()
            )

    def test_validation_inputs_do_not_change_training_selection(self):
        """Even validation embedding and graph-edge changes cannot affect training-only scores."""
        embeddings, responses, graphs = response_arrays()
        first = select_training_variants(embeddings, responses, graphs, response_settings())
        embeddings[3:] = [[-500, 20], [20, -500]]
        graph = graphs["graph_retrieval"].toarray()
        graph[3:, :] = 0
        graph[:, 3:] = 0
        second = select_training_variants(
            embeddings,
            responses,
            {"graph_retrieval": sparse.csr_matrix(graph)},
            response_settings(),
        )
        self.assertEqual(first, second)

    def test_dual_ridge_matches_standardized_sklearn_objective(self):
        """Check ridge scaling, intercept, constant features and missing-query fallback."""
        training = np.array([[1, 2, 3], [2, -1, 3], [4, 2, 3], [np.nan] * 3], dtype=float)
        responses = np.array([[0, 1], [1, 5], [2, -1], [10, 7]], dtype=float)
        query = np.array([[3, 1, 3], [np.nan] * 3], dtype=float)
        predictions = ridge_grid_predictions(training, responses, query, [0.1, 2.0], 1e-12)
        x = training[:3]
        scale = x.std(axis=0)
        scale[scale <= 1e-12] = 1
        for penalty, actual in predictions.items():
            reference = Ridge(alpha=penalty * len(x)).fit((x - x.mean(0)) / scale, responses[:3])
            expected = reference.predict((query[:1] - x.mean(0)) / scale)
            np.testing.assert_allclose(actual[:1], expected, atol=1e-12)
            np.testing.assert_allclose(actual[1], responses.mean(axis=0), atol=1e-12)

    def test_missing_embeddings_and_empty_graph_use_training_mean(self):
        """Neither unavailable embeddings nor an empty neighbourhood invents a response."""
        embeddings, responses, _ = response_arrays()
        embeddings[:] = np.nan
        graphs = {"graph_retrieval": sparse.csr_matrix((5, 5))}
        candidates = transfer_candidates(
            np.arange(3), np.array([3, 4]), embeddings, responses, graphs, response_settings()
        )
        expected = np.tile(responses.mean(axis=0), (2, 1))
        for method, variants in candidates.items():
            for variant, values in variants.items():
                with self.subTest(method=method, variant=variant):
                    np.testing.assert_array_equal(values, expected)

    def test_bank_uses_single_targets_and_equal_target_weights(self):
        """Exclude double perturbations and merge both spellings of a single target."""
        data = SimpleNamespace(
            metadata=SimpleNamespace(train_conditions=["A+ctrl", "A+B", "ctrl+A", "B+ctrl"]),
            train_condition_index=np.array([0, 1, 2, 2, 3]),
            x_train=np.array([[2, 4], [999, 999], [4, 6], [6, 8], [7, 9]], dtype=float),
            controls_fit=np.array([[1, 1], [1, 1]], dtype=float),
        )
        targets, responses = _target_responses(data, "train")
        self.assertEqual(targets, ["A", "B"])
        np.testing.assert_allclose(responses, [[3, 5], [6, 8]])
        self.assertAlmostEqual(responses.mean(axis=0)[0], 4.5)

    def test_graph_duplicates_and_missing_nodes_do_not_inflate_coverage(self):
        """Both formats yield binary simple edges; rewires must preserve full degrees."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nodes = root / "nodes.json"
            biological, rewire = root / "bio.npy", root / "rewire.npy"
            nodes.write_text(json.dumps(["A", "B", "C", "D"]))
            np.save(biological, np.array([[0, 1, 2, 3, 0, 1, 0], [1, 2, 3, 0, 1, 0, 0]]))
            np.save(rewire, np.array([[0, 2], [2, 1], [1, 3], [3, 0]]))
            graphs, coverage = load_response_graphs(
                nodes, biological, [rewire], ["A", "B", "C", "absent"], 2
            )
            self.assertEqual(coverage["graph_retrieval"]["validation_neighbour_counts"], [1, 0])
            self.assertEqual(coverage["rewire_1"]["validation_neighbour_counts"], [2, 0])
            self.assertTrue(np.all(graphs["graph_retrieval"].data == 1))
            self.assertFalse(graphs["graph_retrieval"][3].nnz)
            np.save(rewire, np.array([[0, 2], [2, 1], [1, 3]]))
            with self.assertRaisesRegex(ValueError, "degree sequence"):
                load_response_graphs(nodes, biological, [rewire], ["A", "B", "C"], 2)

    def test_genept_hash_precedes_loading_and_missing_symbols_remain_missing(self):
        """Verify external prior identity before trusted deserialization and preserve exclusions."""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "genept.pkl"
            path.write_bytes(pickle.dumps({"A": [1.0, 2.0]}))
            digest = compute_file_sha256(path)
            values = load_genept_rows(path, digest, ["B", "A"])
            self.assertTrue(np.isnan(values[0]).all())
            np.testing.assert_array_equal(values[1], [1, 2])
            with patch("graphperturb.data_loaders.norman_response.pickle.load") as read:
                with self.assertRaisesRegex(ValueError, "recorded release identity"):
                    load_genept_rows(path, "0" * 64, ["A"])
                read.assert_not_called()

    def test_strict_settings_and_grid_ties(self):
        """Reject coercible budgets and prefer declared ascending grid order for exact ties."""
        for value in (True, 2.5, "10"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                NormanResponseSettings.model_validate(
                    {**response_settings().model_dump(), "bootstrap_draws": value}
                )
        embeddings, responses, _ = response_arrays()
        responses[:] = [2, 1, 3]
        graphs = {"graph_retrieval": sparse.csr_matrix((5, 5))}
        selected, _ = select_training_variants(embeddings, responses, graphs, response_settings())
        self.assertEqual(selected["graph_retrieval"], "weight_0")
        self.assertEqual(selected["genept_retrieval"], "weight_0_k_1")
        self.assertEqual(selected["ridge"], "penalty_0.1")

    def test_cli_uses_only_integrity_checked_development_artifact(self):
        """Run small fixture comparison after deleting raw data with unreadable test sentinels."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            raw = root / "source.h5ad"
            write_fixture(raw, perturb_reserved=True)
            data = prepare_norman(raw, fixture_settings())
            prepared = root / "prepared"
            save_norman(data, prepared)
            raw.unlink()
            nodes = data.metadata.genes
            (root / "nodes.json").write_text(json.dumps(nodes))
            edges = np.array([[i, (i + 1) % len(nodes)] for i in range(len(nodes))])
            np.save(root / "bio.npy", edges.T)
            np.save(root / "rewire.npy", edges)
            vectors = {gene: np.array([i + 1.0, (i % 3) - 1.0]) for i, gene in enumerate(nodes)}
            (root / "genept.pkl").write_bytes(pickle.dumps(vectors))
            inputs = {
                "prepared": "prepared",
                "graph_nodes": "nodes.json",
                "graph_edges": "bio.npy",
                "rewired_edges": ["rewire.npy"],
                "genept_pickle": "genept.pkl",
                "genept_sha256": compute_file_sha256(root / "genept.pkl"),
            }
            (root / "inputs.yaml").write_text(json.dumps(inputs))
            settings = response_settings().model_dump()
            settings["seed"] = settings.pop("bootstrap_seed")
            settings.pop("shuffle_seed")
            (root / "settings.yaml").write_text(yaml.safe_dump({"fixture": settings}))
            main(
                [
                    "fit",
                    "--config",
                    f"{root / 'settings.yaml'}#fixture",
                    "--inputs",
                    str(root / "inputs.yaml"),
                    "--output",
                    str(root / "result"),
                ]
            )
            summary = json.loads((root / "result" / "summary.json").read_text())
            self.assertFalse(summary["test_expression_accessed"])
            self.assertEqual(len(summary["training_targets"]), 4)
            self.assertEqual(len(summary["validation_targets"]), 2)
            mean = summary["metrics"]["training_mean"]
            self.assertAlmostEqual(mean["discrimination"]["mean"], 0.5)
            self.assertAlmostEqual(mean["specificity"]["mean"], 0.0)
            with (prepared / "development.npz").open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                norman_response.fit_norman_response(
                    norman_response.NormanResponseInputs.model_validate(
                        {
                            **inputs,
                            **{
                                name: root / inputs[name]
                                for name in (
                                    "prepared",
                                    "graph_nodes",
                                    "graph_edges",
                                    "genept_pickle",
                                )
                            },
                            "rewired_edges": [root / "rewire.npy"],
                        }
                    ),
                    response_settings(),
                    root / "blocked",
                )
            self.assertFalse((root / "blocked").exists())


if __name__ == "__main__":
    unittest.main()
