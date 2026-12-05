"""Check K562 transfer loading, baselines, retrieval controls, selection and scoring."""

import builtins
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import torch

from graphperturb.data_loaders.genetic_perturbation import (
    group_aggregation_matrix,
    load_k562_prepared,
    load_responses,
)
from graphperturb.metrics.genetic_perturbation import (
    average_rank_discrimination,
    cell_eval_metrics,
    error_metrics,
    paired_contrast,
    summarise_metric,
    top_gene_recovery,
)
from graphperturb.training.perturbation_transfer import (
    K562TransferFitSettings,
    MLPSettings,
    RewiringError,
    _GroupDesign,
    fit_mlp_candidate,
    fit_weighted_ridge,
    hop_neighbourhoods,
    mlp_fitting_limited,
    rewire_undirected_edges,
    run_k562_transfer_fit,
    select_retrieval_variant,
    shrunk_retrieval,
    symmetrised_simple_edges,
    training_group_weights,
    undirected_adjacency,
)
from graphperturb.workflows.genetic_perturbation_scoring import (
    K562TransferScoreSettings,
    bootstrap_indices,
    freeze_k562_selection,
    score_k562_transfer,
)

SEEDS = {"master_seed": 42, "mlp_stream": 1, "rewiring_stream": 2, "bootstrap_stream": 3}
FIT_SETTINGS = {
    "seeds": SEEDS,
    "ridge": {"penalties": [0.001, 0.1, 10.0], "zero_scale_tolerance": 1.0e-12},
    "mlp": {
        "widths": [4, 8],
        "learning_rates": [0.01, 0.001],
        "seed_indices": [1, 2, 3],
        "weight_decay": 0.0001,
        "batch_size": 8,
        "max_updates": 100,
        "validation_every": 10,
        "patience_checks": 3,
        "fitting_limit_window": 50,
        "fitting_limit_relative_improvement": 0.01,
        "checkpoint_every_checks": 2,
    },
    "retrieval": {"genept_neighbours": [2, 5], "graph_hops": [1, 2], "shrinkage": [0.0, 0.5, 1.0]},
    "rewiring": {"count": 2, "swaps_per_edge": 10, "max_attempts_per_edge": 100},
}
SCORE_SETTINGS = {
    "seeds": SEEDS,
    "bootstrap_draws": 200,
    "pointwise_level": 0.95,
    "primary_contrast_count": 3,
    "top_genes": 5,
}
SPLIT_SIZES = {"train": 18, "val": 6, "test": 6}


def write_prepared_fixture(directory: Path, seed: int = 0) -> None:
    """Write a small artificial prepared directory in the exact prepared schema.

    Args:
        directory (Path): Empty destination directory.
        seed (int): Generator seed for the artificial values.

    Returns:
        None: Write every prepared file.
    """
    rng = np.random.default_rng(seed)
    n_genes, n_batches, n_embedding, n_nodes = 40, 6, 8, 50
    genes = [f"G{index}" for index in range(n_genes)]
    splits = [split for split, size in SPLIT_SIZES.items() for _ in range(size)]
    n_perturbations = len(splits)
    names = [f"G{index}" if index < 25 else f"X{index}" for index in range(n_perturbations)]
    available = np.ones(n_perturbations, dtype=bool)
    available[[3, 7]] = False
    embedding = rng.normal(size=(n_perturbations, n_embedding)).astype(np.float32)
    loading = rng.normal(size=(n_embedding, n_genes))
    effects = embedding.astype(float) @ loading * 0.3
    effects[np.arange(25), np.arange(25)] -= 2.0
    genept = embedding.copy()
    genept[~available] = np.nan
    batches = np.array([f"batch{index}" for index in range(n_batches)])
    control_means = rng.normal(loc=2.0, size=(n_batches, n_genes))
    group_rows = []
    for row in range(n_perturbations):
        for batch in rng.choice(n_batches, size=int(rng.integers(1, 4)), replace=False):
            group_rows.append(
                {
                    "perturbation_index": row,
                    "split": splits[row],
                    "batch": str(batches[batch]),
                    "n_cells": int(rng.integers(3, 20)),
                    "control_index": int(batch),
                }
            )
    groups = pl.DataFrame(
        group_rows,
        schema={
            "perturbation_index": pl.Int64,
            "split": pl.String,
            "batch": pl.String,
            "n_cells": pl.Int64,
            "control_index": pl.Int64,
        },
    )
    owner = groups["perturbation_index"].to_numpy()
    cells = groups["n_cells"].to_numpy().astype(float)
    control_index = groups["control_index"].to_numpy()
    group_change = (
        effects[owner]
        + 0.2 * (control_means[control_index] - 2.0)
        + rng.normal(scale=0.1, size=(owner.size, n_genes))
    )
    totals = np.bincount(owner, weights=cells, minlength=n_perturbations)
    perturbation_change = np.zeros((n_perturbations, n_genes))
    np.add.at(perturbation_change, owner, cells[:, None] * group_change)
    perturbation_change /= totals[:, None]
    matched = np.zeros((n_perturbations, n_genes))
    np.add.at(matched, owner, cells[:, None] * control_means[control_index])
    matched /= totals[:, None]
    perturbations = pl.DataFrame(
        {
            "gene": names,
            "condition": [f"{name}+ctrl" for name in names],
            "split": splits,
            "n_cells": totals.astype(np.int64),
            "node_id": np.arange(n_perturbations, dtype=np.int64),
            "genept_available": available,
            "target_panel_index": np.array(
                [index if index < 25 else -1 for index in range(n_perturbations)], dtype=np.int64
            ),
        }
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "genes.json").write_text(json.dumps(genes))
    perturbations.write_parquet(directory / "perturbations.parquet")
    groups.write_parquet(directory / "groups.parquet")
    np.savez(
        directory / "controls.npz",
        batches=batches,
        counts=rng.integers(50, 100, n_batches).astype(np.int64),
        means=control_means,
    )
    np.save(directory / "perturbation_controls.npy", matched)
    np.save(directory / "overall_control_mean.npy", control_means.mean(axis=0))
    np.save(directory / "genept.npy", genept)
    sources = rng.integers(0, n_nodes, 160)
    targets = rng.integers(0, n_nodes, 160)
    edges = np.stack(
        [
            np.concatenate([sources, sources[:10], [4, 5]]),
            np.concatenate([targets, targets[:10], [4, 5]]),
        ]
    )
    np.save(directory / "graph_edges.npy", edges.astype(np.int64))
    (directory / "graph_nodes.json").write_text(
        json.dumps([f"node{index}" for index in range(n_nodes)])
    )
    for split in SPLIT_SIZES:
        rows = np.flatnonzero(np.asarray(splits) == split)
        group_index = np.flatnonzero(groups["split"].to_numpy() == split)
        order = rng.permutation(rows.size) if split == "val" else np.arange(rows.size)
        np.savez(
            directory / f"responses_{split}.npz",
            perturbation_index=rows[order],
            group_index=group_index[::-1],
            group_mean_change=group_change[group_index[::-1]],
            perturbation_mean_change=perturbation_change[rows[order]],
        )
    train = np.flatnonzero(np.asarray(splits) == "train")
    order = rng.permutation(train.size)
    np.savez(
        directory / "adapert_effect_table.npz",
        node_ids=train[order].astype(np.int64),
        table=perturbation_change[train[order]].astype(np.float32),
    )


class K562MetricTest(unittest.TestCase):
    """Check per-perturbation metrics against hand-computed values."""

    def test_error_metrics_hand_checked(self):
        """Compute RMSE, MAE and Pearson for one small profile.

        Returns:
            None: Assert the described behaviour.
        """
        prediction = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
        observed = np.array([[1.0, 2.0, 5.0], [0.0, 1.0, 2.0]])
        scores = error_metrics(prediction, observed)
        np.testing.assert_allclose(scores["rmse"], [np.sqrt(4 / 3), np.sqrt(2 / 3)])
        np.testing.assert_allclose(scores["mae"], [2 / 3, 2 / 3])
        self.assertAlmostEqual(scores["pearson"][0], np.corrcoef([1, 2, 3], [1, 2, 5])[0, 1])
        self.assertTrue(np.isnan(scores["pearson"][1]))

    def test_exact_predictions_score_perfectly(self):
        """Exact predictions give zero error and discrimination one.

        Returns:
            None: Assert the described behaviour.
        """
        observed = np.random.default_rng(1).normal(size=(7, 12))
        scores = error_metrics(observed.copy(), observed)
        np.testing.assert_allclose(scores["rmse"], 0.0)
        np.testing.assert_allclose(scores["pearson"], 1.0)
        np.testing.assert_allclose(average_rank_discrimination(observed.copy(), observed), 1.0)

    def test_constant_predictor_has_chance_mean_discrimination(self):
        """One shared prediction ranks every candidate once, averaging one half.

        Returns:
            None: Assert the described behaviour.
        """
        observed = np.random.default_rng(2).normal(size=(9, 15))
        constant = np.tile(observed.mean(axis=0), (9, 1))
        scores = average_rank_discrimination(constant, observed)
        self.assertAlmostEqual(scores.mean(), 0.5)
        self.assertEqual(len(set(np.round(scores, 12))), 9)

    def test_shuffled_assignment_loses_discrimination(self):
        """Predicting another perturbation's response ranks the true response below it.

        Returns:
            None: Assert the described behaviour.
        """
        observed = np.random.default_rng(3).normal(size=(8, 20))
        permutation = np.roll(np.arange(8), 1)
        shuffled = observed[permutation]
        self.assertTrue(np.all(average_rank_discrimination(shuffled, observed) < 1.0))
        self.assertTrue(np.all(error_metrics(shuffled, observed)["rmse"] > 0))

    def test_tied_distances_use_average_ranks(self):
        """Two equidistant candidates share rank 1.5.

        Returns:
            None: Assert the described behaviour.
        """
        candidates = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 10.0]])
        prediction = np.array([[1.0, 0.0], [2.0, 0.0], [10.0, 10.0]])
        scores = average_rank_discrimination(prediction, candidates)
        self.assertAlmostEqual(scores[0], (3 - 1.5) / 2)
        self.assertAlmostEqual(scores[1], 1.0)

    def test_target_exclusion_drops_gene_from_query_and_candidates(self):
        """A wrong target-gene prediction affects only the unexcluded metrics.

        Returns:
            None: Assert the described behaviour.
        """
        observed = np.random.default_rng(4).normal(size=(5, 6))
        prediction = observed.copy()
        prediction[:, 2] += 50.0
        excluded = np.array([2, 2, 2, 2, -1])
        full = error_metrics(prediction, observed)
        dropped = error_metrics(prediction, observed, excluded)
        np.testing.assert_allclose(dropped["rmse"][:4], 0.0, atol=1e-12)
        self.assertGreater(dropped["rmse"][4], 0)
        self.assertTrue(np.all(full["rmse"] > 0))
        np.testing.assert_allclose(
            average_rank_discrimination(prediction, observed, excluded)[:4], 1.0
        )

    def test_cell_eval_discrimination_matches_direct_loop(self):
        """The aligned cell-eval metrics agree with a direct gene-by-gene reimplementation.

        Returns:
            None: Assert the described behaviour.
        """
        rng = np.random.default_rng(5)
        n, g = 6, 9
        genes = [f"G{i}" for i in range(g)]
        query_genes = ["G1", "G4", "Z", "G0", "G8", "Y"]
        observed, prediction = rng.normal(size=(n, g)), rng.normal(size=(n, g))
        prediction[3] = observed[3]
        controls, overall = rng.normal(size=(n, g)), rng.normal(size=g)
        scores = cell_eval_metrics(prediction, observed, controls, overall, query_genes, genes)
        expected, maes, pearsons = [], [], []
        for p in range(n):
            distances = []
            for t in range(n):
                total = 0.0
                for j in range(g):
                    if genes[j] == query_genes[p]:
                        continue
                    total += abs(
                        abs(controls[t, j] + observed[t, j] - overall[j])
                        - abs(controls[p, j] + prediction[p, j] - overall[j])
                    )
                distances.append(total)
            rank = list(np.argsort(np.array(distances))).index(p)
            expected.append(1 - rank / n)
            maes.append(np.mean(np.abs(prediction[p] - observed[p])))
            pearsons.append(
                np.corrcoef(
                    controls[p] + prediction[p] - overall, controls[p] + observed[p] - overall
                )[0, 1]
            )
        np.testing.assert_allclose(scores["discrimination_l1_ce"], expected)
        np.testing.assert_allclose(scores["mae_ce"], maes)
        np.testing.assert_allclose(scores["pearson_delta_ce"], pearsons)

    def test_top_gene_recovery(self):
        """Overlap and direction use the observed top genes.

        Returns:
            None: Assert the described behaviour.
        """
        observed = np.array([[5.0, -4.0, 0.1, 0.2]])
        prediction = np.array([[1.0, 3.0, 0.0, 9.0]])
        scores = top_gene_recovery(prediction, observed, 2)
        self.assertAlmostEqual(scores["top_gene_overlap"][0], 0.5)
        self.assertAlmostEqual(scores["top_gene_direction"][0], 0.5)


class K562FittingComponentTest(unittest.TestCase):
    """Check ridge, retrieval, rewiring and selection components."""

    def test_ridge_matches_brute_force_weighted_solve(self):
        """The eigendecomposition solution equals the normal equations with free intercept.

        Returns:
            None: Assert the described behaviour.
        """
        rng = np.random.default_rng(6)
        x, y = rng.normal(size=(25, 4)), rng.normal(size=(25, 3))
        weights = rng.uniform(0.1, 1.0, 25)
        weights /= weights.sum()
        query = rng.normal(size=(5, 4))
        penalty = 0.7
        predictions, coefficients = fit_weighted_ridge(
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(weights),
            [penalty],
            {"q": torch.from_numpy(query)},
        )
        design = np.concatenate([np.ones((25, 1)), x], axis=1)
        system = design.T @ (weights[:, None] * design) + penalty * np.diag([0.0, 1, 1, 1, 1])
        solution = np.linalg.solve(system, design.T @ (weights[:, None] * y))
        expected = np.concatenate([np.ones((5, 1)), query], axis=1) @ solution
        np.testing.assert_allclose(predictions[penalty]["q"].numpy(), expected, atol=1e-10)
        beta, intercept = coefficients(penalty)
        np.testing.assert_allclose(beta.numpy(), solution[1:], atol=1e-10)
        np.testing.assert_allclose(intercept.numpy(), solution[0], atol=1e-10)

    def test_hop_neighbourhoods_on_path_graph(self):
        """Hop limits count undirected paths through any node, excluding the query.

        Returns:
            None: Assert the described behaviour.
        """
        edges = symmetrised_simple_edges(np.array([[1, 0, 2, 3, 3, 4], [0, 1, 1, 2, 3, 5]]), 6)
        np.testing.assert_array_equal(edges, [[0, 1], [1, 2], [2, 3], [4, 5]])
        adjacency = undirected_adjacency(edges, 6)
        candidates = np.array([3, 1, 5])
        neighbourhoods = hop_neighbourhoods(adjacency, np.array([0, -1, 4]), candidates, [1, 2, 3])
        self.assertEqual(neighbourhoods[1][0].tolist(), [1])
        self.assertEqual(neighbourhoods[2][0].tolist(), [1])
        self.assertEqual(sorted(neighbourhoods[3][0].tolist()), [0, 1])
        self.assertEqual(neighbourhoods[3][1].tolist(), [])
        self.assertEqual(neighbourhoods[1][2].tolist(), [2])

    def test_retrieval_falls_back_to_training_mean(self):
        """Queries without neighbours predict the training mean for every shrinkage.

        Returns:
            None: Assert the described behaviour.
        """
        table = np.array([[1.0, 1.0], [3.0, 3.0]])
        mean = np.array([0.0, 0.0])
        prediction = shrunk_retrieval([np.array([0, 1]), np.zeros(0, dtype=int)], table, mean, 0.5)
        np.testing.assert_allclose(prediction, [[1.0, 1.0], [0.0, 0.0]])

    def test_rewiring_preserves_degrees_without_self_or_multi_edges(self):
        """Double-edge swaps keep degrees and edge count and report overlap.

        Returns:
            None: Assert the described behaviour.
        """
        rng = np.random.default_rng(7)
        edges = symmetrised_simple_edges(rng.integers(0, 60, size=(2, 300)), 60)
        rewired, record = rewire_undirected_edges(edges, 60, 11, 10, 100)
        np.testing.assert_array_equal(
            np.bincount(edges.ravel(), minlength=60), np.bincount(rewired.ravel(), minlength=60)
        )
        self.assertEqual(rewired.shape, edges.shape)
        self.assertTrue(np.all(rewired[:, 0] < rewired[:, 1]))
        self.assertEqual(np.unique(rewired[:, 0] * 60 + rewired[:, 1]).size, edges.shape[0])
        self.assertEqual(record["accepted_swaps"], 10 * edges.shape[0])
        self.assertTrue(0 <= record["edge_overlap"] < 0.5)
        again, _ = rewire_undirected_edges(edges, 60, 11, 10, 100)
        np.testing.assert_array_equal(rewired, again)

    def test_rewiring_failure_invalidates_instead_of_reseeding(self):
        """A complete graph admits no swap, so the budget is exhausted.

        Returns:
            None: Assert the described behaviour.
        """
        complete = np.array([[a, b] for a in range(4) for b in range(a + 1, 4)])
        with self.assertRaises(RewiringError):
            rewire_undirected_edges(complete, 4, 3, 1, 5)

    def test_selection_ties_prefer_shrinkage_then_smaller_neighbourhood(self):
        """Exact ties choose the smaller shrinkage weight, then the smaller neighbourhood.

        Returns:
            None: Assert the described behaviour.
        """
        scores = {(5, 0.5): 1.0, (2, 0.5): 1.0, (2, 1.0): 1.0, (5, 0.0): 2.0}
        self.assertEqual(select_retrieval_variant(scores), (2, 0.5))
        self.assertEqual(select_retrieval_variant({(5, 0.0): 1.0, (2, 0.0): 1.0}), (2, 0.0))

    def test_fitting_limit_carries_forward_stopped_seeds(self):
        """Late seed-mean improvement of at least one percent flags the search.

        Returns:
            None: Assert the described behaviour.
        """
        settings = MLPSettings.model_validate(FIT_SETTINGS["mlp"])
        stopped = [{"update": 10, "rmse": 1.0}, {"update": 20, "rmse": 1.1}]
        late = [{"update": u, "rmse": 1.0 if u <= 50 else 0.9} for u in range(10, 101, 10)]
        flat = [{"update": u, "rmse": 1.0} for u in range(10, 101, 10)]
        record = mlp_fitting_limited({"late": [stopped, late], "flat": [stopped, flat]}, settings)
        self.assertAlmostEqual(record["configurations"]["late"]["relative_improvement"], 0.05)
        self.assertTrue(record["configurations"]["late"]["flagged"])
        self.assertFalse(record["configurations"]["flat"]["flagged"])
        self.assertTrue(record["fitting_limited"])


class K562BootstrapTest(unittest.TestCase):
    """Check that bootstrap draws are shared across methods."""

    def test_contrast_draws_pair_whole_perturbations(self):
        """Each draw's contrast equals the difference of the two methods' draw means.

        Returns:
            None: Assert the described behaviour.
        """
        settings = K562TransferScoreSettings.model_validate(SCORE_SETTINGS)
        draws, seed = bootstrap_indices(12, settings)
        again, _ = bootstrap_indices(12, settings)
        np.testing.assert_array_equal(draws, again)
        self.assertIsInstance(seed, int)
        rng = np.random.default_rng(8)
        first, second = rng.normal(size=12), rng.normal(size=12) + 1.0
        contrast = paired_contrast(first, second, "rmse", draws, {"pointwise": 0.95})
        differences = second[draws].mean(axis=1) - first[draws].mean(axis=1)
        np.testing.assert_allclose(
            contrast["intervals"]["pointwise"], np.quantile(differences, [0.025, 0.975])
        )
        self.assertAlmostEqual(contrast["effect"], float(np.mean(second - first)))
        same = paired_contrast(first, first, "rmse", draws, {"pointwise": 0.95})
        self.assertEqual(same["intervals"]["pointwise"], [0.0, 0.0])
        undefined = summarise_metric(np.array([1.0, np.nan, 3.0] * 4), draws, 0.95)
        self.assertEqual((undefined["defined"], undefined["denominator"]), (8, 12))


class K562WorkflowTest(unittest.TestCase):
    """Run loading, fitting, freezing and scoring on the artificial prepared directory."""

    def setUp(self):
        """Write a fresh prepared directory.

        Returns:
            None: Store the prepared fixture paths.
        """
        self.root = Path(tempfile.mkdtemp()).resolve()
        self.prepared = self.root / "prepared"
        write_prepared_fixture(self.prepared)

    def tearDown(self):
        """Remove the temporary directory.

        Returns:
            None: Delete the fixture files.
        """
        shutil.rmtree(self.root)

    def test_loader_reorders_and_gates_test_responses(self):
        """Responses follow stored order and test responses need explicit access.

        Returns:
            None: Assert the described behaviour.
        """
        data = load_k562_prepared(self.prepared)
        val = load_responses(data, "val")
        np.testing.assert_array_equal(val.perturbation_index, data.split_rows("val"))
        with self.assertRaises(PermissionError):
            load_responses(data, "test")
        self.assertEqual(
            load_responses(data, "test", test_access=True).perturbation_mean_change.shape, (6, 40)
        )
        table = data.training_effect_table()
        np.testing.assert_allclose(
            table, load_responses(data, "train").perturbation_mean_change, atol=1e-5
        )

    def test_aggregation_weights_follow_cell_counts(self):
        """Group weights sum to one within perturbation, and to one overall for fitting.

        Returns:
            None: Assert the described behaviour.
        """
        data = load_k562_prepared(self.prepared)
        matrix = group_aggregation_matrix(data, "test")
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0)
        groups = data.split_groups("test")
        cells = data.groups["n_cells"].to_numpy()[groups]
        owner = data.groups["perturbation_index"].to_numpy()[groups]
        first = owner == owner[0]
        np.testing.assert_allclose(matrix[0, first], cells[first] / cells[first].sum())
        weights = training_group_weights(data)
        self.assertAlmostEqual(weights.sum(), 1.0)
        train_owner = data.groups["perturbation_index"].to_numpy()[data.split_groups("train")]
        np.testing.assert_allclose(np.bincount(train_owner, weights=weights), 1 / 18)

    def test_mlp_resume_matches_uninterrupted_fit(self):
        """Resuming from a saved optimizer and generator state reproduces the full fit.

        Returns:
            None: Assert the described behaviour.
        """
        data = load_k562_prepared(self.prepared)
        design = _GroupDesign(data, K562TransferFitSettings.model_validate(FIT_SETTINGS))
        train, val = load_responses(data, "train"), load_responses(data, "val")
        tensors = {
            "train_x": torch.as_tensor(design.features["train"], dtype=torch.float32),
            "train_y": torch.as_tensor(train.group_mean_change, dtype=torch.float32),
            "val_x": torch.as_tensor(design.features["val"], dtype=torch.float32),
            "val_agg": torch.as_tensor(design.aggregation["val"]),
            "val_y": torch.as_tensor(val.perturbation_mean_change),
        }
        full = MLPSettings.model_validate({**FIT_SETTINGS["mlp"], "patience_checks": 100})
        short = MLPSettings.model_validate(
            {
                **FIT_SETTINGS["mlp"],
                "patience_checks": 100,
                "max_updates": 50,
                "fitting_limit_window": 30,
            }
        )
        uninterrupted = fit_mlp_candidate(design, tensors, 4, 0.01, [5, 6], full, self.root / "a")
        fit_mlp_candidate(design, tensors, 4, 0.01, [5, 6], short, self.root / "b")
        resumed = fit_mlp_candidate(design, tensors, 4, 0.01, [5, 6], full, self.root / "b")
        self.assertEqual(resumed["update"], 100)
        self.assertEqual(resumed["trajectory"], uninterrupted["trajectory"])
        self.assertEqual(resumed["best_rmse"], uninterrupted["best_rmse"])

    def test_loader_rejects_inconsistent_cell_counts(self):
        """Perturbation cell counts must equal their groups' sum.

        Returns:
            None: Assert the described behaviour.
        """
        path = self.prepared / "perturbations.parquet"
        rows = pl.read_parquet(path)
        rows.with_columns(pl.col("n_cells") + 1).write_parquet(path)
        with self.assertRaises(ValueError):
            load_k562_prepared(self.prepared)

    def test_fit_freeze_score_without_test_responses_until_scoring(self):
        """Fitting never opens test responses; scoring requires the freeze and explicit access.

        Returns:
            None: Assert the described behaviour.
        """
        settings = K562TransferFitSettings.model_validate(FIT_SETTINGS)
        hidden = self.root / "hidden_responses_test.npz"
        shutil.move(self.prepared / "responses_test.npz", hidden)
        opened = []
        original_open = builtins.open

        def recording_open(file, *args, **kwargs):
            """Record every opened path before opening it.

            Args:
                file (object): Path or descriptor.
                *args (object): Positional open arguments.
                **kwargs (object): Keyword open arguments.

            Returns:
                object: Opened file.
            """
            opened.append(os.fspath(file) if isinstance(file, (str, os.PathLike)) else str(file))
            return original_open(file, *args, **kwargs)

        fits = self.root / "fits"
        with mock.patch("builtins.open", recording_open):
            summary = run_k562_transfer_fit(self.prepared, fits, settings, device="cpu")
        self.assertFalse([path for path in opened if "responses_test" in path])
        self.assertTrue([path for path in opened if "responses_val" in path])
        self.assertEqual(
            set(summary),
            {
                "training_mean",
                "ridge",
                "mlp",
                "genept_retrieval",
                "graph_retrieval",
                "rewired_retrieval",
            },
        )
        mlp = json.loads((fits / "methods" / "mlp.json").read_text())
        self.assertEqual(len(mlp["variants"]), 12)
        self.assertEqual(len(mlp["selected"]), 3)
        self.assertIn("fitting_limited", mlp["fitting_limit"])
        rewired = json.loads((fits / "methods" / "rewired_retrieval.json").read_text())
        self.assertEqual(rewired["valid_rewires"], 2)
        self.assertIn("edge_overlap", rewired["rewires"]["rewire1"]["swaps"])
        for unit in ("training_mean/mean", "ridge/lambda0.1", "graph_retrieval/hops1_shrink0.5"):
            with np.load(fits / "predictions" / unit / "test.npz") as saved:
                self.assertEqual(saved["mean_change"].shape, (6, 40))
        resumed = run_k562_transfer_fit(self.prepared, fits, settings, device="cpu", resume=True)
        self.assertEqual(resumed, summary)
        shutil.move(hidden, self.prepared / "responses_test.npz")
        with self.assertRaises(FileNotFoundError):
            freeze_k562_selection(self.prepared, fits)
        data = load_k562_prepared(self.prepared)
        rng = np.random.default_rng(9)
        for checkpoint in ("seed1", "seed2", "seed3"):
            for split in ("val", "test"):
                rows = data.split_rows(split)
                with np.load(
                    fits / "predictions" / "training_mean" / "mean" / f"{split}.npz"
                ) as base:
                    change = base["mean_change"] + rng.normal(
                        scale=0.1, size=base["mean_change"].shape
                    )
                directory = fits / "predictions" / "adapert" / checkpoint
                directory.mkdir(parents=True, exist_ok=True)
                np.savez(directory / f"{split}.npz", perturbation_index=rows, mean_change=change)
        frozen = freeze_k562_selection(self.prepared, fits)
        self.assertTrue(frozen["adapert_complete"])
        score_settings = K562TransferScoreSettings.model_validate(SCORE_SETTINGS)
        with self.assertRaises(PermissionError):
            score_k562_transfer(
                self.prepared, fits, self.root / "refused", score_settings, test_access=False
            )
        self.assertFalse((self.root / "refused").exists())
        result = score_k562_transfer(
            self.prepared, fits, self.root / "scores", score_settings, test_access=True
        )
        self.assertEqual(
            set(result["primary_contrasts"]),
            {"adapert_vs_strongest_nongraph", "graph_vs_rewired_mean", "graph_vs_genept_retrieval"},
        )
        summary = json.loads((self.root / "scores" / "summary.json").read_text())
        rmse = summary["primary_contrasts"]["graph_vs_rewired_mean"]["metrics"]["rmse"]
        self.assertEqual(set(rmse["intervals"]), {"pointwise", "bonferroni"})
        self.assertEqual(summary["targets_outside_panel"], 5)
        table = pl.read_parquet(self.root / "scores" / "per_perturbation_scores.parquet")
        self.assertEqual(table.filter(pl.col("level") == "unit")["unit"].n_unique(), 12)
        self.assertTrue((self.root / "scores" / "summary.md").read_text().startswith("| Method |"))
        np.savez(
            fits / "predictions" / "ridge" / summary_selected(fits, "ridge") / "test.npz",
            perturbation_index=data.split_rows("test"),
            mean_change=np.zeros((6, 40)),
        )
        with self.assertRaises(ValueError):
            score_k562_transfer(
                self.prepared, fits, self.root / "changed", score_settings, test_access=True
            )


class K562DefaultConfigurationTest(unittest.TestCase):
    """Check that the entry point's default presets validate."""

    def test_default_presets_validate(self):
        """The fit and score presets construct their settings schemas.

        Returns:
            None: Assert the described behaviour.
        """
        from graphperturb.utils.configuration_io import read_experiment_configuration

        configuration = read_experiment_configuration("genetic_perturbation.yaml", "genetic_perturbation")
        fit = K562TransferFitSettings.model_validate(configuration["fit"])
        score = K562TransferScoreSettings.model_validate(configuration["score"])
        self.assertEqual(fit.seeds, score.seeds)
        self.assertEqual(len(fit.mlp.widths) * len(fit.mlp.learning_rates), 4)
        self.assertEqual(fit.seeds.master_seed, 42)
        self.assertEqual(fit.mlp.seed_indices, [1])


def summary_selected(fits: Path, method: str) -> str:
    """Return a method's first selected variant name.

    Args:
        fits (Path): Fit directory.
        method (str): Method name.

    Returns:
        str: Selected variant.
    """
    return json.loads((fits / "methods" / f"{method}.json").read_text())["selected"][0]


if __name__ == "__main__":
    unittest.main()
