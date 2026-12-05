"""Check generator equations, graph interventions and independent-system intervals."""

import unittest

import numpy as np
import torch

from graphperturb.metrics.synthetic_systems import (
    paired_t_interval,
    row_rmse,
    training_mean_rmse,
)
from graphperturb.training.synthetic_graph_systems import (
    GRAPH_ARMS,
    SyntheticSystemSettings,
    arm_inputs,
    build_synthetic_model,
    generate_synthetic_system,
    resolve_synthetic_seeds,
    subset_split,
    synthetic_arrays,
    synthetic_response,
)


def _system_settings(**fitting: object) -> SyntheticSystemSettings:
    """Declare small fixture systems with the retained graph dimensions.

    Args:
        **fitting (object): Optional fitting-setting replacements.

    Returns:
        SyntheticSystemSettings: Validated fixture settings with a fixture-only master seed.
    """
    return SyntheticSystemSettings.model_validate(
        {
            "seeds": {
                "master_seed": 11,
                "system_stream": 4,
                "rewire_stream": 5,
                "optimizer_stream": 6,
                "development_systems": 1,
                "evaluation_systems": 2,
                "optimizer_seeds_per_system": 1,
            },
            "generator": {
                "nodes": 16,
                "in_out_degree": 3,
                "output_genes": 6,
                "topology_attempts_per_edge": 50,
                "rewire_attempts_per_edge": 50,
                "amplitude_low": 0.5,
                "amplitude_high": 1.5,
                "neighbour_local_weight": 0.25,
                "mechanism_scale": 0.8,
                "linear_scale": 0.2,
                "constant_spread": 0.2,
                "training_rows": 64,
                "nested_training_rows": [16, 32],
                "validation_rows": 32,
                "held_rows": 32,
            },
            "architecture": {
                "graph": {"hidden": 16, "layers": 2, "context_dim": 16},
                "response_hidden_dim": 24,
                "max_parameter_gap": 0.05,
            },
            "fitting": {
                "learning_rates": [0.01, 0.001],
                "weight_decay": 0.0001,
                "batch_size": 8,
                "gradient_clip": 5.0,
                "validation_every": 10,
                "update_caps": [20, 40],
                "resume_every": 10,
            }
            | fitting,
            "max_workers": 2,
        }
    )


def _system(index: int = 0):
    """Generate one fixture system.

    Args:
        index (int): System index.

    Returns:
        tuple: Settings, resolved seeds and the generated system.
    """
    settings = _system_settings()
    seeds = resolve_synthetic_seeds(settings.seeds)
    return settings, seeds, generate_synthetic_system(settings, seeds, index)


def _direct_response(split, system, law, generator) -> np.ndarray:
    """Evaluate a response law row by row from the edge list.

    Args:
        split (SyntheticSplit): Generated inputs.
        system (SyntheticSystem): Graph and readout.
        law (str): Response law.
        generator (SyntheticGeneratorSettings): Coefficients.

    Returns:
        np.ndarray: Loop-calculated responses.
    """
    edges = system.graph.edge_index.T.tolist()
    result = np.zeros((len(split.target), generator.output_genes))
    for row in range(len(split.target)):
        x = [float(value) for value in split.state[row]]
        t = int(split.target[row])
        sources = [source for source, target in edges if target == t]
        neighbour = sum(x[source] for source in sources) / len(sources)
        local = x[t]
        z = {
            "neighbour": neighbour + 0.25 * local,
            "interaction": local * neighbour,
            "local": local,
        }[law]
        a = float(split.amplitude[row])
        for output in range(generator.output_genes):
            linear = sum(x[node] * system.linear[node, output] for node in range(len(x)))
            result[row, output] = 0.8 * a * np.tanh(z) * system.loading[output] + 0.2 * linear
    return result


class GenerationTests(unittest.TestCase):
    """Check seeds, graphs, balanced splits and response laws."""

    def test_laws_match_direct_loop_calculation(self):
        """Compare every law with an independent row-wise calculation.

        Returns:
            None: Assert agreement to float64 rounding.
        """
        settings, _, system = _system()
        split = subset_split(system.splits["training"], 32)
        for law in ("neighbour", "interaction", "local"):
            with self.subTest(law=law):
                np.testing.assert_allclose(
                    synthetic_response(split, system, law, settings.generator),
                    _direct_response(split, system, law, settings.generator),
                    rtol=0,
                    atol=1e-12,
                )

    def test_loadings_and_readout_scales(self):
        """Check unit-RMS loadings and readout shape.

        Returns:
            None: Assert the declared normalization.
        """
        _, _, system = _system()
        self.assertAlmostEqual(float(np.sqrt(np.mean(system.loading**2))), 1.0, places=12)
        self.assertEqual(system.linear.shape, (16, 6))

    def test_targets_balance_every_split_and_nested_subset(self):
        """Check exact target balance in nested prefixes and other splits.

        Returns:
            None: Assert equal target counts and amplitude range.
        """
        _, _, system = _system()
        training = system.splits["training"]
        for rows in (16, 32, 64):
            counts = np.bincount(training.target[:rows], minlength=16)
            self.assertTrue((counts == rows // 16).all())
        for name in ("validation", "held"):
            counts = np.bincount(system.splits[name].target, minlength=16)
            self.assertTrue((counts == 2).all())
        self.assertTrue(((training.amplitude >= 0.5) & (training.amplitude <= 1.5)).all())
        self.assertFalse(np.array_equal(training.target[:16], np.repeat(np.arange(16), 1)))

    def test_graph_is_simple_and_regular(self):
        """Check in/out degree three without self-edges or duplicates for each system.

        Returns:
            None: Assert simple regular directed graphs.
        """
        settings = _system_settings()
        seeds = resolve_synthetic_seeds(settings.seeds)
        edges = []
        for index in range(3):
            graph = generate_synthetic_system(settings, seeds, index).graph
            source, target = graph.edge_index
            self.assertTrue((torch.bincount(source, minlength=16) == 3).all())
            self.assertTrue((torch.bincount(target, minlength=16) == 3).all())
            self.assertFalse((source == target).any())
            self.assertEqual(len(set(map(tuple, graph.edge_index.T.tolist()))), 48)
            edges.append(sorted(map(tuple, graph.edge_index.T.tolist())))
        self.assertNotEqual(edges[0], edges[1])

    def test_rewire_preserves_degrees_and_changes_edges(self):
        """Check the rewired control's directed degrees and changed edge set.

        Returns:
            None: Assert equal degrees and a different, simple edge set.
        """
        _, _, system = _system()
        original, rewired = system.graph.edge_index, system.rewired_graph.edge_index
        for side in (0, 1):
            self.assertTrue(
                torch.equal(
                    torch.bincount(original[side], minlength=16),
                    torch.bincount(rewired[side], minlength=16),
                )
            )
        self.assertFalse((rewired[0] == rewired[1]).any())
        before = set(map(tuple, original.T.tolist()))
        after = set(map(tuple, rewired.T.tolist()))
        self.assertEqual(len(after), 48)
        self.assertLess(len(before & after), 48 // 2)

    def test_seed_streams_are_resolved_and_independent(self):
        """Check deterministic, distinct seeds and stable sub-stream positions.

        Returns:
            None: Assert reproducible and distinct integer seeds.
        """
        settings = _system_settings()
        first = resolve_synthetic_seeds(settings.seeds)
        self.assertEqual(first, resolve_synthetic_seeds(settings.seeds))
        self.assertEqual([record["role"] for record in first], ["development", *["evaluation"] * 2])
        values = [
            value
            for record in first
            for key, value in record.items()
            if key not in ("index", "role", "optimizer")
        ] + [seed for record in first for seed in record["optimizer"]]
        self.assertEqual(len(values), len(set(values)))
        child = np.random.SeedSequence([11, 4]).spawn(3)[1].spawn(5)[4]
        self.assertEqual(first[1]["held"], int(child.generate_state(1)[0]))

    def test_optimization_override_preserves_generated_systems(self):
        """An optimisation override changes weights and minibatches, preserving every system.

        Returns:
            None: Compare all generated, rewired and optimiser seed identities.
        """
        original = _system_settings().seeds
        changed = original.model_copy(update={"optimization_seed": 491})
        original_records = resolve_synthetic_seeds(original)
        changed_records = resolve_synthetic_seeds(changed)
        for before, after in zip(original_records, changed_records, strict=True):
            self.assertNotEqual(before["optimizer"], after["optimizer"])
            self.assertEqual(
                {key: value for key, value in before.items() if key != "optimizer"},
                {key: value for key, value in after.items() if key != "optimizer"},
            )

    def test_model_inputs_route_target_amplitude_and_summaries(self):
        """Check fingerprint amplitude, one-hot targets and graph summaries.

        Returns:
            None: Assert the declared input columns.
        """
        settings, _, system = _system()
        split = system.splits["validation"]
        arrays = synthetic_arrays(system, split, "neighbour", settings.generator)
        rows = np.arange(len(split.target))
        np.testing.assert_array_equal(arrays["fingerprint"][:, -1], split.amplitude)
        np.testing.assert_array_equal(arrays["target"].argmax(1), split.target)
        np.testing.assert_array_equal(arrays["spread"], np.full((32, 16), 0.2, np.float32))
        self.assertEqual(arrays["raw"].shape, (32, 65))
        np.testing.assert_array_equal(arrays["summary"][:, -2], split.state[rows, split.target])
        edges = system.graph.edge_index.T.tolist()
        direct = [
            np.mean([split.state[row, s] for s, t in edges if t == split.target[row]])
            for row in rows
        ]
        np.testing.assert_allclose(arrays["summary"][:, -1], direct, rtol=0, atol=1e-6)


class ModelPathTests(unittest.TestCase):
    """Check arm construction, information routes and parameter matching."""

    def test_nodewise_target_state_ignores_neighbours(self):
        """Change one incoming neighbour's state with open message gates.

        Returns:
            None: Assert nodewise target states are unchanged and biological ones change.
        """
        settings, seeds, system = _system()
        arrays = synthetic_arrays(
            system, system.splits["validation"], "neighbour", settings.generator
        )
        target = int(system.splits["validation"].target[0])
        source = next(s for s, t in system.graph.edge_index.T.tolist() if t == target)
        changed = {}
        for arm in ("correct_graph", "nodewise_graph"):
            model = build_synthetic_model(arm, system, settings, 3)
            with torch.no_grad():
                for layer in model.context.layers:
                    layer.message_scale.fill_(0.7)
            mean, spread, _, targets = arm_inputs(arrays, arm)
            mean, spread, targets = mean[:1], spread[:1], targets[:1]
            edited = mean.clone()
            edited[0, source] += 2.0
            with torch.no_grad():
                before = model.context.encode_node_summaries(mean, spread, targets)[0, target]
                after = model.context.encode_node_summaries(edited, spread, targets)[0, target]
            changed[arm] = float((after - before).abs().max())
        self.assertEqual(changed["nodewise_graph"], 0.0)
        self.assertGreater(changed["correct_graph"], 1e-4)

    def test_graph_family_shares_initialization_and_differs_in_operators(self):
        """Check paired initialization across graph arms.

        Returns:
            None: Assert equal parameters and distinct operators.
        """
        settings, _, system = _system()
        models = {arm: build_synthetic_model(arm, system, settings, 5) for arm in GRAPH_ARMS}
        reference = dict(models["correct_graph"].named_parameters())
        for arm in GRAPH_ARMS[1:]:
            for name, value in models[arm].named_parameters():
                self.assertTrue(torch.equal(value, reference[name]))
        operators = [models[arm].context.operator_0.to_dense() for arm in GRAPH_ARMS]
        self.assertFalse(torch.equal(operators[0], operators[1]))
        self.assertFalse(torch.equal(operators[0], operators[2]))
        self.assertTrue(torch.equal(operators[2], torch.eye(16)))


class ScoringTests(unittest.TestCase):
    """Check hand-calculated scores and the development selection rule."""

    def test_row_rmse_and_training_mean(self):
        """Check hand-calculated mean-row RMSE values.

        Returns:
            None: Assert exact small examples.
        """
        truth = np.array([[0.0, 0.0], [3.0, 4.0]])
        self.assertEqual(row_rmse(truth, truth), 0.0)
        self.assertAlmostEqual(row_rmse(np.zeros((2, 2)), truth), np.sqrt(12.5) / 2, places=12)
        training = np.array([[1.0, 1.0], [3.0, 3.0]])
        scored = np.array([[2.0, 2.0], [2.0, 4.0]])
        self.assertAlmostEqual(training_mean_rmse(training, scored), np.sqrt(2) / 2, places=12)
        shuffled = truth[::-1]
        self.assertAlmostEqual(row_rmse(shuffled, truth), np.sqrt(12.5), places=12)

    def test_paired_t_interval(self):
        """Check a hand-calculated two-degree-of-freedom interval.

        Returns:
            None: Assert mean, standard error and t bounds.
        """
        interval = paired_t_interval([1.0, 2.0, 3.0], 0.95)
        self.assertAlmostEqual(interval["standard_error"], 1 / np.sqrt(3), places=12)
        self.assertAlmostEqual(interval["lower"], 2 - 4.302652729911275 / np.sqrt(3), places=9)
        self.assertAlmostEqual(interval["upper"], 2 + 4.302652729911275 / np.sqrt(3), places=9)
        self.assertEqual(interval["degrees_of_freedom"], 2)
