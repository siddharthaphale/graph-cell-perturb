"""Check seed-based randomization and distinguish repeats from scientific sample units."""

import json
import unittest
from types import SimpleNamespace

from graphperturb.training.synthetic_fixed_network import optimization_indices
from graphperturb.training.synthetic_graph_comparison import SyntheticComparisonSettings, make_jobs
from graphperturb.utils.configuration_io import read_experiment_configuration
from graphperturb.utils.paths import REPOSITORY_DATA_DIR, RUNS_DIR
from graphperturb.workflows.synthetic_fixed_network import summarize
from graphperturb.workflows.synthetic_graphs import run as run_synthetic


def settings(name: str, **overrides) -> dict:
    """Resolve one shipped compact file without running its workflow."""
    return read_experiment_configuration(
        f"{name}.yaml", name, overrides=overrides,
    )


class GeneticConfigurationTests(unittest.TestCase):
    """Keep released checkpoints, control seeds and preparation roles explicit."""

    def test_k562_repeats_change_only_optimizer_count(self):
        one = settings("genetic_perturbation")
        two = settings("genetic_perturbation", repeats=2)
        self.assertEqual(one["fit"]["seeds"]["master_seed"], 42)
        self.assertEqual(one["fit"]["mlp"]["seed_indices"], [1])
        self.assertEqual(two["fit"]["mlp"]["seed_indices"], [1, 2])
        self.assertEqual(one["fit"]["rewiring"], two["fit"]["rewiring"])
        self.assertEqual(one["adapert"], two["adapert"])
        self.assertEqual(one["fit"]["seeds"], one["score"]["seeds"])
        manifest = json.loads((REPOSITORY_DATA_DIR / "genetic_perturbation_sources.json").read_text())
        self.assertEqual(one["adapert"]["checkpoint_names"], sorted(manifest["k562"]["checkpoint_sha256"]))

    def test_norman_roles_and_bootstraps_follow_one_seed(self):
        ordinary = settings("norman_preparation")["preparation"]
        self.assertEqual([ordinary["split_seed"], ordinary["control_seed"]], [42, 43])
        self.assertEqual([ordinary["graph"]["coordinate_seed"], ordinary["graph"]["rewire_seed"]], [44, 45])
        changed = settings("norman_preparation", seed=7)["preparation"]
        self.assertEqual([changed["split_seed"], changed["control_seed"]], [7, 8])
        self.assertEqual([changed["graph"]["coordinate_seed"], changed["graph"]["rewire_seed"]], [9, 10])
        response = settings("norman_response")
        self.assertEqual([response["bootstrap_seed"], response["shuffle_seed"]], [42, 43])
        self.assertEqual(settings("k562_neighbour_diagnostics")["bootstrap_seed"], 42)

    def test_scientific_and_runtime_options_are_editable(self):
        self.assertEqual(settings("norman_response", bootstrap_draws=50)["bootstrap_draws"], 50)
        self.assertEqual(settings("synthetic_fixed_network", steps=2000)["steps"], 2000)
        runtime = settings("genetic_perturbation", device="cpu", output_root="../results/custom")
        self.assertEqual(runtime["runtime"]["output_root"], "../results/custom")


class SyntheticConfigurationTests(unittest.TestCase):
    """Preserve independent system counts and independent randomization streams."""

    def test_cpu_only_backend_is_explicit(self):
        self.assertEqual(settings("synthetic_graphs", device="auto")["runtime"]["device"], "cpu")
        with self.assertRaisesRegex(ValueError, "CPU execution only"):
            settings("synthetic_graphs", device="cuda")
        context = SimpleNamespace(settings={"runtime": {"device": "cuda"}})
        with self.assertRaisesRegex(ValueError, "CPU execution only"):
            run_synthetic(context)

    def test_optimizer_repeats_do_not_replace_independent_systems(self):
        one = settings("synthetic_graphs")["design"]
        two = settings("synthetic_graphs", repeats=2)["design"]
        for value in (one, two):
            self.assertEqual(value["systems"]["seeds"]["development_systems"], 2)
            self.assertEqual(value["systems"]["seeds"]["evaluation_systems"], 8)
            self.assertEqual(value["evaluation_streams"], [14, 15, 16])
        self.assertEqual(one["systems"]["seeds"]["optimizer_seeds_per_system"], 1)
        self.assertEqual(two["systems"]["seeds"]["optimizer_seeds_per_system"], 2)
        self.assertEqual(one["systems"]["seeds"]["master_seed"], 42)
        first = make_jobs(SyntheticComparisonSettings.model_validate(one), "development", RUNS_DIR)
        second = make_jobs(SyntheticComparisonSettings.model_validate(two), "development", RUNS_DIR)
        self.assertEqual(len(second), 2 * len(first))

    def test_fixed_network_repeats_keep_existing_random_streams(self):
        one = settings("synthetic_fixed_network")
        two = settings("synthetic_fixed_network", repeats=2)
        self.assertEqual(optimization_indices(one), [1])
        self.assertEqual(optimization_indices(two), [1, 2])
        self.assertEqual(one["master_seed"], 42)
        self.assertEqual(one["graph_arms"], two["graph_arms"])
        for name, value in one["seeds"].items():
            self.assertEqual(two["seeds"][name], value)

    def test_single_optimizer_has_no_seed_uncertainty_interval(self):
        one = summarize([0.2])
        self.assertEqual(one["mean"], 0.2)
        self.assertIsNone(one["sd"])
        self.assertIsNone(one["pointwise_seed_t_interval"])
        self.assertIsNotNone(summarize([0.2, 0.3])["pointwise_seed_t_interval"])


if __name__ == "__main__":
    unittest.main()
