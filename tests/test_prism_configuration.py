"""Protect compact PRISM recipes, seed pairing, and conditional intervals."""

import unittest

import numpy as np

from graphperturb.metrics.prism_paired_comparisons import (
    PairedComparisonSettings,
    crossed_paired_intervals,
)
from graphperturb.utils.configuration_io import read_experiment_configuration


class PrismConfigurationTests(unittest.TestCase):
    def test_repeat_changes_do_not_change_the_fixed_input_control(self) -> None:
        one = read_experiment_configuration("prism_signaling.yaml", "prism_signaling")
        two = read_experiment_configuration(
            "prism_signaling.yaml", "prism_signaling", overrides={"repeats": 2},
        )
        self.assertEqual(one["seeds"], [42])
        self.assertEqual(two["seeds"], [42, 43])
        self.assertEqual(one["controls"], two["controls"])
        PairedComparisonSettings.model_validate(one["paired_comparisons"])
        changed = read_experiment_configuration(
            "prism_signaling.yaml", "prism_signaling", overrides={"seed": 17, "repeats": 2},
        )
        self.assertEqual(changed["seeds"], [17, 18])
        self.assertEqual(changed["controls"]["rewired"]["seed"], 17)

    def test_scientific_overrides_and_residual_anchor_are_resolved(self) -> None:
        changed = read_experiment_configuration(
            "prism_signaling.yaml", "prism_signaling", overrides={"learning_rates": [0.001]},
        )
        self.assertEqual(changed["selection"]["learning_rates"], [0.001])
        residual = read_experiment_configuration("prism_residual.yaml", "prism_residual")
        two = read_experiment_configuration(
            "prism_residual.yaml", "prism_residual", overrides={"repeats": 2},
        )
        self.assertEqual(residual["seeds"], [42])
        self.assertEqual(two["seeds"], [42, 43])
        self.assertEqual(residual["bootstrap_seed"], 42)
        anchor = read_experiment_configuration(
            residual["anchor_config"], "prism_elastic_net",
        )
        self.assertEqual(anchor["reference"]["elastic_net"]["preferred_genes"], 2000)

    def test_single_fit_uses_the_conditional_cell_interval(self) -> None:
        y = np.zeros((6, 2))
        prediction = np.ones((1, 6, 2))
        reference = np.zeros_like(prediction)
        result = crossed_paired_intervals(
            y, prediction, reference, np.ones_like(y, dtype=bool), repetitions=20, seed=42,
        )
        self.assertEqual(result["paired_training_seeds"], 1)
        self.assertEqual(result["mean_seed_equal_drug_mse_difference"], 1.0)
        self.assertEqual(result["conditional_cell_95_ci"], [1.0, 1.0])
        self.assertEqual(result["crossed_seed_cell_95_ci"], result["conditional_cell_95_ci"])
