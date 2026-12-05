"""Qualify refitted information controls without changing outcomes or exclusions."""

import unittest

import numpy as np
import test_mean_response_training as training_fixture
import torch
from pydantic import ValidationError

from graphperturb.graphs.expression_biology import (
    ExpressionBiologyGraph,
    rewire_expression_biology_targets,
)
from graphperturb.training.mean_response import mean_response_features
from graphperturb.training.mean_response_information import (
    MeanResponseInformationSettings,
    apply_mean_response_information,
)


def _settings(**overrides) -> MeanResponseInformationSettings:
    """Declare a complete small information-control policy.

    Args:
        **overrides (dict): Explicit intervention values for the fixture.

    Returns:
        MeanResponseInformationSettings: Validated independent control settings.
    """
    return MeanResponseInformationSettings(
        **{
            "state": "observed",
            "targets": "observed",
            "seed": 42,
            "target_attempts_per_edge": 100,
            "graph_seed": None,
            "graph_attempts_per_edge": 20,
            **overrides,
        }
    )


class MeanResponseInformationTests(unittest.TestCase):
    """Check predictor-only state interventions and structurally matched target nulls."""

    def setUp(self):
        """Reuse the independent preparation fixture without executing its test methods.

        Returns:
            None: Retain a disposable preparation factory.
        """
        self.fixture = training_fixture.MeanResponseTrainingTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_absence_changes_predictor_only_and_rejects_nested_intervention(self):
        """Remove every state feature while preserving all scored measurements."""
        inputs = self.fixture._inputs()
        changed, _ = apply_mean_response_information(inputs, _settings(state="absent"))
        features = mean_response_features(changed)
        np.testing.assert_array_equal(features["mean"], 0)
        np.testing.assert_array_equal(features["spread"], 0)
        np.testing.assert_array_equal(changed.data.target_change, inputs.data.target_change)
        np.testing.assert_array_equal(changed.data.control_mean, inputs.data.control_mean)
        np.testing.assert_array_equal(changed.fingerprints, inputs.fingerprints)
        with self.assertRaisesRegex(ValueError, "unmodified"):
            apply_mean_response_information(changed, _settings(state="shuffled"))

    def test_state_permutation_retains_plate_and_complete_partition_eligibility(self):
        """Move whole contexts without admitting held-group state into fitting inputs."""
        for task in ("unseen_compound", "unseen_line"):
            inputs = self.fixture._inputs(task)
            changed, audit = apply_mean_response_information(inputs, _settings(state="shuffled"))
            sources = audit["state_context_sources"]
            contexts = inputs.data.contexts
            roles = {
                index: set(
                    inputs.data.rows.filter(inputs.data.rows["context_index"] == index)["split"]
                )
                for index in range(contexts.height)
            }
            self.assertEqual(sorted(sources), list(range(contexts.height)))
            for target, source in enumerate(sources):
                self.assertEqual(contexts["plate"][target], contexts["plate"][source])
                self.assertEqual(roles[target], roles[source])
            np.testing.assert_array_equal(
                changed.predictor_control_mean, inputs.data.control_mean[sources]
            )
            np.testing.assert_array_equal(
                changed.predictor_control_spread, inputs.data.control_spread[sources]
            )
            np.testing.assert_array_equal(changed.data.target_change, inputs.data.target_change)
            _, repeated = apply_mean_response_information(inputs, _settings(state="shuffled"))
            self.assertEqual(audit, repeated)

    def test_target_rewire_preserves_both_degrees_missingness_and_feature_width(self):
        """Disrupt overlapping annotations beyond an uninformative feature permutation."""
        graph = self.fixture._inputs().graph
        targets = torch.tensor(
            [
                [0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [1, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0],
            ],
            dtype=torch.float32,
        )
        graph = ExpressionBiologyGraph.model_validate(
            {**graph.model_dump(), "drug_targets": targets}
        )
        changed = rewire_expression_biology_targets(graph, seed=42, attempts_per_edge=100)
        torch.testing.assert_close(changed.drug_targets.sum(0), targets.sum(0))
        torch.testing.assert_close(changed.drug_targets.sum(1), targets.sum(1))
        torch.testing.assert_close(changed.edge_index, graph.edge_index)
        torch.testing.assert_close(changed.drug_targets[[0, 3]], targets[[0, 3]])
        self.assertFalse(torch.equal(changed.drug_targets, targets))
        audit = changed.audit["target_degree_preserving_rewire"]
        self.assertTrue(audit["pairwise_annotation_overlap_changed"])
        self.assertFalse(audit["equivalent_to_target_column_permutation"])
        repeated = rewire_expression_biology_targets(graph, seed=42, attempts_per_edge=100)
        torch.testing.assert_close(changed.drug_targets, repeated.drug_targets)

    def test_strict_intervention_seeds(self):
        """Reject coerced randomization identities before manipulating data."""
        for value in (True, "42", 1.5):
            with self.assertRaises(ValidationError):
                _settings(seed=value)

    def test_uninformative_annotation_permutation_cannot_enter_refitted_comparison(self):
        """Reject singleton-only annotation nulls that merely rename decoder columns."""
        with self.assertRaisesRegex(ValueError, "feature-column permutation"):
            apply_mean_response_information(self.fixture._inputs(), _settings(targets="shuffled"))


if __name__ == "__main__":
    unittest.main()
