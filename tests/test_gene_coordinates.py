"""Check graph controls and random-walk coordinates on independent small fixtures."""

import unittest

import numpy as np
from pydantic import ValidationError

from graphperturb.graphs.gene_coordinates import (
    GeneCoordinateSettings,
    coexpression_adjacency,
    random_walk_coordinates,
    rewire_adjacency,
)


class GeneCoordinateTests(unittest.TestCase):
    """Exercise structural exclusions, numerical coordinates and constrained rewiring."""

    def test_unsigned_correlation_excludes_constant_genes(self) -> None:
        """Retain inverse relationships while isolating zero-variance genes.

        Returns:
            None: Check edge semantics and deterministic correlation ties.
        """
        x = np.array([[0, 0, 4, 1], [1, 1, 3, 1], [2, 2, 2, 1], [3, 3, 1, 1]], dtype=float)
        actual = coexpression_adjacency(x, 1)
        expected = np.zeros((4, 4), dtype=bool)
        expected[0, 1] = expected[1, 0] = True
        expected[0, 2] = expected[2, 0] = True
        np.testing.assert_array_equal(actual, expected)

    def test_coordinates_equal_explicit_walks_and_preserve_control(self) -> None:
        """Compare coordinates with a manually computed finite transition matrix.

        Returns:
            None: Check one/two-step averaging and the independent control token.
        """
        adjacency = np.array([[False, True, False], [True, False, True], [False, True, False]])
        codes = np.arange(8, dtype=float).reshape(4, 2)
        p = np.array([[0.5, 0.5, 0, 0], [1 / 3, 1 / 3, 1 / 3, 0], [0, 0.5, 0.5, 0], [0, 0, 0, 1]])
        expected = np.concatenate([codes, p @ codes, p @ p @ codes], axis=1)
        np.testing.assert_allclose(random_walk_coordinates(adjacency, codes), expected, atol=1e-6)
        np.testing.assert_array_equal(
            random_walk_coordinates(np.zeros_like(adjacency), codes),
            np.tile(codes, (1, 3)),
        )

    def test_rewire_preserves_degrees_components_and_isolates(self) -> None:
        """Rewire two disjoint cycles without exchanging nodes or creating self loops.

        Returns:
            None: Check exact accepted-swap counts and deterministic replay.
        """
        graph = np.zeros((17, 17), dtype=bool)
        for offset in (0, 8):
            for index in range(8):
                a, b = offset + index, offset + (index + 1) % 8
                graph[a, b] = graph[b, a] = True
        rewired, accepted, attempts = rewire_adjacency(graph, 41004, 3, 200)
        repeated = rewire_adjacency(graph, 41004, 3, 200)[0]
        np.testing.assert_array_equal(rewired.sum(1), graph.sum(1))
        np.testing.assert_array_equal(repeated, rewired)
        self.assertFalse(rewired[:8, 8:].any())
        self.assertFalse(rewired[16].any())
        self.assertFalse(np.diag(rewired).any())
        self.assertEqual(accepted, 48)
        self.assertGreaterEqual(attempts, accepted)
        self.assertFalse(np.array_equal(graph, rewired))

    def test_unswappable_graph_fails_instead_of_relaxing_control(self) -> None:
        """Reject an impossible requested control without changing its constraints.

        Returns:
            None: Check a complete graph cannot silently satisfy rewiring.
        """
        complete = ~np.eye(4, dtype=bool)
        with self.assertRaisesRegex(ValueError, "constrained swaps"):
            rewire_adjacency(complete, 1, 1, 4)

    def test_strict_settings_reject_coerced_integers(self) -> None:
        """Reject Boolean, fractional and textual graph settings.

        Returns:
            None: Confirm strict schema behavior.
        """
        values = dict(
            top_k=3,
            coordinate_dim=2,
            coordinate_seed=1,
            rewire_seed=2,
            rewire_swaps_per_edge=1,
            rewire_max_attempts_per_swap=100,
        )
        for invalid in (True, 3.5, "3"):
            with self.assertRaises(ValidationError):
                GeneCoordinateSettings(**(values | {"top_k": invalid}))


if __name__ == "__main__":
    unittest.main()
