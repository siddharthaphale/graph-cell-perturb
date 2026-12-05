"""Preserve numerical support and in-memory result displays without image exports."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from notebook_helpers import run_notebook
from test_notebooks import INVENTORY

from graphperturb.analysis import synthetic_response_laws as synthetic_graphs
from graphperturb.analysis import tahoe_generalisation as benchmark
from graphperturb.analysis import tahoe_scaffold_transfer as compound_generalisation
from graphperturb.analysis.synthetic_perturbation_baselines import (
    CONTROL_CENTRE,
    PERTURBATION_CENTRES,
    response_clouds,
)
from graphperturb.plot_style import WIDTH, configure

FIXTURES = Path(__file__).parent / "fixtures" / "plotting"


class PlottingTests(unittest.TestCase):
    """Preserve inference identities, numerical orientation and displayed results."""

    def tearDown(self):
        """Release figure state after every numerical or display check.

        Returns:
            None: Close Matplotlib figures.
        """
        plt.close("all")

    def test_reference_changes_preserve_the_same_centered_cells(self):
        """Keep the reference illustration deterministic with its declared means.

        Returns:
            None: Compare point arrays and population means.
        """
        first, second = response_clouds(), response_clouds()
        centres = np.vstack([CONTROL_CENTRE, PERTURBATION_CENTRES])
        for left, right, centre in zip(first, second, centres, strict=True):
            np.testing.assert_array_equal(left, right)
            np.testing.assert_allclose(left.mean(axis=0), centre, atol=1e-14)

    def test_benchmark_requires_complete_repetition_support(self):
        """Prevent partial repetitions from acquiring complete-study uncertainty.

        Returns:
            None: Reject modified support before drawing.
        """
        record = benchmark.load_results(FIXTURES / "benchmark.json")
        estimate = deepcopy(record["tasks"]["unseen_compound"]["overview"]["graph"]["rmse"])
        estimate["values"][0] = None
        estimate["n"] = 9
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            benchmark._validate_estimate(estimate)

    def test_parent_intervals_keep_their_scientific_identity(self):
        """Reject changed independent units and changed primary-contrast status.

        Returns:
            None: Preserve chemical-parent uncertainty identity.
        """
        data = compound_generalisation.load_results(FIXTURES / "compound_generalisation.json")
        row = next(
            row for row in data["additional_contrasts"]
            if row["contrast"] == "mlp_target_correspondence" and row["stratum"] == "all"
        )
        row["parents"] = 16
        with self.assertRaisesRegex(ValueError, "17-parent"):
            compound_generalisation.fresh_record(data, "mlp_target_correspondence", "mlp", "MLP")
        row["parents"] = 17
        row["primary_inference"] = False
        with self.assertRaisesRegex(ValueError, "sole primary"):
            compound_generalisation.fresh_record(data, "mlp_target_correspondence", "mlp", "MLP")

    def test_synthetic_intervals_count_systems_not_optimisation_seeds(self):
        """Require the eight independent systems underlying every interval.

        Returns:
            None: Reject repeated seed-level observations.
        """
        data = json.loads((FIXTURES / "synthetic_graphs.json").read_text())["normalized"]
        synthetic_graphs.validate_results(data)
        data["local"]["correct_graph"]["values"] *= 2
        with self.assertRaisesRegex(ValueError, "eight independent systems"):
            synthetic_graphs.validate_results(data)

    def test_published_notebooks_display_figures_in_memory(self):
        """Exercise the published readers and plots without saving image files.

        Returns:
            None: Require each analysis notebook to display labelled axes at shared width.
        """
        for name in sorted(INVENTORY - {"walkthroughs/prism_relational_message_passing"}):
            with self.subTest(notebook=name):
                namespace = run_notebook(name)
                figures = namespace["displayed_figures"]
                self.assertTrue(figures)
                for figure in figures:
                    self.assertEqual(figure.get_figwidth(), WIDTH)
                    self.assertTrue(figure.axes)

    def test_graph_model_display_matches_saved_normalized_errors(self):
        """Keep the graph marker at its saved law-level mean.

        Returns:
            None: Compare plotted coordinates with independent fixture values.
        """
        data = json.loads((FIXTURES / "synthetic_graphs.json").read_text())["normalized"]
        figure = synthetic_graphs.draw_figure(data, configure("light"))
        first_model = figure.axes[0].lines[2]
        self.assertEqual(
            float(first_model.get_xdata()[0]), data["neighbour"]["correct_graph"]["mean"]
        )
        self.assertEqual(figure.axes[0].get_yticklabels()[0].get_text(), "Correct graph")

    def test_theme_validation_is_explicit(self):
        """Reject a misspelled display theme.

        Returns:
            None: Require an explicit style error.
        """
        with self.assertRaisesRegex(ValueError, "Unknown figure theme"):
            configure("unknown")


if __name__ == "__main__":
    unittest.main()
