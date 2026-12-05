"""Protect readable, unexecuted notebooks and their explicit published-result inputs."""

import ast
import json
import tempfile
import unittest
from pathlib import Path

import nbformat
from notebook_helpers import NOTEBOOKS, run_notebook

INVENTORY = {
    "walkthroughs/synthetic_perturbation_holdouts_and_baselines",
    "walkthroughs/prism_relational_message_passing",
    "data_analysis/tahoe_cohort_and_response_similarity",
    "experiments/tahoe_unseen_compounds_and_cell_lines",
    "experiments/tahoe_scaffold_transfer_and_training_coverage",
    "experiments/tahoe_control_references_and_plate_transfer",
    "experiments/k562_norman_unseen_gene_transfer",
    "experiments/synthetic_graph_structure_and_response_laws",
    "experiments/prism_unseen_cell_line_prediction",
}


class NotebookTests(unittest.TestCase):
    """Keep notebook narratives, saved state and display-only boundaries explicit."""

    def test_inventory_narrative_and_clean_saved_state(self):
        """Require the agreed study notebooks with explanatory prose and no saved outputs.

        Returns:
            None: Validate structure without executing notebook cells.
        """
        paths = list(NOTEBOOKS.rglob("*.ipynb"))
        self.assertEqual(
            {path.relative_to(NOTEBOOKS).with_suffix("").as_posix() for path in paths}, INVENTORY
        )
        for path in paths:
            with self.subTest(notebook=path.name):
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                self.assertTrue(notebook.cells[0].source.startswith("# "))
                prose = [cell.source for cell in notebook.cells if cell.cell_type == "markdown"]
                self.assertTrue(any("\n\n" in cell for cell in prose))
                for cell in notebook.cells:
                    if cell.cell_type != "code":
                        continue
                    self.assertIsNone(cell.execution_count)
                    self.assertEqual(cell.outputs, [])
                    tree = ast.parse(cell.source)
                    self.assertFalse(
                        any(
                            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                            for node in ast.walk(tree)
                        )
                    )
                    tokens = ("savefig", "save_figure", "EXPORT_", "write_animation", "subprocess")
                    for token in tokens:
                        self.assertNotIn(token, cell.source)
                    self.assertNotIn("RUN_EXPERIMENTS", cell.source)

    def test_empirical_notebooks_use_published_inputs_and_shared_style(self):
        """Keep empirical readers independent of a local training run or working directory.

        Returns:
            None: Check source declarations and explicit editable input cells.
        """
        for name in sorted(INVENTORY):
            if name.startswith("walkthroughs/"):
                continue
            notebook = nbformat.read(NOTEBOOKS / f"{name}.ipynb", as_version=4)
            source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
            self.assertIn("PUBLISHED_RESULTS_DIR", source)
            self.assertIn("from graphperturb.plot_style import configure", source)
            self.assertNotIn("Path.cwd()", source)
            self.assertEqual(
                sum("config" in cell.metadata.get("tags", []) for cell in notebook.cells), 1
            )

    def test_explicit_input_override_is_used_and_missing_inputs_are_not_fabricated(self):
        """Verify a reader honours its selected summary and fails visibly when it is absent.

        Returns:
            None: Preserve custom-input identity and missing-file errors.
        """
        fixture = Path(__file__).parent / "fixtures" / "plotting" / "data_overview.json"
        namespace = run_notebook(
            "data_analysis/tahoe_cohort_and_response_similarity", {"SUMMARY_PATH": fixture}
        )
        self.assertEqual(namespace["summary"], json.loads(fixture.read_text()))
        self.assertEqual(len(namespace["displayed_figures"]), 2)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                run_notebook(
                    "data_analysis/tahoe_cohort_and_response_similarity",
                    {"SUMMARY_PATH": Path(temporary) / "missing.json"},
                )


if __name__ == "__main__":
    unittest.main()
