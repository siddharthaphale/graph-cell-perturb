"""Inspect notebook flow with explicit inputs and captured inline displays."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from matplotlib.figure import Figure

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = PROJECT_ROOT / "notebooks"


def run_notebook(name: str, overrides: dict | None = None) -> dict:
    """Execute notebook cells in order while retaining displayed figures in memory.

    Args:
        name (str): Notebook path relative to notebooks, without the ipynb suffix.
        overrides (dict | None): Explicit inputs applied after the editable settings cell.

    Returns:
        dict: Namespace, captured text and figures; no notebook or image files are written.
    """
    path = NOTEBOOKS / f"{name}.ipynb"
    notebook = json.loads(path.read_text())
    namespace = {"__name__": "__main__"}
    output = io.StringIO()
    figures = []

    def capture(*values, **kwargs):
        """Retain figure objects displayed by the notebook.

        Args:
            *values (object): Objects supplied to IPython display.
            **kwargs (object): Display options, unused by this in-memory capture.

        Returns:
            None: Record figures without rendering files.
        """
        figures.extend(value for value in values if isinstance(value, Figure))

    with redirect_stdout(output), patch("IPython.display.display", side_effect=capture):
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = cell["source"]
            if isinstance(source, list):
                source = "".join(source)
            exec(compile(source, f"{path}:cell{index}", "exec"), namespace)
            if "config" in cell["metadata"].get("tags", []):
                namespace.update(overrides or {})
    namespace["captured_stdout"] = output.getvalue()
    namespace["displayed_figures"] = figures
    return namespace
