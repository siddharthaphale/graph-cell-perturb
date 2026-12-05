"""Locate checkout resources, published numerical evidence and new run outputs."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config"
RESULTS_DIR = PROJECT_ROOT / "results"
PUBLISHED_RESULTS_DIR = RESULTS_DIR / "published"
RUNS_DIR = RESULTS_DIR / "runs"
REPOSITORY_DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR = (
    Path(os.environ.get("GRAPHPERTURB_DATA_ROOT", REPOSITORY_DATA_DIR)).expanduser().resolve()
)


def require_repository_resources() -> None:
    """Explain the editable-checkout requirement when research resources are absent.

    Returns:
        None: Raise when the installed package cannot locate its repository resources.
    """
    if not CONFIG_DIR.is_dir() or not (PROJECT_ROOT / "pyproject.toml").is_file():
        raise FileNotFoundError(
            "Experiment commands require an editable repository checkout containing config/ "
            "and pyproject.toml. Clone the repository and use its uv-managed environment."
        )
