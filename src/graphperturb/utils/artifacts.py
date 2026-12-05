"""Serialize numerical summaries and minimal run metadata."""

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from graphperturb.utils.paths import PROJECT_ROOT


def compute_file_sha256(path: Path | str) -> str:
    """Compute a streaming SHA-256 digest of an existing file.

    Args:
        path (Path | str): File whose bytes should be fingerprinted.

    Returns:
        str: Hexadecimal SHA-256 digest.
    """
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_ready(value: Any) -> Any:
    """Convert undefined numerical summaries to explicit JSON null values.

    Args:
        value (Any): Nested summary containing numerical scalars and arrays.

    Returns:
        Any: JSON-compatible summary with undefined values retained as null.
    """
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_ready(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def save_run_metadata(output_dir: Path) -> None:
    """Record the code revision and runtime versions once per run.

    Args:
        output_dir (Path): Existing experiment directory receiving the metadata record.

    Returns:
        None: Save the timestamp, Git state, Python and installed package versions.
    """
    packages = {}
    for name in (
        "graph-perturbation-generalisation",
        "torch",
        "numpy",
        "scipy",
        "scikit-learn",
        "polars",
        "anndata",
        "rdkit",
        "pydantic",
        "pyarrow",
        "matplotlib",
        "pyyaml",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    revision, dirty = None, None
    try:
        head = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode == 0:
            revision = head.stdout.strip()
            status = subprocess.run(
                ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=False,
            )
            dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except FileNotFoundError:
        pass
    metadata = {
        "created_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "packages": packages,
        "git_revision": revision,
        "git_worktree_dirty": dirty,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def start_run(output_dir: Path) -> dict:
    """Claim a new run directory with an exclusively created running status.

    Args:
        output_dir (Path): New run directory; existing nonempty directories are rejected.

    Returns:
        dict: Running status record.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose a new run directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    status = {"status": "running", "started_utc": datetime.now(UTC).isoformat()}
    # Exclusive creation also prevents simultaneous jobs from claiming the same empty directory.
    with (output_dir / "status.json").open("x") as stream:
        json.dump(status, stream, indent=2)
    return status


def write_json(path: Path, value: dict) -> None:
    """Write a JSON record with undefined numbers as null.

    Args:
        path (Path): Destination file.
        value (dict): Record to write.

    Returns:
        None: Save the file.
    """
    path.write_text(json.dumps(json_ready(value), indent=2, allow_nan=False) + "\n")
