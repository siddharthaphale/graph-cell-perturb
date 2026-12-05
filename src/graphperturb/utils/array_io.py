"""Read explicit array archives and tabular experiment inputs without pickle."""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from graphperturb.utils.artifacts import compute_file_sha256 as sha256

__all__ = ["load_arrays", "read_csv", "sha256", "write_csv", "write_json"]


def load_arrays(path: Path | str) -> dict[str, np.ndarray]:
    """Read a non-pickled numerical archive.

    Args:
        path (Path | str): Existing NPZ archive.

    Returns:
        dict[str, np.ndarray]: Independent arrays keyed by their stored names.
    """
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def read_csv(path: Path | str, delimiter: str = ",") -> list[dict[str, str]]:
    """Read a delimited table while preserving source strings.

    Args:
        path (Path | str): Input table.
        delimiter (str): Source field separator.

    Returns:
        list[dict[str, str]]: Ordered records without implicit missing-value conversion.
    """
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def write_csv(
    path: Path | str,
    rows: list[dict[str, Any]],
    fields: list[str] | None = None,
    line_ending: str = "\r\n",
) -> None:
    """Write an explicit ordered record table.

    Args:
        path (Path | str): Destination outside immutable inputs.
        rows (list[dict[str, Any]]): Nonempty records.
        fields (list[str] | None): Explicit column order, or the first record's keys.
        line_ending (str): Serialization used by the original experiment CSV writer.

    Returns:
        None: Write the table with the declared line endings.
    """
    if not rows:
        raise ValueError("An output table needs records or a separately declared empty schema.")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields or list(rows[0]), lineterminator=line_ending
        )
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path | str, value: Any) -> None:
    """Write strict JSON without silently replacing undefined scientific values.

    Args:
        path (Path | str): Destination outside immutable inputs.
        value (Any): JSON-compatible value with finite numerical entries.

    Returns:
        None: Write a newline-terminated JSON document.
    """
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
