"""Verify immutable PRISM graph manifests and explicit response-array schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from graphperturb.utils.array_io import sha256


def verify_manifest(root: Path | str) -> Any:
    """Verify every file in the prepared bundle's manifest.

    Args:
        root (Path | str): Directory containing ``manifest.json``.

    Returns:
        dict[str, Any]: Manifest contents after verifying the recorded SHA-256 digests.
    """
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    entries = manifest.get("outputs")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Dataset needs a nonempty manifest outputs inventory.")
    for name, entry in entries.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Manifest path escapes dataset directory.")
        expected = entry["sha256"] if isinstance(entry, dict) else entry
        if sha256(path) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    return manifest


def response_key(arrays: dict[str, Any], shape: Any) -> Any:
    """Identify the single floating-point response array with the expected dimensions.

    Args:
        arrays (dict[str, np.ndarray]): Response archive members indexed by file key.
        shape (tuple[int, int]): Expected number of cells and treatments, in that order.

    Returns:
        str: Archive key for the response matrix.
    """
    candidates = [k for k, v in arrays.items() if v.shape == shape and v.dtype.kind == "f"]
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous response schema: {candidates}")
    return candidates[0]
