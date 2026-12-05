"""Construct response-blind signaling-topology and expression-alignment controls."""

import copy
import hashlib
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field, PositiveInt

from graphperturb.utils.validation import StrictModel


class SignalingControlSettings(StrictModel):
    """Declare fixed topology randomization and partition-local expression controls."""

    graph: Literal["original", "rewired"] = "original"
    expression: Literal["aligned", "permuted"] = "aligned"
    seed: Annotated[int, Field(ge=0)] = 42
    forward_relations: PositiveInt = 4
    swaps_per_edge: PositiveInt = 10
    attempts_per_edge: PositiveInt = 200


def rewire_signaling_edges(
    edges: np.ndarray, types: np.ndarray, nodes: int, settings: SignalingControlSettings
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Swap directed edges within relations and rebuild the corresponding inverses.

    Args:
        edges (np.ndarray): Integer source and destination indices for all message edges.
        types (np.ndarray): Forward relation IDs followed by their inverse ID range.
        nodes (int): Number of fixed protein nodes.
        settings (SignalingControlSettings): Response-independent randomization policy.

    Returns:
        tuple[np.ndarray, np.ndarray, dict]: Rewired messages, types and degree/swap audit.
    """
    count = settings.forward_relations
    if (
        edges.shape != (2, len(types))
        or edges.dtype != np.int64
        or types.dtype != np.int64
        or not len(types)
        or edges.min() < 0
        or edges.max() >= nodes
        or types.min() < 0
        or types.max() >= 2 * count
    ):
        raise ValueError("Control graph must have valid fixed node and relation axes.")
    forward = edges[:, types < count].copy()
    forward_types = types[types < count].copy()
    expected_inverse = sorted(zip(forward_types + count, forward[1], forward[0], strict=True))
    actual_inverse = sorted(
        zip(types[types >= count], edges[0, types >= count], edges[1, types >= count], strict=True)
    )
    if expected_inverse != actual_inverse:
        raise ValueError("Original inverse edges do not match the forward biological edges.")
    rng = np.random.default_rng(settings.seed)
    reports = []
    for relation in range(count):
        positions = np.flatnonzero(forward_types == relation)
        original = [tuple(map(int, edge)) for edge in forward[:, positions].T]
        values = list(original)
        existing = set(values)
        if len(existing) != len(values) or any(a == b for a, b in values):
            raise ValueError("Forward relations require unique edges without self loops.")
        desired = settings.swaps_per_edge * len(values)
        accepted, attempted = 0, 0
        while (
            len(values) >= 2
            and accepted < desired
            and attempted < (settings.attempts_per_edge * len(values))
        ):
            attempted += 1
            i, j = rng.integers(len(values), size=2)
            if i == j:
                continue
            # Swap receivers within one relation to preserve both directed degree sequences.
            a, b = values[i]
            c, d = values[j]
            if a in (c, d) or b == d or c == b or (a, d) in existing or (c, b) in existing:
                continue
            existing.remove((a, b))
            existing.remove((c, d))
            existing.update(((a, d), (c, b)))
            values[i], values[j] = (a, d), (c, b)
            accepted += 1
        if values:
            rewired = np.asarray(values, dtype=np.int64).T
            before = np.asarray(original, dtype=np.int64).T
            for axis in (0, 1):
                if not np.array_equal(
                    np.bincount(before[axis], minlength=nodes),
                    np.bincount(rewired[axis], minlength=nodes),
                ):
                    raise ValueError("Rewiring changed a relation-specific directed degree.")
            forward[:, positions] = rewired
        reports.append(
            {
                "relation": relation,
                "edges": len(values),
                "desired_swaps": desired,
                "accepted_swaps": accepted,
                "attempted_swaps": attempted,
                "changed_edge_fraction": len(set(original) - existing) / len(values)
                if values
                else None,
            }
        )
    return (
        np.concatenate((forward, forward[::-1]), axis=1),
        np.concatenate((forward_types, forward_types + count)),
        {
            "relations": reports,
            "relation_specific_in_out_degrees_preserved": True,
            "inverse_edges_rebuilt": True,
            "synthetic_edges_have_no_curated_interaction_evidence": True,
            "source_or_target_responses_used": False,
        },
    )


def controlled_signaling_data(
    data: Any, settings: SignalingControlSettings | None
) -> tuple[Any, dict]:
    """Copy graph arrays for a declared control without modifying the dataset.

    Args:
        data (Any): Loaded benchmark with fixed protein and observation axes.
        settings (SignalingControlSettings | None): Control settings, if supplied.
            The graph changes only when rewiring is selected.

    Returns:
        tuple[Any, dict]: Original or shallow-copied data and response-blind graph audit.
    """
    if settings is None or settings.graph == "original":
        return data, {"graph": "original", "source_or_target_responses_used": False}
    result = copy.copy(data)
    result.edge_index, result.edge_type, report = rewire_signaling_edges(
        data.edge_index, data.edge_type, len(data.nodes), settings
    )
    return result, report


def expression_derangement(indices: np.ndarray, seed: int, role: str) -> np.ndarray:
    """Permute expression contexts within one partition with no fixed points.

    Args:
        indices (np.ndarray): Cell indices from one actual fitting or query partition.
        seed (int): Declared control seed, independent of response values.
        role (str): Partition role separating training and query random streams.

    Returns:
        np.ndarray: Permutation positions for moving node and global contexts together.
    """
    if len(indices) < 2:
        raise ValueError("Expression permutation needs at least two partition members.")
    identity = np.arange(len(indices))
    key = f"{seed}:{role}:" + ",".join(map(str, indices))
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8]))
    for _ in range(10000):
        permutation = rng.permutation(len(indices))
        if np.all(permutation != identity):
            return permutation
    raise RuntimeError("Could not construct the declared expression derangement.")
