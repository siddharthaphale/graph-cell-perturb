"""Load pretrained gene descriptions for the reserved-test-free Norman comparison."""

import json
import pickle
from pathlib import Path

import numpy as np
from scipy import sparse

from graphperturb.utils.artifacts import compute_file_sha256


def load_genept_rows(path: Path, expected_sha256: str, genes: list[str]) -> np.ndarray:
    """Align a verified previously acquired GenePT dictionary to target symbols.

    Args:
        path (Path): Trusted public-release pickle already acquired for K562.
        expected_sha256 (str): Recorded release-file SHA-256, checked before unpickling.
        genes (list[str]): Unique target symbols in requested order.

    Returns:
        np.ndarray: Embeddings with entirely NaN rows for absent target symbols.
    """
    if len(set(genes)) != len(genes) or not genes:
        raise ValueError("Requested GenePT symbols must be nonempty and unique.")
    if compute_file_sha256(path) != expected_sha256:
        raise ValueError("GenePT source differs from its recorded release identity.")
    with path.open("rb") as stream:
        values = pickle.load(stream)
    if not isinstance(values, dict) or not values:
        raise ValueError("GenePT source must be a nonempty symbol-to-vector mapping.")
    first = np.asarray(next(iter(values.values())), dtype=np.float64)
    if first.ndim != 1 or not first.size:
        raise ValueError("GenePT vectors must be nonempty one-dimensional arrays.")
    rows = np.full((len(genes), first.size), np.nan)
    for index, gene in enumerate(genes):
        if gene in values:
            vector = np.asarray(values[gene], dtype=np.float64)
            if vector.shape != first.shape or not np.isfinite(vector).all():
                raise ValueError(f"Malformed GenePT vector for {gene}.")
            if np.linalg.norm(vector) == 0:
                raise ValueError(f"Zero GenePT vector for {gene}.")
            rows[index] = vector
    return rows


def load_response_graphs(
    graph_nodes: Path,
    graph_edges: Path,
    rewired_edges: list[Path],
    targets: list[str],
    n_training: int,
) -> tuple[dict[str, sparse.csr_matrix], dict]:
    """Restrict verified simple biological and degree-preserving rewired graphs to targets.

    The biological source stores directed ``[2, E]`` edges; the frozen rewires store
    undirected ``[E, 2]`` pairs. Symmetrisation removes duplicated and self edges in
    exactly the same way as the original retrieval comparison.

    Args:
        graph_nodes (Path): JSON graph node vocabulary.
        graph_edges (Path): Original biological edges in [2, E] format.
        rewired_edges (list[Path]): Frozen rewires in [E, 2] format.
        targets (list[str]): Unique training-then-validation target symbols.
        n_training (int): Number of initial training targets.

    Returns:
        tuple[dict[str, sparse.csr_matrix], dict]: Binary restricted graphs and coverage.
    """
    nodes = json.loads(graph_nodes.read_text())
    if not nodes or any(not isinstance(node, str) or not node for node in nodes):
        raise ValueError("Graph nodes must be nonempty gene symbols.")
    if len(set(nodes)) != len(nodes) or len(set(targets)) != len(targets):
        raise ValueError("Graph nodes and query targets must have unique symbols.")
    node_index = {gene: i for i, gene in enumerate(nodes)}
    mapped = np.array([node_index.get(gene, -1) for gene in targets])
    files = {"graph_retrieval": graph_edges} | {
        f"rewire_{i + 1}": path for i, path in enumerate(rewired_edges)
    }
    adjacencies, coverage, biological_degrees = {}, {}, None
    for name, path in files.items():
        edges = np.load(path, allow_pickle=False)
        orientation = 0 if name == "graph_retrieval" else 1
        if edges.ndim != 2 or edges.shape[orientation] != 2 or edges.dtype.kind not in "iu":
            raise ValueError("Expected integer biological [2, E] or rewired [E, 2] edges.")
        if edges.size and (edges.min() < 0 or edges.max() >= len(nodes)):
            raise ValueError("Graph edges exceed the recorded node vocabulary.")
        directed = edges if orientation == 0 else edges.T
        low, high = np.minimum(directed[0], directed[1]), np.maximum(directed[0], directed[1])
        keys = np.unique(low[low != high] * len(nodes) + high[low != high])
        simple = np.stack((keys // len(nodes), keys % len(nodes)), axis=1)
        rows = np.concatenate((simple[:, 0], simple[:, 1]))
        columns = np.concatenate((simple[:, 1], simple[:, 0]))
        adjacency = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, columns)), shape=(len(nodes), len(nodes))
        )
        degrees = np.diff(adjacency.indptr)
        if name == "graph_retrieval":
            biological_degrees = degrees
        elif not np.array_equal(degrees, biological_degrees):
            raise ValueError(f"Rewired graph {name} changed the biological degree sequence.")
        restricted = adjacency[np.maximum(mapped, 0)][:, np.maximum(mapped, 0)].tolil()
        missing = np.flatnonzero(mapped < 0)
        restricted[missing, :] = 0
        restricted[:, missing] = 0
        restricted.setdiag(0)
        restricted = restricted.tocsr()
        restricted.eliminate_zeros()
        adjacencies[name] = restricted
        counts = np.asarray(restricted[n_training:, :n_training].sum(axis=1)).ravel()
        coverage[name] = {
            "validation_neighbour_counts": counts.astype(int).tolist(),
            "validation_covered": int(np.count_nonzero(counts)),
            "validation_missing_graph_nodes": int(np.sum(mapped[n_training:] < 0)),
            "simple_undirected_edges": len(simple),
            "degree_sequence_preserved": True,
        }
    return adjacencies, coverage
