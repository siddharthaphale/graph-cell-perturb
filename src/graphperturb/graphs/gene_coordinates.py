"""Construct unsigned coexpression graphs and matched fixed random-walk coordinates."""

from typing import Self

import numpy as np
from pydantic import NonNegativeInt, PositiveInt, model_validator
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from graphperturb.utils.validation import StrictModel, validate_arguments


class GeneCoordinateSettings(StrictModel):
    """Specify graph sparsity, random coordinates and constrained rewiring."""

    top_k: PositiveInt
    coordinate_dim: PositiveInt
    coordinate_seed: NonNegativeInt
    rewire_seed: NonNegativeInt
    rewire_swaps_per_edge: PositiveInt
    rewire_max_attempts_per_swap: PositiveInt


class GeneCoordinateGraphs(StrictModel):
    """Validate aligned biological/control graphs and their coordinate features."""

    adjacency_bio: np.ndarray
    adjacency_rewire: np.ndarray
    random_codes: np.ndarray
    coordinates_bio: np.ndarray
    coordinates_rewire: np.ndarray
    coordinates_noedges: np.ndarray
    accepted_swaps: NonNegativeInt
    attempted_swaps: NonNegativeInt
    original_edge_retention: float

    @model_validator(mode="after")
    def validate_arrays(self) -> Self:
        """Check graph degrees, components and coordinate dimensions at construction.

        Returns:
            Self: Aligned graph and coordinate arrays.
        """
        validate_adjacency(self.adjacency_bio)
        validate_adjacency(self.adjacency_rewire)
        a, b = self.adjacency_bio, self.adjacency_rewire
        if a.shape != b.shape or not np.array_equal(a.sum(1), b.sum(1)):
            raise ValueError("Rewiring must preserve every node's degree.")
        if not np.array_equal(_components(a), _components(b)):
            raise ValueError("Rewiring must preserve connected-component membership.")
        if self.random_codes.ndim != 2 or self.random_codes.shape[0] != len(a) + 1:
            raise ValueError("Random codes must include all genes and one isolated control token.")
        expected = (len(a) + 1, self.random_codes.shape[1] * 3)
        for values in (
            self.random_codes,
            self.coordinates_bio,
            self.coordinates_rewire,
            self.coordinates_noedges,
        ):
            if not np.isfinite(values).all():
                raise ValueError("Coordinates must be finite.")
        if any(
            values.shape != expected
            for values in (self.coordinates_bio, self.coordinates_rewire, self.coordinates_noedges)
        ):
            raise ValueError("Coordinate arrays must share three aligned feature blocks.")
        if not 0 <= self.original_edge_retention <= 1:
            raise ValueError("Original-edge retention must be a proportion.")
        return self


def validate_adjacency(adjacency: np.ndarray) -> None:
    """Require a simple symmetric Boolean graph without self loops.

    Args:
        adjacency (np.ndarray): Gene-by-gene adjacency matrix.

    Returns:
        None: Raise for malformed graph inputs.
    """
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("Adjacency must be square.")
    if adjacency.dtype != np.bool_ or not np.array_equal(adjacency, adjacency.T):
        raise ValueError("Adjacency must be symmetric and Boolean.")
    if np.diag(adjacency).any():
        raise ValueError("Stored adjacency excludes self loops.")


def _components(adjacency: np.ndarray) -> np.ndarray:
    """Label components deterministically by their smallest node.

    Args:
        adjacency (np.ndarray): Validated undirected graph.

    Returns:
        np.ndarray: Component label per node.
    """
    return connected_components(csr_matrix(adjacency), directed=False, return_labels=True)[1]


@validate_arguments
def coexpression_adjacency(expression: np.ndarray, top_k: PositiveInt) -> np.ndarray:
    """Select absolute Pearson neighbours and symmetrise their union.

    Args:
        expression (np.ndarray): Eligible fitting cells by ordered genes, in source units.
        top_k (int): Maximum nonzero off-diagonal correlations selected per gene.

    Returns:
        np.ndarray: Symmetric Boolean adjacency without self loops.
    """
    x = np.asarray(expression, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("Coexpression needs at least two finite cells and one gene.")
    centered = x - x.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    nonconstant = norms > 0
    centered[:, nonconstant] /= norms[nonconstant]
    centered[:, ~nonconstant] = 0
    correlations = np.abs(centered.T @ centered)
    np.fill_diagonal(correlations, 0)
    adjacency = np.zeros(correlations.shape, dtype=bool)
    for gene in np.flatnonzero(nonconstant):
        candidates = np.flatnonzero((correlations[gene] > 0) & nonconstant)
        order = np.lexsort((candidates, -correlations[gene, candidates]))
        adjacency[gene, candidates[order[:top_k]]] = True
    return adjacency | adjacency.T


@validate_arguments
def rewire_adjacency(
    adjacency: np.ndarray,
    seed: NonNegativeInt,
    swaps_per_edge: PositiveInt,
    max_attempts_per_swap: PositiveInt,
) -> tuple[np.ndarray, int, int]:
    """Swap undirected edges while preserving degrees and exact component membership.

    Args:
        adjacency (np.ndarray): Simple symmetric Boolean graph without self loops.
        seed (int): Fixed randomization seed.
        swaps_per_edge (int): Required accepted swaps per original undirected edge.
        max_attempts_per_swap (int): Maximum attempts per required accepted swap.

    Returns:
        tuple[np.ndarray, int, int]: Rewired graph, accepted swaps and attempted swaps.
    """
    validate_adjacency(adjacency)
    result = adjacency.copy()
    edges = np.column_stack(np.where(np.triu(result, k=1)))
    target = len(edges) * swaps_per_edge
    if not target:
        return result, 0, 0
    if len(edges) < 2:
        raise ValueError("The graph cannot provide two edges for degree-preserving swaps.")
    components = _components(result)
    rng = np.random.default_rng(seed)
    accepted = attempted = 0
    while accepted < target and attempted < target * max_attempts_per_swap:
        attempted += 1
        i, j = rng.choice(len(edges), 2, replace=False)
        a, b = edges[i]
        c, d = edges[j]
        if rng.integers(2):
            c, d = d, c
        if len({int(a), int(b), int(c), int(d)}) != 4:
            continue
        if components[a] != components[c] or result[a, d] or result[c, b]:
            continue
        result[a, b] = result[b, a] = result[c, d] = result[d, c] = False
        result[a, d] = result[d, a] = result[c, b] = result[b, c] = True
        if not np.array_equal(_components(result), components):
            result[a, d] = result[d, a] = result[c, b] = result[b, c] = False
            result[a, b] = result[b, a] = result[c, d] = result[d, c] = True
            continue
        edges[i] = sorted((a, d))
        edges[j] = sorted((c, b))
        accepted += 1
    if accepted != target:
        raise ValueError(
            f"Only {accepted}/{target} constrained swaps accepted in {attempted} tries."
        )
    return result, accepted, attempted


def random_walk_coordinates(adjacency: np.ndarray, random_codes: np.ndarray) -> np.ndarray:
    """Concatenate identity codes and their one/two-step graph averages.

    Args:
        adjacency (np.ndarray): Gene graph without self loops or the control node.
        random_codes (np.ndarray): Fixed codes for genes followed by the isolated control token.

    Returns:
        np.ndarray: Float32 features [R, PR, P²R], including the control row.
    """
    validate_adjacency(adjacency)
    r = np.asarray(random_codes, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != len(adjacency) + 1 or not np.isfinite(r).all():
        raise ValueError("Random codes need one finite row per gene and the control token.")
    transition = np.eye(len(r), dtype=np.float64)
    transition[:-1, :-1] += adjacency
    transition /= transition.sum(axis=1, keepdims=True)
    first = transition @ r
    return np.concatenate((r, first, transition @ first), axis=1).astype(np.float32)


def build_gene_coordinates(
    expression: np.ndarray, settings: GeneCoordinateSettings
) -> GeneCoordinateGraphs:
    """Build the common graph, constrained control and fixed coordinate variants.

    Args:
        expression (np.ndarray): Eligible fitting cells by ordered panel genes.
        settings (GeneCoordinateSettings): Validated graph and randomization choices.

    Returns:
        GeneCoordinateGraphs: Aligned graph arrays with an isolated control token in coordinates.
    """
    biological = coexpression_adjacency(expression, settings.top_k)
    rewired, accepted, attempted = rewire_adjacency(
        biological,
        settings.rewire_seed,
        settings.rewire_swaps_per_edge,
        settings.rewire_max_attempts_per_swap,
    )
    codes = (
        np.random.default_rng(settings.coordinate_seed)
        .standard_normal((len(biological) + 1, settings.coordinate_dim))
        .astype(np.float32)
    )
    edge_count = int(biological.sum())
    retention = float(np.logical_and(biological, rewired).sum() / edge_count) if edge_count else 0.0
    return GeneCoordinateGraphs(
        adjacency_bio=biological,
        adjacency_rewire=rewired,
        random_codes=codes,
        coordinates_bio=random_walk_coordinates(biological, codes),
        coordinates_rewire=random_walk_coordinates(rewired, codes),
        coordinates_noedges=random_walk_coordinates(np.zeros_like(biological), codes),
        accepted_swaps=accepted,
        attempted_swaps=attempted,
        original_edge_retention=retention,
    )
