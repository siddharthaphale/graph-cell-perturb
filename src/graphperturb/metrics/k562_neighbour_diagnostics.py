"""Describe graph coverage and error using frozen K562 scores and training responses.

The workflow never opens held-out expression or selects a model. Its eligible response
pool is the original graph/GenePT retrieval pool: training perturbations with GenePT
embeddings. Associations on the previously inspected test panel are descriptive.
"""

from collections import deque
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
from pydantic import Field, model_validator
from scipy import sparse, stats

from graphperturb.utils.validation import StrictModel


class K562NeighbourSettings(StrictModel):
    """Declare fixed reporting choices for an exploratory saved-score analysis."""

    bootstrap_draws: Annotated[int, Field(ge=1)] = 5000
    bootstrap_seed: Annotated[int, Field(ge=0)] = 42
    interval_level: Annotated[float, Field(gt=0, lt=1)] = 0.95
    count_bin_starts: list[Annotated[int, Field(ge=0)]] = Field(default_factory=lambda: [0, 1, 2, 5])
    focal_method: str = "graph_retrieval"
    reference_methods: list[str] = Field(default_factory=lambda: ["genept_retrieval", "training_mean", "rewired_retrieval"])
    reported_metrics: list[str] = Field(default_factory=lambda: [
        "rmse", "mae", "pearson", "discrimination", "top_gene_overlap",
        "top_gene_direction", "pearson_delta_ce", "discrimination_l1_ce",
    ])
    split: Literal["test"] = "test"

    @model_validator(mode="after")
    def validate_reporting(self) -> Self:
        """Reject ambiguous bins, duplicate metrics and self comparisons.

        Returns:
            Self: Validated reporting settings.
        """
        starts = self.count_bin_starts
        if not starts or starts[0] != 0 or starts != sorted(set(starts)):
            raise ValueError("Count-bin starts must be increasing unique integers beginning at 0.")
        for name, values in (
            ("reference_methods", self.reference_methods),
            ("reported_metrics", self.reported_metrics),
        ):
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be nonempty and unique.")
        if self.focal_method in self.reference_methods:
            raise ValueError("The focal method cannot be its own reference.")
        if "rmse" not in self.reported_metrics:
            raise ValueError("RMSE is required to define the fixed-method gain.")
        return self


class K562NeighbourInputs(StrictModel):
    """Locate the original prepared metadata, frozen selection and completed scores."""

    prepared: Path
    selection: Path
    scores: Path


class K562NeighbourData(StrictModel):
    """Validate graph identities, eligible training responses and held-out score alignment."""

    graph_nodes: list[str]
    graph_edges: np.ndarray
    training_nodes: np.ndarray
    training_responses: np.ndarray
    query_nodes: np.ndarray
    query_indices: np.ndarray
    query_genes: list[str]
    scores: pl.DataFrame

    @model_validator(mode="after")
    def validate_alignment(self) -> Self:
        """Check graph indexing, exclusions, numerical inputs and unique query identities.

        Returns:
            Self: Aligned data with training-only neighbourhood response information.
        """
        n_nodes = len(self.graph_nodes)
        if not n_nodes or len(set(self.graph_nodes)) != n_nodes:
            raise ValueError("Graph node names must be unique and nonempty.")
        edges = self.graph_edges
        if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype.kind not in "iu":
            raise ValueError("Graph edges must be an integer [2, E] array.")
        if edges.size and (edges.min() < 0 or edges.max() >= n_nodes):
            raise ValueError("Graph edges address unknown nodes.")
        for name, nodes, minimum in (
            ("training", self.training_nodes, 0),
            ("query", self.query_nodes, -1),
        ):
            if nodes.ndim != 1 or nodes.dtype.kind not in "iu":
                raise ValueError(f"{name} nodes must be a one-dimensional integer array.")
            if nodes.size and (nodes.min() < minimum or nodes.max() >= n_nodes):
                raise ValueError(f"{name} nodes address unknown nodes.")
            present = nodes[nodes >= 0]
            if len(np.unique(present)) != len(present):
                raise ValueError(f"{name} nodes must be unique when present.")
        if (
            not self.training_nodes.size
            or np.intersect1d(self.training_nodes, self.query_nodes).size
        ):
            raise ValueError("A nonempty training pool must exclude every query node.")
        responses = self.training_responses
        if (
            responses.ndim != 2
            or responses.shape[0] != self.training_nodes.size
            or responses.shape[1] == 0
            or not np.isfinite(responses).all()
        ):
            raise ValueError("Training responses must be finite and aligned with training nodes.")
        indices = self.query_indices
        if (
            indices.ndim != 1
            or not indices.size
            or indices.dtype.kind not in "iu"
            or len(np.unique(indices)) != indices.size
            or indices.size != self.query_nodes.size
            or indices.size != len(self.query_genes)
            or len(set(self.query_genes)) != indices.size
        ):
            raise ValueError("Query indices, nodes and unique gene names must align.")
        return self



def graph_neighbour_features(data: K562NeighbourData) -> pl.DataFrame:
    """Compute topology and training-response disagreement without query responses.

    Neighbourhoods contain eligible training nodes at distance at most one or two.
    Dispersion is the square root of mean across-gene unbiased sample variance of
    those responses; it is undefined for fewer than two neighbours.

    Args:
        data (K562NeighbourData): Validated graph and training-only response table.

    Returns:
        pl.DataFrame: One row per query, preserving missing and isolated graph nodes.
    """
    n_nodes = len(data.graph_nodes)
    edges = data.graph_edges[:, data.graph_edges[0] != data.graph_edges[1]]
    rows = np.concatenate((edges[0], edges[1]))
    columns = np.concatenate((edges[1], edges[0]))
    adjacency = sparse.csr_matrix((np.ones(rows.size), (rows, columns)), shape=(n_nodes, n_nodes))
    adjacency.sum_duplicates()
    nearest = np.full(n_nodes, -1, dtype=int)
    nearest[data.training_nodes] = 0
    queue = deque(data.training_nodes.tolist())
    while queue:
        node = queue.popleft()
        for neighbor in adjacency.indices[adjacency.indptr[node] : adjacency.indptr[node + 1]]:
            if nearest[neighbor] < 0:
                nearest[neighbor] = nearest[node] + 1
                queue.append(int(neighbor))
    pool = {int(node): row for row, node in enumerate(data.training_nodes)}
    records = []
    for index, gene, node in zip(
        data.query_indices, data.query_genes, data.query_nodes, strict=True
    ):
        one = (
            set(adjacency.indices[adjacency.indptr[node] : adjacency.indptr[node + 1]].tolist())
            if node >= 0
            else set()
        )
        two = set(one)
        for neighbor in one:
            two.update(
                adjacency.indices[
                    adjacency.indptr[neighbor] : adjacency.indptr[neighbor + 1]
                ].tolist()
            )
        two.discard(int(node))
        distance = int(nearest[node]) if node >= 0 and nearest[node] >= 0 else None
        record = {
            "perturbation_index": int(index),
            "gene": gene,
            "graph_present": bool(node >= 0),
            "graph_degree": len(one),
            "nearest_training_distance": distance,
            "training_reachable": distance is not None,
        }
        for hops, neighborhood in ((1, one), (2, two)):
            members = sorted(pool[member] for member in neighborhood if member in pool)
            record[f"training_neighbors_{hops}hop"] = len(members)
            record[f"response_dispersion_{hops}hop"] = (
                float(np.sqrt(np.var(data.training_responses[members], axis=0, ddof=1).mean()))
                if len(members) >= 2
                else None
            )
        records.append(record)
    return pl.DataFrame(records, schema_overrides={"nearest_training_distance": pl.Int64})


def _mean_interval(values: np.ndarray, settings: K562NeighbourSettings, seed: int) -> dict:
    """Bootstrap query-level values, retaining an explicit count of undefined rows.

    Args:
        values (np.ndarray): One value or paired difference per query.
        settings (K562NeighbourSettings): Bootstrap reporting choices.
        seed (int): Reproducible bootstrap seed.

    Returns:
        dict: Mean, percentile interval and finite/missing query counts.
    """
    finite = values[np.isfinite(values)]
    result = {"n": int(finite.size), "undefined": int(values.size - finite.size)}
    if not finite.size:
        return {**result, "mean": None, "interval": [None, None]}
    rng = np.random.default_rng(seed)
    draws = rng.integers(finite.size, size=(settings.bootstrap_draws, finite.size))
    tail = (1 - settings.interval_level) / 2
    interval = np.quantile(finite[draws].mean(axis=1), [tail, 1 - tail])
    return {**result, "mean": float(finite.mean()), "interval": interval.tolist()}


def summarize_neighbour_diagnostics(
    data: K562NeighbourData, features: pl.DataFrame, settings: K562NeighbourSettings
) -> tuple[pl.DataFrame, dict]:
    """Join frozen errors and summarize paired gains by fixed coverage bins.

    Args:
        data (K562NeighbourData): Validated source data and saved scores.
        features (pl.DataFrame): Graph/training response features in query order.
        settings (K562NeighbourSettings): Explicit fixed reporting choices.

    Returns:
        tuple[pl.DataFrame, dict]: Query-level diagnostics and descriptive summaries.
    """
    methods = [settings.focal_method, *settings.reference_methods]
    ordered = {
        method: data.scores.filter(
            (pl.col("level") == "method") & (pl.col("method") == method)
        ).sort("perturbation_index")
        for method in methods
    }
    table = features
    for method in methods:
        table = table.with_columns(pl.Series(f"rmse_{method}", ordered[method]["rmse"].to_numpy()))
    focal = ordered[settings.focal_method]["rmse"].to_numpy()
    outcomes = {"focal_rmse": focal}
    for method in settings.reference_methods:
        key = f"gain_vs_{method}"
        outcomes[key] = ordered[method]["rmse"].to_numpy() - focal
        table = table.with_columns(pl.Series(key, outcomes[key]))
    starts = settings.count_bin_starts
    labels = [
        str(start) if stop == start + 1 else f"{start}-{stop - 1}"
        for start, stop in zip(starts[:-1], starts[1:], strict=True)
    ] + [f"{starts[-1]}+"]
    bins = {}
    for hops in (1, 2):
        feature = f"training_neighbors_{hops}hop"
        assignments = np.searchsorted(starts, features[feature].to_numpy(), side="right") - 1
        table = table.with_columns(
            pl.Series(f"coverage_bin_{hops}hop", np.asarray(labels)[assignments])
        )
        bins[feature] = {
            label: {
                key: _mean_interval(values[assignments == i], settings, settings.bootstrap_seed)
                for key, values in outcomes.items()
            }
            for i, label in enumerate(labels)
        }
    associations = {}
    for name in (
        "training_neighbors_1hop",
        "training_neighbors_2hop",
        "nearest_training_distance",
        "response_dispersion_1hop",
        "response_dispersion_2hop",
    ):
        x = features[name].to_numpy().astype(float)
        associations[name] = {}
        for key, y in outcomes.items():
            finite = np.isfinite(x) & np.isfinite(y)
            enough = (
                finite.sum() > 2 and np.unique(x[finite]).size > 1 and np.unique(y[finite]).size > 1
            )
            associations[name][key] = {
                "n": int(finite.sum()),
                "undefined": int((~finite).sum()),
                "spearman_rho": float(stats.spearmanr(x[finite], y[finite]).statistic)
                if enough
                else None,
            }
    summary = {
        "query_count": len(data.query_indices),
        "eligible_training_count": len(data.training_nodes),
        "unreachable_queries": int((~features["training_reachable"]).sum()),
        "missing_graph_nodes": int((~features["graph_present"]).sum()),
        "methods": {
            method: {
                metric: _mean_interval(
                    ordered[method][metric].to_numpy(), settings, settings.bootstrap_seed
                )
                for metric in settings.reported_metrics
            }
            for method in methods
        },
        "paired_gains": {
            key: _mean_interval(values, settings, settings.bootstrap_seed)
            for key, values in outcomes.items()
            if key != "focal_rmse"
        },
        "coverage_bins": bins,
        "associations": associations,
        "interpretation": {
            "status": "Exploratory associations on the previously inspected K562 test panel.",
            "gain": (
                "Reference per-perturbation RMSE minus biological retrieval RMSE; "
                "positive favors graph."
            ),
            "eligible_pool": (
                "Training perturbations with GenePT embeddings, "
                "matching the original retrieval pool."
            ),
            "neighbors": (
                "Distinct eligible training nodes at undirected shortest-path distance "
                "at most 1 or 2."
            ),
            "dispersion": (
                "Square root of mean gene-wise unbiased response variance; "
                "undefined below two neighbors."
            ),
            "unreachable": (
                "Nearest-training distance is null; these queries remain in "
                "coverage and error summaries."
            ),
            "uncertainty": (
                "Percentile bootstrap of paired perturbations, conditional on fixed models; "
                "no multiplicity correction."
            ),
            "associations": (
                "Spearman correlations omit only undefined pairs; "
                "no causal or calibrated-uncertainty claim."
            ),
            "discrimination": (
                "Saved signed-L1 inverse average rank (N-r)/(N-1); ties average, chance 0.5."
            ),
            "top_genes": (
                "Saved response-ranked overlap/direction, not differential-expression significance."
            ),
        },
    }
    return table, summary
