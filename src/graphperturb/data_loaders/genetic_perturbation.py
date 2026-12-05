"""Read the prepared Replogle K562 perturbation-transfer directory with split-gated responses.

The prepared directory separates metadata that every predictor may use (perturbation identities,
batch controls, GenePT embeddings, the knowledge graph and the released training response table)
from measured responses, which live in one archive per split. ``load_responses`` opens only the
requested split's archive and refuses the test archive unless the caller declares test access, so
fitting and selection code paths cannot read held-out test measurements by accident.
"""

import json
from pathlib import Path
from typing import Literal, Self

import numpy as np
import polars as pl
from pydantic import model_validator

from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.utils.validation import StrictModel

Split = Literal["train", "val", "test"]
SPLITS: tuple[str, ...] = ("train", "val", "test")
PREDICTION_SPLITS: tuple[str, ...] = ("val", "test")
RESPONSE_FREE_FILES: tuple[str, ...] = (
    "genes.json",
    "perturbations.parquet",
    "groups.parquet",
    "controls.npz",
    "perturbation_controls.npy",
    "overall_control_mean.npy",
    "genept.npy",
    "graph_edges.npy",
    "graph_nodes.json",
    "adapert_effect_table.npz",
)
_PERTURBATION_COLUMNS = {
    "gene": pl.String,
    "condition": pl.String,
    "split": pl.String,
    "n_cells": pl.Int64,
    "node_id": pl.Int64,
    "genept_available": pl.Boolean,
    "target_panel_index": pl.Int64,
}
_GROUP_COLUMNS = {
    "perturbation_index": pl.Int64,
    "split": pl.String,
    "batch": pl.String,
    "n_cells": pl.Int64,
    "control_index": pl.Int64,
}


class K562PreparedData(StrictModel):
    """Hold the response-free inputs shared by every K562 transfer predictor."""

    directory: Path
    genes: list[str]
    perturbations: pl.DataFrame
    groups: pl.DataFrame
    control_batches: list[str]
    control_counts: np.ndarray
    control_means: np.ndarray
    perturbation_controls: np.ndarray
    overall_control_mean: np.ndarray
    genept: np.ndarray
    graph_edges: np.ndarray
    graph_nodes: list[str]
    effect_node_ids: np.ndarray
    effect_table: np.ndarray

    @model_validator(mode="after")
    def validate_alignment(self) -> Self:
        """Check shapes, identities, finiteness and metadata relationships once.

        Returns:
            Self: Aligned prepared inputs.

        Raises:
            ValueError: If any table, array or identity relationship disagrees with the schema.
        """
        genes = self.genes
        if not genes or len(set(genes)) != len(genes):
            raise ValueError("genes.json must list unique output genes.")
        n_genes = len(genes)
        _check_columns(self.perturbations, _PERTURBATION_COLUMNS, "perturbations.parquet")
        _check_columns(self.groups, _GROUP_COLUMNS, "groups.parquet")
        rows = self.perturbations
        n_perturbations = rows.height
        splits = rows["split"].to_list()
        if not set(splits) <= set(SPLITS) or any(split not in splits for split in SPLITS):
            raise ValueError("Perturbations must cover train, val and test splits only.")
        rank = np.array([SPLITS.index(split) for split in splits])
        if np.any(np.diff(rank) < 0):
            raise ValueError("Perturbation rows must be ordered train, then val, then test.")
        if rows["gene"].n_unique() != n_perturbations:
            raise ValueError("Each perturbed gene must appear once.")
        if (rows["n_cells"] < 1).any():
            raise ValueError("Perturbation cell counts must be positive.")
        target = rows["target_panel_index"].to_numpy()
        if np.any((target < -1) | (target >= n_genes)):
            raise ValueError("target_panel_index must be -1 or a genes.json position.")
        n_nodes = len(self.graph_nodes)
        if n_nodes < 1 or len(set(self.graph_nodes)) != n_nodes:
            raise ValueError("graph_nodes.json must list unique node names.")
        node_ids = rows["node_id"].to_numpy()
        if np.any((node_ids < -1) | (node_ids >= n_nodes)):
            raise ValueError("Perturbation node_id must be -1 or a graph node position.")
        present = node_ids[node_ids >= 0]
        if np.unique(present).size != present.size:
            raise ValueError("Perturbations must map to distinct graph nodes.")
        training = np.asarray(splits) == "train"
        if np.any(node_ids[training] < 0):
            raise ValueError("Every training perturbation needs a graph node to match the table.")
        groups = self.groups
        group_owner = groups["perturbation_index"].to_numpy()
        if np.any((group_owner < 0) | (group_owner >= n_perturbations)):
            raise ValueError("Group perturbation_index must address perturbations.parquet rows.")
        if groups["split"].to_list() != [splits[index] for index in group_owner]:
            raise ValueError("Each group must carry its perturbation's split.")
        if (groups["n_cells"] < 1).any():
            raise ValueError("Group cell counts must be positive.")
        group_cells = np.bincount(
            group_owner, weights=groups["n_cells"].to_numpy(), minlength=n_perturbations
        )
        if np.any(group_cells == 0):
            raise ValueError("Every perturbation needs at least one perturbation-batch group.")
        if not np.array_equal(group_cells, rows["n_cells"].to_numpy().astype(float)):
            raise ValueError("Perturbation n_cells must equal the sum over its groups.")
        n_batches = len(self.control_batches)
        if n_batches < 1 or len(set(self.control_batches)) != n_batches:
            raise ValueError("Control batches must be unique.")
        control_index = groups["control_index"].to_numpy()
        if np.any((control_index < 0) | (control_index >= n_batches)):
            raise ValueError("Group control_index must address controls.npz rows.")
        if groups["batch"].to_list() != [self.control_batches[i] for i in control_index]:
            raise ValueError("Group batch labels must match their control rows.")
        if self.control_counts.shape != (n_batches,) or np.any(self.control_counts < 1):
            raise ValueError("Control counts must be positive and aligned with batches.")
        _check_finite(self.control_means, (n_batches, n_genes), "controls.npz means")
        _check_finite(
            self.perturbation_controls, (n_perturbations, n_genes), "perturbation_controls.npy"
        )
        _check_finite(self.overall_control_mean, (n_genes,), "overall_control_mean.npy")
        weights = groups["n_cells"].to_numpy().astype(float)
        expected_controls = np.zeros((n_perturbations, n_genes))
        np.add.at(
            expected_controls, group_owner, weights[:, None] * self.control_means[control_index]
        )
        expected_controls /= group_cells[:, None]
        if not np.allclose(self.perturbation_controls, expected_controls, rtol=1e-6, atol=1e-8):
            raise ValueError("perturbation_controls must be the cell-weighted matched controls.")
        available = rows["genept_available"].to_numpy()
        if self.genept.ndim != 2 or self.genept.shape[0] != n_perturbations:
            raise ValueError("genept.npy must hold one row per perturbation.")
        if not np.isfinite(self.genept[available]).all():
            raise ValueError("Available GenePT embeddings must be finite.")
        if not np.isnan(self.genept[~available]).all():
            raise ValueError("Unavailable GenePT rows must be entirely NaN.")
        if np.any(np.linalg.norm(self.genept[available].astype(float), axis=1) == 0):
            raise ValueError("Available GenePT embeddings must have nonzero norm.")
        if not np.any(available & training):
            raise ValueError("At least one training perturbation needs a GenePT embedding.")
        edges = self.graph_edges
        if edges.ndim != 2 or edges.shape[0] != 2 or not np.issubdtype(edges.dtype, np.integer):
            raise ValueError("graph_edges.npy must be an integer [2, E] array.")
        if edges.size and (edges.min() < 0 or edges.max() >= n_nodes):
            raise ValueError("Graph edges must address graph_nodes.json positions.")
        table_ids = self.effect_node_ids
        if table_ids.ndim != 1 or np.unique(table_ids).size != table_ids.size:
            raise ValueError("Effect-table node ids must be unique.")
        if set(table_ids.tolist()) != set(node_ids[training].tolist()):
            raise ValueError("Effect-table rows must be exactly the training perturbations.")
        _check_finite(self.effect_table, (table_ids.size, n_genes), "adapert_effect_table table")
        return self

    def split_rows(self, split: str) -> np.ndarray:
        """Return perturbation row indices of one split in stored order.

        Args:
            split (str): ``train``, ``val`` or ``test``.

        Returns:
            np.ndarray: Ascending perturbations.parquet row indices.
        """
        return np.flatnonzero(self.perturbations["split"].to_numpy() == split)

    def split_groups(self, split: str) -> np.ndarray:
        """Return group row indices of one split in stored order.

        Args:
            split (str): ``train``, ``val`` or ``test``.

        Returns:
            np.ndarray: Ascending groups.parquet row indices.
        """
        return np.flatnonzero(self.groups["split"].to_numpy() == split)

    def training_effect_table(self) -> np.ndarray:
        """Order the released response table by training perturbation rows.

        Returns:
            np.ndarray: Float64 table whose rows follow ``split_rows("train")``.
        """
        position = {int(node): row for row, node in enumerate(self.effect_node_ids.tolist())}
        node_ids = self.perturbations["node_id"].to_numpy()[self.split_rows("train")]
        return self.effect_table[[position[int(node)] for node in node_ids]].astype(np.float64)


class K562SplitResponses(StrictModel):
    """Hold one split's measured group and perturbation response changes."""

    split: str
    perturbation_index: np.ndarray
    group_index: np.ndarray
    group_mean_change: np.ndarray
    perturbation_mean_change: np.ndarray


def _check_columns(frame: pl.DataFrame, columns: dict, name: str) -> None:
    """Require a table to hold the declared columns and data types.

    Args:
        frame (pl.DataFrame): Table read from parquet.
        columns (dict): Required column names mapped to Polars data types.
        name (str): File name used in error messages.

    Returns:
        None: Raise when a column is missing or has the wrong type.
    """
    for column, dtype in columns.items():
        if column not in frame.columns:
            raise ValueError(f"{name} lacks column {column!r}.")
        if frame.schema[column] != dtype:
            raise ValueError(
                f"{name} column {column!r} must be {dtype}, not {frame.schema[column]}."
            )
        if frame[column].null_count():
            raise ValueError(f"{name} column {column!r} contains nulls.")


def _check_finite(array: np.ndarray, shape: tuple[int, ...], name: str) -> None:
    """Require an array to have the declared shape and finite values.

    Args:
        array (np.ndarray): Numerical array.
        shape (tuple[int, ...]): Required shape.
        name (str): Array name used in error messages.

    Returns:
        None: Raise when the shape or finiteness check fails.
    """
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, not {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite.")


def load_k562_prepared(directory: Path) -> K562PreparedData:
    """Read and validate the response-free prepared K562 inputs.

    Args:
        directory (Path): Prepared directory written in the prepared schema.

    Returns:
        K562PreparedData: Validated metadata, controls, embeddings, graph and training table.
    """
    with np.load(directory / "controls.npz", allow_pickle=False) as controls:
        control_batches = [str(value) for value in controls["batches"].tolist()]
        control_counts = np.asarray(controls["counts"])
        control_means = np.asarray(controls["means"], dtype=np.float64)
    with np.load(directory / "adapert_effect_table.npz", allow_pickle=False) as table:
        effect_node_ids = np.asarray(table["node_ids"])
        effect_table = np.asarray(table["table"])
    return K562PreparedData(
        directory=directory,
        genes=json.loads((directory / "genes.json").read_text()),
        perturbations=pl.read_parquet(directory / "perturbations.parquet"),
        groups=pl.read_parquet(directory / "groups.parquet"),
        control_batches=control_batches,
        control_counts=control_counts,
        control_means=control_means,
        perturbation_controls=np.load(
            directory / "perturbation_controls.npy", allow_pickle=False
        ).astype(np.float64),
        overall_control_mean=np.load(
            directory / "overall_control_mean.npy", allow_pickle=False
        ).astype(np.float64),
        genept=np.load(directory / "genept.npy", allow_pickle=False),
        graph_edges=np.load(directory / "graph_edges.npy", allow_pickle=False),
        graph_nodes=json.loads((directory / "graph_nodes.json").read_text()),
        effect_node_ids=effect_node_ids,
        effect_table=effect_table,
    )


def load_responses(
    data: K562PreparedData, split: str, *, test_access: bool = False
) -> K562SplitResponses:
    """Read one split's measured responses, refusing test responses without explicit access.

    Rows are returned in the stored split order of perturbations.parquet and groups.parquet,
    whatever order the archive used.

    Args:
        data (K562PreparedData): Validated prepared inputs from the same directory.
        split (str): ``train``, ``val`` or ``test``.
        test_access (bool): Explicit declaration that held-out test scoring is authorised.

    Returns:
        K562SplitResponses: Aligned group and perturbation response changes.

    Raises:
        PermissionError: If test responses are requested without ``test_access``.
        ValueError: If the archive is misaligned, nonfinite or internally inconsistent.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}.")
    if split == "test" and not test_access:
        raise PermissionError("Test responses require explicit test access after the freeze.")
    with np.load(data.directory / f"responses_{split}.npz", allow_pickle=False) as source:
        perturbation_index = np.asarray(source["perturbation_index"])
        group_index = np.asarray(source["group_index"])
        group_change = np.asarray(source["group_mean_change"], dtype=np.float64)
        perturbation_change = np.asarray(source["perturbation_mean_change"], dtype=np.float64)
    rows, groups = data.split_rows(split), data.split_groups(split)
    n_genes = len(data.genes)
    if not np.array_equal(np.sort(perturbation_index), rows):
        raise ValueError(f"responses_{split} perturbations must be exactly the {split} rows.")
    if not np.array_equal(np.sort(group_index), groups):
        raise ValueError(f"responses_{split} groups must be exactly the {split} groups.")
    _check_finite(group_change, (groups.size, n_genes), f"responses_{split} group_mean_change")
    _check_finite(
        perturbation_change, (rows.size, n_genes), f"responses_{split} perturbation_mean_change"
    )
    perturbation_change = perturbation_change[np.argsort(perturbation_index)]
    group_change = group_change[np.argsort(group_index)]
    aggregated = group_aggregation_matrix(data, split) @ group_change
    if not np.allclose(perturbation_change, aggregated, rtol=1e-4, atol=1e-5):
        deviation = float(np.max(np.abs(perturbation_change - aggregated)))
        raise ValueError(
            f"responses_{split} perturbation means disagree with cell-weighted group means "
            f"(maximum absolute deviation {deviation:.3g})."
        )
    return K562SplitResponses(
        split=split,
        perturbation_index=rows,
        group_index=groups,
        group_mean_change=group_change,
        perturbation_mean_change=perturbation_change,
    )


def group_aggregation_matrix(data: K562PreparedData, split: str) -> np.ndarray:
    """Build the cell-count weights that average one split's groups within perturbation.

    Args:
        data (K562PreparedData): Validated prepared inputs.
        split (str): ``train``, ``val`` or ``test``.

    Returns:
        np.ndarray: Dense ``[P_split, G_split]`` matrix whose rows sum to one.
    """
    rows, groups = data.split_rows(split), data.split_groups(split)
    position = {int(row): index for index, row in enumerate(rows.tolist())}
    owner = data.groups["perturbation_index"].to_numpy()[groups]
    cells = data.groups["n_cells"].to_numpy()[groups].astype(np.float64)
    matrix = np.zeros((rows.size, groups.size))
    matrix[[position[int(row)] for row in owner], np.arange(groups.size)] = cells
    return matrix / matrix.sum(axis=1, keepdims=True)


def prepared_file_sha256(directory: Path, splits: tuple[str, ...]) -> dict[str, str]:
    """Fingerprint the response-free prepared files and the named response archives.

    Args:
        directory (Path): Prepared directory.
        splits (tuple[str, ...]): Splits whose response archives are included; fitting passes
            only ``train`` and ``val`` so the test archive is never opened.

    Returns:
        dict[str, str]: SHA-256 digests keyed by file name.
    """
    names = [*RESPONSE_FREE_FILES, *(f"responses_{split}.npz" for split in splits)]
    return {name: compute_file_sha256(directory / name) for name in names}
