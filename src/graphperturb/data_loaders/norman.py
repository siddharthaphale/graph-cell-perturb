"""Prepare Norman development arrays while leaving reserved test expression unread."""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Annotated, Literal, Self

import h5py
import numpy as np
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator
from scipy import sparse

from graphperturb.graphs.gene_coordinates import (
    GeneCoordinateGraphs,
    GeneCoordinateSettings,
    build_gene_coordinates,
)
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.utils.validation import StrictModel


class NormanPreparationSettings(StrictModel):
    """Specify target exclusions, control access and training-only preparation."""

    panel_size: PositiveInt = 512
    min_single_cells: PositiveInt = 64
    holdout_fraction: Annotated[float, Field(gt=0, lt=0.5)] = 0.2
    min_heldout_targets: PositiveInt = 12
    control_fit_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.8
    split_seed: NonNegativeInt = 42
    control_seed: NonNegativeInt = 43
    read_chunk_size: PositiveInt = 1024
    graph: GeneCoordinateSettings = Field(default_factory=lambda: GeneCoordinateSettings(
        top_k=30, coordinate_dim=16, coordinate_seed=44, rewire_seed=45,
        rewire_swaps_per_edge=10, rewire_max_attempts_per_swap=100,
    ))


class NormanMetadata(StrictModel):
    """Record identities and split membership without reserved expression values."""

    schema_version: Literal[1]
    units: Literal["processed_log_expression"]
    source_path: str
    source_shape: list[PositiveInt]
    settings: NormanPreparationSettings
    genes: list[str]
    source_gene_indices: list[NonNegativeInt]
    train_conditions: list[str]
    validation_conditions: list[str]
    condition_roles: dict[str, str]
    target_splits: dict[str, list[str]]
    source_rows: dict[str, list[NonNegativeInt]]
    cell_ids: dict[str, list[str]]
    excluded_targets: dict[str, str]
    graph_accepted_swaps: NonNegativeInt
    graph_attempted_swaps: NonNegativeInt
    graph_original_edge_retention: Annotated[float, Field(ge=0, le=1)]
    target_graph_coverage: dict[str, list[NonNegativeInt]] = Field(
        description="Training-target counts at one/two hops in biological then rewired graphs."
    )

    @model_validator(mode="after")
    def validate_memberships(self) -> Self:
        """Check complete disjoint source memberships and aligned gene identities.

        Returns:
            Self: Consistent metadata whose test records contain identities only.
        """
        if len(self.source_shape) != 2 or len(self.genes) != self.settings.panel_size:
            raise ValueError("Source shape and requested gene panel must be explicit.")
        if len(set(self.genes)) != len(self.genes):
            raise ValueError("Panel gene symbols must be unique.")
        if len(self.source_gene_indices) != len(self.genes) or len(
            set(self.source_gene_indices)
        ) != len(self.genes):
            raise ValueError("Panel genes must map to unique source columns.")
        if max(self.source_gene_indices) >= self.source_shape[1]:
            raise ValueError("Panel column exceeds source gene count.")
        roles = {"train", "validation", "controls_fit", "controls_query", "test", "excluded"}
        if set(self.source_rows) != roles or set(self.cell_ids) != roles:
            raise ValueError("Every source cell needs exactly one declared role.")
        all_rows = [i for role in roles for i in self.source_rows[role]]
        all_ids = [i for role in roles for i in self.cell_ids[role]]
        if sorted(all_rows) != list(range(self.source_shape[0])):
            raise ValueError("Source rows must be a complete disjoint partition.")
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Cell identifiers must be globally unique.")
        for role in roles:
            if len(self.source_rows[role]) != len(self.cell_ids[role]):
                raise ValueError("Source row and cell-ID arrays must align.")
        if set(self.target_splits) != {"train", "validation", "test"}:
            raise ValueError("Targets need train, validation and test memberships.")
        targets = [t for values in self.target_splits.values() for t in values]
        if len(targets) != len(set(targets)) or not set(targets) <= set(self.genes):
            raise ValueError("Target memberships must be disjoint and included in the panel.")
        for role in ("validation", "test"):
            if len(self.target_splits[role]) < self.settings.min_heldout_targets:
                raise ValueError("Held-target counts fall below the declared minimum.")
        for role, conditions in (
            ("train", self.train_conditions),
            ("validation", self.validation_conditions),
        ):
            if not conditions or len(conditions) != len(set(conditions)):
                raise ValueError("Training and validation conditions must be nonempty and unique.")
            if any(self.condition_roles.get(condition) != role for condition in conditions):
                raise ValueError("Stored condition roles disagree with development arrays.")
            for condition in conditions:
                members = condition_targets(condition)
                if not members or not set(members) <= set(self.target_splits[role]):
                    raise ValueError(
                        "Development conditions include excluded perturbation targets."
                    )
                if role == "validation" and len(members) != 1:
                    raise ValueError("Validation includes single-target conditions only.")
        if set(self.target_graph_coverage) != set(targets) or any(
            len(counts) != 4 for counts in self.target_graph_coverage.values()
        ):
            raise ValueError("Every eligible target needs biological/rewired one/two-hop counts.")
        return self


@dataclass
class NormanPreparedData:
    """Hold development cells, aligned graph inputs and response-free test metadata."""

    metadata: NormanMetadata
    x_train: np.ndarray
    x_validation: np.ndarray
    train_condition_index: np.ndarray
    validation_condition_index: np.ndarray
    train_target_pairs: np.ndarray
    validation_target_pairs: np.ndarray
    controls_fit: np.ndarray
    controls_query: np.ndarray
    adjacency_bio: np.ndarray
    adjacency_rewire: np.ndarray
    random_codes: np.ndarray
    coordinates_bio: np.ndarray
    coordinates_rewire: np.ndarray
    coordinates_noedges: np.ndarray
    training_mean: np.ndarray
    training_std: np.ndarray

    def __post_init__(self) -> None:
        """Validate expression, targets and graph alignment at the artifact boundary.

        Returns:
            None: Raise for malformed prepared arrays.
        """
        genes = len(self.metadata.genes)
        for name, role in (
            ("x_train", "train"),
            ("x_validation", "validation"),
            ("controls_fit", "controls_fit"),
            ("controls_query", "controls_query"),
        ):
            values = getattr(self, name)
            if values.shape != (len(self.metadata.source_rows[role]), genes):
                raise ValueError(f"{name} does not match its metadata rows and genes.")
            if not len(values) or not np.isfinite(values).all():
                raise ValueError(f"{name} must contain finite development observations.")
        for role in ("train", "validation"):
            codes = getattr(self, f"{role}_condition_index")
            pairs = getattr(self, f"{role}_target_pairs")
            conditions = getattr(self.metadata, f"{role}_conditions")
            if codes.shape != (len(self.metadata.source_rows[role]),) or not np.issubdtype(
                codes.dtype, np.integer
            ):
                raise ValueError("Condition indices must be one integer per expression row.")
            if set(codes.tolist()) != set(range(len(conditions))):
                raise ValueError("Condition indices must cover precisely the declared conditions.")
            if pairs.shape != (len(conditions), 2) or not np.issubdtype(pairs.dtype, np.integer):
                raise ValueError("Each condition needs two integer target-token indices.")
            expected = _target_pairs(conditions, self.metadata.genes)
            if not np.array_equal(pairs, expected):
                raise ValueError("Target pairs disagree with condition symbols or control token.")
        if self.training_mean.shape != (genes,) or self.training_std.shape != (genes,):
            raise ValueError("Training moments must align with panel genes.")
        if not np.isfinite(self.training_mean).all() or not np.isfinite(self.training_std).all():
            raise ValueError("Training moments must be finite.")
        if np.any(self.training_std < 0):
            raise ValueError("Training standard deviations cannot be negative.")
        graph = GeneCoordinateGraphs(
            **{
                name: getattr(self, name)
                for name in (
                    "adjacency_bio",
                    "adjacency_rewire",
                    "random_codes",
                    "coordinates_bio",
                    "coordinates_rewire",
                    "coordinates_noedges",
                )
            },
            accepted_swaps=self.metadata.graph_accepted_swaps,
            attempted_swaps=self.metadata.graph_attempted_swaps,
            original_edge_retention=self.metadata.graph_original_edge_retention,
        )
        if graph.adjacency_bio.shape != (genes, genes):
            raise ValueError("Graphs must align with the expression panel.")
        if graph.random_codes.shape[1] != self.metadata.settings.graph.coordinate_dim:
            raise ValueError("Coordinate dimensions disagree with the resolved settings.")


def _strings(values: np.ndarray) -> list[str]:
    """Decode HDF5 string metadata without inspecting expression.

    Args:
        values (np.ndarray): Byte or Unicode metadata values.

    Returns:
        list[str]: Decoded strings in source order.
    """
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def _column(group: h5py.Group, name: str) -> np.ndarray:
    """Read an ordinary or categorically encoded AnnData metadata column.

    Args:
        group (h5py.Group): AnnData obs or var metadata group.
        name (str): Column name.

    Returns:
        np.ndarray: Decoded column values, preserving source order.
    """
    node = group[name]
    if isinstance(node, h5py.Dataset):
        return node[:]
    codes = node["codes"][:]
    categories = node["categories"][:]
    if np.any(codes < 0) or np.any(codes >= len(categories)):
        raise ValueError(f"Metadata column {name} contains missing or invalid category codes.")
    return categories[codes]


def condition_targets(condition: str) -> tuple[str, ...]:
    """Parse one control, single-target or double-target condition label.

    Args:
        condition (str): Source condition such as GENE+ctrl or GENE1+GENE2.

    Returns:
        tuple[str, ...]: Ordered target symbols with the control token removed.
    """
    parts = condition.split("+")
    if any(not part or part.strip() != part for part in parts) or len(parts) > 2:
        raise ValueError(f"Invalid perturbation label {condition!r}.")
    targets = tuple(sorted(part for part in parts if part != "ctrl"))
    if len(targets) != len(set(targets)):
        raise ValueError(f"Repeated target in perturbation label {condition!r}.")
    return targets


def _canonical_condition(condition: str) -> str:
    """Canonicalize condition order while preserving the singleton control convention.

    Args:
        condition (str): Valid source condition label.

    Returns:
        str: Canonical control, singleton or double label.
    """
    targets = condition_targets(condition)
    return "+".join(targets + ("ctrl",)) if len(targets) < 2 else "+".join(targets)


def _target_pairs(conditions: list[str], genes: list[str]) -> np.ndarray:
    """Map condition symbols to gene tokens, using the final index for control.

    Args:
        conditions (list[str]): Canonical treated condition labels.
        genes (list[str]): Ordered measured-gene vocabulary.

    Returns:
        np.ndarray: Integer [conditions, 2] perturbation-token pairs.
    """
    lookup = {gene: index for index, gene in enumerate(genes)}
    lookup["ctrl"] = len(genes)
    return np.array(
        [[lookup[part] for part in condition.split("+")] for condition in conditions],
        dtype=np.int64,
    )


def _read_rows(handle: h5py.File, rows: np.ndarray) -> sparse.csr_matrix:
    """Read only explicitly eligible expression rows, never intervening reserved rows.

    Args:
        handle (h5py.File): Open source AnnData file.
        rows (np.ndarray): Strictly increasing source row indices authorized for this operation.

    Returns:
        scipy.sparse.csr_matrix: Selected rows in source gene order.
    """
    if rows.ndim != 1 or not len(rows) or np.any(np.diff(rows) <= 0):
        raise ValueError("Expression reads need nonempty, strictly increasing eligible rows.")
    node = handle["X"]
    if isinstance(node, h5py.Dataset):
        return sparse.csr_matrix(node[rows, :])
    if node.attrs.get("encoding-type") != "csr_matrix":
        raise ValueError("Restricted expression reads require dense or CSR AnnData storage.")
    columns = int(node.attrs["shape"][1])
    chunks = []
    for run in np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1):
        pointers = node["indptr"][int(run[0]) : int(run[-1]) + 2]
        start, stop = int(pointers[0]), int(pointers[-1])
        values = node["data"][start:stop]
        indices = node["indices"][start:stop]
        chunks.append(
            sparse.csr_matrix((values, indices, pointers - start), shape=(len(run), columns))
        )
    return sparse.vstack(chunks, format="csr")


def _moments(handle: h5py.File, rows: np.ndarray, chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate source-scale gene moments over eligible fitting rows only.

    Args:
        handle (h5py.File): Open source file.
        rows (np.ndarray): Sorted fitting-control and training-treatment rows.
        chunk_size (int): Maximum rows read into memory per chunk.

    Returns:
        tuple[np.ndarray, np.ndarray]: Population means and variances in source gene order.
    """
    total = square = None
    for start in range(0, len(rows), chunk_size):
        matrix = _read_rows(handle, rows[start : start + chunk_size]).astype(np.float64)
        if not np.isfinite(matrix.data).all():
            raise ValueError("Fitting expression contains nonfinite values.")
        summed = np.asarray(matrix.sum(axis=0)).ravel()
        squared = np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel()
        total = summed if total is None else total + summed
        square = squared if square is None else square + squared
    mean = total / len(rows)
    return mean, np.maximum(square / len(rows) - mean * mean, 0)


def _panel_values(
    handle: h5py.File, rows: np.ndarray, panel: np.ndarray, chunk_size: int
) -> np.ndarray:
    """Read one permitted role into a compact source-scale expression matrix.

    Args:
        handle (h5py.File): Open source file.
        rows (np.ndarray): Sorted authorized source rows.
        panel (np.ndarray): Ordered selected source gene indices.
        chunk_size (int): Maximum source rows per read.

    Returns:
        np.ndarray: Float32 expression without normalization or another log transform.
    """
    result = np.empty((len(rows), len(panel)), dtype=np.float32)
    for start in range(0, len(rows), chunk_size):
        selected = rows[start : start + chunk_size]
        result[start : start + len(selected)] = _read_rows(handle, selected)[:, panel].toarray()
    return result


def prepare_norman(source: Path, settings: NormanPreparationSettings) -> NormanPreparedData:
    """Prepare training/validation arrays and graphs without opening reserved expression rows.

    Args:
        source (Path): Processed Norman AnnData source with condition and gene-name metadata.
        settings (NormanPreparationSettings): Validated eligibility, split and graph settings.

    Returns:
        NormanPreparedData: Development data and response-free reserved memberships.
    """
    with h5py.File(source, "r") as handle:
        genes = _strings(_column(handle["var"], "gene_name"))
        cell_ids = _strings(_column(handle["obs"], str(handle["obs"].attrs["_index"])))
        conditions = np.array(
            [_canonical_condition(c) for c in _strings(_column(handle["obs"], "condition"))]
        )
        stored_x = handle["X"]
        stored_shape = (
            stored_x.shape if isinstance(stored_x, h5py.Dataset) else stored_x.attrs["shape"]
        )
        if tuple(stored_shape) != (len(cell_ids), len(genes)) or len(conditions) != len(cell_ids):
            raise ValueError("Source matrix shape must agree with observation and gene metadata.")
        if len(set(genes)) != len(genes) or any(not g or g.strip() != g for g in genes):
            raise ValueError("Source gene symbols must be unique, nonempty and canonical.")
        if "ctrl" in genes or len(set(cell_ids)) != len(cell_ids) or any(not c for c in cell_ids):
            raise ValueError("Control token must be distinct and source cell IDs unique.")
        if "control" in handle["obs"]:
            flags = _column(handle["obs"], "control").astype(float)
            if not np.isin(flags, [0, 1]).all() or not np.array_equal(
                flags == 1, conditions == "ctrl"
            ):
                raise ValueError("Control flags disagree with condition labels.")
        labels, counts = np.unique(conditions, return_counts=True)
        excluded = {}
        eligible = []
        for condition, count in zip(labels, counts, strict=True):
            targets = condition_targets(str(condition))
            if len(targets) != 1:
                continue
            target = targets[0]
            if target not in genes:
                excluded[target] = "Target gene is absent from source expression."
            elif count < settings.min_single_cells:
                excluded[target] = "Single-perturbation cell count is below the declared minimum."
            else:
                eligible.append(target)
        eligible.sort()
        if len(eligible) > settings.panel_size or settings.panel_size > len(genes):
            raise ValueError("Panel must fit every eligible target and stay within source genes.")
        shuffled = np.random.default_rng(settings.split_seed).permutation(eligible).tolist()
        held = int(np.floor(settings.holdout_fraction * len(eligible)))
        if held < settings.min_heldout_targets:
            raise ValueError("Too few eligible held-out single targets for the declared design.")
        splits = {
            "test": sorted(shuffled[:held]),
            "validation": sorted(shuffled[held : 2 * held]),
            "train": sorted(shuffled[2 * held :]),
        }
        train_targets, val_targets, test_targets = (
            set(splits[s]) for s in ("train", "validation", "test")
        )
        roles = {}
        for condition in labels:
            targets = set(condition_targets(str(condition)))
            if not targets:
                roles[str(condition)] = "control"
            elif targets <= train_targets:
                roles[str(condition)] = "train"
            elif len(targets) == 1 and targets <= val_targets:
                roles[str(condition)] = "validation"
            elif targets <= train_targets | test_targets and targets & test_targets:
                roles[str(condition)] = "test"
            else:
                roles[str(condition)] = "excluded"
        rows = {
            role: np.flatnonzero(np.array([roles[c] == role for c in conditions]))
            for role in ("train", "validation", "test", "excluded")
        }
        control_rows = np.flatnonzero(conditions == "ctrl")
        ordered_control = np.array(sorted(control_rows.tolist(), key=lambda row: cell_ids[row]))
        permutation = np.random.default_rng(settings.control_seed).permutation(ordered_control)
        fit_count = int(np.floor(len(control_rows) * settings.control_fit_fraction))
        if fit_count < 2 or fit_count >= len(control_rows):
            raise ValueError("Both control roles need cells, including two fitting controls.")
        rows["controls_fit"] = np.sort(permutation[:fit_count])
        rows["controls_query"] = np.sort(permutation[fit_count:])
        fitting = np.sort(np.concatenate((rows["train"], rows["controls_fit"])))
        mean, variance = _moments(handle, fitting, settings.read_chunk_size)
        lookup = {gene: index for index, gene in enumerate(genes)}
        target_columns = [lookup[target] for target in eligible]
        remaining = [i for i, gene in enumerate(genes) if gene not in set(eligible)]
        remaining.sort(key=lambda index: (-variance[index], genes[index]))
        selected = target_columns + remaining[: settings.panel_size - len(target_columns)]
        selected.sort(key=lambda index: genes[index])
        panel = np.array(selected, dtype=np.int64)
        panel_genes = [genes[index] for index in selected]
        values = {
            role: _panel_values(handle, rows[role], panel, settings.read_chunk_size)
            for role in ("train", "validation", "controls_fit", "controls_query")
        }
    graph = build_gene_coordinates(
        np.concatenate((values["train"], values["controls_fit"])), settings.graph
    )
    train_conditions = sorted(c for c, role in roles.items() if role == "train")
    validation_conditions = sorted(c for c, role in roles.items() if role == "validation")
    coverage = {}
    training_indices = [panel_genes.index(target) for target in splits["train"]]
    for target in eligible:
        node = panel_genes.index(target)
        counts = []
        for adjacency in (graph.adjacency_bio, graph.adjacency_rewire):
            one = adjacency[node].copy()
            two = one | adjacency[one].any(axis=0)
            one[node] = two[node] = False
            counts.extend([int(one[training_indices].sum()), int(two[training_indices].sum())])
        coverage[target] = counts
    metadata = NormanMetadata(
        schema_version=1,
        units="processed_log_expression",
        source_path=str(source.resolve()),
        source_shape=[len(cell_ids), len(genes)],
        settings=settings,
        genes=panel_genes,
        source_gene_indices=selected,
        train_conditions=train_conditions,
        validation_conditions=validation_conditions,
        condition_roles=roles,
        target_splits=splits,
        source_rows={role: indices.tolist() for role, indices in rows.items()},
        cell_ids={role: [cell_ids[index] for index in indices] for role, indices in rows.items()},
        excluded_targets=excluded,
        graph_accepted_swaps=graph.accepted_swaps,
        graph_attempted_swaps=graph.attempted_swaps,
        graph_original_edge_retention=graph.original_edge_retention,
        target_graph_coverage=coverage,
    )
    codes = {}
    for role, names in (("train", train_conditions), ("validation", validation_conditions)):
        index = {condition: i for i, condition in enumerate(names)}
        codes[role] = np.array([index[conditions[row]] for row in rows[role]], dtype=np.int64)
    return NormanPreparedData(
        metadata=metadata,
        x_train=values["train"],
        x_validation=values["validation"],
        train_condition_index=codes["train"],
        validation_condition_index=codes["validation"],
        train_target_pairs=_target_pairs(train_conditions, panel_genes),
        validation_target_pairs=_target_pairs(validation_conditions, panel_genes),
        controls_fit=values["controls_fit"],
        controls_query=values["controls_query"],
        **{
            name: getattr(graph, name)
            for name in (
                "adjacency_bio",
                "adjacency_rewire",
                "random_codes",
                "coordinates_bio",
                "coordinates_rewire",
                "coordinates_noedges",
            )
        },
        training_mean=mean[panel],
        training_std=np.sqrt(variance[panel]),
    )


def save_norman(data: NormanPreparedData, output: Path) -> None:
    """Save a fresh development artifact containing no test expression arrays.

    Args:
        data (NormanPreparedData): Validated prepared development cells and metadata.
        output (Path): Fresh or empty destination directory.

    Returns:
        None: Write strict metadata and a checksummed numerical archive.
    """
    data.__post_init__()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Prepared output {output} is not empty.")
    output.mkdir(parents=True, exist_ok=True)
    arrays = {
        field.name: getattr(data, field.name) for field in fields(data) if field.name != "metadata"
    }
    np.savez_compressed(output / "development.npz", **arrays)
    (output / "metadata.json").write_text(data.metadata.model_dump_json(indent=2) + "\n")
    hashes = {
        name: compute_file_sha256(output / name) for name in ("development.npz", "metadata.json")
    }
    (output / "integrity.json").write_text(json.dumps(hashes, indent=2) + "\n")


def load_norman(directory: Path) -> NormanPreparedData:
    """Restore and validate development arrays without any source-data access.

    Args:
        directory (Path): Prepared artifact containing metadata and the development archive.

    Returns:
        NormanPreparedData: Restored development data and response-free test memberships.
    """
    hashes = json.loads((directory / "integrity.json").read_text())
    if set(hashes) != {"development.npz", "metadata.json"}:
        raise ValueError("Prepared artifact integrity record has unexpected files.")
    for name, digest in hashes.items():
        if compute_file_sha256(directory / name) != digest:
            raise ValueError(f"Prepared artifact checksum mismatch: {name}.")
    metadata = NormanMetadata.model_validate_json((directory / "metadata.json").read_text())
    with np.load(directory / "development.npz", allow_pickle=False) as archive:
        expected = {field.name for field in fields(NormanPreparedData)} - {"metadata"}
        if set(archive.files) != expected:
            raise ValueError(
                "Prepared archive must contain exactly the declared development arrays."
            )
        arrays = {name: archive[name] for name in expected}
    return NormanPreparedData(metadata=metadata, **arrays)
