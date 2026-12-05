"""Prepare separate mean-response transfer tasks from frozen Tahoe cell identities."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
from pydantic import Field, PositiveFloat, PositiveInt, model_validator
from scipy import sparse

from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.utils.validation import StrictModel, validate_arguments

TransferTask = Literal["unseen_compound", "unseen_line"]
_ROLES = {"fitting", "validation", "outer"}
_ARRAY_NAMES = (
    "target_change",
    "treated_mean",
    "control_mean",
    "control_spread",
    "fitting_weights",
    "selection_mean",
    "selection_scale",
    "control_mean_center",
    "control_mean_scale",
    "control_spread_center",
    "control_spread_scale",
    "target_center",
    "target_scale",
)


class MeanResponsePreparationSettings(StrictModel):
    """Declare the numerical and control-cell contract for one transfer task."""

    output_genes: Annotated[PositiveInt, Field(ge=2)]
    normalization_total: PositiveFloat
    minimum_scale: PositiveFloat
    batch_size: PositiveInt
    query_cells_per_well: PositiveInt
    control_wells_per_context: PositiveInt
    excluded_treated_drugs: list[str]

    @model_validator(mode="after")
    def validate_exclusions(self) -> Self:
        """Require explicit unique compound exclusions for common-development preparation.

        Returns:
            Self: Settings with an unambiguous exclusion set, possibly empty.
        """
        if len(set(self.excluded_treated_drugs)) != len(self.excluded_treated_drugs) or any(
            not name.strip() for name in self.excluded_treated_drugs
        ):
            raise ValueError("Excluded treated compounds must have unique nonblank identifiers.")
        return self


class PreparedMeanResponseData(StrictModel):
    """Hold original-unit targets and frozen control summaries for one task."""

    task: TransferTask
    settings: MeanResponsePreparationSettings
    rows: pl.DataFrame
    contexts: pl.DataFrame
    gene_ids: list[str]
    output_gene_ids: list[str]
    target_change: np.ndarray
    treated_mean: np.ndarray
    control_mean: np.ndarray
    target_control_mean: np.ndarray | None = None
    outer_response_status: Literal["included", "sealed"] = "included"
    control_spread: np.ndarray
    fitting_weights: np.ndarray
    selection_mean: np.ndarray
    selection_scale: np.ndarray
    control_mean_center: np.ndarray
    control_mean_scale: np.ndarray
    control_spread_center: np.ndarray
    control_spread_scale: np.ndarray
    target_center: np.ndarray
    target_scale: np.ndarray
    source_identity: dict

    @model_validator(mode="after")
    def validate_arrays(self) -> Self:
        """Require aligned finite arrays and training-only weighting.

        Returns:
            Self: Validated original-unit prepared data.
        """
        n_rows, n_contexts = self.rows.height, self.contexts.height
        n_genes, n_outputs = len(self.gene_ids), len(self.output_gene_ids)
        if len(set(self.gene_ids)) != n_genes or not n_genes:
            raise ValueError("The full measured gene axis must be nonempty and unique.")
        if len(set(self.output_gene_ids)) != n_outputs or n_outputs != self.settings.output_genes:
            raise ValueError("The output axis must match the declared unique gene count.")
        if not set(self.output_gene_ids).issubset(self.gene_ids):
            raise ValueError("Output genes must occur in the full measured axis.")
        shapes = {
            "target_change": (n_rows, n_outputs),
            "treated_mean": (n_rows, n_outputs),
            "control_mean": (n_contexts, n_genes),
            "control_spread": (n_contexts, n_genes),
            "fitting_weights": (n_rows,),
            "selection_mean": (n_outputs,),
            "selection_scale": (n_outputs,),
            "control_mean_center": (n_genes,),
            "control_mean_scale": (n_genes,),
            "control_spread_center": (n_genes,),
            "control_spread_scale": (n_genes,),
            "target_center": (n_outputs,),
            "target_scale": (n_outputs,),
        }
        for name, shape in shapes.items():
            value = getattr(self, name)
            if value.shape != shape or not np.issubdtype(value.dtype, np.floating):
                raise ValueError(f"{name} must have aligned floating-point shape {shape}.")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains nonfinite values.")
            if name.endswith("scale") and np.any(value <= 0):
                raise ValueError(f"{name} must be positive.")
        if np.any(self.control_spread < 0):
            raise ValueError("Population control standard deviations cannot be negative.")
        if not {"split", "context_index"}.issubset(self.rows.columns):
            raise ValueError("Prepared rows must preserve split and query-control references.")
        expected_roles = _ROLES if self.outer_response_status == "included" else _ROLES - {"outer"}
        if set(self.rows["split"]) != expected_roles:
            raise ValueError("Population roles must match the declared outer-response access.")
        context_index = self.rows["context_index"].to_numpy()
        if not np.issubdtype(context_index.dtype, np.integer) or np.any(
            (context_index < 0) | (context_index >= n_contexts)
        ):
            raise ValueError("Context indices must identify saved query-control summaries.")
        eligible = self.rows["split"].to_numpy() == "fitting"
        if (
            np.any(self.fitting_weights < 0)
            or np.any(self.fitting_weights[~eligible])
            or not np.isclose(self.fitting_weights.sum(), 1)
        ):
            raise ValueError("Fitting weights must assign unit mass only to fitting populations.")
        index = {gene: i for i, gene in enumerate(self.gene_ids)}
        selected = [index[gene] for gene in self.output_gene_ids]
        control_reference = self.control_mean
        if self.target_control_mean is not None:
            value = self.target_control_mean
            if (
                value.shape != (n_contexts, n_genes)
                or not np.issubdtype(value.dtype, np.floating)
                or not np.isfinite(value).all()
            ):
                raise ValueError(
                    "Independent target controls must align with all contexts and genes."
                )
            required = {"context_index", "state_input_sample", "target_reference_sample"}
            if not required.issubset(self.contexts.columns) or not np.array_equal(
                self.contexts["context_index"].to_numpy(), np.arange(n_contexts)
            ):
                raise ValueError(
                    "Independent controls require ordered context and physical-well IDs."
                )
            if (
                self.contexts.select("state_input_sample", "target_reference_sample")
                .null_count()
                .to_numpy()
                .any()
                or self.contexts.filter(
                    pl.col("state_input_sample") == pl.col("target_reference_sample")
                ).height
            ):
                raise ValueError(
                    "State and target controls must identify different physical wells."
                )
            control_reference = value
        reference = control_reference[context_index][:, selected]
        if not np.allclose(self.target_change, self.treated_mean - reference, atol=1e-6):
            raise ValueError("Target subtraction must use the saved target-control reference.")
        return self


@validate_arguments
def mean_response_population_weights(rows: pl.DataFrame, eligible: np.ndarray) -> np.ndarray:
    """Weight lines equally, compounds within lines, then physical wells.

    Args:
        rows (pl.DataFrame): Unique line-compound-physical-well metadata.
        eligible (np.ndarray): Boolean fitting-population eligibility.

    Returns:
        np.ndarray: Float64 unit-mass weights, zero outside fitting populations.
    """
    if eligible.dtype != np.bool_ or eligible.shape != (rows.height,) or not eligible.any():
        raise ValueError("Fitting eligibility must be a nonempty aligned boolean mask.")
    if not {"cell_line", "drug", "sample"}.issubset(rows.columns):
        raise ValueError("Population weighting requires line, compound and physical well.")
    if rows.select("cell_line", "drug", "sample").n_unique() != rows.height:
        raise ValueError("Each line-compound-physical-well population must be unique.")
    line_drugs: dict[str, set[str]] = {}
    wells: Counter = Counter()
    identities = list(rows.select("cell_line", "drug").iter_rows())
    for i in np.flatnonzero(eligible):
        line, drug = identities[i]
        line_drugs.setdefault(line, set()).add(drug)
        wells[line, drug] += 1
    weights = np.zeros(rows.height, dtype=np.float64)
    for i in np.flatnonzero(eligible):
        line, drug = identities[i]
        weights[i] = 1 / (len(line_drugs) * len(line_drugs[line]) * wells[line, drug])
    return weights


def _normalised_batch(frame: pl.DataFrame, n_genes: int, total: float) -> sparse.csr_matrix:
    """Normalize sparse count rows using their validated full-library totals.

    Args:
        frame (pl.DataFrame): Extracted count lists and full-library totals.
        n_genes (int): Full registered vocabulary size.
        total (float): Normalization target before log1p.

    Returns:
        sparse.csr_matrix: Float64 full-vocabulary log-normalized counts.
    """
    lengths = frame["gene_columns"].list.len().to_numpy().astype(np.int64)
    if not np.array_equal(lengths, frame["counts"].list.len().to_numpy()):
        raise ValueError("Gene and count list lengths differ.")
    if not np.all(lengths > 0):
        raise ValueError("Every cell must have a positive full-library count.")
    indices = frame["gene_columns"].explode().to_numpy()
    values = frame["counts"].explode().to_numpy()
    if not np.issubdtype(indices.dtype, np.integer) or np.any((indices < 0) | (indices >= n_genes)):
        raise ValueError("Extracted gene columns fall outside the full vocabulary.")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Extracted counts must be finite and nonnegative.")
    matrix = sparse.csr_matrix(
        (values.astype(np.float64), indices, np.r_[0, np.cumsum(lengths)]),
        shape=(frame.height, n_genes),
    )
    library = frame["library_size"].to_numpy()
    if not np.isfinite(library).all() or np.any(library <= 0):
        raise ValueError("Full-library totals must be finite and positive.")
    if not np.array_equal(np.asarray(matrix.sum(axis=1)).ravel(), library):
        raise ValueError("Extracted full-library totals disagree with their count lists.")
    matrix.sum_duplicates()
    matrix.data *= np.repeat(total / library, np.diff(matrix.indptr))
    np.log1p(matrix.data, out=matrix.data)
    return matrix


def _weighted_center_scale(
    values: np.ndarray, weights: np.ndarray, floor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fit weighted population means and standard deviations without sample correction.

    Args:
        values (np.ndarray): Finite row-by-feature observations.
        weights (np.ndarray): Unit-mass row weights with explicit exclusions.
        floor (float): Minimum allowed feature scale.

    Returns:
        tuple[np.ndarray, np.ndarray]: Float64 centers and positive scales.
    """
    mean = weights @ values
    variance = weights @ np.square(values - mean)
    return mean, np.maximum(np.sqrt(np.maximum(variance, 0)), floor)


def _validate_metadata(
    selected: pl.DataFrame,
    populations: pl.DataFrame,
    query: pl.DataFrame,
    task: TransferTask,
    settings: MeanResponsePreparationSettings,
) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Bind frozen cells to unique task populations and equally weighted control wells.

    Args:
        selected (pl.DataFrame): Frozen pilot identities, roles and query flags.
        populations (pl.DataFrame): Eligible population identities and both task partitions.
        query (pl.DataFrame): Exact permitted query-control identities.
        task (TransferTask): Independent transfer task being prepared.
        settings (MeanResponsePreparationSettings): Control budgets and numerical settings.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]: Population rows,
            contexts, cell-to-population indices, cell-to-control-well indices and well contexts.
    """
    required = {
        "BARCODE_SUB_LIB_ID",
        "cell_line",
        "plate",
        "sample",
        "drug",
        "role",
        "line_role",
        "query_control_cell",
    }
    if not required.issubset(selected.columns) or selected.height == 0:
        raise ValueError("Frozen selection lacks required cell and exclusion metadata.")
    if selected.select(sorted(required)).null_count().to_numpy().any():
        raise ValueError("Frozen selection contains null identities or roles.")
    if selected["BARCODE_SUB_LIB_ID"].n_unique() != selected.height:
        raise ValueError("Frozen source cell identifiers must be unique.")
    if selected.schema["query_control_cell"] != pl.Boolean:
        raise ValueError("Frozen query-control flags must be boolean.")
    split_column = f"{task}_split"
    required_population = {
        "cell_line",
        "drug",
        "plate",
        "sample",
        "stored_treated_cells",
        split_column,
        "related_group",
        "chemical_parent_id",
    }
    if not required_population.issubset(populations.columns):
        raise ValueError("Population memberships lack group identities, counts or task split.")
    if populations.select(sorted(required_population)).null_count().to_numpy().any():
        raise ValueError("Population memberships contain null identities or counts.")
    if set(populations[split_column]) != _ROLES:
        raise ValueError("The task must contain fitting, validation and outer populations.")
    group = "chemical_parent_id" if task == "unseen_compound" else "related_group"
    if (
        populations.group_by(group)
        .agg(pl.col(split_column).n_unique().alias("n"))
        .filter(pl.col("n") != 1)
        .height
    ):
        raise ValueError("A task group crosses fitting, validation or outer partitions.")
    keys = ["cell_line", "drug", "plate", "sample"]
    if populations.select(keys).n_unique() != populations.height:
        raise ValueError("Population memberships contain repeated physical populations.")
    eligible = selected.filter(pl.col("line_role") == "train")
    treated = eligible.filter(pl.col("role") == "treated")
    excluded_drugs = set(settings.excluded_treated_drugs)
    if not excluded_drugs.issubset(treated["drug"]):
        raise ValueError("A declared excluded compound is absent from the eligible source.")
    treated = treated.filter(~pl.col("drug").is_in(settings.excluded_treated_drugs))
    observed = treated.group_by(keys).len(name="stored_treated_cells").sort(keys)
    if not observed.equals(populations.select(observed.columns).sort(keys)):
        raise ValueError("Memberships must retain every stored historically eligible treated cell.")
    query_keys = ["BARCODE_SUB_LIB_ID", "cell_line", "plate", "sample"]
    if not set(query_keys).issubset(query.columns):
        raise ValueError("Query controls lack their fixed source identities.")
    expected_query = (
        eligible.filter((pl.col("role") == "control") & pl.col("query_control_cell"))
        .select(query_keys)
        .sort("BARCODE_SUB_LIB_ID")
    )
    if not expected_query.equals(query.select(query_keys).sort("BARCODE_SUB_LIB_ID")):
        raise ValueError("Query controls must equal the historical frozen eligible query cells.")
    wells = (
        query.group_by("cell_line", "plate", "sample").len().sort("cell_line", "plate", "sample")
    )
    if (wells["len"] != settings.query_cells_per_well).any():
        raise ValueError("A physical control well differs from the fixed query-cell budget.")
    contexts = wells.group_by("cell_line", "plate").len().sort("cell_line", "plate")
    if (contexts["len"] != settings.control_wells_per_context).any():
        raise ValueError("Every line and plate needs the fixed number of control wells.")
    contexts = contexts.drop("len").with_row_index("context_index")
    rows = populations.with_columns(pl.col(split_column).alias("split")).join(
        contexts, on=["cell_line", "plate"], how="left", maintain_order="left", validate="m:1"
    )
    if rows["context_index"].null_count():
        raise ValueError("Every treated population requires permitted matched controls.")
    context_lookup = {
        (row["cell_line"], row["plate"]): row["context_index"]
        for row in contexts.iter_rows(named=True)
    }
    population_lookup = {identity: i for i, identity in enumerate(rows.select(keys).iter_rows())}
    well_lookup = {
        identity: i
        for i, identity in enumerate(wells.select("cell_line", "plate", "sample").iter_rows())
    }
    query_ids = set(query["BARCODE_SUB_LIB_ID"])
    cell_population = np.full(selected.height, -1, dtype=np.int64)
    cell_control_well = np.full(selected.height, -1, dtype=np.int64)
    for i, row in enumerate(selected.iter_rows(named=True)):
        if (
            row["line_role"] == "train"
            and row["role"] == "treated"
            and row["drug"] not in excluded_drugs
        ):
            cell_population[i] = population_lookup[tuple(row[key] for key in keys)]
        if row["BARCODE_SUB_LIB_ID"] in query_ids:
            cell_control_well[i] = well_lookup[row["cell_line"], row["plate"], row["sample"]]
    well_context = np.asarray(
        [
            context_lookup[line, plate]
            for line, plate in wells.select("cell_line", "plate").iter_rows()
        ],
        dtype=np.int64,
    )
    return rows, contexts, cell_population, cell_control_well, well_context


@validate_arguments
def prepare_mean_response_data(
    extraction: Path,
    selected_cells: pl.DataFrame,
    populations: pl.DataFrame,
    query_controls: pl.DataFrame,
    gene_ids: Annotated[list[str], Field(min_length=2)],
    task: TransferTask,
    settings: MeanResponsePreparationSettings,
    expected_extraction_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")],
) -> PreparedMeanResponseData:
    """Stream one task's full-library moments and original-unit population changes.

    Args:
        extraction (Path): Immutable extracted Tahoe cells parquet.
        selected_cells (pl.DataFrame): Verified frozen pilot cell identities and roles.
        populations (pl.DataFrame): Frozen eligible population and task-membership records.
        query_controls (pl.DataFrame): Exact saved query-control cell membership.
        gene_ids (list[str]): Complete vocabulary in extracted column order.
        task (TransferTask): Task with independently fitted preparation.
        settings (MeanResponsePreparationSettings): Explicit numerical and control budget.
        expected_extraction_sha256 (str): Frozen checksum of the full extracted source.

    Returns:
        PreparedMeanResponseData: Training-selected output genes and unscaled mean-change targets.
    """
    if len(set(gene_ids)) != len(gene_ids) or any(not gene for gene in gene_ids):
        raise ValueError("Full-vocabulary identifiers must be nonempty and unique.")
    if compute_file_sha256(extraction) != expected_extraction_sha256:
        raise ValueError("Extracted source checksum differs from the frozen design.")
    rows, contexts, cell_population, cell_well, well_context = _validate_metadata(
        selected_cells, populations, query_controls, task, settings
    )
    weights = mean_response_population_weights(rows, rows["split"].to_numpy() == "fitting")
    cell_weights = np.zeros(selected_cells.height, dtype=np.float64)
    treated_indices = np.flatnonzero(cell_population >= 0)
    cell_weights[treated_indices] = (
        weights[cell_population[treated_indices]]
        / rows["stored_treated_cells"].to_numpy()[cell_population[treated_indices]]
    )
    identity_lookup = {
        identity: i for i, identity in enumerate(selected_cells["BARCODE_SUB_LIB_ID"])
    }
    n_genes = len(gene_ids)
    first = np.zeros(n_genes, dtype=np.float64)
    second = np.zeros(n_genes, dtype=np.float64)
    control_first = np.zeros((len(well_context), n_genes), dtype=np.float64)
    control_second = np.zeros_like(control_first)
    seen = np.zeros(selected_cells.height, dtype=bool)
    columns = ["BARCODE_SUB_LIB_ID", "gene_columns", "counts", "library_size"]
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(extraction)
    for batch in parquet.iter_batches(batch_size=settings.batch_size, columns=columns):
        frame = pl.from_arrow(batch)
        ids = frame["BARCODE_SUB_LIB_ID"].to_list()
        if any(identity not in identity_lookup for identity in ids):
            raise ValueError("Extracted cell identities exceed the frozen selection.")
        index = np.asarray([identity_lookup[identity] for identity in ids], dtype=np.int64)
        if len(np.unique(index)) != len(index) or seen[index].any():
            raise ValueError("Extracted cell identities are duplicated.")
        seen[index] = True
        keep = (cell_weights[index] > 0) | (cell_well[index] >= 0)
        if not keep.any():
            continue
        normalized = _normalised_batch(
            frame.filter(pl.Series(keep)), n_genes, settings.normalization_total
        )
        index = index[keep]
        first += np.asarray(normalized.T @ cell_weights[index]).ravel()
        second += np.asarray(normalized.multiply(normalized).T @ cell_weights[index]).ravel()
        for well in np.unique(cell_well[index][cell_well[index] >= 0]):
            value = normalized[cell_well[index] == well]
            control_first[well] += np.asarray(value.sum(axis=0)).ravel()
            control_second[well] += np.asarray(value.multiply(value).sum(axis=0)).ravel()
    if not seen.all():
        raise ValueError("The extraction omits frozen selected cells.")
    variance = np.maximum(second - first**2, 0)
    variable = np.flatnonzero(variance > 1e-8)
    if len(variable) < settings.output_genes:
        raise ValueError("Too few variable inner-fitting genes for the requested output panel.")
    output_indices = variable[
        np.argsort(-variance[variable], kind="stable")[: settings.output_genes]
    ]
    control_mean = np.zeros((contexts.height, n_genes), dtype=np.float64)
    control_moment = np.zeros_like(control_mean)
    divisor = settings.query_cells_per_well * settings.control_wells_per_context
    np.add.at(control_mean, well_context, control_first / divisor)
    np.add.at(control_moment, well_context, control_second / divisor)
    control_spread = np.sqrt(np.maximum(control_moment - control_mean**2, 0))
    treated_sum = np.zeros((rows.height, settings.output_genes), dtype=np.float64)
    for batch in parquet.iter_batches(batch_size=settings.batch_size, columns=columns):
        frame = pl.from_arrow(batch)
        index = np.asarray(
            [identity_lookup[i] for i in frame["BARCODE_SUB_LIB_ID"]], dtype=np.int64
        )
        keep = cell_population[index] >= 0
        if not keep.any():
            continue
        normalized = _normalised_batch(
            frame.filter(pl.Series(keep)), n_genes, settings.normalization_total
        )
        normalized = normalized[:, output_indices]
        population = cell_population[index[keep]]
        unique, inverse = np.unique(population, return_inverse=True)
        assignment = sparse.csr_matrix(
            (np.ones(len(population)), (inverse, np.arange(len(population)))),
            shape=(len(unique), len(population)),
        )
        treated_sum[unique] += (assignment @ normalized).toarray()
    treated_mean = treated_sum / rows["stored_treated_cells"].to_numpy()[:, None]
    target = treated_mean - control_mean[rows["context_index"].to_numpy()][:, output_indices]
    fitting_contexts = set(rows.filter(pl.col("split") == "fitting")["context_index"])
    line_context_counts = Counter(
        row["cell_line"]
        for row in contexts.iter_rows(named=True)
        if row["context_index"] in fitting_contexts
    )
    context_weights = np.asarray(
        [
            1 / (len(line_context_counts) * line_context_counts[row["cell_line"]])
            if row["context_index"] in fitting_contexts
            else 0.0
            for row in contexts.iter_rows(named=True)
        ],
        dtype=np.float64,
    )
    mean_center, mean_scale = _weighted_center_scale(
        control_mean, context_weights, settings.minimum_scale
    )
    spread_center, spread_scale = _weighted_center_scale(
        control_spread, context_weights, settings.minimum_scale
    )
    target_center, target_scale = _weighted_center_scale(target, weights, settings.minimum_scale)
    return PreparedMeanResponseData(
        task=task,
        settings=settings,
        rows=rows,
        contexts=contexts,
        gene_ids=gene_ids,
        output_gene_ids=[gene_ids[i] for i in output_indices],
        target_change=target,
        treated_mean=treated_mean,
        control_mean=control_mean,
        control_spread=control_spread,
        fitting_weights=weights,
        selection_mean=first[output_indices],
        selection_scale=np.maximum(np.sqrt(variance[output_indices]), settings.minimum_scale),
        control_mean_center=mean_center,
        control_mean_scale=mean_scale,
        control_spread_center=spread_center,
        control_spread_scale=spread_scale,
        target_center=target_center,
        target_scale=target_scale,
        source_identity={
            "extraction_sha256": expected_extraction_sha256,
            "selected_cells_csv_sha256": hashlib.sha256(
                selected_cells.write_csv().encode()
            ).hexdigest(),
            "population_memberships_csv_sha256": hashlib.sha256(
                populations.write_csv().encode()
            ).hexdigest(),
            "query_controls_csv_sha256": hashlib.sha256(
                query_controls.write_csv().encode()
            ).hexdigest(),
            "gene_ids_sha256": hashlib.sha256(json.dumps(gene_ids).encode()).hexdigest(),
            "gene_selection": "weighted inner-fitting treated-cell variance",
            "control_spread": "population standard deviation under equal control-well weighting",
            "fit_weighting": (
                "equal lines, compounds within lines, wells within line-compound, cells within well"
            ),
        },
    )


@validate_arguments
def save_prepared_mean_response(data: PreparedMeanResponseData, directory: Path) -> Path:
    """Save a task's resolved settings, memberships and arrays to a fresh directory.

    Args:
        data (PreparedMeanResponseData): Independently prepared task.
        directory (Path): New artifact directory that must not already exist.

    Returns:
        Path: Artifact directory with complete file checksums.
    """
    directory.mkdir(parents=True, exist_ok=False)
    data.rows.write_parquet(directory / "rows.parquet")
    data.contexts.write_parquet(directory / "contexts.parquet")
    arrays = {name: getattr(data, name) for name in _ARRAY_NAMES}
    extended = data.target_control_mean is not None or data.outer_response_status == "sealed"
    if data.target_control_mean is not None:
        arrays["target_control_mean"] = data.target_control_mean
    np.savez_compressed(directory / "arrays.npz", **arrays)
    metadata = {
        "schema_version": "mean_response_preparation_2"
        if extended
        else "mean_response_preparation_1",
        "task": data.task,
        "settings": data.settings.model_dump(mode="json"),
        "gene_ids": data.gene_ids,
        "output_gene_ids": data.output_gene_ids,
        "source_identity": data.source_identity,
    }
    if extended:
        metadata.update(
            outer_response_status=data.outer_response_status,
            has_target_control_mean=data.target_control_mean is not None,
        )
    (directory / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    hashes = {
        name: compute_file_sha256(directory / name)
        for name in ("rows.parquet", "contexts.parquet", "arrays.npz", "settings.json")
    }
    (directory / "manifest.json").write_text(json.dumps({"sha256": hashes}, indent=2) + "\n")
    return directory


@validate_arguments
def load_prepared_mean_response(directory: Path) -> PreparedMeanResponseData:
    """Restore a prepared task from its verified resolved settings and immutable arrays.

    Args:
        directory (Path): Saved task artifact directory.

    Returns:
        PreparedMeanResponseData: Restored data with validated relationships and checksums.
    """
    manifest = json.loads((directory / "manifest.json").read_text())
    names = {"rows.parquet", "contexts.parquet", "arrays.npz", "settings.json"}
    if set(manifest["sha256"]) != names:
        raise ValueError("Prepared-task manifest must cover exactly every saved payload.")
    for name, expected in manifest["sha256"].items():
        if compute_file_sha256(directory / name) != expected:
            raise ValueError(f"Prepared-task checksum mismatch: {name}")
    metadata = json.loads((directory / "settings.json").read_text())
    version = metadata.pop("schema_version")
    if version not in {"mean_response_preparation_1", "mean_response_preparation_2"}:
        raise ValueError("Unknown mean-response preparation schema.")
    array_names = set(_ARRAY_NAMES)
    if version == "mean_response_preparation_2":
        if metadata.pop("has_target_control_mean"):
            array_names.add("target_control_mean")
        if "outer_response_status" not in metadata:
            raise ValueError("Extended preparation must declare outer-response access.")
    metadata["settings"] = MeanResponsePreparationSettings.model_validate(metadata["settings"])
    with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != array_names:
            raise ValueError("Prepared-task arrays do not match the declared schema.")
        return PreparedMeanResponseData(
            **metadata,
            rows=pl.read_parquet(directory / "rows.parquet"),
            contexts=pl.read_parquet(directory / "contexts.parquet"),
            **{name: arrays[name] for name in array_names},
        )
