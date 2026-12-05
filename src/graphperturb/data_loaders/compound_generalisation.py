"""Prepare responses with independent control wells and verify held-out release evidence."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
from pydantic import Field, PositiveInt, model_validator
from scipy import sparse

from graphperturb.data_loaders.drug_response import (
    MeanResponsePreparationSettings,
    PreparedMeanResponseData,
    TransferTask,
    _normalised_batch,
    _weighted_center_scale,
    mean_response_population_weights,
    save_prepared_mean_response,
)
from graphperturb.data_loaders.response_preparation import (
    MeanResponsePreparationWorkflowSettings,
    _verify_rewire,
    load_prepared_mean_response_inputs,
)
from graphperturb.features.drug_features import morgan_fingerprints
from graphperturb.graphs.annotations import OmniPathLoader, load_hgnc_aliases
from graphperturb.graphs.expression_biology import (
    rewire_expression_biology_graph,
    save_expression_biology_graph,
)
from graphperturb.graphs.expression_input_universe import (
    audit_expression_input_candidates,
    build_expression_input_universe,
)
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.utils.validation import StrictModel, validate_arguments


class IndependentControlPreparationSettings(StrictModel):
    """Specify fixed cell depths, controls and optional training-only gene panel."""

    preparation: MeanResponsePreparationSettings
    fitting_cells_per_population: PositiveInt
    evaluation_cells_per_population: PositiveInt
    reference_cells_per_well: PositiveInt
    minimum_treated_availability: PositiveInt
    control_role_swap: bool
    output_gene_ids: list[str] | None

    @model_validator(mode="after")
    def validate_contract(self) -> Self:
        """Require single independent control wells and sufficient fixed coverage.

        Returns:
            Self: Compatible numerical and measurement settings.
        """
        if self.preparation.control_wells_per_context != 1:
            raise ValueError("Independent controls use exactly one state-input well per context.")
        if self.preparation.excluded_treated_drugs:
            raise ValueError("Freeze population exclusions before independent-control preparation.")
        if self.minimum_treated_availability < max(
            self.fitting_cells_per_population, self.evaluation_cells_per_population
        ):
            raise ValueError("Fixed population availability must cover every requested depth.")
        if self.output_gene_ids is not None and (
            len(self.output_gene_ids) != self.preparation.output_genes
            or len(set(self.output_gene_ids)) != len(self.output_gene_ids)
        ):
            raise ValueError("A fixed output panel must have the declared unique gene count.")
        return self


Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ExtensionReleaseJob(StrictModel):
    """Bind a required fitted recipe to one immutable development preparation."""

    id: str
    prepared: str
    method: Literal[
        "mlp", "mlp_annotations", "graph", "nodewise", "rewired", "ridge", "ridge_annotations"
    ]
    settings: dict
    information: dict | None


class ExtensionReleasePlan(StrictModel):
    """Declare every required fit and the evaluation recipe before fitting starts."""

    schema_version: Literal["extension_release_plan_1"]
    status: Literal["frozen_before_fitting"]
    cohort_manifest_sha256: Sha256
    sealed_outer_sha256: Sha256
    source_sha256: dict[str, Sha256]
    preparation_manifest_sha256: dict[str, Sha256]
    jobs: list[ExtensionReleaseJob]
    evaluation: dict

    @model_validator(mode="after")
    def validate_memberships(self) -> Self:
        """Require unique jobs, complete preparation coverage and a scoring contract.

        Returns:
            Self: Complete frozen release prerequisites.
        """
        names = [job.id for job in self.jobs]
        if not names or len(names) != len(set(names)):
            raise ValueError("The release plan needs distinct required job IDs.")
        if {job.prepared for job in self.jobs} != set(self.preparation_manifest_sha256):
            raise ValueError("Required fits must cover exactly the declared preparations.")
        if not self.source_sha256 or not self.evaluation:
            raise ValueError(
                "Freeze implementation identities and evaluation settings before fitting."
            )
        for name in [*names, *self.preparation_manifest_sha256, *self.source_sha256]:
            _local_path(Path("."), name)
        return self


class ExtensionReleaseFreeze(StrictModel):
    """Retain the complete actual model inventory after restored validation checks."""

    schema_version: Literal["extension_release_freeze_1"]
    status: Literal["all_required_fits_restored_validation_verified"]
    plan_sha256: Sha256
    job_artifact_sha256: dict[str, dict[str, Sha256]]
    restored_validation_rmse: dict[str, float]


class ExtensionOuterReleaseInputs(StrictModel):
    """Locate frozen release evidence without opening the sealed expression file."""

    cohort: Path
    sealed_outer: Path
    plan: Path
    expected_plan_sha256: Sha256
    release: Path
    expected_release_sha256: Sha256
    source_root: Path
    prepared_root: Path
    fit_root: Path
    prepared: str


def _local_path(root: Path, name: str) -> Path:
    """Resolve an artifact identifier while rejecting traversal and escaped symlinks.

    Args:
        root (Path): Authorized artifact directory.
        name (str): Relative artifact name.

    Returns:
        Path: Local path inside the authorized directory.
    """
    relative = Path(name)
    if not name or relative.is_absolute() or ".." in relative.parts or relative == Path("."):
        raise ValueError("Artifact identifiers must be nonempty local relative paths.")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Artifact symlinks must stay inside their declared root.")
    return path


@validate_arguments
def extension_artifact_hashes(directory: Path) -> dict[str, str]:
    """Hash the exact file inventory of a retained preparation or fitted job.

    Args:
        directory (Path): Existing artifact directory.

    Returns:
        dict[str, str]: Relative file names and actual SHA-256 digests.
    """
    if not directory.is_dir():
        raise ValueError(f"Required artifact directory is missing: {directory}")
    return {
        str(path.relative_to(directory)): compute_file_sha256(
            _local_path(directory, str(path.relative_to(directory)))
        )
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@validate_arguments
def verify_extension_release(inputs: ExtensionOuterReleaseInputs) -> ExtensionReleasePlan:
    """Check the entire completed-fit gate before touching any sealed outer bytes.

    Args:
        inputs (ExtensionOuterReleaseInputs): Explicit pinned plan, freeze and local roots.

    Returns:
        ExtensionReleasePlan: Verified predeclared recipe; no outer file has been read.
    """
    for path, expected in (
        (inputs.plan, inputs.expected_plan_sha256),
        (inputs.release, inputs.expected_release_sha256),
    ):
        if compute_file_sha256(path) != expected:
            raise ValueError("Release plan or final freeze differs from its pinned checksum.")
    plan = ExtensionReleasePlan.model_validate_json(inputs.plan.read_text())
    release = ExtensionReleaseFreeze.model_validate_json(inputs.release.read_text())
    if release.plan_sha256 != inputs.expected_plan_sha256:
        raise ValueError("Final fit freeze belongs to another predeclared plan.")
    required = {job.id for job in plan.jobs}
    if (
        set(release.job_artifact_sha256) != required
        or set(release.restored_validation_rmse) != required
    ):
        raise ValueError("Release requires every exact predeclared job, with no replacements.")
    if inputs.prepared not in plan.preparation_manifest_sha256:
        raise ValueError("The requested preparation is not in the release plan.")
    verify_frozen_extension(inputs.cohort)
    if compute_file_sha256(inputs.cohort / "cohort.json") != plan.cohort_manifest_sha256:
        raise ValueError("Release cohort differs from the frozen memberships.")
    for name, expected in plan.source_sha256.items():
        if compute_file_sha256(_local_path(inputs.source_root, name)) != expected:
            raise ValueError(f"Release implementation checksum mismatch: {name}")
    for name, expected in plan.preparation_manifest_sha256.items():
        directory = _local_path(inputs.prepared_root, name)
        if compute_file_sha256(directory / "manifest.json") != expected:
            raise ValueError(f"Release preparation checksum mismatch: {name}")
        data, *_ = load_prepared_mean_response_inputs(directory)
        if (
            data.outer_response_status != "sealed"
            or data.source_identity.get("cohort_manifest_sha256") != plan.cohort_manifest_sha256
        ):
            raise ValueError("Every released model must use the frozen sealed development cohort.")
    for job in plan.jobs:
        directory = _local_path(inputs.fit_root, job.id)
        if extension_artifact_hashes(directory) != release.job_artifact_sha256[job.id]:
            raise ValueError(f"Completed fit inventory or checksum changed: {job.id}")
        saved = json.loads((directory / "settings.json").read_text())
        method = (
            ("ridge_annotations" if saved["annotations"] else "ridge")
            if "annotations" in saved
            else saved["method"]
        )
        if saved["settings"] != job.settings or method != job.method:
            raise ValueError(f"Completed fit recipe differs from its required job: {job.id}")
        if job.information is not None:
            intervention = json.loads((directory / "information.json").read_text())
            if intervention["settings"] != job.information:
                raise ValueError(f"Completed fit intervention differs: {job.id}")
        elif (directory / "information.json").exists():
            raise ValueError(f"Undeclared information intervention: {job.id}")
        summary = json.loads((directory / "summary.json").read_text())
        if summary.get("outer_inspected") is not False:
            raise ValueError(
                f"A required development fit already records outer inspection: {job.id}"
            )
        score = release.restored_validation_rmse[job.id]
        if (
            not np.isfinite(score)
            or not np.isclose(score, summary["best_validation_rmse"], rtol=1e-5, atol=1e-7)
            or not np.isclose(score, summary["restored_validation_rmse"], rtol=1e-5, atol=1e-7)
        ):
            raise ValueError(f"Restored validation evidence is inconsistent: {job.id}")
        payload, hash_key = (
            ("model.npz", "model_sha256")
            if "annotations" in saved
            else ("best.pt", "best_checkpoint_sha256")
        )
        for name, expected in (
            (payload, summary[hash_key]),
            ("settings.json", summary["settings_sha256"]),
        ):
            if release.job_artifact_sha256[job.id].get(name) != expected:
                raise ValueError(f"Selected model identity is inconsistent: {job.id}/{name}")
    return plan


def _write_json(path: Path, value: dict) -> None:
    """Write one structured artifact without implicit source access.

    Args:
        path (Path): Output JSON path.
        value (dict): JSON-serializable resolved metadata.

    Returns:
        None: Save the metadata.
    """
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


@validate_arguments
def verify_frozen_extension(cohort: Path) -> dict:
    """Verify frozen memberships before any source expression is accessed.

    Args:
        cohort (Path): Metadata-only cohort directory.

    Returns:
        dict: Frozen manifest with verified local payload hashes.
    """
    manifest = json.loads((cohort / "cohort.json").read_text())
    if manifest["status"] != "frozen_metadata_memberships":
        raise ValueError("An explicit frozen metadata manifest is required.")
    for name, expected in manifest["artifact_sha256"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Frozen cohort payload paths must remain inside the cohort directory.")
        if compute_file_sha256(cohort / relative) != expected:
            raise ValueError(f"Frozen cohort checksum mismatch: {name}")
    return manifest


def _independent_metadata(
    selected: pl.DataFrame,
    populations: pl.DataFrame,
    control_roles: pl.DataFrame,
    settings: IndependentControlPreparationSettings,
    outer_status: Literal["included", "sealed"],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Bind frozen cell ranks to treated populations and distinct control wells.

    Args:
        selected (pl.DataFrame): Ranked cell IDs, physical samples and cohort roles.
        populations (pl.DataFrame): Eligible treated rows with final split and availability.
        control_roles (pl.DataFrame): Both independent physical control-well assignments.
        settings (IndependentControlPreparationSettings): Explicit per-role cell budgets.
        outer_status (str): Whether outer outcomes are present or sealed.

    Returns:
        tuple: Ordered populations, contexts, retained metadata and three cell-to-row maps.
    """
    needed = {"BARCODE_SUB_LIB_ID", "cell_line", "plate", "sample", "nested_rank", "split"}
    if (
        not needed.issubset(selected.columns)
        or selected["BARCODE_SUB_LIB_ID"].n_unique() != selected.height
    ):
        raise ValueError("Selected cell metadata requires unique identities and frozen ranks.")
    if (
        selected.select("cell_line", "sample", "nested_rank").n_unique() != selected.height
        or selected["nested_rank"].min() < 1
        or not selected["nested_rank"].dtype.is_integer()
    ):
        raise ValueError(
            "Nested cell ranks must be positive unique integers within each population."
        )
    expected = (
        {"fitting", "validation", "outer"}
        if outer_status == "included"
        else {"fitting", "validation"}
    )
    rows = populations.filter(pl.col("split").is_in(sorted(expected))).sort(
        "cell_line", "drug", "plate", "sample"
    )
    if (
        set(rows["split"]) != expected
        or rows.select("cell_line", "sample").n_unique() != rows.height
    ):
        raise ValueError(
            "Treated populations must have unique physical identities and all declared roles."
        )
    if rows.filter(
        pl.col("cells")
        < pl.when(pl.col("split") == "fitting")
        .then(pl.lit(settings.minimum_treated_availability))
        .otherwise(pl.lit(settings.evaluation_cells_per_population))
    ).height:
        raise ValueError("Population eligibility was not frozen at the requested minimum depth.")
    roles = control_roles.filter(pl.col("control_role_swap") == settings.control_role_swap)
    contexts = (
        rows.select("cell_line", "plate")
        .unique()
        .sort("cell_line", "plate")
        .join(
            roles.select("cell_line", "plate", "state_input_sample", "target_reference_sample"),
            on=["cell_line", "plate"],
            how="left",
            validate="1:1",
        )
        .with_row_index("context_index")
    )
    if (
        contexts.null_count().to_numpy().any()
        or contexts.filter(pl.col("state_input_sample") == pl.col("target_reference_sample")).height
    ):
        raise ValueError("Every context requires two different frozen physical control wells.")
    rows = rows.join(
        contexts.select("cell_line", "plate", "context_index"),
        on=["cell_line", "plate"],
        how="left",
        validate="m:1",
        maintain_order="left",
    )
    rows = rows.with_columns(
        pl.when(pl.col("split") == "fitting")
        .then(pl.lit(settings.fitting_cells_per_population))
        .otherwise(pl.lit(settings.evaluation_cells_per_population))
        .alias("stored_treated_cells")
    )
    if outer_status == "sealed":
        selected = selected.filter(pl.col("split") != "outer")
    selected = selected.sort("BARCODE_SUB_LIB_ID")
    population = np.full(selected.height, -1, dtype=np.int64)
    state = np.full_like(population, -1)
    reference = np.full_like(population, -1)
    row_keys = {
        (row["cell_line"], row["sample"]): (i, row["stored_treated_cells"])
        for i, row in enumerate(rows.iter_rows(named=True))
    }
    state_keys = {
        (row["cell_line"], row["state_input_sample"]): row["context_index"]
        for row in contexts.iter_rows(named=True)
    }
    reference_keys = {
        (row["cell_line"], row["target_reference_sample"]): row["context_index"]
        for row in contexts.iter_rows(named=True)
    }
    for i, row in enumerate(selected.iter_rows(named=True)):
        key, rank = (row["cell_line"], row["sample"]), row["nested_rank"]
        if key in row_keys and rank <= row_keys[key][1]:
            population[i] = row_keys[key][0]
        if key in state_keys and rank <= settings.preparation.query_cells_per_well:
            state[i] = state_keys[key]
        if key in reference_keys and rank <= settings.reference_cells_per_well:
            reference[i] = reference_keys[key]
    if np.any((state >= 0) & (reference >= 0)) or np.any(
        (population >= 0) & ((state >= 0) | (reference >= 0))
    ):
        raise ValueError("Treated, state and reference cells must be disjoint.")
    for mapping, size, expected_counts in (
        (population, rows.height, rows["stored_treated_cells"].to_numpy()),
        (state, contexts.height, settings.preparation.query_cells_per_well),
        (reference, contexts.height, settings.reference_cells_per_well),
    ):
        if np.any(np.bincount(mapping[mapping >= 0], minlength=size) != expected_counts):
            raise ValueError("Frozen nested ranks do not provide the exact requested cell budgets.")
    return rows, contexts, selected, population, state, reference


@validate_arguments
def prepare_independent_control_data(
    extraction: Path,
    selected_cells: pl.DataFrame,
    populations: pl.DataFrame,
    control_roles: pl.DataFrame,
    gene_ids: Annotated[list[str], Field(min_length=2)],
    task: TransferTask,
    settings: IndependentControlPreparationSettings,
    expected_extraction_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")],
    outer_response_status: Literal["included", "sealed"],
) -> PreparedMeanResponseData:
    """Prepare fixed-depth changes with disjoint state-input and centring controls.

    Args:
        extraction (Path): Verified count file; sealed mode accepts development rows only.
        selected_cells (pl.DataFrame): Frozen ranked metadata, possibly including sealed IDs.
        populations (pl.DataFrame): Final treated-population eligibility and split assignments.
        control_roles (pl.DataFrame): Frozen physical-well assignments and their role swap.
        gene_ids (list[str]): Complete measured vocabulary in extracted column order.
        task (TransferTask): Scientific transfer axis for the eligible populations.
        settings (IndependentControlPreparationSettings): Explicit normalization and cell budgets.
        expected_extraction_sha256 (str): Frozen checksum of the input count file.
        outer_response_status (str): Explicit permission boundary for outer responses.

    Returns:
        PreparedMeanResponseData: State features, independent-reference targets and fitting scales.
    """

    import pyarrow.parquet as pq

    if len(set(gene_ids)) != len(gene_ids) or any(not gene for gene in gene_ids):
        raise ValueError("Measured gene identifiers must be unique and nonblank.")
    if compute_file_sha256(extraction) != expected_extraction_sha256:
        raise ValueError("Extracted source checksum differs from the explicit input identity.")
    rows, contexts, selected, population, state, reference = _independent_metadata(
        selected_cells, populations, control_roles, settings, outer_response_status
    )
    base = settings.preparation
    weights = mean_response_population_weights(rows, rows["split"].to_numpy() == "fitting")
    cell_weights = np.zeros(selected.height, dtype=np.float64)
    treated = population >= 0
    cell_weights[treated] = (
        weights[population[treated]] / rows["stored_treated_cells"].to_numpy()[population[treated]]
    )
    lookup = {identity: i for i, identity in enumerate(selected["BARCODE_SUB_LIB_ID"])}
    genes, n_contexts = len(gene_ids), contexts.height
    first, second = np.zeros(genes), np.zeros(genes)
    state_first = np.zeros((n_contexts, genes))
    state_second = np.zeros_like(state_first)
    reference_first = np.zeros_like(state_first)
    seen = np.zeros(selected.height, dtype=bool)
    parquet = pq.ParquetFile(extraction)
    columns = ["BARCODE_SUB_LIB_ID", "gene_columns", "counts", "library_size"]
    for batch in parquet.iter_batches(batch_size=base.batch_size, columns=columns):
        frame = pl.from_arrow(batch)
        ids = frame["BARCODE_SUB_LIB_ID"].to_list()
        if outer_response_status == "sealed" and any(identity not in lookup for identity in ids):
            raise ValueError(
                "Development preparation received unapproved or sealed cell identities."
            )
        keep_ids = np.asarray([identity in lookup for identity in ids])
        frame = frame.filter(pl.Series(keep_ids))
        index = np.asarray(
            [lookup[identity] for identity in frame["BARCODE_SUB_LIB_ID"]], dtype=np.int64
        )
        if len(np.unique(index)) != len(index) or seen[index].any():
            raise ValueError("Source expression contains repeated selected cells.")
        seen[index] = True
        keep = (cell_weights[index] > 0) | (state[index] >= 0) | (reference[index] >= 0)
        if not keep.any():
            continue
        normalized = _normalised_batch(
            frame.filter(pl.Series(keep)), genes, base.normalization_total
        )
        index = index[keep]
        first += np.asarray(normalized.T @ cell_weights[index]).ravel()
        squared = normalized.multiply(normalized)
        second += np.asarray(squared.T @ cell_weights[index]).ravel()
        for mapping, target in ((state, state_first), (reference, reference_first)):
            for context in np.unique(mapping[index][mapping[index] >= 0]):
                mask = mapping[index] == context
                target[context] += np.asarray(normalized[mask].sum(axis=0)).ravel()
                if mapping is state:
                    state_second[context] += np.asarray(squared[mask].sum(axis=0)).ravel()
    if not seen.all():
        raise ValueError("Source expression omits frozen development cell identities.")
    variance = np.maximum(second - first**2, 0)
    if settings.output_gene_ids is None:
        variable = np.flatnonzero(variance > 1e-8)
        if len(variable) < base.output_genes:
            raise ValueError("Too few variable fitting genes for the requested output panel.")
        output_indices = variable[
            np.argsort(-variance[variable], kind="stable")[: base.output_genes]
        ]
    else:
        if not set(settings.output_gene_ids).issubset(gene_ids):
            raise ValueError("Fixed output genes fall outside the measured vocabulary.")
        gene_index = {gene: i for i, gene in enumerate(gene_ids)}
        output_indices = np.asarray([gene_index[gene] for gene in settings.output_gene_ids])
    control_mean = state_first / base.query_cells_per_well
    control_spread = np.sqrt(
        np.maximum(state_second / base.query_cells_per_well - control_mean**2, 0)
    )
    target_control_mean = reference_first / settings.reference_cells_per_well
    treated_sum = np.zeros((rows.height, base.output_genes))
    for batch in parquet.iter_batches(batch_size=base.batch_size, columns=columns):
        frame = pl.from_arrow(batch)
        index = np.asarray([lookup.get(identity, -1) for identity in frame["BARCODE_SUB_LIB_ID"]])
        retained = index >= 0
        retained[retained] &= population[index[retained]] >= 0
        if not retained.any():
            continue
        normalized = _normalised_batch(
            frame.filter(pl.Series(retained)), genes, base.normalization_total
        )[:, output_indices]
        groups = population[index[retained]]
        unique, inverse = np.unique(groups, return_inverse=True)
        assignment = sparse.csr_matrix(
            (np.ones(len(groups)), (inverse, np.arange(len(groups)))),
            shape=(len(unique), len(groups)),
        )
        treated_sum[unique] += (assignment @ normalized).toarray()
    treated_mean = treated_sum / rows["stored_treated_cells"].to_numpy()[:, None]
    target = treated_mean - target_control_mean[rows["context_index"].to_numpy()][:, output_indices]
    fitting_contexts = set(rows.filter(pl.col("split") == "fitting")["context_index"])
    line_counts = Counter(
        row["cell_line"]
        for row in contexts.iter_rows(named=True)
        if row["context_index"] in fitting_contexts
    )
    context_weights = np.asarray(
        [
            1 / (len(line_counts) * line_counts[row["cell_line"]])
            if row["context_index"] in fitting_contexts
            else 0.0
            for row in contexts.iter_rows(named=True)
        ]
    )
    mean_center, mean_scale = _weighted_center_scale(
        control_mean, context_weights, base.minimum_scale
    )
    spread_center, spread_scale = _weighted_center_scale(
        control_spread, context_weights, base.minimum_scale
    )
    target_center, target_scale = _weighted_center_scale(target, weights, base.minimum_scale)
    return PreparedMeanResponseData(
        task=task,
        settings=base,
        rows=rows,
        contexts=contexts,
        gene_ids=gene_ids,
        output_gene_ids=[gene_ids[i] for i in output_indices],
        target_change=target,
        treated_mean=treated_mean,
        control_mean=control_mean,
        control_spread=control_spread,
        target_control_mean=target_control_mean,
        outer_response_status=outer_response_status,
        fitting_weights=weights,
        selection_mean=first[output_indices],
        selection_scale=np.maximum(np.sqrt(variance[output_indices]), base.minimum_scale),
        control_mean_center=mean_center,
        control_mean_scale=mean_scale,
        control_spread_center=spread_center,
        control_spread_scale=spread_scale,
        target_center=target_center,
        target_scale=target_scale,
        source_identity={
            "extraction_sha256": expected_extraction_sha256,
            "independent_control_settings": settings.model_dump(mode="json"),
            "control_roles_csv_sha256": hashlib.sha256(
                control_roles.write_csv().encode()
            ).hexdigest(),
            "population_memberships_csv_sha256": hashlib.sha256(
                rows.write_csv().encode()
            ).hexdigest(),
            "selected_indices_csv_sha256": hashlib.sha256(
                selected.write_csv().encode()
            ).hexdigest(),
            "target_control_mean_sha256": hashlib.sha256(target_control_mean.tobytes()).hexdigest(),
            "gene_selection": "fixed supplied panel"
            if settings.output_gene_ids is not None
            else "weighted fitting treated-cell variance",
            "outer_response_status": outer_response_status,
            "fit_weighting": (
                "equal lines, compounds within lines, wells within line-compound, cells within well"
            ),
        },
    )


@validate_arguments
def prepare_frozen_extension_development(
    cohort: Path,
    extraction: Path,
    expected_extraction_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")],
    gene_metadata: Path,
    settings: IndependentControlPreparationSettings,
    fitting_compound_groups: PositiveInt,
    fitting_origins: PositiveInt,
) -> PreparedMeanResponseData:
    """Prepare only frozen plate3 development roles at a declared nested breadth.

    Args:
        cohort (Path): Verified frozen cohort directory.
        extraction (Path): Development count file, excluding every sealed outer cell.
        expected_extraction_sha256 (str): Recorded development-file checksum.
        gene_metadata (Path): Pinned full gene vocabulary.
        settings (IndependentControlPreparationSettings): Measurement and numerical settings.
        fitting_compound_groups (int): One declared compound-breadth level.
        fitting_origins (int): One declared origin-breadth level.

    Returns:
        PreparedMeanResponseData: Development-only independent-control task.
    """
    manifest = verify_frozen_extension(cohort)
    if fitting_compound_groups not in manifest["nested_training_compound_group_counts"]:
        raise ValueError("Compound breadth must be one of the frozen nested levels.")
    if fitting_origins not in manifest["nested_training_origin_counts"]:
        raise ValueError("Origin breadth must be one of the frozen nested levels.")
    if (
        compute_file_sha256(gene_metadata)
        != manifest["source_file_sha256"]["gene_metadata.parquet"]
    ):
        raise ValueError("Gene metadata differs from the frozen source identity.")
    origins = pl.read_csv(cohort / "cell_line_groups.csv")
    populations = (
        pl.read_csv(cohort / "treatment_conditions.csv")
        .filter(pl.col("split").is_in(["train", "validation"]))
        .join(
            origins.select(
                "cell_line",
                "related_group",
                "lineage",
                "tissue",
                "histology",
                "training_origin_breadth_rank",
            ),
            on="cell_line",
            how="left",
            validate="m:1",
        )
    )
    populations = populations.filter(
        pl.when(pl.col("split") == "train")
        .then(
            (pl.col("cells") >= settings.minimum_treated_availability)
            & (pl.col("training_breadth_rank") <= fitting_compound_groups)
            & (pl.col("training_origin_breadth_rank") <= fitting_origins)
        )
        .otherwise(pl.col("cells") >= settings.evaluation_cells_per_population)
    ).with_columns(
        pl.when(pl.col("split") == "train")
        .then(pl.lit("fitting"))
        .otherwise(pl.col("split"))
        .alias("split"),
        pl.format("{}|{}", "sample", "cell_line").alias("well_id"),
        pl.lit(float(manifest["exposure_hours"])).alias("exposure_hours"),
    )
    data = prepare_independent_control_data(
        extraction,
        pl.read_parquet(cohort / "selected_cells.parquet"),
        populations,
        pl.read_csv(cohort / "control_well_roles.csv"),
        pl.read_parquet(gene_metadata).sort("token_id")["ensembl_id"].to_list(),
        "unseen_compound",
        settings,
        expected_extraction_sha256,
        "sealed",
    )
    data.source_identity.update(
        cohort_manifest_sha256=compute_file_sha256(cohort / "cohort.json"),
        fitting_compound_groups=fitting_compound_groups,
        fitting_origins=fitting_origins,
    )
    return data


@validate_arguments
def save_extension_model_inputs(
    data: PreparedMeanResponseData,
    compounds: pl.DataFrame,
    genes: pl.DataFrame,
    data_root: Path,
    registry: Path,
    settings: MeanResponsePreparationWorkflowSettings,
    output: Path,
) -> dict:
    """Bind independent-control data to the existing public graph/fingerprint contract.

    Args:
        data (PreparedMeanResponseData): Independently prepared task with sealed outer outcomes.
        compounds (pl.DataFrame): Frozen compound identities, normalized structures and targets.
        genes (pl.DataFrame): Registered full gene table with symbols and token order.
        data_root (Path): Local registered public annotation data root.
        registry (Path): Immutable source registry snapshot for annotation verification.
        settings (MeanResponsePreparationWorkflowSettings): Existing public-input recipe.
        output (Path): New complete prepared-input directory.

    Returns:
        dict: Loadable model-input identities without fitting or outcome scoring.
    """
    if output.exists():
        raise FileExistsError(output)
    if settings.preparation != data.settings:
        raise ValueError(
            "Public-input workflow must record the actual independent-control settings."
        )
    compounds = compounds.sort("drug")
    if compounds["drug"].n_unique() != compounds.height or not set(data.rows["drug"]).issubset(
        compounds["drug"]
    ):
        raise ValueError("Frozen public compound metadata must uniquely cover all response rows.")
    for row in compounds.iter_rows(named=True):
        parent = (
            "parent_sha256:" + hashlib.sha256(row["canonical_parent_smiles"].encode()).hexdigest()
        )
        if parent != row["chemical_parent_id"]:
            raise ValueError("Frozen compound parent hash disagrees with its normalized structure.")
    interactions = OmniPathLoader(data_root, manifest_path=registry).load(
        datasets=settings.network_audit.network.datasets,
        organism=settings.network_audit.network.organism,
        download=False,
    )
    aliases = load_hgnc_aliases(data_root, manifest_path=registry, download=False)
    candidates = audit_expression_input_candidates(
        interactions, genes, compounds.select("drug", "targets"), aliases, settings.network_audit
    )
    universe = build_expression_input_universe(candidates, data.output_gene_ids, settings.graph)
    original = universe.graph
    rewired = rewire_expression_biology_graph(
        original, seed=settings.rewire.seed, attempts_per_edge=settings.rewire.attempts_per_edge
    )
    verification = _verify_rewire(original, rewired)
    drug_ids = ["dmso", *compounds["drug"].to_list()]
    if original.drug_ids != drug_ids:
        raise ValueError("Public graph changed the frozen compound axis.")
    fingerprints = np.vstack(
        [
            np.zeros((1, settings.fingerprints.bits), dtype=np.float32),
            morgan_fingerprints(
                compounds["canonical_parent_smiles"].to_list(),
                bits=settings.fingerprints.bits,
                radius=settings.fingerprints.radius,
            ),
        ]
    )
    output.mkdir(parents=True)
    save_prepared_mean_response(data, output / "data")
    save_expression_biology_graph(original, output / "graph")
    universe.nodes.write_parquet(output / "graph/nodes.parquet")
    universe.edges.write_parquet(output / "graph/edges.parquet")
    universe.target_resolution.write_parquet(output / "graph/target_resolution.parquet")
    save_expression_biology_graph(rewired, output / "rewired")
    np.savez_compressed(
        output / "fingerprints.npz", fingerprints=fingerprints, drug_ids=np.asarray(drug_ids)
    )
    _write_json(
        output / "settings.json",
        {
            "schema_version": "mean_response_workflow_1",
            "task": data.task,
            "outer_response_status": data.outer_response_status,
            "drug_ids": drug_ids,
            "settings": settings.model_dump(mode="json"),
            "source_identity": data.source_identity,
            "public_source_registry_sha256": compute_file_sha256(registry),
        },
    )
    _write_json(output / "rewire_verification.json", verification)
    hashes = {
        str(path.relative_to(output)): compute_file_sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    _write_json(output / "manifest.json", {"sha256": hashes})
    return {
        "output": str(output),
        "rows": data.rows.height,
        "contexts": data.contexts.height,
        "outer_response_status": data.outer_response_status,
        "manifest_sha256": compute_file_sha256(output / "manifest.json"),
    }


@validate_arguments
def append_released_extension_outer(
    inputs: ExtensionOuterReleaseInputs,
) -> PreparedMeanResponseData:
    """Append outer means only after the full actual-fit freeze passes verification.

    Args:
        inputs (ExtensionOuterReleaseInputs): Frozen release identities and local artifact roots.

    Returns:
        PreparedMeanResponseData: Separate query copy with an unchanged development prefix.
    """

    import pyarrow.parquet as pq

    plan = verify_extension_release(inputs)
    directory = _local_path(inputs.prepared_root, inputs.prepared)
    data, *_ = load_prepared_mean_response_inputs(directory)
    settings = IndependentControlPreparationSettings.model_validate(
        data.source_identity["independent_control_settings"]
    )
    if settings.preparation != data.settings or data.target_control_mean is None:
        raise ValueError("Outer release requires the saved independent-control preparation recipe.")
    manifest = json.loads((inputs.cohort / "cohort.json").read_text())
    selected = (
        pl.read_parquet(inputs.cohort / "selected_cells.parquet")
        .filter(pl.col("split") == "outer")
        .sort("BARCODE_SUB_LIB_ID")
    )
    if (
        not selected.height
        or selected["BARCODE_SUB_LIB_ID"].n_unique() != selected.height
        or selected.select("cell_line", "sample", "nested_rank").n_unique() != selected.height
        or not selected["nested_rank"].dtype.is_integer()
        or selected["nested_rank"].min() < 1
    ):
        raise ValueError(
            "Outer cell identities require distinct positive frozen within-well ranks."
        )
    origins = pl.read_csv(inputs.cohort / "cell_line_groups.csv")
    rows = (
        pl.read_csv(inputs.cohort / "treatment_conditions.csv")
        .filter(
            (pl.col("split") == "outer")
            & (pl.col("cells") >= settings.evaluation_cells_per_population)
        )
        .join(
            origins.select(
                "cell_line",
                "related_group",
                "lineage",
                "tissue",
                "histology",
                "training_origin_breadth_rank",
            ),
            on="cell_line",
            how="left",
            validate="m:1",
        )
        .join(
            data.contexts.select("cell_line", "plate", "context_index"),
            on=["cell_line", "plate"],
            how="left",
            validate="m:1",
        )
        .with_columns(
            pl.format("{}|{}", "sample", "cell_line").alias("well_id"),
            pl.lit(float(manifest["exposure_hours"])).alias("exposure_hours"),
            pl.lit(settings.evaluation_cells_per_population).alias("stored_treated_cells"),
        )
        .sort("cell_line", "drug", "plate", "sample")
    )
    if (
        not rows.height
        or rows["context_index"].null_count()
        or rows.select("cell_line", "sample").n_unique() != rows.height
    ):
        raise ValueError("Outer populations must have unique wells and previously frozen contexts.")
    if set(rows.select("cell_line", "sample").iter_rows()) & set(
        data.rows.select("cell_line", "sample").iter_rows()
    ):
        raise ValueError("Released wells overlap the original development populations.")
    rows = rows.select(data.rows.columns).cast(data.rows.schema)
    row_keys = {
        (row["cell_line"], row["sample"]): i for i, row in enumerate(rows.iter_rows(named=True))
    }
    population = np.asarray(
        [
            row_keys.get((row["cell_line"], row["sample"]), -1)
            if row["nested_rank"] <= settings.evaluation_cells_per_population
            else -1
            for row in selected.iter_rows(named=True)
        ],
        dtype=np.int64,
    )
    if np.any(
        np.bincount(population[population >= 0], minlength=rows.height)
        != settings.evaluation_cells_per_population
    ):
        raise ValueError("Outer frozen ranks do not supply the declared evaluation depth.")
    # This is the first access to any sealed expression bytes, after every required fit passes.
    if compute_file_sha256(inputs.sealed_outer) != plan.sealed_outer_sha256:
        raise ValueError("Sealed outer extraction checksum differs from the pre-fit plan.")
    positions = {value: i for i, value in enumerate(selected["BARCODE_SUB_LIB_ID"])}
    seen = np.zeros(selected.height, dtype=bool)
    output_indices = np.asarray([data.gene_ids.index(gene) for gene in data.output_gene_ids])
    total = np.zeros((rows.height, len(output_indices)), dtype=np.float64)
    for batch in pq.ParquetFile(inputs.sealed_outer).iter_batches(
        batch_size=data.settings.batch_size,
        columns=["BARCODE_SUB_LIB_ID", "gene_columns", "counts", "library_size"],
    ):
        frame = pl.from_arrow(batch)
        if any(value not in positions for value in frame["BARCODE_SUB_LIB_ID"]):
            raise ValueError(
                "The sealed file contains identities outside the frozen outer partition."
            )
        cell_indices = np.asarray([positions[value] for value in frame["BARCODE_SUB_LIB_ID"]])
        if np.unique(cell_indices).size != cell_indices.size or seen[cell_indices].any():
            raise ValueError("A sealed outer cell was repeated in the extraction.")
        seen[cell_indices] = True
        eligible = population[cell_indices] >= 0
        if not eligible.any():
            continue
        values = _normalised_batch(
            frame.filter(pl.Series(eligible)), len(data.gene_ids), data.settings.normalization_total
        )[:, output_indices]
        indices = population[cell_indices[eligible]]
        selector = sparse.csr_matrix(
            (np.ones(len(indices)), (indices, np.arange(len(indices)))),
            shape=(rows.height, len(indices)),
        )
        total += (selector @ values).toarray()
    if not seen.all():
        raise ValueError("The sealed extraction is missing frozen outer cell identities.")
    means = total / settings.evaluation_cells_per_population
    changes = means - data.target_control_mean[rows["context_index"].to_numpy()][:, output_indices]
    return PreparedMeanResponseData.model_validate(
        {
            **data.model_dump(),
            "rows": pl.concat([data.rows, rows]),
            "treated_mean": np.vstack([data.treated_mean, means]),
            "target_change": np.vstack([data.target_change, changes]),
            "fitting_weights": np.r_[data.fitting_weights, np.zeros(rows.height)],
            "outer_response_status": "included",
            "source_identity": {
                **data.source_identity,
                "outer_response_status": "included",
                "outer_release": {
                    "plan_sha256": inputs.expected_plan_sha256,
                    "release_sha256": inputs.expected_release_sha256,
                    "development_manifest_sha256": plan.preparation_manifest_sha256[
                        inputs.prepared
                    ],
                    "sealed_outer_sha256": plan.sealed_outer_sha256,
                    "outer_rows_sha256": hashlib.sha256(rows.write_csv().encode()).hexdigest(),
                    "development_prefix_rows": data.rows.height,
                },
            },
        }
    )


@validate_arguments
def save_released_extension_inputs(
    development: Path, query: PreparedMeanResponseData, output: Path
) -> dict:
    """Persist a query copy while copying public inputs exactly and preserving development.

    Args:
        development (Path): Original verified fitting-input directory.
        query (PreparedMeanResponseData): Outer-appended copy under the actual-fit release gate.
        output (Path): New query directory, distinct from immutable fitting inputs.

    Returns:
        dict: Saved query identity and unchanged original fitting-artifact identity.
    """
    original, *_ = load_prepared_mean_response_inputs(development)
    release = query.source_identity.get("outer_release", {})
    if (
        query.outer_response_status != "included"
        or original.outer_response_status != "sealed"
        or release.get("development_manifest_sha256")
        != compute_file_sha256(development / "manifest.json")
    ):
        raise ValueError("Released query must retain the original development artifact binding.")
    if output.exists() or output.resolve().is_relative_to(development.resolve()):
        raise FileExistsError("The query destination must be a fresh separate directory.")
    output.mkdir(parents=True)
    for source in development.iterdir():
        if source.name in {"data", "settings.json", "manifest.json"}:
            continue
        if source.is_dir():
            shutil.copytree(source, output / source.name)
        else:
            shutil.copy2(source, output / source.name)
    save_prepared_mean_response(query, output / "data")
    resolved = json.loads((development / "settings.json").read_text())
    resolved.update(outer_response_status="included", source_identity=query.source_identity)
    _write_json(output / "settings.json", resolved)
    _write_json(output / "manifest.json", {"sha256": extension_artifact_hashes(output)})
    return {"query_manifest_sha256": compute_file_sha256(output / "manifest.json"), **release}
