"""Bind one mean-response task to verified public graph and molecular inputs."""

import hashlib
import json
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt

from graphperturb.data_loaders.drug_response import (
    MeanResponsePreparationSettings,
    PreparedMeanResponseData,
    TransferTask,
    load_prepared_mean_response,
    prepare_mean_response_data,
    save_prepared_mean_response,
)
from graphperturb.data_loaders.source_files import load_dataset_metadata
from graphperturb.features.drug_features import morgan_fingerprints
from graphperturb.graphs.annotations import OmniPathLoader, load_hgnc_aliases
from graphperturb.graphs.expression_biology import (
    ExpressionBiologyGraph,
    load_expression_biology_graph,
    rewire_expression_biology_graph,
    save_expression_biology_graph,
)
from graphperturb.graphs.expression_input_universe import (
    ExpressionInputUniverseAuditSettings,
    ExpressionInputUniverseBuildSettings,
    audit_expression_input_candidates,
    build_expression_input_universe,
)
from graphperturb.graphs.gene_networks import RELATIONS
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.utils.validation import StrictModel, validate_arguments


class MeanResponsePreparationInputs(StrictModel):
    """Bind immutable extraction, frozen memberships and verified annotation sources."""

    extraction: Path
    selected_cells: Path
    populations: Path
    query_controls: Path
    gene_metadata: Path
    compound_memberships: Path
    origin_memberships: Path
    data_root: Path
    registry: Path
    expected_extraction_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class MeanResponseFingerprintSettings(StrictModel):
    """Declare the shared chiral Morgan fingerprint dimensions."""

    bits: PositiveInt
    radius: NonNegativeInt


class MeanResponseRewireSettings(StrictModel):
    """Declare one fixed degree-preserving graph randomization."""

    seed: NonNegativeInt
    attempts_per_edge: PositiveInt


class MeanResponsePreparationWorkflowSettings(StrictModel):
    """Compose task preparation with the audited public graph and molecular recipe."""

    preparation: MeanResponsePreparationSettings
    network_audit: ExpressionInputUniverseAuditSettings
    graph: ExpressionInputUniverseBuildSettings
    fingerprints: MeanResponseFingerprintSettings
    rewire: MeanResponseRewireSettings
    exposure_hours: PositiveFloat


def _verify_rewire(original: ExpressionBiologyGraph, rewired: ExpressionBiologyGraph) -> dict:
    """Verify graph identities, relation degrees, edge rules and changed connectivity.

    Args:
        original (ExpressionBiologyGraph): Biological graph before endpoint swaps.
        rewired (ExpressionBiologyGraph): Graph after the single declared randomization.

    Returns:
        dict: Degree preservation and observed changed-edge fractions by relation.
    """
    if (
        original.symbols != rewired.symbols
        or original.expression_gene_ids != rewired.expression_gene_ids
        or original.response_gene_ids != rewired.response_gene_ids
        or original.drug_ids != rewired.drug_ids
        or not np.array_equal(original.expression_index.numpy(), rewired.expression_index.numpy())
        or not np.array_equal(original.drug_targets.numpy(), rewired.drug_targets.numpy())
    ):
        raise ValueError("Rewiring changed node, measurement or treatment information.")
    nodes = len(original.symbols)
    reports = {}
    changed, total = 0, 0
    for relation, name in enumerate(RELATIONS):
        before = original.edge_index[:, original.edge_type == relation].numpy()
        after = rewired.edge_index[:, rewired.edge_type == relation].numpy()
        for edges in (before, after):
            if np.any(edges[0] == edges[1]) or len(set(map(tuple, edges.T))) != edges.shape[1]:
                raise ValueError("Stored graphs must exclude self edges and duplicate relations.")
            if relation == 3 and np.any(edges[0] >= edges[1]):
                raise ValueError("Stored undirected edges must have canonical ordered endpoints.")
        degrees_before = (
            np.bincount(before.ravel(), minlength=nodes)[None, :]
            if relation == 3
            else np.stack([np.bincount(axis, minlength=nodes) for axis in before])
        )
        degrees_after = (
            np.bincount(after.ravel(), minlength=nodes)[None, :]
            if relation == 3
            else np.stack([np.bincount(axis, minlength=nodes) for axis in after])
        )
        if not np.array_equal(degrees_before, degrees_after):
            raise ValueError(f"Rewiring changed {name} node degrees.")
        original_set, rewired_set = set(map(tuple, before.T)), set(map(tuple, after.T))
        removed = len(original_set - rewired_set)
        changed += removed
        total += len(original_set)
        reports[name] = {
            "edges": len(original_set),
            "changed_edges": removed,
            "changed_fraction": removed / len(original_set) if original_set else None,
            "degrees_preserved": True,
            "degree_sha256": hashlib.sha256(degrees_before.tobytes()).hexdigest(),
        }
    if not total or not changed:
        raise ValueError("The declared rewire did not change the graph connectivity.")
    return {
        "node_features_and_axes_preserved": True,
        "self_edges": 0,
        "duplicate_edges_within_relation": 0,
        "relations": reports,
        "stored_edges": total,
        "changed_edges": changed,
        "changed_fraction": changed / total,
        "inverse_edges": (
            "Stored graphs contain four biological relations only. Model construction rebuilds "
            "three directed reverse operators and both directions of the undirected operator "
            "from each graph's own post-rewire edges."
        ),
    }


@validate_arguments
def prepare_mean_response_workflow(
    inputs: MeanResponsePreparationInputs,
    settings: MeanResponsePreparationWorkflowSettings,
    output: Path,
    task: TransferTask,
    *,
    qualification: bool = False,
) -> dict:
    """Prepare one independent task and its fixed real/rewired graph inputs without fitting.

    Args:
        inputs (MeanResponsePreparationInputs): Explicit source and membership file locations.
        settings (MeanResponsePreparationWorkflowSettings): Numerical and public-input recipe.
        output (Path): New destination, separate from existing prepared data.
        task (TransferTask): Transfer task whose fitting partition selects its output genes.
        qualification (bool): Exclude outer compounds from line-task preparation.

    Returns:
        dict: Saved artifact paths, dimensions, timing and rewire verification.
    """
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    if qualification and task != "unseen_line":
        raise ValueError("Common-development qualification uses the frozen unseen-line task.")
    if settings.preparation.excluded_treated_drugs:
        raise ValueError("The workflow binds compound exclusions from the qualification flag only.")
    files = {
        name: value
        for name, value in inputs.model_dump().items()
        if isinstance(value, Path) and name != "data_root"
    }
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}: {path}")
    genes = pl.read_parquet(inputs.gene_metadata).sort("token_id")
    selected = pl.read_parquet(inputs.selected_cells)
    populations = pl.read_csv(inputs.populations)
    query = pl.read_csv(inputs.query_controls)
    compounds = pl.read_csv(inputs.compound_memberships).sort("drug")
    origins = pl.read_csv(inputs.origin_memberships)
    if not {"cell_line", "related_group", "lineage", "split"}.issubset(origins.columns):
        raise ValueError("Origin memberships must preserve related groups, lineage and task split.")
    if origins["cell_line"].n_unique() != origins.height or set(origins["cell_line"]) != set(
        populations["cell_line"]
    ):
        raise ValueError("Origin memberships must cover each eligible cell line exactly once.")
    origin_lookup = {row["cell_line"]: row for row in origins.iter_rows(named=True)}
    for row in populations.iter_rows(named=True):
        origin = origin_lookup[row["cell_line"]]
        if (
            origin["related_group"] != row["related_group"]
            or origin["split"] != row["unseen_line_split"]
        ):
            raise ValueError(
                "Population origin groups or line-task splits disagree with memberships."
            )
    annotation_columns = [
        name for name in ("lineage", "tissue", "histology") if name in origins.columns
    ]
    populations = populations.join(
        origins.select("cell_line", *annotation_columns),
        on="cell_line",
        how="left",
        maintain_order="left",
        validate="m:1",
    ).with_columns(
        pl.format("{}|{}", "sample", "cell_line").alias("well_id"),
        pl.lit(settings.exposure_hours).alias("exposure_hours"),
    )
    required = {"drug", "targets", "canonical_parent_smiles", "chemical_parent_id", "split"}
    if not required.issubset(compounds.columns) or compounds["drug"].n_unique() != compounds.height:
        raise ValueError("Compound memberships need unique identities, structures and annotations.")
    if set(compounds["drug"]) != set(populations["drug"]):
        raise ValueError("Public compound membership must cover exactly the full eligible cohort.")
    for row in compounds.iter_rows(named=True):
        parent_id = (
            "parent_sha256:"
            + hashlib.sha256(row["canonical_parent_smiles"].encode("utf-8")).hexdigest()
        )
        if parent_id != row["chemical_parent_id"]:
            raise ValueError(
                "Chemical parent identity disagrees with its frozen canonical structure."
            )
    if qualification:
        excluded = compounds.filter(pl.col("split") == "outer")["drug"].to_list()
        if not excluded:
            raise ValueError("Qualification requires the frozen unseen-compound outer groups.")
        populations = populations.filter(pl.col("unseen_compound_split") != "outer")
        preparation = MeanResponsePreparationSettings.model_validate(
            {
                **settings.preparation.model_dump(),
                "excluded_treated_drugs": excluded,
            }
        )
        settings = MeanResponsePreparationWorkflowSettings.model_validate(
            {
                **settings.model_dump(),
                "preparation": preparation,
            }
        )
    loader = OmniPathLoader(inputs.data_root, manifest_path=inputs.registry)
    interactions = loader.load(
        datasets=settings.network_audit.network.datasets,
        organism=settings.network_audit.network.organism,
        download=False,
    )
    aliases = load_hgnc_aliases(inputs.data_root, manifest_path=inputs.registry, download=False)
    for dataset in ("omnipath_interactions", "hgnc_gene_aliases"):
        record = load_dataset_metadata(dataset, manifest_path=inputs.registry)
        for source in record["files"]:
            files[f"{dataset}:{source['name']}"] = inputs.data_root / source["path"]
    sources = {
        name: {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": inputs.expected_extraction_sha256
            if name == "extraction"
            else compute_file_sha256(path),
        }
        for name, path in files.items()
    }
    source_seconds = time.monotonic() - start
    stage = time.monotonic()
    data = prepare_mean_response_data(
        extraction=inputs.extraction,
        selected_cells=selected,
        populations=populations,
        query_controls=query,
        gene_ids=genes["ensembl_id"].to_list(),
        task=task,
        settings=settings.preparation,
        expected_extraction_sha256=inputs.expected_extraction_sha256,
    )
    preparation_seconds = time.monotonic() - stage
    stage = time.monotonic()
    candidates = audit_expression_input_candidates(
        interactions, genes, compounds.select("drug", "targets"), aliases, settings.network_audit
    )
    universe = build_expression_input_universe(candidates, data.output_gene_ids, settings.graph)
    original = universe.graph
    rewired = rewire_expression_biology_graph(
        original, seed=settings.rewire.seed, attempts_per_edge=settings.rewire.attempts_per_edge
    )
    verification = _verify_rewire(original, rewired)
    active = compounds["drug"].to_list()
    drug_ids = ["dmso", *active]
    if original.drug_ids != drug_ids:
        raise ValueError("The graph changed the frozen sorted compound ordering.")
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
    graph_seconds = time.monotonic() - stage
    stage = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    save_prepared_mean_response(data, output / "data")
    save_expression_biology_graph(original, output / "graph")
    universe.nodes.write_parquet(output / "graph/nodes.parquet")
    universe.edges.write_parquet(output / "graph/edges.parquet")
    universe.target_resolution.write_parquet(output / "graph/target_resolution.parquet")
    save_expression_biology_graph(rewired, output / "rewired")
    np.savez_compressed(
        output / "fingerprints.npz", fingerprints=fingerprints, drug_ids=np.asarray(drug_ids)
    )
    resolved = {
        "schema_version": "mean_response_workflow_1",
        "task": task,
        "qualification": qualification,
        "drug_ids": drug_ids,
        "settings": settings.model_dump(mode="json"),
        "inputs": inputs.model_dump(mode="json"),
    }
    (output / "settings.json").write_text(json.dumps(resolved, indent=2) + "\n")
    (output / "input_identities.json").write_text(json.dumps(sources, indent=2) + "\n")
    (output / "rewire_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    timing = {
        "source_loading_seconds": source_seconds,
        "task_preparation_seconds": preparation_seconds,
        "graph_and_fingerprint_seconds": graph_seconds,
        "saving_seconds": time.monotonic() - stage,
        "total_seconds": time.monotonic() - start,
        "model_fitting_seconds": 0.0,
    }
    (output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    hashes = {
        str(path.relative_to(output)): compute_file_sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    (output / "manifest.json").write_text(json.dumps({"sha256": hashes}, indent=2) + "\n")
    return {
        "output": str(output),
        "task": task,
        "qualification": qualification,
        "data": str(output / "data"),
        "graph": str(output / "graph"),
        "rewired": str(output / "rewired"),
        "fingerprints": str(output / "fingerprints.npz"),
        "drug_ids": drug_ids,
        "dimensions": universe.audit["acceptance_counts"],
        "rewire_changed_fraction": verification["changed_fraction"],
        "timing": timing,
    }


@validate_arguments
def load_prepared_mean_response_inputs(
    directory: Path, *, rewired: bool = False
) -> tuple[PreparedMeanResponseData, ExpressionBiologyGraph, np.ndarray, list[str], dict[str, str]]:
    """Restore verified task, graph and fingerprint inputs without importing fitting code.

    Args:
        directory (Path): Complete workflow output directory.
        rewired (bool): Whether to select the saved rewired graph instead of the biological graph.

    Returns:
        tuple: Prepared task, graph, molecular fingerprints, drug ordering and saved identities.
    """
    manifest = json.loads((directory / "manifest.json").read_text())
    observed = {
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file() and path != directory / "manifest.json"
    }
    if set(manifest["sha256"]) != observed:
        raise ValueError("Prepared input manifest must cover exactly every saved payload.")
    for name, expected in manifest["sha256"].items():
        path = directory / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Prepared input manifest contains a nonlocal payload path.")
        if compute_file_sha256(path) != expected:
            raise ValueError(f"Prepared input checksum mismatch: {name}")
    resolved = json.loads((directory / "settings.json").read_text())
    if resolved["schema_version"] != "mean_response_workflow_1":
        raise ValueError("Unknown mean-response workflow schema.")
    graph_name = "rewired" if rewired else "graph"
    graph = load_expression_biology_graph(directory / graph_name)
    data = load_prepared_mean_response(directory / "data")
    with np.load(directory / "fingerprints.npz", allow_pickle=False) as saved:
        fingerprints = saved["fingerprints"].copy()
        drug_ids = saved["drug_ids"].tolist()
    if graph.drug_ids != drug_ids or resolved["drug_ids"] != drug_ids:
        raise ValueError("Saved graph and fingerprint drug identities disagree.")
    if graph.response_gene_ids != data.output_gene_ids:
        raise ValueError("Saved graph and prepared response gene axes disagree.")
    if fingerprints.shape[0] != len(drug_ids) or not np.isfinite(fingerprints).all():
        raise ValueError("Saved molecular fingerprints are nonfinite or misaligned.")
    identity = {
        "workflow_manifest": compute_file_sha256(directory / "manifest.json"),
        "data_manifest": compute_file_sha256(directory / "data/manifest.json"),
        "graph_arrays": compute_file_sha256(directory / graph_name / "graph.npz"),
        "fingerprints": compute_file_sha256(directory / "fingerprints.npz"),
    }
    return data, graph, fingerprints, drug_ids, identity
