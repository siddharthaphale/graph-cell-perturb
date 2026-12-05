"""Build the final PRISM v1.1 graph inputs using frozen axes and source snapshots."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import Field

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.data_loaders.prism_identifiers import GeneMapper
from graphperturb.graphs.prism_signaling import (
    RELATIONS,
    SignalingGraphSettings,
    biological_graph,
    expression_columns,
)
from graphperturb.utils.array_io import read_csv, sha256, write_csv, write_json
from graphperturb.utils.validation import StrictModel

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Source(StrictModel):
    """Identify one required input by filename, checksum, and origin."""

    filename: str
    sha256: Digest
    url: str


class Sources(StrictModel):
    """Declare the raw screen, baseline expression, and independent annotation files."""

    expression: Source
    responses: Source
    treatments: Source
    hgnc: Source
    interactions: Source
    resources: Source


class PrismPreparationSettings(StrictModel):
    """Bind source snapshots and selected output arrays to the frozen benchmark."""

    sources: Sources
    graph: SignalingGraphSettings
    unresolved_structure_ids: list[str]
    expected_array_sha256: dict[str, Digest]


def _source_paths(screen_dir: Path, annotations_dir: Path, sources: Sources) -> dict[str, Path]:
    """Check the local input bytes against the pinned preparation settings.

    Args:
        screen_dir (Path): Directory containing the official expression and screen CSVs.
        annotations_dir (Path): Directory containing HGNC and OmniPath snapshots.
        sources (Sources): Required source filenames and expected digests.

    Returns:
        dict[str, Path]: Verified source paths by role.
    """
    paths = {}
    for key in ("expression", "responses", "treatments", "hgnc", "interactions", "resources"):
        entry = getattr(sources, key)
        directory = (
            screen_dir if key in ("expression", "responses", "treatments") else annotations_dir
        )
        if Path(entry.filename).name != entry.filename or not entry.filename:
            raise ValueError(f"Invalid source filename for {key}.")
        path = directory / entry.filename
        if not path.is_file():
            raise FileNotFoundError(f"Provide the pinned {key} input at {path}.")
        if sha256(path) != entry.sha256:
            raise ValueError(f"Checksum mismatch for source {key}: {path.name}.")
        paths[key] = path
    return paths


def _expression(path: Path, cell_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    """Read native single-precision pretreatment expression in frozen cell order.

    Args:
        path (Path): Official DepMap expression CSV with a leading cell ID field.
        cell_ids (list[str]): Frozen DepMap cell identifiers.

    Returns:
        tuple: Cell-by-gene expression and its original column headers.
    """
    index = {cell_id: i for i, cell_id in enumerate(cell_ids)}
    seen = set()
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        _, *headers = next(reader)
        if not headers or len(set(headers)) != len(headers):
            raise ValueError("Expression columns must have distinct source labels.")
        expression = np.empty((len(cell_ids), len(headers)), dtype=np.float32)
        for row in reader:
            if not row or row[0] not in index:
                continue
            cell_id = row[0]
            if cell_id in seen or len(row) != len(headers) + 1:
                raise ValueError(f"Duplicate or malformed expression row for {cell_id}.")
            expression[index[cell_id]] = np.asarray(row[1:], dtype=np.float32)
            seen.add(cell_id)
    if seen != set(index) or not np.isfinite(expression).all():
        raise ValueError("Expression must be finite and cover every frozen cell.")
    return expression, headers


def _responses(path: Path, cell_ids: list[str], response_columns: list[str]) -> np.ndarray:
    """Select official measured responses without changing values or filling missingness.

    Args:
        path (Path): Replicate-collapsed PRISM log-fold change CSV.
        cell_ids (list[str]): Frozen DepMap identifiers in output row order.
        response_columns (list[str]): Frozen PRISM treatment columns in output order.

    Returns:
        np.ndarray: Float64 responses aligned to the frozen cell and treatment axes.
    """
    import pandas as pd

    with path.open(newline="") as stream:
        _, *columns = next(csv.reader(stream))
    if len(set(columns)) != len(columns) or not set(response_columns) <= set(columns):
        raise ValueError("The PRISM response table does not contain unique frozen columns.")
    wanted = set(response_columns)
    positions = [0, *(i for i, column in enumerate(columns, 1) if column in wanted)]
    labels = pd.read_csv(path, usecols=positions, index_col=0)
    if not labels.index.is_unique or not set(cell_ids) <= set(labels.index):
        raise ValueError("The PRISM response table does not contain unique frozen cell IDs.")
    return labels.loc[cell_ids, response_columns].to_numpy(dtype=np.float64)


def _treatments(path: Path, drugs: list[dict[str, str]]) -> list[dict[str, str]]:
    """Resolve the frozen treatment columns to the pinned 2.5 micromolar HTS metadata.

    Args:
        path (Path): Replicate-collapsed PRISM treatment metadata CSV.
        drugs (list[dict[str, str]]): Frozen drug IDs, response columns, and eligibility.

    Returns:
        list[dict[str, str]]: Matching metadata rows in frozen order.
    """
    wanted = {row["collapsed_response_column"]: row["broad_id"] for row in drugs}
    by_column = {}
    for row in read_csv(path):
        column = row["column_name"]
        if column not in wanted:
            continue
        if (
            column in by_column
            or row["broad_id"] != wanted[column]
            or row["screen_id"] != "HTS"
            or float(row["dose"]) != 2.5
        ):
            raise ValueError(f"Treatment identity or screen conditions differ for {column}.")
        by_column[column] = row
    if by_column.keys() != wanted.keys():
        raise ValueError("Treatment metadata is missing part of the frozen panel.")
    return [by_column[row["collapsed_response_column"]] for row in drugs]


def _targets(
    drugs: list[dict[str, str]],
    target_sets: list[set[str]],
    nodes: list[dict[str, Any]],
    fingerprints: np.ndarray,
    fingerprint_valid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Align compound targets to graph indices and enforce the final v1.1 eligibility.

    Args:
        drugs (list[dict[str, str]]): Frozen PRISM rows and final eligibility flags.
        target_sets (list[set[str]]): Independently annotated target IDs per treatment.
        nodes (list[dict[str, Any]]): Graph node records in graph-index order.
        fingerprints (np.ndarray): ECFP4 features in treatment order.
        fingerprint_valid (np.ndarray): Whether each structure produced a valid fingerprint.

    Returns:
        dict[str, np.ndarray]: Fingerprints, validity, eligibility and CSR target lookup.
    """
    index = {row["hgnc_id"]: row["node_index"] for row in nodes}
    incident = {row["hgnc_id"] for row in nodes if row["biological_incident_degree"] > 0}
    targets, ptr = [], [0]
    eligible = np.zeros(len(drugs), dtype=bool)
    for i, genes in enumerate(target_sets):
        targets.extend(sorted(index[gene] for gene in genes if gene in index))
        ptr.append(len(targets))
        eligible[i] = fingerprint_valid[i] and bool(genes & incident)
    expected = np.asarray([drug["graph_eligible"] == "True" for drug in drugs], dtype=bool)
    if not np.array_equal(eligible, expected):
        changed = [
            row["broad_id"]
            for row, differs in zip(drugs, eligible != expected, strict=True)
            if differs
        ]
        raise ValueError(f"Computed eligibility disagrees with the frozen v1.1 panel: {changed}.")
    return {
        "fingerprints": fingerprints,
        "fingerprint_valid": fingerprint_valid,
        "graph_eligible": eligible,
        "target_indices": np.asarray(targets, dtype=np.int64),
        "target_ptr": np.asarray(ptr, dtype=np.int64),
    }


def _features(expression: np.ndarray, nodes: list[dict[str, Any]], fit: np.ndarray) -> dict:
    """Build node expression features with statistics fitted on the frozen fitting rows.

    Args:
        expression (np.ndarray): Native cell-by-gene expression.
        nodes (list[dict[str, Any]]): Source expression indices in graph order.
        fit (np.ndarray): Frozen fitting row indices.

    Returns:
        dict: Whole-cell and node features with their preprocessing metadata.
    """
    cols = np.asarray([row["expression_index"] for row in nodes], dtype=np.int64)
    fit_expression = expression[fit]
    mean = fit_expression.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = fit_expression.std(axis=0, dtype=np.float64).astype(np.float32)
    constant = scale < 1e-8
    scale[constant] = 1
    node_expression = expression[:, cols]
    return {
        "expression": expression,
        "graph_expression": node_expression,
        "graph_expression_standardized": (node_expression - mean[cols]) / scale[cols],
        "expression_mean": mean,
        "expression_scale": scale,
        "constant_expression_columns": constant,
        "graph_expression_column_indices": cols,
        "scaler_fit_cell_indices": fit,
    }


def build_prism(
    screen_dir: Path,
    annotations_dir: Path,
    cohort_dir: Path,
    output: Path,
    settings: PrismPreparationSettings,
) -> dict[str, int]:
    """Build the v1.1 scientific inputs without refitting or changing frozen membership.

    Args:
        screen_dir (Path): Local directory for the pinned PRISM and DepMap CSVs.
        annotations_dir (Path): Local directory for the frozen external annotations.
        cohort_dir (Path): Directory with the frozen public cell, drug, and split references.
        output (Path): Fresh destination outside input directories.
        settings (PrismPreparationSettings): Source and output digests and graph policy.

    Returns:
        dict[str, int]: Validated dataset and split dimensions.
    """
    screen_dir, annotations_dir, cohort_dir = (
        path.resolve() for path in (screen_dir, annotations_dir, cohort_dir)
    )
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}.")
    if any(
        output.is_relative_to(inputs) or inputs.is_relative_to(output)
        for inputs in (screen_dir, annotations_dir, cohort_dir)
    ):
        raise ValueError("Choose an output directory separate from all immutable inputs.")

    sources = _source_paths(screen_dir, annotations_dir, settings.sources)
    cells, drugs = (read_csv(cohort_dir / filename) for filename in ("cells.csv", "drugs.csv"))
    references = (cohort_dir / "split_references.json").read_text()
    split = json.loads(references)
    cell_ids = [row["depmap_id"] for row in cells]
    response_columns = [row["collapsed_response_column"] for row in drugs]
    if (
        cell_ids != split["cell_order"]
        or len(set(cell_ids)) != len(cells)
        or len(set(response_columns)) != len(drugs)
        or len({row["broad_id"] for row in drugs}) != len(drugs)
    ):
        raise ValueError("The frozen cell and treatment axes must be unique and ordered.")
    for rows, key in ((cells, "cell_index"), (drugs, "drug_index")):
        if [int(row[key]) for row in rows] != list(range(len(rows))):
            raise ValueError(f"Unexpected frozen {key} order.")
    split_keys = ("fit_indices", "validation_indices", "holdout_indices")
    groups = [split[key] for key in split_keys]
    if any(not group or any(type(i) is not int for i in group) for group in groups) or sorted(
        i for group in groups for i in group
    ) != list(range(len(cells))):
        raise ValueError("The frozen partitions must cover each cell exactly once.")
    fit = np.asarray(groups[0], dtype=np.int64)
    expression, headers = _expression(sources["expression"], cell_ids)
    mapper = GeneMapper(sources["hgnc"])
    treatment_rows = _treatments(sources["treatments"], drugs)
    from graphperturb.features.prism_compounds import compounds

    fingerprints, valid, target_sets = compounds(
        treatment_rows, mapper, set(settings.unresolved_structure_ids)
    )
    nodes, biological_edges, graph = biological_graph(
        mapper,
        expression_columns(headers, mapper),
        target_sets,
        sources["interactions"],
        sources["resources"],
        settings.graph,
    )
    drug_features = _targets(drugs, target_sets, nodes, fingerprints, valid)

    # Read response values only after all identifier, graph, and eligibility decisions.
    y = _responses(sources["responses"], cell_ids, response_columns)
    observed = np.isfinite(y)
    response = {
        "y": y,
        "full_observation_mask": observed,
        "common_graph_evaluation_mask": observed & drug_features["graph_eligible"][None, :],
    }
    cell_features = _features(expression, nodes, fit)
    arrays = graph | drug_features | response | cell_features
    for name, expected in settings.expected_array_sha256.items():
        if name not in arrays or hashlib.sha256(arrays[name].tobytes()).hexdigest() != expected:
            raise ValueError(
                f"Rebuilt {name} differs from the frozen v1.1 array. Check the source "
                "snapshots and recorded build environment."
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prism-build-", dir=output.parent) as staging:
        temporary = Path(staging) / output.name
        folder = temporary / "data"
        folder.mkdir(parents=True)
        for name, values in (
            ("cell_features", cell_features),
            ("drug_features", drug_features),
            ("responses", response),
            ("graph", graph),
        ):
            np.savez_compressed(folder / f"{name}.npz", **values)
        for name, rows in (
            ("cells.csv", cells),
            ("drugs.csv", drugs),
            ("nodes.csv", nodes),
            ("biological_edges.csv", biological_edges),
        ):
            write_csv(folder / name, rows)
        (folder / "split_references.json").write_text(references)
        write_json(
            temporary / "manifest.json",
            {
                "dataset_id": "prism20q2_graph_v1_1_rebuilt",
                "schema_version": 1,
                "sources": settings.sources.model_dump(),
                "graph_policy": settings.graph.model_dump(),
                "edge_relations": [*RELATIONS, *(f"inverse_{r}" for r in RELATIONS)],
                "verified_array_sha256": settings.expected_array_sha256,
                "outputs": {
                    str(path.relative_to(temporary)): {"sha256": sha256(path)}
                    for path in sorted(folder.iterdir())
                },
            },
        )
        verified = Benchmark(temporary)
        verified.target_pool()
        if output.exists():
            raise FileExistsError(f"Output was created while preparing the dataset: {output}.")
        temporary.rename(output)

    return {
        "cells": len(cells),
        "fit": len(verified.fit),
        "validation": len(verified.validation),
        "holdout": len(verified.holdout),
        "drugs": len(drugs),
        "eligible_drugs": len(verified.drug_indices),
        "proteins": len(nodes),
        "biological_edges": len(biological_edges),
    }
