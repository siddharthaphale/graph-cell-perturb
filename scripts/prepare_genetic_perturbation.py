"""Prepare the released Replogle K562 benchmark for unseen-perturbation comparisons.

The source is the processed K562 release distributed with TxPert and reused by the
AdaPert checkpoints: one AnnData file with 5,000 output genes, its predefined
perturbation split, the TxPert gene sets and STRING v11.5 graph, and GenePT
embeddings. Preparation aligns identities, computes batch-control means and
perturbation–batch group means, and writes split-specific response files so that
fitting code can read training and validation responses without opening test
responses. It fits no representation and assigns no split.
"""

import argparse
import hashlib
import json
import pickle
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from pydantic import NonNegativeFloat

from graphperturb.utils.configuration_io import read_experiment_configuration
from graphperturb.utils.paths import CONFIG_DIR
from graphperturb.utils.validation import StrictModel

SPLITS = ("train", "val", "test")
CONTROL_LABEL = "ctrl"


class ReplogleK562Sources(StrictModel):
    """Locate the release files in the upstream directory layout.

    The layout is the one documented by the AdaPert release: ``research/cache`` for
    the expression data, split and GenePT embeddings and ``research/data`` for the
    TxPert gene sets and graph.
    """

    research_root: Path
    checkpoint: Path
    effect_table_tolerance: NonNegativeFloat
    expected_sha256: dict[str, str]


def _sha256(path: Path) -> str:
    """Hash a source file for the preparation record.

    Args:
        path (Path): File to hash.

    Returns:
        str: Hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _perturbed_gene(condition: str) -> str:
    """Return the perturbed gene of a single-gene condition label.

    Args:
        condition (str): Condition such as ``UBL5+ctrl``.

    Returns:
        str: Perturbed gene symbol.
    """
    genes = [gene for gene in condition.split("+") if gene != CONTROL_LABEL]
    if len(genes) != 1:
        raise ValueError(f"Expected one perturbed gene in condition {condition!r}.")
    return genes[0]


def _group_means(matrix: sp.csr_matrix, codes: np.ndarray, groups: int) -> np.ndarray:
    """Average expression rows within integer-coded groups in float64.

    Args:
        matrix (sp.csr_matrix): Cell-by-gene expression.
        codes (np.ndarray): Group code per row, in ``0..groups-1``.
        groups (int): Number of groups.

    Returns:
        np.ndarray: Group means [groups, genes].
    """
    rows = len(codes)
    indicator = sp.csr_matrix(
        (np.ones(rows), (codes, np.arange(rows))), shape=(groups, rows), dtype=np.float64
    )
    sums = np.asarray((indicator @ matrix.astype(np.float64)).todense())
    counts = np.bincount(codes, minlength=groups).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("Every group must contain at least one cell.")
    return sums / counts[:, None]


def prepare_replogle_k562(sources: ReplogleK562Sources, output: Path) -> dict:
    """Write aligned K562 arrays, split-specific responses and identity checks.

    Args:
        sources (ReplogleK562Sources): Validated release locations and the agreement
            tolerance for the checkpoint's stored training response table.
        output (Path): Fresh directory for the prepared files.

    Returns:
        dict: Preparation record with counts, identities and agreement checks.
    """
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Preparation output {output} is not empty.")
    root = sources.research_root
    paths = {
        "expression": root / "cache/K562_single_cell_line/de_adata_test.h5ad",
        "split": root / "cache/K562_single_cell_line/splits/predefined/train_test_split.pkl",
        "genept": root
        / "cache/GenePT_emebdding_v2/GenePT_gene_protein_embedding_model_3_text.pickle",
        "master_genes": root / "data/master_gene_set_sorted.csv",
        "gears_genes": root / "data/gears_gene_set.csv",
        "string": root / "data/graphs/string/v11.5.parquet",
        "checkpoint": sources.checkpoint,
    }
    if set(paths) != set(sources.expected_sha256):
        raise ValueError("The source manifest must identify every required input exactly once.")
    digests = {name: _sha256(path) for name, path in paths.items()}
    for name, digest in digests.items():
        if digest != sources.expected_sha256[name]:
            raise ValueError(f"Source {name} differs from the declared release checksum.")
    import anndata
    import joblib
    import pandas as pd
    import torch

    output.mkdir(parents=True, exist_ok=True)
    adata = anndata.read_h5ad(paths["expression"])
    matrix = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    obs = adata.obs
    # Two symbols occur twice in the release panel (TBCE, HSPA14); the unique variable
    # names (TBCE-1, HSPA14-1) identify genes, as in the release's cell-eval scoring.
    genes = [str(gene) for gene in adata.var_names]
    if len(set(genes)) != len(genes):
        raise ValueError("Output variable names must be unique.")
    duplicated_symbols = sorted(
        set(adata.var["gene_name"].astype(str)[adata.var["gene_name"].astype(str).duplicated()])
    )
    split = joblib.load(paths["split"])
    memberships = {name: set(split[name]) - {CONTROL_LABEL} for name in SPLITS}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if memberships[first] & memberships[second]:
            raise ValueError(f"Split {first} overlaps {second}.")
    conditions = obs["condition"].astype(str).to_numpy()
    in_split = set().union(*memberships.values())
    observed = set(conditions) - {CONTROL_LABEL}
    if in_split - observed:
        raise ValueError("Every split condition must be observed.")
    excluded = sorted(observed - in_split)

    master = pd.read_csv(paths["master_genes"])
    node_of = dict(zip(master["gene_name"].astype(str), master["gene_id"].astype(int), strict=True))
    gears = pd.read_csv(paths["gears_genes"], index_col=0)["0"].astype(str).to_dict()
    pert_node = {gene: int(node) for node, gene in gears.items()}
    if any(node_of.get(gene) != node for gene, node in pert_node.items()):
        raise ValueError("GEARS perturbation ids must equal master graph node ids.")
    with paths["genept"].open("rb") as handle:
        genept = pickle.load(handle)

    rows = []
    for name in SPLITS:
        for condition in sorted(memberships[name], key=_perturbed_gene):
            gene = _perturbed_gene(condition)
            if gene not in pert_node:
                raise ValueError(f"Perturbed gene {gene} lacks a graph node.")
            rows.append(
                {
                    "gene": gene,
                    "condition": condition,
                    "split": name,
                    "node_id": pert_node[gene],
                    "genept_available": gene in genept,
                    "target_panel_index": genes.index(gene) if gene in genes else -1,
                }
            )
    perturbations = pd.DataFrame(rows)
    index_of = {condition: i for i, condition in enumerate(perturbations["condition"])}

    is_control = obs["control"].astype(int).to_numpy() == 1
    if set(conditions[is_control]) != {CONTROL_LABEL}:
        raise ValueError("Control flags must coincide with the control condition label.")
    batches = obs["batch"].astype(str).to_numpy()
    control_batches = np.array(sorted(set(batches[is_control])))
    control_code = {batch: i for i, batch in enumerate(control_batches)}
    control_rows = np.flatnonzero(is_control)
    control_means = _group_means(
        matrix[control_rows],
        np.array([control_code[batch] for batch in batches[control_rows]]),
        len(control_batches),
    )
    control_counts = np.bincount(
        [control_code[batch] for batch in batches[control_rows]], minlength=len(control_batches)
    )
    overall_control_mean = np.asarray(matrix[control_rows].astype(np.float64).mean(0)).ravel()

    eligible = np.flatnonzero(
        ~is_control & np.isin(conditions, perturbations["condition"].to_numpy())
    )
    keys = pd.DataFrame(
        {
            "perturbation_index": [index_of[c] for c in conditions[eligible]],
            "batch": batches[eligible],
        }
    )
    if set(keys["batch"]) - set(control_code):
        raise ValueError("Every perturbed batch needs matched control cells.")
    grouped = keys.groupby(["perturbation_index", "batch"], sort=True).ngroup().to_numpy()
    group_table = (
        keys.assign(group=grouped)
        .groupby("group", sort=True)
        .agg(
            perturbation_index=("perturbation_index", "first"),
            batch=("batch", "first"),
            n_cells=("batch", "size"),
        )
        .reset_index(drop=True)
    )
    group_table["split"] = perturbations["split"].to_numpy()[group_table["perturbation_index"]]
    group_table["control_index"] = [control_code[batch] for batch in group_table["batch"]]
    group_mean = _group_means(matrix[eligible], grouped, len(group_table))
    group_change = group_mean - control_means[group_table["control_index"].to_numpy()]

    n_cells = np.bincount(
        group_table["perturbation_index"],
        weights=group_table["n_cells"],
        minlength=len(perturbations),
    )
    perturbations["n_cells"] = n_cells.astype(np.int64)
    weights = group_table["n_cells"].to_numpy() / n_cells[group_table["perturbation_index"]]
    pert_change = np.zeros((len(perturbations), len(genes)))
    pert_controls = np.zeros((len(perturbations), len(genes)))
    np.add.at(
        pert_change, group_table["perturbation_index"].to_numpy(), weights[:, None] * group_change
    )
    np.add.at(
        pert_controls,
        group_table["perturbation_index"].to_numpy(),
        weights[:, None] * control_means[group_table["control_index"].to_numpy()],
    )

    embedding = np.full((len(perturbations), 3072), np.nan, dtype=np.float32)
    for i, gene in enumerate(perturbations["gene"]):
        if gene in genept:
            embedding[i] = np.asarray(genept[gene], dtype=np.float32)

    network = pd.read_parquet(paths["string"])
    network["regulator"] = network["regulator"].map(node_of)
    network["target"] = network["target"].map(node_of)
    network = network.dropna()
    network = (
        network.groupby("target")[["regulator", "target", "weight"]]
        .apply(lambda frame: frame.nlargest(10, ["weight"]))
        .reset_index(drop=True)
    )
    edges = network[["regulator", "target"]].to_numpy().T.astype(np.int64)

    checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    row = state["model.effect_row"].numpy()
    stored_nodes = np.flatnonzero(row >= 0)
    order = np.argsort(row[stored_nodes])
    table_nodes = stored_nodes[order]
    table = state["model.effect_table"].numpy()
    train = perturbations[perturbations["split"] == "train"]
    train_nodes = train["node_id"].to_numpy()
    if set(table_nodes) != set(train_nodes) or len(table_nodes) != len(train_nodes):
        raise ValueError("Stored response-table rows must be exactly the training perturbations.")
    recomputed = pert_change[
        [train.index[np.flatnonzero(train_nodes == node)[0]] for node in table_nodes]
    ]
    difference = float(np.max(np.abs(recomputed - table.astype(np.float64))))
    if difference > sources.effect_table_tolerance:
        raise ValueError(f"Stored response table differs from recomputation by {difference}.")

    output.joinpath("genes.json").write_text(json.dumps(genes) + "\n")
    output.joinpath("graph_nodes.json").write_text(
        json.dumps(list(master["gene_name"].astype(str))) + "\n"
    )
    perturbations[
        [
            "gene",
            "condition",
            "split",
            "n_cells",
            "node_id",
            "genept_available",
            "target_panel_index",
        ]
    ].to_parquet(output / "perturbations.parquet", index=False)
    group_table[["perturbation_index", "split", "batch", "n_cells", "control_index"]].to_parquet(
        output / "groups.parquet", index=False
    )
    np.savez(
        output / "controls.npz", batches=control_batches, counts=control_counts, means=control_means
    )
    np.save(output / "perturbation_controls.npy", pert_controls)
    np.save(output / "overall_control_mean.npy", overall_control_mean)
    np.save(output / "genept.npy", embedding)
    np.save(output / "graph_edges.npy", edges)
    np.savez(
        output / "adapert_effect_table.npz", node_ids=table_nodes.astype(np.int64), table=table
    )
    for name in SPLITS:
        members = np.flatnonzero(perturbations["split"].to_numpy() == name)
        group_rows = np.flatnonzero(group_table["split"].to_numpy() == name)
        np.savez(
            output / f"responses_{name}.npz",
            perturbation_index=members.astype(np.int64),
            group_index=group_rows.astype(np.int64),
            group_mean_change=group_change[group_rows],
            perturbation_mean_change=pert_change[members],
        )
    record = {
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "sources": {name: str(path) for name, path in paths.items()},
        "source_sha256": digests,
        "cells": int(matrix.shape[0]),
        "genes": len(genes),
        "control_cells": int(is_control.sum()),
        "control_batches": len(control_batches),
        "perturbations": perturbations["split"].value_counts().to_dict(),
        "perturbed_cells": {
            name: int(perturbations.loc[perturbations["split"] == name, "n_cells"].sum())
            for name in SPLITS
        },
        "groups": group_table["split"].value_counts().to_dict(),
        "excluded_conditions": excluded,
        "excluded_cells": int(np.isin(conditions, excluded).sum()),
        "genept_available": perturbations.groupby("split")["genept_available"]
        .sum()
        .astype(int)
        .to_dict(),
        "duplicated_panel_symbols": duplicated_symbols,
        "perturbed_duplicated_symbols": sorted(
            set(perturbations["gene"]) & set(duplicated_symbols)
        ),
        "targets_in_output_panel": perturbations.assign(
            present=perturbations["target_panel_index"] >= 0
        )
        .groupby("split")["present"]
        .sum()
        .astype(int)
        .to_dict(),
        "graph": {"nodes": len(master), "directed_edges": int(edges.shape[1])},
        "effect_table_max_abs_difference": difference,
        "effect_table_tolerance": sources.effect_table_tolerance,
        "inherited_preprocessing": "Release expression scale (log1p-normalised) and its "
        "5,000-gene panel are used unchanged; the release's panel and uns "
        "differential-expression tables were computed upstream on the whole dataset.",
    }
    output.joinpath("preparation.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def prepare_from_configuration(configuration: Path) -> dict:
    """Bind pinned release files and prepare the configured genetic-perturbation inputs.

    Args:
        configuration (Path): Experiment YAML containing source and preparation settings.

    Returns:
        dict: Counts, source identities and response-table agreement for the prepared inputs.
    """
    configuration = configuration.resolve()
    settings = read_experiment_configuration(configuration, "genetic_perturbation")
    paths = {
        name: (configuration.parent / Path(settings["paths"][name]).expanduser()).resolve()
        for name in ("upstream", "prepared", "source_manifest")
    }
    sources = ReplogleK562Sources(
        research_root=paths["upstream"] / "research",
        checkpoint=paths["upstream"] / "checkpoints" / settings["adapert"]["checkpoint_names"][0],
        expected_sha256=json.loads(paths["source_manifest"].read_text())["k562"]["source_sha256"],
        **settings["preparation"],
    )
    return prepare_replogle_k562(sources, paths["prepared"])


def main(argv: list[str] | None = None) -> None:
    """Parse a preparation recipe and convert its verified genetic-perturbation sources.

    Args:
        argv (list[str] | None): Explicit arguments or the process command line.

    Returns:
        None: Save the prepared inputs and print their preparation summary.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "genetic_perturbation.yaml")
    arguments = parser.parse_args(argv)
    print(json.dumps(prepare_from_configuration(arguments.config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
