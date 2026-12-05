"""Read frozen K562 scores and training-only responses for neighbour diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from graphperturb.metrics.k562_neighbour_diagnostics import (
    K562NeighbourData,
    K562NeighbourInputs,
    K562NeighbourSettings,
    graph_neighbour_features,
    summarize_neighbour_diagnostics,
)
from graphperturb.utils.artifacts import (
    compute_file_sha256,
    save_run_metadata,
    start_run,
    write_json,
)
from graphperturb.utils.configuration_io import read_experiment_configuration
from graphperturb.utils.paths import CONFIG_DIR


def load_k562_neighbour_data(
    inputs: K562NeighbourInputs, settings: K562NeighbourSettings
) -> tuple[K562NeighbourData, dict]:
    """Read only graph metadata, the eligible training table and existing test scores.

    Args:
        inputs (K562NeighbourInputs): Explicit source artifact locations.
        settings (K562NeighbourSettings): Validated reporting choices.

    Returns:
        tuple[K562NeighbourData, dict]: Validated data and source identities.
    """
    selection = json.loads(inputs.selection.read_text())
    summary = json.loads((inputs.scores / "summary.json").read_text())
    if summary["selection_sha256"] != compute_file_sha256(inputs.selection):
        raise ValueError("Saved scores do not bind this frozen selection.")
    if json.loads((inputs.scores / "status.json").read_text())["status"] != "complete":
        raise ValueError("Saved scoring must be complete.")
    names = (
        "graph_nodes.json",
        "graph_edges.npy",
        "perturbations.parquet",
        "adapert_effect_table.npz",
    )
    identities = {}
    for name in names:
        digest = compute_file_sha256(inputs.prepared / name)
        if digest != selection["prepared_sha256"][name]:
            raise ValueError(f"Prepared input changed after model selection: {name}.")
        identities[f"prepared/{name}"] = digest
    perturbations = pl.read_parquet(inputs.prepared / "perturbations.parquet")
    train = perturbations["split"].to_numpy() == "train"
    eligible = train & perturbations["genept_available"].to_numpy()
    queries = np.flatnonzero(perturbations["split"].to_numpy() == settings.split)
    node_ids = perturbations["node_id"].to_numpy()
    with np.load(inputs.prepared / "adapert_effect_table.npz", allow_pickle=False) as source:
        table_nodes, table = source["node_ids"], source["table"]
    if (
        table_nodes.ndim != 1
        or len(np.unique(table_nodes)) != table_nodes.size
        or set(table_nodes.tolist()) != set(node_ids[train].tolist())
        or table.ndim != 2
        or table.shape[0] != table_nodes.size
    ):
        raise ValueError("Released response rows must be exactly the training perturbations.")
    positions = {int(node): row for row, node in enumerate(table_nodes)}
    table_rows = [positions[int(node)] for node in node_ids[eligible]]
    scores = pl.read_parquet(inputs.scores / "per_perturbation_scores.parquet")
    methods = [settings.focal_method, *settings.reference_methods]
    genes = perturbations["gene"].to_numpy()[queries].tolist()
    for method in methods:
        stored = scores.filter((pl.col("level") == "method") & (pl.col("method") == method))
        stored = stored.sort("perturbation_index")
        if (
            not np.array_equal(stored["perturbation_index"].to_numpy(), queries)
            or stored["gene"].to_list() != genes
        ):
            raise ValueError(f"Method {method} is incomplete or misaligned with test identities.")
        for metric in settings.reported_metrics:
            values = stored[metric].to_numpy()
            if stored[metric].null_count() or np.isinf(values).any():
                raise ValueError(f"Invalid saved values for {method}/{metric}.")
            if metric == "rmse" and (not np.isfinite(values).all() or np.any(values < 0)):
                raise ValueError("Saved RMSE values must be finite and nonnegative.")
            if not np.isclose(
                np.nanmean(values), summary["methods"][method][metric]["mean"], rtol=1e-10
            ):
                raise ValueError(f"Saved score table and summary disagree for {method}/{metric}.")
        unit_values = []
        for unit in selection["units"][method]:
            rows = scores.filter((pl.col("level") == "unit") & (pl.col("unit") == unit))
            rows = rows.sort("perturbation_index")
            if not np.array_equal(rows["perturbation_index"].to_numpy(), queries):
                raise ValueError(f"Selected unit {unit} is incomplete or misaligned.")
            unit_values.append(rows.select(settings.reported_metrics).to_numpy())
        if not np.allclose(
            np.mean(unit_values, axis=0),
            stored.select(settings.reported_metrics).to_numpy(),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError(f"Method {method} scores differ from the selected-unit average.")
    for name in ("summary.json", "status.json", "per_perturbation_scores.parquet"):
        identities[f"scores/{name}"] = compute_file_sha256(inputs.scores / name)
    identities["selection.json"] = compute_file_sha256(inputs.selection)
    data = K562NeighbourData(
        graph_nodes=json.loads((inputs.prepared / "graph_nodes.json").read_text()),
        graph_edges=np.load(inputs.prepared / "graph_edges.npy", allow_pickle=False),
        training_nodes=node_ids[eligible],
        training_responses=table[table_rows].astype(np.float64),
        query_nodes=node_ids[queries],
        query_indices=queries,
        query_genes=genes,
        scores=scores,
    )
    return data, {"sha256": identities, "selected_units": selection["units"]}


def run_k562_neighbour_diagnostics(
    inputs: K562NeighbourInputs, settings: K562NeighbourSettings, output: Path
) -> dict:
    """Write a fresh descriptive artifact without refitting or accessing query expression.

    Args:
        inputs (K562NeighbourInputs): Explicit input artifact paths.
        settings (K562NeighbourSettings): Validated analysis settings.
        output (Path): Fresh result directory.

    Returns:
        dict: Complete descriptive summary.
    """
    data, identities = load_k562_neighbour_data(inputs, settings)
    start_run(output)
    save_run_metadata(output)
    features = graph_neighbour_features(data)
    table, summary = summarize_neighbour_diagnostics(data, features, settings)
    table.write_parquet(output / "per_perturbation_diagnostics.parquet")
    table.write_csv(output / "per_perturbation_diagnostics.csv")
    summary["settings"] = settings.model_dump(mode="json")
    summary["inputs"] = inputs.model_dump(mode="json")
    summary["source_identities"] = identities
    write_json(output / "summary.json", summary)
    write_json(output / "status.json", {"status": "complete"})
    return summary


def diagnostic_main(argv: list[str] | None = None) -> None:
    """Parse explicit frozen-score inputs for the genetic comparison's diagnostic stage.

    Args:
        argv (list[str] | None): Diagnostic arguments after ``diagnose-neighbours``.

    Returns:
        None: Write a fresh diagnostic without opening held-out expression.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=CONFIG_DIR / "k562_neighbour_diagnostics.yaml"
    )
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Override the configured bootstrap seed.")
    args = parser.parse_args(argv)
    settings = K562NeighbourSettings.model_validate(read_experiment_configuration(
        args.config.resolve(), "k562_neighbour_diagnostics",
        overrides={} if args.seed is None else {"seed": args.seed},
    ))
    inputs = K562NeighbourInputs(
        prepared=args.prepared.resolve(),
        selection=args.selection.resolve(),
        scores=args.scores.resolve(),
    )
    run_k562_neighbour_diagnostics(inputs, settings, args.output.resolve())
