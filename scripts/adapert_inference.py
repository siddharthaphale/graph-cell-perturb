"""Replay released AdaPert K562 checkpoints in its separate upstream environment.

Run through the genetic-perturbation experiment replay stage. Each checkpoint
restores the saved settings and every weight,
checks the stored training response table against a recomputation from training
cells, compares the released cell-level inference path with one forward pass per
perturbation–batch group on training and validation cells, and writes
perturbation-level mean response changes in the prepared perturbation order. All
checkpoint response tables must pass qualification before any predictions are
written. Test predictions use batch-control means, perturbation identities and
GenePT embeddings only; the upstream dataset also loads measured expression.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

if TYPE_CHECKING:
    import pandas as pd


def _sha256(path: Path) -> str:
    """Hash a checkpoint file.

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


def _qualify_response_tables(
    checkpoints: list[Path],
    recomputed_by_node: dict[int, np.ndarray],
    train_nodes: set[int],
    tolerance: float,
) -> dict[Path, dict]:
    """Check every response table before inference or prediction output begins.

    Args:
        checkpoints (list[Path]): Released checkpoint files to replay.
        recomputed_by_node (dict[int, np.ndarray]): Response changes recomputed from
            eligible training cells and their batch controls, indexed by graph node.
        train_nodes (set[int]): Exact training perturbation node identities.
        tolerance (float): Maximum allowed absolute recomputation discrepancy.

    Returns:
        dict[Path, dict]: Qualified checkpoint hashes, row counts and discrepancies.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Response-table tolerance must be finite and nonnegative.")
    if not checkpoints or len(set(checkpoints)) != len(checkpoints):
        raise ValueError("Supply distinct checkpoint files for response-table qualification.")
    if not train_nodes or set(recomputed_by_node) != train_nodes:
        raise ValueError("Recomputed responses must cover exactly the training perturbations.")
    expected = np.stack([recomputed_by_node[node] for node in sorted(train_nodes)])
    if expected.ndim != 2 or expected.shape[1] == 0 or not np.isfinite(expected).all():
        raise ValueError("Recomputed response profiles must be finite nonempty gene vectors.")
    reference_nodes = reference_table = None
    records = {}
    for checkpoint in checkpoints:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        row = saved["state_dict"]["model.effect_row"].numpy()
        table = saved["state_dict"]["model.effect_table"].double().numpy()
        if row.ndim != 1 or not np.issubdtype(row.dtype, np.integer) or np.any(row < -1):
            raise ValueError(f"{checkpoint}: effect_row must be a one-dimensional integer lookup.")
        nodes = np.flatnonzero(row >= 0)
        if set(nodes.tolist()) != train_nodes:
            raise ValueError(
                f"{checkpoint}: response-table nodes must be exactly the training set."
            )
        if not np.array_equal(np.sort(row[nodes]), np.arange(len(train_nodes))):
            raise ValueError(
                f"{checkpoint}: effect_row must map training nodes bijectively to rows."
            )
        table_nodes = nodes[np.argsort(row[nodes])]
        if table.shape != expected.shape or not np.isfinite(table).all():
            raise ValueError(
                f"{checkpoint}: response table has an invalid shape or nonfinite values."
            )
        aligned = np.stack([recomputed_by_node[int(node)] for node in table_nodes])
        difference = float(np.max(np.abs(aligned - table)))
        if difference > tolerance:
            raise ValueError(
                f"{checkpoint}: response table differs from recomputation by {difference}, "
                f"exceeding tolerance {tolerance}."
            )
        if reference_nodes is None:
            reference_nodes, reference_table = table_nodes.copy(), table.copy()
        elif not (
            np.array_equal(reference_nodes, table_nodes) and np.array_equal(reference_table, table)
        ):
            raise ValueError(
                f"{checkpoint}: response-table identities or values differ across checkpoints."
            )
        records[checkpoint] = {
            "checkpoint_sha256": _sha256(checkpoint),
            "response_table_rows": int(len(table_nodes)),
            "response_table_max_abs_difference_from_recomputation": difference,
            "response_table_tolerance": tolerance,
        }
    return records


def _cell_keys(dataset) -> pd.DataFrame:
    """Index a released dataset's perturbed cells by condition and batch.

    Args:
        dataset: Upstream ``PerturbDataset`` without appended control cells.

    Returns:
        pd.DataFrame: Condition, batch and dataset row of every cell.
    """
    import pandas as pd

    names = dataset.condition_names.astype(str).to_numpy()
    return pd.DataFrame(
        {
            "condition": [name.split("_")[1] for name in names],
            "batch": dataset.treatment_cell_batches.astype(str).to_numpy(),
            "row": np.arange(len(names)),
        }
    )


@torch.no_grad()
def _group_predictions(model, dataset, rows: np.ndarray, batch_size: int) -> np.ndarray:
    """Predict once per group from the upstream inputs of one representative cell.

    Args:
        model: Restored upstream ``PertPredictor`` in evaluation mode.
        dataset: Upstream dataset supplying control, perturbation and embedding inputs.
        rows (np.ndarray): Representative dataset row of each group.
        batch_size (int): Groups per forward pass.

    Returns:
        np.ndarray: Predicted expression [groups, genes] in float64.
    """
    outputs = []
    for start in range(0, len(rows), batch_size):
        items = [dataset[int(row)] for row in rows[start : start + batch_size]]
        control = torch.stack([item[1] for item in items])
        embedding = torch.stack([item[2] for item in items])
        perturbations = [item[4] for item in items]
        outputs.append(model(control, perturbations, embedding).double().cpu())
    return torch.cat(outputs).numpy()


def _cell_predictions(evaluate, model, dataset, rows: np.ndarray, collate_fn) -> np.ndarray:
    """Predict cells through the released evaluation loop.

    Args:
        evaluate: Upstream ``src.evaluation.evaluate``.
        model: Restored upstream ``PertPredictor`` in evaluation mode.
        dataset: Upstream dataset.
        rows (np.ndarray): Dataset rows to predict, in order.
        collate_fn: Upstream batch collation.

    Returns:
        np.ndarray: Predicted expression [cells, genes].
    """
    loader = DataLoader(
        Subset(dataset, rows.tolist()), batch_size=64, shuffle=False, collate_fn=collate_fn
    )
    return evaluate(loader, model)["pred"].astype(np.float64)


def main() -> None:
    """Restore checkpoints, check identities and write grouped predictions.

    Returns:
        None: Write prediction files and a JSON replay record per checkpoint.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.settings.read_text())
    arguments = SimpleNamespace(**payload)
    arguments.checkpoints = [Path(value) for value in arguments.checkpoints]
    arguments.prepared, arguments.output = Path(arguments.prepared), Path(arguments.output)
    import pandas as pd
    from src.data.datamodule import PertDataModule, collate_fn
    from src.data.graphmodule import GSPGraph
    from src.evaluation import evaluate
    from src.metrics import compute_metrics
    from src.models.adapert import compute_effects
    from src.predictor import PertPredictor

    device = arguments.device
    prepared = arguments.prepared
    perturbations = pd.read_parquet(prepared / "perturbations.parquet")
    groups = pd.read_parquet(prepared / "groups.parquet")
    groups["condition"] = perturbations["condition"].to_numpy()[groups["perturbation_index"]]
    pert_controls = np.load(prepared / "perturbation_controls.npy")
    genes = json.loads((prepared / "genes.json").read_text())

    first = torch.load(arguments.checkpoints[0], map_location="cpu", weights_only=False)
    datamodule = PertDataModule(**{**first["hyper_parameters"]["data_args"], "mask_degs": None})
    datamodule.prepare_data()
    datamodule.setup()
    if list(datamodule.adata.var_names.astype(str)) != genes:
        raise ValueError("Upstream gene order differs from the prepared panel.")
    graph = GSPGraph(gene2id=datamodule.gene2id)
    node_ids, recomputed = compute_effects(datamodule)
    recomputed_by_node = dict(zip(node_ids.tolist(), recomputed.double().numpy(), strict=True))
    train_nodes = set(perturbations.loc[perturbations["split"] == "train", "node_id"])
    qualified = _qualify_response_tables(
        arguments.checkpoints, recomputed_by_node, train_nodes, arguments.tolerance
    )
    datasets = {
        "train": datamodule.train_data,
        "val": datamodule.val_data,
        "test": datamodule.test_data,
    }
    keys = {name: _cell_keys(dataset) for name, dataset in datasets.items()}
    keys["train"] = keys["train"][keys["train"]["condition"] != "ctrl"]
    representatives, members = {}, {}
    for name in ("train", "val", "test"):
        split_groups = groups[groups["split"] == name].reset_index()
        merged = split_groups.merge(keys[name], on=["condition", "batch"], how="left")
        if merged["row"].isna().any():
            raise ValueError(f"Prepared {name} groups lack upstream cells.")
        counts = merged.groupby("index").size()
        if not np.array_equal(
            counts.loc[split_groups["index"]].to_numpy(), split_groups["n_cells"]
        ):
            raise ValueError(f"Prepared {name} group counts differ from upstream cells.")
        representatives[name] = (
            merged.groupby("index", sort=False)["row"]
            .first()
            .loc[split_groups["index"]]
            .to_numpy(dtype=np.int64)
        )
        members[name] = (split_groups, merged)

    rng = np.random.default_rng(arguments.seed)
    training_rows = np.sort(
        rng.choice(keys["train"]["row"].to_numpy(), arguments.training_check_cells, replace=False)
    )
    for checkpoint in arguments.checkpoints:
        started = time.perf_counter()
        if _sha256(checkpoint) != qualified[checkpoint]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after response-table qualification: {checkpoint}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        hparams = saved["hyper_parameters"]
        for key in ("input_dim", "p_emb_dim", "adata_output_dim"):
            if getattr(datamodule, key) != hparams[key]:
                raise ValueError(f"Checkpoint {key} differs from the data.")
        model = PertPredictor.load_from_checkpoint(
            str(checkpoint), map_location="cpu", graph=graph, strict=True
        ).to(device)
        model.eval()

        checks = {}
        for name, rows in (("train", training_rows), ("val", keys["val"]["row"].to_numpy())):
            cells = _cell_predictions(evaluate, model, datasets[name], rows, collate_fn)
            split_groups, merged = members[name]
            grouped = _group_predictions(model, datasets[name], representatives[name], 512)
            position = pd.Series(np.arange(len(split_groups)), index=split_groups["index"])
            cell_group = merged.set_index("row").loc[rows, "index"].to_numpy()
            difference = np.abs(cells - grouped[position.loc[cell_group].to_numpy()])
            checks[name] = {"cells": int(len(rows)), "max_abs_difference": float(difference.max())}
        if max(check["max_abs_difference"] for check in checks.values()) > arguments.tolerance:
            raise ValueError(f"Cell-level and grouped inference disagree: {checks}")
        val_results = evaluate(datamodule.val_dataloader(), model)
        upstream_val_metrics = compute_metrics(val_results, datamodule.adata)

        seed_name = checkpoint.stem.split("-")[-1]
        destination = arguments.output / seed_name
        destination.mkdir(parents=True, exist_ok=False)
        for name in ("val", "test"):
            split_groups, _ = members[name]
            grouped = _group_predictions(model, datasets[name], representatives[name], 512)
            indices = perturbations.index[perturbations["split"] == name].to_numpy()
            weights = (
                split_groups["n_cells"].to_numpy()
                / perturbations["n_cells"].to_numpy()[split_groups["perturbation_index"]]
            )
            mean_expression = np.zeros((len(perturbations), grouped.shape[1]))
            np.add.at(
                mean_expression,
                split_groups["perturbation_index"].to_numpy(),
                weights[:, None] * grouped,
            )
            change = mean_expression[indices] - pert_controls[indices]
            np.savez(destination / f"{name}.npz", perturbation_index=indices, mean_change=change)
            np.save(destination / f"{name}_group_expression.npy", grouped.astype(np.float32))
        record = {
            "replayed_at_utc": datetime.now(UTC).isoformat(),
            "checkpoint": str(checkpoint),
            **qualified[checkpoint],
            "replay_source_sha256": _sha256(Path(__file__)),
            "hyper_parameters": hparams,
            "device": device,
            "strict_restore": True,
            "inference_equivalence": checks,
            "inference_tolerance": arguments.tolerance,
            "training_check_seed": arguments.seed,
            "upstream_validation_metrics": upstream_val_metrics,
            "seconds": time.perf_counter() - started,
        }
        (destination / "replay.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
        print(json.dumps(record, default=str), flush=True)
    summary = {
        "checkpoints": [path.name for path in arguments.checkpoints],
        "response_tables_identical": True,
    }
    (arguments.output / "replay_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
