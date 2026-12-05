"""Select contextual graph models inside the fitting domain before a locked validation refit."""

from __future__ import annotations

import copy
import json
import shutil
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from graphperturb.features.prism_expression import ExpressionTransform, drug_means
from graphperturb.graphs.prism_controls import (
    SignalingControlSettings,
    controlled_signaling_data,
    expression_derangement,
)
from graphperturb.metrics.prism_graph_artifacts import prediction_artifacts
from graphperturb.metrics.prism_graph_diagnostics import gradient_groups, residual_structure
from graphperturb.metrics.prism_graph_metrics import squared_score
from graphperturb.models.prism_signaling import make_matched_model
from graphperturb.training.prism_graph_settings import (
    BudgetExceededError,
    ContextRunSettings,
    NeuralSelectionSettings,
)
from graphperturb.utils.array_io import sha256, write_csv, write_json
from graphperturb.utils.paths import PROJECT_ROOT


def source_paths() -> list[Path]:
    """Locate the installed package sources consumed by the controlled comparison.

    Returns:
        list[Path]: Source files with repository-relative snapshot identities.
    """
    patterns = (
        "src/graphperturb/configuration/prism.py",
        "src/graphperturb/data_loaders/prism_graph*.py",
        "src/graphperturb/features/prism_expression.py",
        "src/graphperturb/graphs/prism_controls.py",
        "src/graphperturb/models/prism_signaling.py",
        "src/graphperturb/training/prism_*.py",
        "src/graphperturb/metrics/prism_graph*.py",
        "src/graphperturb/utils/array_io.py",
        "src/graphperturb/utils/validation.py",
    )
    return sorted({p for pattern in patterns for p in PROJECT_ROOT.glob(pattern)})


def source_lock(
    output: Path | str,
    data: Any,
    plan: dict[str, Any],
    config: dict[str, Any],
    controls: SignalingControlSettings | None = None,
) -> None:
    """Record exact sources, dataset identity, and settings before any training.

    Args:
        output (Path): New run directory.
        data (Benchmark): Validated frozen dataset.
        plan (dict): Validated fitting-domain selection plan.
        config (dict): Validated common model settings.
        controls (SignalingControlSettings | None): Explicit response-blind input controls.

    Returns:
        None: Save package-relative source snapshots and a protocol lock.
    """
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    sources = source_paths()
    for path in sources:
        target = snapshot / path.relative_to(PROJECT_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        output / "protocol_lock.json",
        {
            "plan": plan,
            "resolved_model_config": config,
            "input_controls": None if controls is None else controls.model_dump(),
            "dataset_manifest_sha256": sha256(data.root / "manifest.json"),
            "split_reference_sha256": sha256(data.root / "data/split_references.json"),
            "fit_indices": data.fit.tolist(),
            "validation_indices": data.validation.tolist(),
            "drug_indices": data.drug_indices.tolist(),
            "code": {str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in sources},
            "environment": {
                name: version(name) for name in ("numpy", "scipy", "scikit-learn", "torch")
            },
            "holdout_scored": False,
        },
    )


def fold_indices(data: Any, folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split fitting cells into tissue-disjoint inner training and query folds.

    Args:
        data (Benchmark): Frozen fitting cell indices and tissue labels.
        folds (int): Number of inner folds.

    Returns:
        list[tuple[np.ndarray, np.ndarray]]: Training and query cell-axis indices per fold.
    """
    result = []
    for train, query in GroupKFold(folds).split(data.fit, groups=data.groups[data.fit]):
        train, query = data.fit[train], data.fit[query]
        if set(data.groups[train]) & set(data.groups[query]):
            raise ValueError("Inner tissue groups overlap.")
        result.append((train, query))
    return result


def prepare_partition(
    data: Any,
    config: dict[str, Any],
    train: np.ndarray,
    query: np.ndarray,
    outer: bool = False,
    controls: SignalingControlSettings | None = None,
) -> dict[str, Any]:
    """Fit gene selection, scaling, PCA, and drug means on this partition's training cells.

    Args:
        data (Benchmark): Frozen feature, graph, and response arrays.
        config (dict[str, Any]): Shared expression settings.
        train (np.ndarray): Cell-axis indices used to fit transforms and models.
        query (np.ndarray): Cell-axis indices for inner selection or final scoring.
        outer (bool): Require the full frozen fitting and development-validation split.
        controls (SignalingControlSettings | None): Optional expression alignment control.

    Returns:
        dict[str, Any]: Fitted transforms, aligned feature arrays, cell indices, and
            training responses. Query responses are present only for fitting-domain selection.
    """
    train, query = np.asarray(train), np.asarray(query)
    if (
        not len(train)
        or not len(query)
        or len(set(train)) != len(train)
        or len(set(query)) != len(query)
    ):
        raise ValueError("Partition IDs must be nonempty and unique.")
    if not set(train).issubset(set(data.fit)) or set(train) & set(query):
        raise ValueError("Partition must train within the fixed fitting domain without overlap.")
    if outer:
        if not np.array_equal(train, data.fit) or not np.array_equal(query, data.validation):
            raise ValueError("Outer refit must use the exact existing reference.")
    elif not set(query).issubset(set(data.fit)):
        raise ValueError("Inner query cells must remain in the fitting domain.")
    y, mask = data.labels("fit")
    positions = {int(index): i for i, index in enumerate(data.fit)}
    train_positions = np.asarray([positions[int(i)] for i in train])
    train_y, train_mask = y[train_positions], mask[train_positions]
    means = drug_means(train_y, train_mask)
    transform = ExpressionTransform(config["context_genes"], config["context_components"]).fit(
        data.expression[train]
    )
    mean, scale = data.node_expression[train].mean(0), data.node_expression[train].std(0)
    scale[scale < np.finfo(np.float32).eps] = 1
    result = {
        "train": train,
        "query": query,
        "transform": transform,
        "node_mean": mean,
        "node_scale": scale,
        "means": means,
        "train_y": train_y,
        "train_mask": train_mask,
        "train_node": ((data.node_expression[train] - mean) / scale).astype(np.float32),
        "query_node": ((data.node_expression[query] - mean) / scale).astype(np.float32),
        "train_context": transform.context(data.expression[train]),
        "query_context": transform.context(data.expression[query]),
        "outer": outer,
    }
    if outer:
        result.update(query_y=None, query_mask=None)
    else:
        query_positions = np.asarray([positions[int(i)] for i in query])
        result.update(query_y=y[query_positions], query_mask=mask[query_positions])
    if controls is not None:
        for role, indices in (("train", train), ("query", query)):
            permutation = (
                expression_derangement(indices, controls.seed, role)
                if controls.expression == "permuted"
                else np.arange(len(indices))
            )
            # Move both expression views together and leave response rows in place.
            result[f"{role}_node"] = result[f"{role}_node"][permutation]
            result[f"{role}_context"] = result[f"{role}_context"][permutation]
            result[f"{role}_feature_source_indices"] = indices[permutation]
    return result


def save_partition(directory: Path | str, prepared: dict[str, Any], data: Any) -> None:
    """Save partition identities and fitted preprocessing for replay.

    Args:
        directory (Path | str): Fresh partition output directory.
        prepared (dict[str, Any]): Partition from ``prepare_partition``.
        data (Benchmark): Frozen cell and treatment IDs and tissue labels.

    Returns:
        None: Write the expression transform, partition arrays, and split metadata.
    """
    directory.mkdir(parents=True)
    prepared["transform"].save(directory / "expression_transform.npz")
    np.savez_compressed(
        directory / "partition_arrays.npz",
        train_indices=prepared["train"],
        query_indices=prepared["query"],
        node_mean=prepared["node_mean"],
        node_scale=prepared["node_scale"],
        fit_drug_means=prepared["means"],
        train_y=prepared["train_y"],
        train_mask=prepared["train_mask"],
        **(
            {}
            if prepared["outer"]
            else {"query_y": prepared["query_y"], "query_mask": prepared["query_mask"]}
        ),
        **{
            key: prepared[key]
            for key in ("train_feature_source_indices", "query_feature_source_indices")
            if key in prepared
        },
    )
    write_json(
        directory / "ids.json",
        {
            "train_indices": prepared["train"].tolist(),
            "query_indices": prepared["query"].tolist(),
            "train_depmap_ids": [data.cells[i]["depmap_id"] for i in prepared["train"]],
            "query_depmap_ids": [data.cells[i]["depmap_id"] for i in prepared["query"]],
            "train_tissues": sorted(set(data.groups[prepared["train"]])),
            "query_tissues": sorted(set(data.groups[prepared["query"]])),
            "drug_indices": data.drug_indices.tolist(),
            "outer_refit": prepared["outer"],
            "query_labels_present_for_inner_scoring": not prepared["outer"],
            "query_labels_used_in_optimization": False,
            "holdout_scored": False,
        },
    )


def model_inputs(data: Any, prepared: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Convert prepared expression, drug features, and graph arrays to CPU tensors.

    Args:
        data (Benchmark): Frozen fingerprints, target weights, and typed edges.
        prepared (dict[str, Any]): Scaled node expression and PCA scores for both partitions.

    Returns:
        dict[str, torch.Tensor]: Partition-specific expression tensors and shared graph
            and drug tensors in the frozen axis order.
    """
    result = {
        key: torch.as_tensor(prepared[key])
        for key in ("train_node", "query_node", "train_context", "query_context")
    }
    result.update(
        fp=torch.as_tensor(data.fingerprints[data.drug_indices]),
        pool=torch.as_tensor(data.target_pool()),
        edges=torch.as_tensor(data.edge_index),
        types=torch.as_tensor(data.edge_type),
    )
    return result


@torch.no_grad()
def predict_residual(model: Any, inputs: Any, role: str, batch_size: int) -> Any:
    """Predict residuals in cell batches and aggregate gate statistics by cell count.

    Args:
        model (BiologicalRegressor): Fitted residual predictor.
        inputs (dict[str, torch.Tensor]): Aligned tensors from ``model_inputs``.
        role (str): Either ``train`` or ``query``.
        batch_size (int): Maximum number of cells encoded at once.

    Returns:
        tuple[np.ndarray, list[float] | None]: Cell-by-treatment residuals and optional
            gate mean, mean batch variance, and saturation fraction.
    """
    model.eval()
    predictions, gate_rows, weights = [], [], []
    node, context = inputs[f"{role}_node"], inputs[f"{role}_context"]
    for start in range(0, len(node), batch_size):
        result, _, gates = model(
            node[start : start + batch_size],
            context[start : start + batch_size],
            inputs["fp"],
            inputs["pool"],
            inputs["edges"],
            inputs["types"],
        )
        predictions.append(result.numpy().astype(np.float64))
        if gates is not None:
            gate_rows.append(gates.numpy().astype(np.float64))
            weights.append(len(result))
    if not predictions:
        raise ValueError("Prediction query must be nonempty.")
    # Weight by the number of cells in each batch. The variance summary averages
    # within-batch variances.
    gate_summary = np.average(gate_rows, axis=0, weights=weights).tolist() if gate_rows else None
    return np.concatenate(predictions), gate_summary


def train_candidate(
    data: Any,
    prepared: dict[str, Any],
    config: dict[str, Any],
    arm: str,
    learning_rate: float,
    epochs: int,
    evaluation_epochs: list[int],
    directory: Path | str,
    study_deadline: float | None = None,
) -> Any:
    """Fit one candidate with masked, drug-balanced loss on training responses.

    Args:
        data (Benchmark): Frozen graph, drug features, and cell and treatment axes.
        prepared (dict[str, Any]): Fitting and query arrays from ``prepare_partition``.
        config (dict[str, Any]): Shared model and optimizer settings.
        arm (str): Model variant to fit.
        learning_rate (float): AdamW learning rate for this candidate.
        epochs (int): Number of training epochs.
        evaluation_epochs (list[int]): Epochs at which fitted states and metrics are saved.
        directory (Path | str): Fresh directory for this candidate's checkpoints and metrics.
        study_deadline (float | None): Monotonic deadline for the full comparison, if bounded.

    Returns:
        tuple: Fitted model, input tensors, evaluation history, and runtime summary.
    """
    if directory.exists():
        raise FileExistsError(f"Candidate outputs are immutable: {directory}")
    directory.mkdir(parents=True)
    started = time.monotonic()
    write_json(directory / "status.json", {"status": "running", "holdout_scored": False})
    try:
        inputs = model_inputs(data, prepared)
        model = make_matched_model(
            len(data.nodes),
            data.relations,
            prepared["train_context"].shape[1],
            data.fingerprints.shape[1],
            config,
            arm,
        )
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=learning_rate,
            weight_decay=config["weight_decay"],
        )
        residual = torch.as_tensor(
            np.where(
                prepared["train_mask"], prepared["train_y"] - prepared["means"][None], 0
            ).astype(np.float32)
        )
        observed = torch.as_tensor(prepared["train_mask"])
        # Inverse observation counts balance treatment weights across the fitting set.
        weight = torch.as_tensor((1 / prepared["train_mask"].sum(0)).astype(np.float32))
        rng, steps = np.random.default_rng(config["seed"]), 0
        history, predictions, gradients = [], [], []
        train_seconds, evaluation_seconds = 0.0, 0.0

        def check_budget() -> None:
            """Raise if the candidate or full comparison exceeds its time cap.

            Returns:
                None: Continue when the elapsed time is within both configured limits.
            """
            if (
                config["fit_wall_limit_seconds"] is not None
                and time.monotonic() - started > config["fit_wall_limit_seconds"]
            ):
                raise BudgetExceededError(
                    "Fit exceeded the declared wall-time cap; no completed comparison."
                )
            if study_deadline is not None and time.monotonic() > study_deadline:
                raise BudgetExceededError(
                    "Study exceeded its declared wall-time cap; no completed comparison."
                )

        def snapshot(epoch: int) -> None:
            """Record a checkpoint and metrics for the partitions permitted at this stage.

            Args:
                epoch (int): Completed epoch, with zero denoting initialization.

            Returns:
                None: Append metrics and save the model state for the scheduled epoch.
            """
            nonlocal evaluation_seconds
            check_budget()
            tick = time.monotonic()
            train_prediction, train_gates = predict_residual(
                model, inputs, "train", config["batch_cells"]
            )
            row = {
                "epoch": epoch,
                "steps": steps,
                "exact_train_equal_drug_mse": squared_score(
                    prepared["train_y"],
                    train_prediction + prepared["means"][None],
                    prepared["train_mask"],
                ),
                "train_prediction_structure": residual_structure(train_prediction),
                "train_gate_batch_summary": train_gates,
            }
            if not prepared["outer"]:
                prediction, gates = predict_residual(model, inputs, "query", config["batch_cells"])
                row.update(
                    query_equal_drug_mse=squared_score(
                        prepared["query_y"],
                        prediction + prepared["means"][None],
                        prepared["query_mask"],
                    ),
                    query_prediction_structure=residual_structure(prediction),
                    query_gate_batch_summary=gates,
                )
                predictions.append(prediction + prepared["means"][None])
            history.append(row)
            torch.save(
                {
                    "state_dict": copy.deepcopy(model.state_dict()),
                    "arm": arm,
                    "epoch": epoch,
                    "learning_rate": learning_rate,
                    "seed": config["seed"],
                    "config": config,
                    "fit_drug_means": prepared["means"],
                    "train_indices": prepared["train"],
                    "dataset_manifest_sha256": sha256(data.root / "manifest.json"),
                },
                directory / f"checkpoint_epoch_{epoch:03d}.pt",
            )
            write_json(directory / "learning_curve.json", history)
            evaluation_seconds += time.monotonic() - tick

        snapshot(0)
        for epoch in range(1, epochs + 1):
            tick = time.monotonic()
            model.train()
            order = rng.permutation(len(prepared["train"]))
            for start in range(0, len(order), config["batch_cells"]):
                check_budget()
                positions = order[start : start + config["batch_cells"]]
                result, penalty, _ = model(
                    inputs["train_node"][positions],
                    inputs["train_context"][positions],
                    inputs["fp"],
                    inputs["pool"],
                    inputs["edges"],
                    inputs["types"],
                )
                w = observed[positions] * weight[None]
                loss = ((result - residual[positions]).square() * w).sum() / w.sum() + config[
                    "gate_penalty"
                ] * penalty
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if steps in (0, 1, 2, 19, 99) or (
                    epoch == epochs and start + config["batch_cells"] >= len(order)
                ):
                    gradients.append(dict(step=steps + 1, **gradient_groups(model)))
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 5.0, error_if_nonfinite=True
                )
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite gradient norm.")
                optimizer.step()
                steps += 1
            train_seconds += time.monotonic() - tick
            if epoch in evaluation_epochs:
                snapshot(epoch)
                print(
                    f"{directory.name} {arm}: epoch {epoch}/{epochs}, steps {steps}"
                    + (
                        f", inner MSE {history[-1]['query_equal_drug_mse']:.6f}"
                        if not prepared["outer"]
                        else ""
                    ),
                    flush=True,
                )
        if epochs not in evaluation_epochs:
            raise ValueError("Final epoch must be retained.")
        if not prepared["outer"]:
            np.savez_compressed(
                directory / "query_predictions.npz",
                prediction=np.asarray(predictions),
                epochs=np.asarray([r["epoch"] for r in history]),
                query_indices=prepared["query"],
                drug_indices=data.drug_indices,
            )
        if gradients:
            write_csv(directory / "gradient_norms.csv", gradients)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "arm": arm,
                "epoch": epochs,
                "learning_rate": learning_rate,
                "seed": config["seed"],
                "config": config,
                "fit_drug_means": prepared["means"],
            },
            directory / "final_checkpoint.pt",
        )
        summary = {
            "status": "completed",
            "arm": arm,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "steps": steps,
            "training_seconds": train_seconds,
            "evaluation_seconds": evaluation_seconds,
            "snapshot_count": len(history),
            "seconds": time.monotonic() - started,
            "outer_refit": prepared["outer"],
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "holdout_scored": False,
        }
        write_json(directory / "fit_details.json", summary)
        write_json(directory / "status.json", {"status": "completed", "holdout_scored": False})
        return model, inputs, history, summary
    except Exception as error:
        write_json(
            directory / "status.json",
            {
                "status": "incomplete_budget"
                if isinstance(error, BudgetExceededError)
                else "failed",
                "error": str(error),
                "holdout_scored": False,
            },
        )
        raise


def select_candidates(
    rows: list[dict[str, Any]], arms: list[str], folds: int, rates: list[float], epochs: list[int]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select one learning rate and stopping epoch per arm using inner-fold MSE.

    Args:
        rows (list[dict[str, Any]]): Inner query scores for each fitted configuration.
        arms (list[str]): Model arms required in the search grid.
        folds (int): Number of expected inner folds per arm and configuration.
        rates (list[float]): Learning rates in the declared search grid.
        epochs (list[int]): Evaluation epochs in the declared search grid.

    Returns:
        tuple[dict[str, Any], list[dict[str, Any]]]: Per-arm selections and complete
            fold-averaged scores. Ties favor fewer epochs, then a lower learning rate.
    """
    expected = {
        (a, f, float(lr), int(e))
        for a in arms
        for f in range(folds)
        for lr in rates
        for e in epochs
    }
    actual = [(r["arm"], int(r["fold"]), float(r["learning_rate"]), int(r["epoch"])) for r in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete, duplicate or unexpected tuning grid; cannot select.")
    choices, aggregates = {}, []
    for arm in arms:
        candidates = []
        for lr in rates:
            for epoch in epochs:
                selected = [
                    r
                    for r in rows
                    if r["arm"] == arm and r["learning_rate"] == lr and r["epoch"] == epoch
                ]
                scores = [r["query_equal_drug_mse"] for r in selected]
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite inner score.")
                row = {
                    "arm": arm,
                    "learning_rate": lr,
                    "epoch": epoch,
                    "mean_inner_equal_drug_mse": float(np.mean(scores)),
                    "fold_mse": scores,
                }
                aggregates.append(row)
                candidates.append(row)
        choices[arm] = min(
            candidates,
            key=lambda r: (r["mean_inner_equal_drug_mse"], r["epoch"], r["learning_rate"]),
        )
    return choices, aggregates


def run_study(
    data: Any,
    plan: dict[str, Any],
    config: dict[str, Any],
    output: Path | str,
    calibration: Path | str | None = None,
    calibration_mode: bool = False,
    controls: SignalingControlSettings | None = None,
) -> Any:
    """Calibrate runtime or lock fitting-domain choices and score the frozen validation split.

    Args:
        data (Benchmark): Frozen dataset exposing fitting and development-validation labels.
        plan (dict[str, Any]): Dataset digest, candidate grid, and runtime limits.
        config (dict[str, Any]): Shared preprocessing, model, and training settings.
        output (Path | str): Fresh run directory outside the dataset.
        calibration (Path | str | None): Accepted calibration verified against the same
            settings and source files.
        calibration_mode (bool): Estimate runtime from one fitting fold and stop there.
        controls (SignalingControlSettings | None): Optional rewiring or expression control.

    Returns:
        dict[str, Any] | list[dict[str, Any]]: Runtime estimate in calibration mode,
            or one development-validation report per completed model arm.
    """
    config = ContextRunSettings.model_validate(config).model_dump()
    plan = NeuralSelectionSettings.model_validate(plan).model_dump()
    if config["fit_wall_limit_seconds"] is None:
        config["fit_wall_limit_seconds"] = plan["fit_wall_limit_seconds"]
    if config["seed"] != plan["seed"] or config["inner_folds"] != plan["inner_folds"]:
        raise ValueError("Common model and selection settings disagree on seed or folds.")
    if sha256(data.root / "manifest.json") != plan["dataset_manifest_sha256"]:
        raise ValueError("Unexpected dataset manifest.")
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(data.root) or data.root.is_relative_to(output):
        raise ValueError("Use a fresh run directory separate from immutable data.")
    output.mkdir(parents=True)
    source_lock(output, data, plan, config, controls)
    data, graph_report = controlled_signaling_data(data, controls)
    if controls is not None:
        write_json(output / "input_controls.json", graph_report)
        np.savez_compressed(
            output / "message_graph.npz", edge_index=data.edge_index, edge_type=data.edge_type
        )
    write_json(
        output / "status.json",
        {
            "status": "running_calibration" if calibration_mode else "running_inner_selection",
            "holdout_scored": False,
        },
    )
    started = time.monotonic()
    deadline = (
        None
        if plan["study_wall_limit_seconds"] is None
        else started + plan["study_wall_limit_seconds"]
    )
    try:
        folds = fold_indices(data, plan["inner_folds"])
        if calibration_mode:
            prepared = prepare_partition(data, config, *folds[0], controls=controls)
            save_partition(output / "partition", prepared, data)
            details = []
            for arm in plan["arms"]:
                _, _, _, summary = train_candidate(
                    data,
                    prepared,
                    config,
                    arm,
                    plan["learning_rates"][0],
                    plan["calibration_epochs"],
                    list(range(plan["calibration_epochs"] + 1)),
                    output / arm,
                    deadline,
                )
                details.append(summary)
            train_per_epoch = sum(
                r["training_seconds"] / plan["calibration_epochs"] for r in details
            )
            eval_per_snapshot = sum(r["evaluation_seconds"] / r["snapshot_count"] for r in details)
            inner_estimate = (
                (
                    train_per_epoch * plan["epochs"]
                    + eval_per_snapshot * len(plan["evaluation_epochs"])
                )
                * plan["inner_folds"]
                * len(plan["learning_rates"])
            )
            outer_estimate = (
                (
                    train_per_epoch * plan["epochs"]
                    + eval_per_snapshot * len(plan["evaluation_epochs"])
                )
                * len(data.fit)
                / len(prepared["train"])
            )
            estimate = (inner_estimate + outer_estimate) * plan["calibration_margin"]
            cost = {
                "status": "completed",
                "projected_inner_seconds": inner_estimate,
                "projected_maximum_outer_refit_seconds": outer_estimate,
                "projected_total_with_margin_seconds": estimate,
                "margin": plan["calibration_margin"],
                "accepted": plan["estimated_study_ceiling_seconds"] is None
                or estimate <= plan["estimated_study_ceiling_seconds"],
                "details": details,
                "outcomes_used_for_budget_decision": False,
                "warning": (
                    "Approximate extrapolation from first fitting-only fold; no GPU or paid"
                    " service."
                ),
                "holdout_scored": False,
            }
            write_json(output / "cost_estimate.json", cost)
            write_json(
                output / "status.json", {"status": "completed_calibration", "holdout_scored": False}
            )
            return cost

        calibration = Path(calibration)
        cost = json.loads((calibration / "cost_estimate.json").read_text())
        prior_lock = json.loads((calibration / "protocol_lock.json").read_text())
        if (
            not cost["accepted"]
            or prior_lock["plan"] != plan
            or prior_lock["resolved_model_config"] != config
            or prior_lock["input_controls"] != (None if controls is None else controls.model_dump())
        ):
            raise BudgetExceededError("Calibration did not accept this exact locked study.")
        current_sources = {str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in source_paths()}
        if set(prior_lock["code"]) != set(current_sources):
            raise ValueError("Calibration and training source inventories differ.")
        for name, digest in prior_lock["code"].items():
            if digest != current_sources[name]:
                raise ValueError("Training/preprocessing code changed after calibration.")
        write_json(output / "accepted_cost_estimate.json", cost)
        rows = []
        for fold, indices in enumerate(folds):
            prepared = prepare_partition(data, config, *indices, controls=controls)
            save_partition(output / "partitions" / f"fold_{fold}", prepared, data)
            for arm in plan["arms"]:
                for lr_index, lr in enumerate(plan["learning_rates"]):
                    directory = output / "inner" / f"fold_{fold}" / arm / f"lr_{lr_index}"
                    _, _, history, _ = train_candidate(
                        data,
                        prepared,
                        config,
                        arm,
                        lr,
                        plan["epochs"],
                        plan["evaluation_epochs"],
                        directory,
                        deadline,
                    )
                    rows.extend(dict(arm=arm, fold=fold, learning_rate=lr, **r) for r in history)
                    write_json(
                        output / "progress.json",
                        {
                            "completed_inner_fits": len(rows) // len(plan["evaluation_epochs"]),
                            "planned_inner_fits": len(plan["arms"])
                            * plan["inner_folds"]
                            * len(plan["learning_rates"]),
                            "last_fit": str(directory.relative_to(output)),
                            "holdout_scored": False,
                        },
                    )
        choices, aggregates = select_candidates(
            rows,
            plan["arms"],
            plan["inner_folds"],
            plan["learning_rates"],
            plan["evaluation_epochs"],
        )
        write_json(output / "inner_fold_results.json", rows)
        write_json(output / "inner_aggregate_results.json", aggregates)
        write_json(
            output / "selection_lock.json",
            {
                "choices": choices,
                "rule": plan["selection"],
                "selection_uses_only_fitting_domain": True,
                "outer_labels_requested_before_lock": False,
                "inner_results_sha256": sha256(output / "inner_fold_results.json"),
                "holdout_scored": False,
            },
        )
        lock_digest = sha256(output / "selection_lock.json")
        write_json(
            output / "status.json",
            {
                "status": "refitting_locked_choices",
                "selection_lock_sha256": lock_digest,
                "holdout_scored": False,
            },
        )
        prepared = prepare_partition(
            data, config, data.fit, data.validation, outer=True, controls=controls
        )
        save_partition(output / "partitions/outer_refit", prepared, data)
        results = []
        for arm in plan["arms"]:
            choice = choices[arm]
            epochs = choice["epoch"]
            schedule = [e for e in plan["evaluation_epochs"] if e <= epochs]
            directory = output / "outer" / arm
            model, inputs, _, summary = train_candidate(
                data,
                prepared,
                config,
                arm,
                choice["learning_rate"],
                epochs,
                schedule,
                directory,
                deadline,
            )
            prediction, _ = predict_residual(model, inputs, "query", config["batch_cells"])
            if sha256(output / "selection_lock.json") != lock_digest:
                raise ValueError("Selection lock changed during outer refits.")
            report = prediction_artifacts(
                directory, data, prediction + prepared["means"][None], prepared["means"]
            )
            report.update(
                arm=arm,
                selected_epoch=epochs,
                selected_learning_rate=choice["learning_rate"],
                inner_mean_mse=choice["mean_inner_equal_drug_mse"],
                trainable_parameters=summary["trainable_parameters"],
                outer_optimizer_steps=summary["steps"],
                selection_lock_sha256=lock_digest,
                uncertainty=(
                    "Single-seed development reference; no confirmatory generalization claim."
                ),
            )
            write_json(directory / "metrics.json", report)
            results.append(report)
            print(
                f"LOCKED OUTER {arm}: epoch {epochs}, MSE {report['mean_per_drug_mse']:.6f}",
                flush=True,
            )
        write_json(
            output / "results.json",
            {
                "status": "completed",
                "results": results,
                "seconds": time.monotonic() - started,
                "selection_lock_sha256": lock_digest,
                "completed_inner_fits": len(rows) // len(plan["evaluation_epochs"]),
                "expected_inner_fits": len(plan["arms"])
                * plan["inner_folds"]
                * len(plan["learning_rates"]),
                "holdout_scored": False,
                "scope": plan["scope"],
            },
        )
        write_json(output / "status.json", {"status": "completed", "holdout_scored": False})
        return results
    except Exception as error:
        write_json(
            output / "status.json",
            {
                "status": "incomplete_budget"
                if isinstance(error, BudgetExceededError)
                else "failed",
                "error": str(error),
                "holdout_scored": False,
            },
        )
        raise
