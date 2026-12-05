"""Select a global residual scale using complete fitting-domain prediction grids."""

import json
from pathlib import Path
from typing import Annotated, Self

import numpy as np
from pydantic import Field, model_validator
from threadpoolctl import threadpool_limits
import torch

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.graphs.prism_controls import SignalingControlSettings, controlled_signaling_data
from graphperturb.models.prism_signaling import make_matched_model
from graphperturb.metrics.prism_graph_metrics import squared_score
from graphperturb.training.prism_signaling import (
    fold_indices,
    predict_residual,
    prepare_partition,
    save_partition,
    source_lock,
    train_candidate,
)
from graphperturb.metrics.prism_graph_artifacts import prediction_artifacts
from graphperturb.training.prism_graph_settings import ContextRunSettings, NeuralSelectionSettings
from graphperturb.utils.array_io import load_arrays, sha256, write_csv, write_json
from graphperturb.utils.validation import StrictModel


class ResidualShrinkageSettings(StrictModel):
    """Require a complete declared scale grid including the mean and original model."""

    scales: Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=2)] = [
        0.0, 0.1, 0.25, 0.5, 0.75, 1.0
    ]
    selection: str = "Mean inner-fold MSE; ties prefer fewer epochs, smaller rate, then smaller scale."

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        """Keep distinct scales and both reference endpoints.

        Returns:
            Self: An explicit ordered grid without response-selected omissions.
        """
        if (
            self.scales != sorted(set(self.scales))
            or 0.0 not in self.scales
            or 1.0 not in self.scales
        ):
            raise ValueError("Residual scales must be sorted, distinct and include zero and one.")
        return self


def select_shrunken_candidate(
    rows: list[dict], rates: list[float], epochs: list[int], scales: list[float], folds: int
) -> tuple[dict, list[dict]]:
    """Select one rate, epoch and residual scale with equal weight per inner fold.

    Args:
        rows (list[dict]): Complete scores for one architecture arm's inner candidates.
        rates (list[float]): Declared learning-rate grid.
        epochs (list[int]): Declared saved epochs, including initialization.
        scales (list[float]): Declared post-fit residual scales.
        folds (int): Number of fixed fitting-domain folds.

    Returns:
        tuple[dict, list[dict]]: Locked choice and complete aggregate candidate scores.
    """
    expected = {(lr, e, s, f) for lr in rates for e in epochs for s in scales for f in range(folds)}
    actual = [(r["learning_rate"], r["epoch"], r["scale"], r["fold"]) for r in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Residual selection needs every candidate and fitting fold exactly once.")
    aggregates = []
    for lr in rates:
        for epoch in epochs:
            for scale in scales:
                scores = [
                    r["inner_mse"]
                    for r in rows
                    if (r["learning_rate"] == lr and r["epoch"] == epoch and r["scale"] == scale)
                ]
                if not np.isfinite(scores).all():
                    raise ValueError("Residual selection requires finite inner scores.")
                aggregates.append(
                    dict(
                        learning_rate=lr,
                        epoch=epoch,
                        scale=scale,
                        mean_inner_equal_drug_mse=float(np.mean(scores)),
                        fold_mse=scores,
                    )
                )
    choice = min(
        aggregates,
        key=lambda r: (r["mean_inner_equal_drug_mse"], r["epoch"], r["learning_rate"], r["scale"]),
    )
    return choice, aggregates


def fit_residual_shrinkage(
    dataset: Path,
    source: Path,
    verification: Path,
    output: Path,
    settings: ResidualShrinkageSettings,
) -> None:
    """Reuse verified inner predictions, lock scale choices and refit selected models.

    Args:
        dataset (Path): Immutable frozen benchmark directory.
        source (Path): Complete neural study containing all inner prediction snapshots.
        verification (Path): Independent verification directory for the source study.
        output (Path): Fresh derived run outside all immutable inputs.
        settings (ResidualShrinkageSettings): Fixed scale grid and documented selection rule.

    Returns:
        None: Save all selected refits, predictions and exact checkpoint-replay checks.
    """
    dataset, source, output = dataset.resolve(), source.resolve(), output.resolve()
    if output.exists() or any(
        output.is_relative_to(p) or p.is_relative_to(output) for p in (dataset, source)
    ):
        raise ValueError("Use a fresh residual run outside source artifacts and immutable data.")
    status = json.loads((source / "status.json").read_text())
    checked = json.loads((verification / "verification.json").read_text())
    if (
        status["status"] != "completed"
        or checked["status"] != "passed"
        or status["holdout_scored"]
        or checked["holdout_scored"]
        or checked["selection_lock_sha256"] != sha256(source / "selection_lock.json")
    ):
        raise ValueError("Require the complete independently verified source comparison.")
    lock = json.loads((source / "protocol_lock.json").read_text())
    archive = (source / "source_snapshot").resolve()
    for name, digest in lock["code"].items():
        path = (archive / name).resolve()
        if not path.is_relative_to(archive) or sha256(path) != digest:
            raise ValueError("Verified upstream source archive changed.")
    plan = NeuralSelectionSettings.model_validate(lock["plan"]).model_dump()
    config = ContextRunSettings.model_validate(lock["resolved_model_config"]).model_dump()
    if sha256(dataset / "manifest.json") != lock["dataset_manifest_sha256"]:
        raise ValueError("Residual selection cannot change the frozen dataset.")
    controls = (
        SignalingControlSettings.model_validate(lock["input_controls"])
        if "input_controls" in lock and lock["input_controls"] is not None
        else None
    )
    data, _ = controlled_signaling_data(
        Benchmark(dataset, expected=config["expected_counts"]), controls
    )
    output.mkdir(parents=True)
    source_lock(
        output, data, {**plan, "residual_shrinkage": settings.model_dump()}, config, controls
    )
    write_json(
        output / "source_reference.json",
        dict(
            source_run=str(source),
            source_selection_lock_sha256=sha256(source / "selection_lock.json"),
            verification_sha256=sha256(verification / "verification.json"),
            source_outer_results_previously_inspected=True,
            holdout_scored=False,
        ),
    )
    write_json(
        output / "status.json", dict(status="selecting_fitting_only_scales", holdout_scored=False)
    )
    try:
        choices, all_aggregates, scored = {}, [], []
        original_rows = json.loads((source / "inner_fold_results.json").read_text())
        original_scores = {
            (r["arm"], r["fold"], r["learning_rate"], r["epoch"]): r["query_equal_drug_mse"]
            for r in original_rows
        }
        if len(original_scores) != len(original_rows):
            raise ValueError("Upstream inner score table contains duplicate candidate keys.")
        prediction_sources = {}
        for arm in plan["arms"]:
            arm_rows = []
            for fold, (train, query) in enumerate(fold_indices(data, plan["inner_folds"])):
                prepared = prepare_partition(data, config, train, query, controls=controls)
                for index, lr in enumerate(plan["learning_rates"]):
                    p = (
                        source
                        / "inner"
                        / f"fold_{fold}"
                        / arm
                        / f"lr_{index}"
                        / "query_predictions.npz"
                    )
                    arrays = load_arrays(p)
                    prediction_sources[str(p.relative_to(source))] = sha256(p)
                    if (
                        not np.array_equal(arrays["query_indices"], query)
                        or not np.array_equal(arrays["drug_indices"], data.drug_indices)
                        or not np.array_equal(arrays["epochs"], plan["evaluation_epochs"])
                        or arrays["prediction"].shape
                        != (len(plan["evaluation_epochs"]), len(query), len(data.drug_indices))
                    ):
                        raise ValueError("Source prediction snapshots differ from the fixed axes.")
                    if not np.isfinite(arrays["prediction"]).all():
                        raise ValueError("Every saved inner prediction must be finite.")
                    for epoch, prediction in zip(
                        arrays["epochs"], arrays["prediction"], strict=True
                    ):
                        for scale in settings.scales:
                            shrunken = prepared["means"][None] + scale * (
                                prediction - prepared["means"][None]
                            )
                            score = squared_score(
                                prepared["query_y"], shrunken, prepared["query_mask"]
                            )
                            if scale == 1.0 and not np.isclose(
                                score,
                                original_scores[(arm, fold, lr, int(epoch))],
                                atol=1e-12,
                                rtol=0,
                            ):
                                raise ValueError(
                                    "Cached inner predictions no longer replay verified scores."
                                )
                            arm_rows.append(
                                dict(
                                    arm=arm,
                                    fold=fold,
                                    learning_rate=lr,
                                    epoch=int(epoch),
                                    scale=scale,
                                    inner_mse=score,
                                )
                            )
            choices[arm], aggregates = select_shrunken_candidate(
                arm_rows,
                plan["learning_rates"],
                plan["evaluation_epochs"],
                settings.scales,
                plan["inner_folds"],
            )
            all_aggregates.extend(dict(arm=arm, **row) for row in aggregates)
            scored.extend(arm_rows)
        write_json(output / "input_prediction_sources.json", prediction_sources)
        write_csv(output / "inner_scale_scores.csv", scored)
        write_json(output / "inner_aggregate_scores.json", all_aggregates)
        write_json(
            output / "selection_lock.json",
            dict(
                choices=choices,
                rule=settings.selection,
                selection_uses_only_fitting_domain=True,
                outer_labels_requested_before_lock=False,
                holdout_scored=False,
            ),
        )
        digest = sha256(output / "selection_lock.json")
        write_json(
            output / "status.json", dict(status="refitting_locked_choices", holdout_scored=False)
        )
        prepared = prepare_partition(
            data, config, data.fit, data.validation, outer=True, controls=controls
        )
        save_partition(output / "partitions/outer_refit", prepared, data)
        reports = []
        with threadpool_limits(limits=config["threads"]):
            torch.set_num_threads(config["threads"])
            torch.use_deterministic_algorithms(True)
            for arm, choice in choices.items():
                directory = output / "outer" / arm
                model, inputs, _, details = train_candidate(
                    data,
                    prepared,
                    config,
                    arm,
                    choice["learning_rate"],
                    choice["epoch"],
                    [e for e in plan["evaluation_epochs"] if e <= choice["epoch"]],
                    directory,
                )
                residual, _ = predict_residual(model, inputs, "query", config["batch_cells"])
                state = torch.load(
                    directory / "final_checkpoint.pt", map_location="cpu", weights_only=False
                )
                restored = make_matched_model(
                    len(data.nodes),
                    data.relations,
                    prepared["train_context"].shape[1],
                    data.fingerprints.shape[1],
                    config,
                    arm,
                )
                restored.load_state_dict(state["state_dict"])
                replay, _ = predict_residual(restored, inputs, "query", config["batch_cells"])
                if (
                    not np.array_equal(replay, residual)
                    or sha256(output / "selection_lock.json") != digest
                ):
                    raise ValueError("Checkpoint replay or locked scale choice changed.")
                prediction = prepared["means"][None] + choice["scale"] * residual.astype(np.float64)
                report = prediction_artifacts(directory, data, prediction, prepared["means"])
                report.update(
                    arm=arm,
                    selected_epoch=choice["epoch"],
                    selected_learning_rate=choice["learning_rate"],
                    selected_scale=choice["scale"],
                    inner_mean_mse=choice["mean_inner_equal_drug_mse"],
                    trainable_parameters=details["trainable_parameters"],
                    checkpoint_replayed_bitwise=True,
                    selection_lock_sha256=digest,
                )
                write_json(directory / "shrinkage.json", choice)
                write_json(directory / "metrics.json", report)
                reports.append(report)
        write_json(
            output / "results.json",
            dict(
                status="completed",
                results=reports,
                selection_lock_sha256=digest,
                all_checkpoints_replayed_bitwise=True,
                holdout_scored=False,
            ),
        )
        write_json(output / "status.json", dict(status="completed", holdout_scored=False))
    except Exception as error:
        write_json(
            output / "status.json", dict(status="failed", error=str(error), holdout_scored=False)
        )
        raise
