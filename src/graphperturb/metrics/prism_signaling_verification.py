"""Verify a completed contextual graph comparison against explicitly supplied baseline artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import Field, PositiveInt, model_validator
from threadpoolctl import threadpool_limits
import torch

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.graphs.prism_controls import SignalingControlSettings, controlled_signaling_data
from graphperturb.metrics.prism_graph_diagnostics import residual_structure
from graphperturb.metrics.prism_graph_metrics import metrics
from graphperturb.models.prism_signaling import make_matched_model
from graphperturb.metrics.prism_graph_metrics import squared_score
from graphperturb.training.prism_signaling import (
    fold_indices,
    model_inputs,
    predict_residual,
    prepare_partition,
    select_candidates,
)
from graphperturb.utils.array_io import load_arrays, sha256, write_csv, write_json
from graphperturb.utils.validation import StrictModel


class EvaluationSettings(StrictModel):
    """Declare the conditional cell-bootstrap settings used by saved-prediction evaluation."""

    repetitions: PositiveInt
    seed: Annotated[int, Field(ge=0)]
    contrasts: Annotated[
        list[Annotated[list[str], Field(min_length=2, max_length=2)]], Field(min_length=1)
    ]

    @model_validator(mode="after")
    def check_contrasts(self) -> EvaluationSettings:
        """Reject duplicate, empty or self-comparison labels.

        Returns:
            EvaluationSettings: Explicit distinct candidate/reference comparisons.
        """
        if len(self.contrasts) != len({tuple(pair) for pair in self.contrasts}) or any(
            not a or not b or a == b for a, b in self.contrasts
        ):
            raise ValueError("Contrasts must be distinct pairs of different nonempty labels.")
        return self


def verify_comparison(
    dataset: Path | str,
    run: Path | str,
    out: Path | str,
    drug_mean_run: Path | str,
    elastic_run: Path | str,
    repetitions: int,
    seed: int,
    contrasts: list[list[str]],
) -> None:
    """Recompute the saved comparison using explicit matched baseline artifacts.

    Args:
        dataset (Path | str): Explicit graph dataset path.
        run (Path | str): Run for this operation.
        out (Path | str): Fresh output path outside immutable inputs.
        drug_mean_run (Path | str): Drug mean run for this operation.
        elastic_run (Path | str): Elastic run for this operation.
        repetitions (int): Repetitions for this operation.
        seed (int): Seed for this operation.
        contrasts (list[list[str]]): Declared candidate/reference labels; elastic_net
            resolves to the supplied reference's recorded gene width.

    Returns:
        None: Complete the declared operation.
    """
    settings = EvaluationSettings(repetitions=repetitions, seed=seed, contrasts=contrasts)
    repetitions, seed = settings.repetitions, settings.seed
    drug_mean_run = Path(drug_mean_run).resolve()
    elastic_run = Path(elastic_run).resolve()
    run, out, dataset = Path(run).resolve(), Path(out).resolve(), Path(dataset).resolve()
    if out.exists() or any(
        out.is_relative_to(path) or path.is_relative_to(out)
        for path in (dataset, run, drug_mean_run, elastic_run)
    ):
        raise ValueError("Use a fresh report directory separate from immutable inputs.")
    status = json.loads((run / "status.json").read_text())
    if status["status"] != "completed" or status["holdout_scored"]:
        raise ValueError("The whole study must complete without glioma scoring.")
    lock = json.loads((run / "protocol_lock.json").read_text())
    plan, config = lock["plan"], lock["resolved_model_config"]
    for name, digest in lock["code"].items():
        source = (run / "source_snapshot" / name).resolve()
        if not source.is_relative_to((run / "source_snapshot").resolve()):
            raise ValueError("Source snapshot path escapes its archive.")
        if sha256(source) != digest:
            raise ValueError("Source snapshot differs from the protocol lock.")
    data = Benchmark(dataset, expected=config["expected_counts"])
    # Historical protocols predate input controls and used the original graph/expression.
    controls = (
        SignalingControlSettings.model_validate(lock["input_controls"])
        if "input_controls" in lock and lock["input_controls"] is not None
        else None
    )
    data, _ = controlled_signaling_data(data, controls)
    if sha256(dataset / "manifest.json") != lock["dataset_manifest_sha256"]:
        raise ValueError("Dataset version mismatch.")
    folds = fold_indices(data, plan["inner_folds"])
    baseline_fold_ids = json.loads((elastic_run / "inner_fold_ids.json").read_text())
    rows, fit_rows = [], []
    predictions_by_candidate = {}
    with threadpool_limits(limits=config["threads"]):
        for fold, (train, query) in enumerate(folds):
            old_fold = baseline_fold_ids[fold]
            if not (old_fold["fit_depmap_ids"] == [data.cells[i]["depmap_id"] for i in train]):
                raise ValueError(
                    "Invalid scientific input: old_fold['fit_depmap_ids'] == "
                    "[data.cells[i]['depmap_id'] for i in train]"
                )
            if not (
                old_fold["validation_depmap_ids"] == [data.cells[i]["depmap_id"] for i in query]
            ):
                raise ValueError(
                    "Invalid scientific input: old_fold['validation_depmap_ids'] == "
                    "[data.cells[i]['depmap_id'] for i in query]"
                )
            prepared = prepare_partition(data, config, train, query, controls=controls)
            stored = load_arrays(run / "partitions" / f"fold_{fold}" / "partition_arrays.npz")
            for field, current in (
                ("train_indices", train),
                ("query_indices", query),
                ("node_mean", prepared["node_mean"]),
                ("node_scale", prepared["node_scale"]),
                ("fit_drug_means", prepared["means"]),
                ("train_y", prepared["train_y"]),
                ("train_mask", prepared["train_mask"]),
                ("query_y", prepared["query_y"]),
                ("query_mask", prepared["query_mask"]),
            ):
                np.testing.assert_array_equal(stored[field], current)
            transformed = load_arrays(
                run / "partitions" / f"fold_{fold}" / "expression_transform.npz"
            )
            for field, current in (
                ("selected_columns", prepared["transform"].columns),
                ("mean", prepared["transform"].mean),
                ("scale", prepared["transform"].scale),
                ("pca_components", prepared["transform"].pca.components_),
                ("pca_mean", prepared["transform"].pca.mean_),
            ):
                np.testing.assert_allclose(transformed[field], current, rtol=0, atol=1e-12)
            for arm in plan["arms"]:
                for lr_index, lr in enumerate(plan["learning_rates"]):
                    directory = run / "inner" / f"fold_{fold}" / arm / f"lr_{lr_index}"
                    details = json.loads((directory / "fit_details.json").read_text())
                    expected_steps = (
                        int(np.ceil(len(train) / config["batch_cells"])) * plan["epochs"]
                    )
                    if (
                        details["status"] != "completed"
                        or details["steps"] != expected_steps
                        or details["epochs"] != plan["epochs"]
                        or details["learning_rate"] != lr
                        or details["arm"] != arm
                    ):
                        raise ValueError(
                            "An arm did not finish the identical declared epoch budget."
                        )
                    arrays = load_arrays(directory / "query_predictions.npz")
                    np.testing.assert_array_equal(arrays["query_indices"], query)
                    np.testing.assert_array_equal(arrays["drug_indices"], data.drug_indices)
                    np.testing.assert_array_equal(arrays["epochs"], plan["evaluation_epochs"])
                    curve = json.loads((directory / "learning_curve.json").read_text())
                    for index, epoch in enumerate(plan["evaluation_epochs"]):
                        prediction = arrays["prediction"][index]
                        if not (prediction.shape == prepared["query_y"].shape):
                            raise ValueError(
                                "Invalid scientific input: prediction.shape == "
                                "prepared['query_y'].shape"
                            )
                        if not (np.isfinite(prediction).all()):
                            raise ValueError(
                                "Invalid scientific input: np.isfinite(prediction).all()"
                            )
                        mse = squared_score(prepared["query_y"], prediction, prepared["query_mask"])
                        np.testing.assert_allclose(
                            mse, curve[index]["query_equal_drug_mse"], rtol=0, atol=1e-12
                        )
                        rows.append(
                            dict(
                                arm=arm,
                                fold=fold,
                                learning_rate=lr,
                                epoch=epoch,
                                query_equal_drug_mse=mse,
                            )
                        )
                        predictions_by_candidate[(arm, fold, lr, epoch)] = prediction
                    fit_rows.append(
                        dict(
                            fold=fold,
                            arm=arm,
                            learning_rate=lr,
                            steps=details["steps"],
                            epochs=details["epochs"],
                            seconds=details["seconds"],
                            train_cells=len(train),
                            query_cells=len(query),
                        )
                    )
    choices, aggregate = select_candidates(
        rows, plan["arms"], plan["inner_folds"], plan["learning_rates"], plan["evaluation_epochs"]
    )
    selected = json.loads((run / "selection_lock.json").read_text())
    for arm in plan["arms"]:
        expected, actual = choices[arm], selected["choices"][arm]
        if not (
            expected["epoch"] == actual["epoch"]
            and expected["learning_rate"] == actual["learning_rate"]
        ):
            raise ValueError(
                "Invalid scientific input: expected['epoch'] == actual['epoch'] and "
                "expected['learning_rate'] == actual['learning_rate']"
            )
        np.testing.assert_allclose(
            expected["mean_inner_equal_drug_mse"],
            actual["mean_inner_equal_drug_mse"],
            rtol=0,
            atol=1e-12,
        )
    out.mkdir(parents=True)
    write_csv(out / "inner_candidate_scores.csv", rows)
    write_csv(out / "inner_fit_budgets.csv", fit_rows)
    write_json(out / "inner_aggregate_scores.json", aggregate)
    write_json(out / "verified_choices.json", choices)

    # Save one out-of-fold prediction per fitting cell under the globally selected
    # epoch/rate for each arm. This is descriptive post-selection OOF performance.
    fit_y, fit_mask = data.labels("fit")
    fit_positions = {int(row): i for i, row in enumerate(data.fit)}
    oof_dir = out / "selected_oof"
    oof_dir.mkdir()
    for arm, choice in choices.items():
        prediction = np.full_like(fit_y, np.nan)
        means = np.full_like(fit_y, np.nan)
        assignments = np.full(len(fit_y), -1, dtype=int)
        for fold, (_, query) in enumerate(folds):
            positions = [fit_positions[int(i)] for i in query]
            prediction[positions] = predictions_by_candidate[
                (arm, fold, choice["learning_rate"], choice["epoch"])
            ]
            means[positions] = load_arrays(
                run / "partitions" / f"fold_{fold}" / "partition_arrays.npz"
            )["fit_drug_means"][None]
            assignments[positions] = fold
        if not (np.isfinite(prediction).all() and (assignments >= 0).all()):
            raise ValueError(
                "Invalid scientific input: np.isfinite(prediction).all() and "
                "(assignments >= 0).all()"
            )
        np.savez_compressed(
            oof_dir / f"{arm}.npz",
            prediction=prediction,
            y=fit_y,
            mask=fit_mask,
            fold_fit_drug_means=means,
            fold_assignment=assignments,
            cell_indices=data.fit,
            drug_indices=data.drug_indices,
        )

    baseline = load_arrays(drug_mean_run / "validation_predictions.npz")
    elastic_genes = json.loads((elastic_run / "results.json").read_text())["genes"]
    if type(elastic_genes) is not int or elastic_genes < 1:
        raise ValueError("Elastic-net reference needs a positive recorded gene width.")
    elastic_name = f"elastic_net_converged_{elastic_genes}"
    sources = {
        "drug_mean": drug_mean_run,
        elastic_name: elastic_run / "expanded_reference",
    }
    sources.update({arm: run / "outer" / arm for arm in plan["arms"]})
    pairs = [
        tuple(elastic_name if name == "elastic_net" else name for name in pair)
        for pair in settings.contrasts
    ]
    if any(name not in sources for pair in pairs for name in pair):
        raise ValueError("A declared contrast names an unavailable model or reference.")
    outer_prepared = prepare_partition(
        data, config, data.fit, data.validation, outer=True, controls=controls
    )
    outer_inputs = model_inputs(data, outer_prepared)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    outer_results, tissue_results, all_arrays = [], [], {}
    intervals = {}
    for name, directory in sources.items():
        arrays = load_arrays(directory / "validation_predictions.npz")
        all_arrays[name] = arrays
        for field in (
            "y",
            "mask",
            "cell_indices",
            "drug_indices",
            "fit_drug_means",
            "depmap_ids",
            "broad_ids",
        ):
            np.testing.assert_array_equal(arrays[field], baseline[field])
        if not (set(arrays["cell_indices"]) == set(data.validation)):
            raise ValueError(
                "Invalid scientific input: set(arrays['cell_indices']) == set(data.validation)"
            )
        if set(arrays["cell_indices"]) & set(data.holdout):
            raise ValueError(
                "Invalid scientific input: not set(arrays['cell_indices']) & set(data.holdout)"
            )
        summary = metrics(
            arrays["y"],
            arrays["prediction"],
            arrays["mask"],
            arrays["fit_drug_means"],
            arrays["broad_ids"],
        )[0]
        stored_metrics = json.loads((directory / "metrics.json").read_text())
        for key, value in summary.items():
            if isinstance(value, (int, float)):
                np.testing.assert_allclose(value, stored_metrics[key], rtol=0, atol=1e-12)
        row = dict(model=name, **{k: v for k, v in summary.items() if k != "uncertainty"})
        row.update(
            trainable_parameters=stored_metrics.get("trainable_parameters"),
            outer_optimizer_steps=stored_metrics.get("outer_optimizer_steps"),
        )
        structure = residual_structure(arrays["prediction"] - arrays["fit_drug_means"][None])
        row.update(
            residual_prediction_std=structure["residual_std"],
            cell_main_prediction_variance_fraction=structure["cell_main_variance_fraction"],
            drug_main_prediction_variance_fraction=structure["drug_main_variance_fraction"],
            interaction_prediction_variance_fraction=structure["interaction_variance_fraction"],
        )
        if name in choices:
            fit_curve = json.loads((directory / "learning_curve.json").read_text())
            row.update(
                exact_fit_equal_drug_mse=fit_curve[-1]["exact_train_equal_drug_mse"],
                fit_mean_reference_mse=fit_curve[0]["exact_train_equal_drug_mse"],
            )
            checkpoint = torch.load(
                directory / "final_checkpoint.pt", map_location="cpu", weights_only=False
            )
            if not (checkpoint["epoch"] == choices[name]["epoch"]):
                raise ValueError(
                    "Invalid scientific input: checkpoint['epoch'] == choices[name]['epoch']"
                )
            if not (checkpoint["learning_rate"] == choices[name]["learning_rate"]):
                raise ValueError(
                    "Invalid scientific input: checkpoint['learning_rate'] == "
                    "choices[name]['learning_rate']"
                )
            model = make_matched_model(
                len(data.nodes),
                data.relations,
                outer_prepared["train_context"].shape[1],
                data.fingerprints.shape[1],
                config,
                name,
            )
            model.load_state_dict(checkpoint["state_dict"])
            replay, _ = predict_residual(model, outer_inputs, "query", config["batch_cells"])
            np.testing.assert_array_equal(
                replay + outer_prepared["means"][None], arrays["prediction"]
            )
            row.update(
                selected_epoch=choices[name]["epoch"],
                selected_learning_rate=choices[name]["learning_rate"],
                mean_inner_equal_drug_mse=choices[name]["mean_inner_equal_drug_mse"],
            )
        else:
            row.update(
                selected_epoch=None,
                selected_learning_rate=None,
                mean_inner_equal_drug_mse=None,
                exact_fit_equal_drug_mse=None,
                fit_mean_reference_mse=None,
            )
        outer_results.append(row)
        with threadpool_limits(limits=2):
            intervals[name] = paired_bootstrap(
                arrays["y"],
                arrays["prediction"],
                baseline["prediction"],
                arrays["mask"],
                repetitions=repetitions,
                seed=seed,
            )
        for tissue in sorted(set(data.groups[data.validation])):
            ix = data.groups[data.validation] == tissue
            result = metrics(
                arrays["y"][ix],
                arrays["prediction"][ix],
                arrays["mask"][ix],
                arrays["fit_drug_means"],
                arrays["broad_ids"],
            )[0]
            tissue_results.append(
                dict(
                    model=name,
                    primary_tissue=tissue,
                    **{k: v for k, v in result.items() if k != "uncertainty"},
                )
            )
    write_csv(out / "outer_results.csv", outer_results)
    write_csv(out / "outer_by_tissue.csv", tissue_results)
    write_json(out / "outer_drug_mean_intervals.json", intervals)
    paired = []
    for candidate, reference in pairs:
        a, b = all_arrays[candidate], all_arrays[reference]
        point = squared_score(a["y"], a["prediction"], a["mask"]) - squared_score(
            b["y"], b["prediction"], b["mask"]
        )
        with threadpool_limits(limits=2):
            bootstrap = paired_bootstrap(
                a["y"],
                a["prediction"],
                b["prediction"],
                a["mask"],
                repetitions=repetitions,
                seed=seed,
            )
        interval = bootstrap["mse_difference_95_percentile_interval"]
        paired.append(
            dict(
                candidate=candidate,
                reference=reference,
                equal_drug_mse_difference=point,
                paired_cell_95_ci_low=interval[0],
                paired_cell_95_ci_high=interval[1],
            )
        )
    write_csv(out / "paired_comparisons.csv", paired)
    write_json(
        out / "verification.json",
        {
            "status": "passed",
            "inner_fits_verified": len(fit_rows),
            "candidate_scores_recomputed": len(rows),
            "fold_preprocessing_refitted_and_compared": True,
            "fold_ids_identical_to_converged_elastic_net": True,
            "selection_recomputed_from_predictions": True,
            "identical_outer_labels_masks_means_and_axes": True,
            "all_outer_checkpoints_replayed_bitwise": True,
            "outer_checkpoints_replayed_bitwise": len(plan["arms"]),
            "elastic_net_reference_genes": elastic_genes,
            "selection_lock_sha256": sha256(run / "selection_lock.json"),
            "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
            "source_snapshots_verified": True,
            "verifier_sha256": sha256(Path(__file__)),
            "holdout_scored": False,
            "uncertainty": (
                "Exploratory conditional cell bootstrap; one seed, two previously "
                "inspected validation tissues, historical panel selection and related-"
                "line uncertainty remain."
            ),
        },
    )
    print(
        json.dumps(
            {
                "verified": True,
                "inner_fits": len(fit_rows),
                "choices": choices,
                "outer": [
                    {"model": r["model"], "mse": r["mean_per_drug_mse"]} for r in outer_results
                ],
            },
            indent=2,
        )
    )


def paired_bootstrap(
    y: np.ndarray,
    prediction: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    seed: int = 224,
    repetitions: int = 2000,
) -> Any:
    """Resample validation cells jointly and recompute equal-drug metric differences.

    Args:
        y (np.ndarray): Source response values with missing observations retained.
        prediction (np.ndarray): Predictions aligned to the declared cell and drug axes.
        reference (np.ndarray): Explicit comparison or split reference.
        mask (np.ndarray): Boolean finite-observation mask aligned to the response matrix.
        seed (int): Seed for this operation.
        repetitions (int): Repetitions for this operation.

    Returns:
        Any: Validated values in the declared source order.
    """
    rng = np.random.default_rng(seed)
    count = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=repetitions).astype(float)
    denominators = count @ mask.astype(float)
    if (denominators == 0).any():
        raise ValueError(
            "A bootstrap draw lacks observations for a drug; do not silently change scope."
        )
    error = np.where(mask, prediction - y, 0) ** 2
    ref_error = np.where(mask, reference - y, 0) ** 2
    scores = ((count @ error) / denominators).mean(1)
    reference_scores = ((count @ ref_error) / denominators).mean(1)
    delta, r2 = scores - reference_scores, 1 - scores / reference_scores
    return {
        "repetitions": repetitions,
        "seed": seed,
        "mse_difference_95_percentile_interval": np.quantile(delta, [0.025, 0.975]).tolist(),
        "drug_mean_relative_r2_95_percentile_interval": np.quantile(r2, [0.025, 0.975]).tolist(),
        "interpretation": (
            "Exploratory paired cell bootstrap conditional on two inspected "
            "validation tissues; no tissue-level, related-line, seed, or model-"
            "selection uncertainty coverage."
        ),
    }
