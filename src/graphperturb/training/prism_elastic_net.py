"""Fit a converged per-drug elastic-net reference on grouped fitting folds."""

from __future__ import annotations

import multiprocessing
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.features.prism_expression import fitting_inputs, inner_scopes
from graphperturb.metrics.prism_graph_artifacts import prediction_artifacts
from graphperturb.metrics.prism_graph_diagnostics import hashed_positions
from graphperturb.training.prism_graph_settings import (
    BudgetExceededError,
    ContextRunSettings,
    ElasticExecutionSettings,
    ElasticReferenceSettings,
)
from graphperturb.training.prism_signaling import source_paths
from graphperturb.utils.array_io import sha256, write_csv, write_json
from graphperturb.utils.paths import PROJECT_ROOT


class NonconvergenceError(RuntimeError):
    """Report an unfinished elastic-net solve."""

    pass


_worker_inputs: tuple | None = None


def _initialize_reference_worker(values: tuple) -> None:
    """Cache the common read-only arrays once in each spawned worker.

    Args:
        values (tuple): Data, prepared folds, fitting labels/masks, policy and thread count.

    Returns:
        None: Retain arrays locally without repeatedly copying them for every drug.
    """
    global _worker_inputs
    _worker_inputs = values


def _fit_reference_worker(position: int) -> tuple[int, dict, list[dict]]:
    """Fit one unchanged drug grid using the worker's validated common inputs.

    Args:
        position (int): Position on the fixed graph-eligible compound axis.

    Returns:
        tuple[int, dict, list[dict]]: Axis position, predictions/selection and solver audit.
    """
    if _worker_inputs is None:
        raise RuntimeError("Reference worker was not initialized.")
    data, prepared, y, mask, policy, threads = _worker_inputs
    records = []
    with threadpool_limits(limits=threads):
        result = fit_drug(position, data, prepared, y, mask, policy, records)
    return position, result, records


def parallel_drug_fits(
    positions: list[int],
    data: Any,
    prepared: dict,
    y: np.ndarray,
    mask: np.ndarray,
    policy: dict,
    execution: ElasticExecutionSettings,
) -> Any:
    """Yield independent complete drug fits from a bounded spawned process pool.

    Args:
        positions (list[int]): Fixed positions to fit without outcome-based filtering.
        data (Any): Aligned benchmark axes and protected fitting/validation partitions.
        prepared (dict): Common fitting-only expression transforms and inner folds.
        y (np.ndarray): Fitting responses on the shared drug axis.
        mask (np.ndarray): Fitting observation mask.
        policy (dict): Unchanged candidate grid and convergence criteria.
        execution (ElasticExecutionSettings): Explicit worker and numerical thread counts.

    Yields:
        tuple[int, dict, list[dict]]: One completed drug and all its solver records.
    """
    axes = SimpleNamespace(
        drugs=data.drugs, drug_indices=data.drug_indices, validation=data.validation
    )
    values = (axes, prepared, y, mask, policy, execution.threads_per_worker)
    iterator = iter(positions)
    with ProcessPoolExecutor(
        max_workers=execution.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_reference_worker,
        initargs=(values,),
    ) as pool:
        pending = {}
        for _ in range(min(execution.workers, len(positions))):
            position = next(iterator)
            pending[pool.submit(_fit_reference_worker, position)] = position
        while pending:
            complete, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in complete:
                expected = pending.pop(future)
                result = future.result()
                if result[0] != expected:
                    raise ValueError("Parallel worker returned a different compound identity.")
                yield result
                position = next(iterator, None)
                if position is not None:
                    pending[pool.submit(_fit_reference_worker, position)] = position


def converged_fit(
    x: np.ndarray, y: np.ndarray, alpha: float, l1_ratio: float, policy: dict[str, Any]
) -> Any:
    """Fit one elastic net, increasing the solver cap until convergence.

    Args:
        x (np.ndarray): Standardized expression for cells with observed responses.
        y (np.ndarray): Observed responses for one drug, aligned to the rows of x.
        alpha (float): Overall regularization strength.
        l1_ratio (float): Fraction of the penalty assigned to the L1 term.
        policy (dict[str, Any]): Allowed iteration caps and convergence tolerance.

    Returns:
        tuple[ElasticNet, dict[str, Any]]: Converged estimator and its solver diagnostics.
    """
    started = time.monotonic()
    attempted, warnings_total = [], 0
    for cap in policy["iteration_caps"]:
        attempted.append(cap)
        model = ElasticNet(
            alpha=alpha, l1_ratio=l1_ratio, tol=policy["tol"], max_iter=cap, selection="cyclic"
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x, y)
        warning_count = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        warnings_total += warning_count
        if warning_count == 0 and np.isfinite(model.coef_).all() and np.isfinite(model.dual_gap_):
            return model, {
                "converged": True,
                "n_iter": int(model.n_iter_),
                "dual_gap": float(model.dual_gap_),
                "attempt_caps": "/".join(map(str, attempted)),
                "warnings_before_convergence": warnings_total,
                "seconds": time.monotonic() - started,
            }
    raise NonconvergenceError(
        f"Unconverged alpha={alpha}, l1={l1_ratio} after caps {attempted}; no benchmark score."
    )


def inputs(data: Any, base: dict[str, Any], genes: int) -> Any:
    """Prepare expression and grouped fitting folds for the elastic-net reference.

    Args:
        data (Benchmark): Frozen expression and response axes.
        base (dict[str, Any]): Shared feature and split settings.
        genes (int): Number of highest-variance genes requested in each training partition.

    Returns:
        dict[str, Any]: Full fitting transform, fold-specific arrays, fitting drug means,
            and standardized expression for the fitting and validation partitions.
    """
    config = dict(base, context_genes=genes)
    transform, _, _, _, means = fitting_inputs(data, config)
    scopes = inner_scopes(data, config)
    return dict(
        transform=transform,
        scopes=scopes,
        means=means,
        x_fit=transform.transform(data.expression[data.fit]),
        x_val=transform.transform(data.expression[data.validation]),
    )


def fit_drug(
    position: int,
    data: Any,
    prepared: dict[str, Any],
    y: np.ndarray,
    mask: np.ndarray,
    policy: dict[str, Any],
    records: list[dict[str, Any]],
) -> Any:
    """Select a drug-mean or elastic-net predictor using fitting-domain folds and refit it.

    Args:
        position (int): Column position in the graph-eligible treatment subset.
        data (Benchmark): Frozen drug IDs and development-validation cell indices.
        prepared (dict[str, Any]): Fold-specific and full fitting expression transforms.
        y (np.ndarray): Fitting responses shaped [fitting cells, eligible treatments].
        mask (np.ndarray): Boolean fitting observation mask aligned to y.
        policy (dict[str, Any]): Candidate grid and convergence policy.
        records (list[dict[str, Any]]): Solver records to append for this drug's candidates.

    Returns:
        dict[str, Any]: Validation predictions, fitted coefficients and intercept,
            chosen candidate, and inner-fold search history.
    """
    broad = data.drugs[data.drug_indices[position]]["broad_id"]
    choices, history = [], []
    candidates = [(a, l1) for a in policy["alphas"] for l1 in policy["l1_ratios"]]
    if policy["include_inner_drug_mean_candidate"]:
        candidates = [(None, None)] + candidates
    for alpha, l1 in candidates:
        total, count = 0.0, 0
        for fold, scope in enumerate(prepared["scopes"]):
            train = scope["mask_train"][:, position]
            query = scope["mask_validation"][:, position]
            if not train.any() or not query.any():
                raise ValueError(
                    "Every fixed drug must have inner fitting and validation observations."
                )
            if alpha is None:
                prediction = np.full(query.sum(), scope["means"][position])
            else:
                model, record = converged_fit(
                    scope["x_train"][train], scope["y_train"][train, position], alpha, l1, policy
                )
                records.append(
                    dict(
                        broad_id=broad,
                        drug_position=position,
                        scope=f"inner_{fold}",
                        alpha=alpha,
                        l1_ratio=l1,
                        **record,
                    )
                )
                prediction = model.predict(scope["x_validation"][query])
            error = prediction - scope["y_validation"][query, position]
            total += float(error @ error)
            count += len(error)
        history.append(
            dict(
                broad_id=broad,
                candidate="drug_mean" if alpha is None else "elastic_net",
                alpha=alpha,
                l1_ratio=l1,
                inner_mse=total / count,
                observations=count,
            )
        )
        # Minimize error, breaking ties with the drug mean, then smaller alpha and L1 ratio.
        choices.append((total / count, 0 if alpha is None else 1, alpha or 0.0, l1 or 0.0))
    score, kind, alpha, l1 = min(choices)
    if kind == 0:
        prediction = np.full(len(data.validation), prepared["means"][position])
        coefficient, intercept = np.zeros(prepared["x_fit"].shape[1]), prepared["means"][position]
    else:
        model, record = converged_fit(
            prepared["x_fit"][mask[:, position]], y[mask[:, position], position], alpha, l1, policy
        )
        records.append(
            dict(
                broad_id=broad,
                drug_position=position,
                scope="final",
                alpha=alpha,
                l1_ratio=l1,
                **record,
            )
        )
        prediction = model.predict(prepared["x_val"])
        coefficient, intercept = model.coef_, float(model.intercept_)
    return {
        "prediction": prediction,
        "coefficient": coefficient,
        "intercept": intercept,
        "selection": dict(
            broad_id=broad,
            drug_position=position,
            candidate="drug_mean" if kind == 0 else "elastic_net",
            alpha=None if kind == 0 else alpha,
            l1_ratio=None if kind == 0 else l1,
            inner_mse=score,
        ),
        "history": history,
    }


def run_reference(
    dataset: Path | str,
    out: Path | str,
    plan: dict[str, Any],
    base: dict[str, Any],
    execution: ElasticExecutionSettings | None = None,
) -> Any:
    """Fit the converged elastic-net reference using grouped fitting-domain folds.

    Args:
        dataset (Path | str): Full prepared graph bundle.
        out (Path | str): Fresh output directory outside the dataset.
        plan (dict[str, Any]): Required dataset digest and elastic-net search policy.
        base (dict[str, Any]): Shared cohort, folds, and expression settings.
        execution (ElasticExecutionSettings | None): Optional parallel worker and thread
            settings. Passing None fits drugs serially.

    Returns:
        None: Write validation scores, aligned predictions, coefficients, and solver records.
    """
    plan = ElasticReferenceSettings.model_validate(plan).model_dump()
    base = ContextRunSettings.model_validate(base).model_dump()
    policy = plan["elastic_net"]
    dataset, out = Path(dataset).resolve(), Path(out).resolve()
    if out.exists() or out.is_relative_to(dataset) or dataset.is_relative_to(out):
        raise ValueError("Choose a fresh output directory separate from immutable data.")
    out.mkdir(parents=True)
    write_json(
        out / "protocol_lock.json",
        {
            "plan": plan,
            "pilot_config": base,
            "code": {str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in source_paths()},
            "holdout_scored": False,
            "execution": None if execution is None else execution.model_dump(),
        },
    )
    write_json(out / "status.json", {"status": "running", "holdout_scored": False})
    try:
        if sha256(dataset / "manifest.json") != plan["dataset_manifest_sha256"]:
            raise ValueError("Unexpected dataset manifest.")
        with threadpool_limits(limits=base["threads"]):
            data = Benchmark(dataset, expected=base["expected_counts"])
            y, mask = data.labels("fit")
            small = inputs(data, base, policy["fallback_genes"])
            positions = hashed_positions(
                [data.drugs[i]["broad_id"] for i in data.drug_indices],
                policy["calibration_drugs"],
                base["seed"],
            )
            preferred = inputs(data, base, policy["preferred_genes"])
            records, calibrated, calibration = [], {}, []
            for genes in dict.fromkeys((policy["preferred_genes"], policy["fallback_genes"])):
                prepared = preferred if genes == policy["preferred_genes"] else small
                begin = time.monotonic()
                local_records, cache = [], {}
                for j in positions:
                    cache[int(j)] = fit_drug(int(j), data, prepared, y, mask, policy, local_records)
                elapsed = time.monotonic() - begin
                projected = elapsed / len(positions) * len(data.drug_indices) * 1.25
                accepted = (
                    policy["estimated_full_run_ceiling_seconds"] is None
                    or projected <= policy["estimated_full_run_ceiling_seconds"]
                )
                calibration.append(
                    dict(
                        genes=genes,
                        drugs=len(positions),
                        seconds=elapsed,
                        projected_with_25_percent_margin_seconds=projected,
                        accepted=accepted,
                    )
                )
                write_csv(out / f"calibration_{genes}_solver_audit.csv", local_records)
                write_csv(
                    out / f"calibration_{genes}_candidate_scores.csv",
                    [h for r in cache.values() for h in r["history"]],
                )
                write_json(
                    out / "cost_calibration.json",
                    {
                        "measurements": calibration,
                        "broad_ids": [
                            data.drugs[data.drug_indices[j]]["broad_id"] for j in positions
                        ],
                        "policy": policy["calibration_policy"],
                        "holdout_scored": False,
                    },
                )
                print(
                    f"elastic calibration: {genes} genes, projected {projected:.1f} seconds",
                    flush=True,
                )
                if accepted:
                    selected_genes, selected_inputs, calibrated, records = (
                        genes,
                        prepared,
                        cache,
                        local_records,
                    )
                    break
            else:
                raise BudgetExceededError(
                    "Both feature widths exceed the locked time estimate; no expanded score"
                    " emitted."
                )
            selected_inputs["transform"].save(out / "preprocessing.npz")
            scopes = selected_inputs["scopes"]
            write_json(
                out / "inner_fold_ids.json",
                [
                    {
                        "fold": i,
                        "fit_depmap_ids": [data.cells[j]["depmap_id"] for j in s["train_cells"]],
                        "validation_depmap_ids": [
                            data.cells[j]["depmap_id"] for j in s["validation_cells"]
                        ],
                    }
                    for i, s in enumerate(scopes)
                ],
            )
            started = time.monotonic()
            if execution is not None:
                pending_positions = [
                    j for j in range(len(data.drug_indices)) if j not in calibrated
                ]
                checkpoint = out / "drug_fits"
                checkpoint.mkdir()
                for j, result, local_records in parallel_drug_fits(
                    pending_positions, data, selected_inputs, y, mask, policy, execution
                ):
                    if (
                        policy["full_run_soft_limit_seconds"] is not None
                        and time.monotonic() - started > policy["full_run_soft_limit_seconds"]
                    ):
                        raise BudgetExceededError("Parallel reference exceeded its soft limit.")
                    calibrated[j] = result
                    records.extend(local_records)
                    np.savez_compressed(
                        checkpoint / f"drug_{j:04d}.npz",
                        prediction=result["prediction"],
                        coefficient=result["coefficient"],
                        intercept=result["intercept"],
                    )
                    write_json(
                        checkpoint / f"drug_{j:04d}.json",
                        {
                            "selection": result["selection"],
                            "history": result["history"],
                            "solver_audit": local_records,
                        },
                    )
                    write_json(
                        out / "progress.json",
                        {
                            "completed_drugs": len(calibrated),
                            "planned_drugs": len(data.drug_indices),
                            "last_drug_position": j,
                            "holdout_scored": False,
                        },
                    )
            predictions, coefficients = np.empty((len(data.validation), len(data.drug_indices))), []
            intercepts, selections, history = [], [], []
            for j in range(len(data.drug_indices)):
                if (
                    policy["full_run_soft_limit_seconds"] is not None
                    and time.monotonic() - started > policy["full_run_soft_limit_seconds"]
                ):
                    raise BudgetExceededError(
                        f"Full reference stopped before drug {j}/{len(data.drug_indices)}; "
                        "no score emitted."
                    )
                result = calibrated.get(j)
                if result is None:
                    result = fit_drug(j, data, selected_inputs, y, mask, policy, records)
                predictions[:, j] = result["prediction"]
                coefficients.append(result["coefficient"])
                intercepts.append(result["intercept"])
                selections.append(result["selection"])
                history.extend(result["history"])
                if j % 100 == 0:
                    print(
                        f"converged elastic reference: {j + 1}/{len(data.drug_indices)} drugs",
                        flush=True,
                    )
            directory = out / "expanded_reference"
            directory.mkdir()
            summary = prediction_artifacts(directory, data, predictions, selected_inputs["means"])
            np.savez_compressed(
                directory / "coefficients.npz",
                coefficients=np.asarray(coefficients),
                intercept=np.asarray(intercepts),
                drug_indices=data.drug_indices,
            )
            write_csv(directory / "selection.csv", selections)
            write_csv(directory / "inner_candidate_scores.csv", history)
            write_csv(directory / "solver_audit.csv", records)
            write_json(directory / "metrics.json", summary)
            write_json(
                out / "results.json",
                {
                    "status": "completed",
                    "genes": selected_genes,
                    "metrics": summary,
                    "all_inner_and_final_fits_converged": True,
                    "solver_fits": len(records),
                    "fits_needing_larger_cap": sum(
                        r["warnings_before_convergence"] > 0 for r in records
                    ),
                    "maximum_final_n_iter": max(r["n_iter"] for r in records),
                    "drug_mean_selected": sum(r["candidate"] == "drug_mean" for r in selections),
                    "full_refit_seconds_excluding_calibration": time.monotonic() - started,
                    "holdout_scored": False,
                    "warning": (
                        "Development reference; single inspected outer split, not other folds "
                        "or a fully tuned benchmark."
                    ),
                },
            )
        write_json(out / "status.json", {"status": "completed", "holdout_scored": False})
    except Exception as error:
        write_json(
            out / "status.json",
            {
                "status": "incomplete_budget"
                if isinstance(error, BudgetExceededError)
                else "failed",
                "error": str(error),
                "holdout_scored": False,
            },
        )
        raise
