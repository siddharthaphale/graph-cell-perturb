"""Generate nested out-of-fold elastic-net predictions on the PRISM fitting split."""

import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, enet_path
from threadpoolctl import threadpool_limits

from graphperturb.training.prism_graph_settings import ElasticPolicy

_WORKER_INPUTS: tuple | None = None


def _scale_expression(expression: np.ndarray, train: np.ndarray, genes: int) -> np.ndarray:
    """Select and scale genes using only the specified training rows.

    Args:
        expression (np.ndarray): Pretreatment expression in fitting-cell order.
        train (np.ndarray): Row positions used to fit gene selection and scaling.
        genes (int): Maximum number of genes selected by fitting variance.

    Returns:
        np.ndarray: Float64 standardized expression for all fitting cells. Selection
            and scaling use the original expression dtype, as in the experiment.
    """
    x = expression[train]
    columns = np.argsort(-x.var(0), kind="stable")[:genes]
    selected = x[:, columns]
    scale = selected.std(0)
    scale[scale < np.finfo(np.float32).eps] = 1
    return np.asarray((expression[:, columns] - selected.mean(0)) / scale, dtype=np.float64)


def _score_path(
    x: np.ndarray, y: np.ndarray, query: np.ndarray, policy: ElasticPolicy, ratio: float
) -> dict[float, np.ndarray]:
    """Fit a centered elastic-net path and restore the intercept for query predictions.

    Args:
        x (np.ndarray): Standardized expression for the observed training pairs.
        y (np.ndarray): Observed fitting responses for one treatment.
        query (np.ndarray): Standardized expression for the groups being predicted.
        policy (ElasticPolicy): Penalty grid and convergence settings.
        ratio (float): Fraction of the penalty assigned to L1 regularization.

    Returns:
        dict[float, np.ndarray]: Query predictions indexed by alpha.
    """
    xm, ym = x.mean(0), y.mean()
    centered = np.asfortranarray(x - xm)
    for cap in policy.iteration_caps:
        with warnings.catch_warnings(record=True) as flags:
            warnings.simplefilter("always", ConvergenceWarning)
            alphas, coefs, gaps = enet_path(
                centered,
                y - ym,
                l1_ratio=ratio,
                alphas=sorted(policy.alphas, reverse=True),
                tol=policy.tol,
                max_iter=cap,
                precompute=False,
            )
        if (
            not any(issubclass(w.category, ConvergenceWarning) for w in flags)
            and np.isfinite(gaps).all()
            and np.isfinite(coefs).all()
        ):
            return dict(zip(alphas, ((query - xm) @ coefs + ym).T, strict=True))
    raise RuntimeError(f"Nested anchor path failed convergence for L1 ratio {ratio}.")


def _fit_column(
    position: int,
    transforms: list[np.ndarray],
    groups: tuple[np.ndarray, ...],
    labels: np.ndarray,
    mask: np.ndarray,
    policy: ElasticPolicy,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Cross-fit one drug without using its omitted group's outcomes for selection.

    Args:
        position (int): Treatment column in the eligible subset.
        transforms (list[np.ndarray]): Three single-group transforms followed by the
            three complementary two-group transforms, in omitted-group order.
        groups (tuple[np.ndarray, ...]): Three fitting-domain groups in fixed order.
        labels (np.ndarray): Fitting-cell responses on the eligible treatment axis.
        mask (np.ndarray): Boolean fitting observation mask aligned to labels.
        policy (ElasticPolicy): Penalties and convergence rules for the frozen anchor.

    Returns:
        tuple: One out-of-fold prediction per fitting row and one penalty pair per group.
            The pair (0, 0) represents the compound-mean candidate.
    """
    y, obs = labels[:, position], mask[:, position]
    candidates = [(0.0, 0.0)] + [(a, ratio) for a in policy.alphas for ratio in policy.l1_ratios]
    scores = np.zeros((3, 3, len(candidates)))
    for i, rows in enumerate(groups):
        fitted = rows[obs[rows]]
        if not len(fitted):
            raise ValueError(f"Group {i} has no observed fitting responses for drug {position}.")
        a, b = [k for k in range(3) if k != i]
        first = groups[a][obs[groups[a]]]
        second = groups[b][obs[groups[b]]]
        query = np.concatenate((first, second))
        x = transforms[i]
        preds = {(0.0, 0.0): np.full(len(query), y[fitted].mean())}
        for ratio in policy.l1_ratios:
            preds.update(
                {
                    (alpha, ratio): values
                    for alpha, values in _score_path(
                        x[fitted], y[fitted], x[query], policy, ratio
                    ).items()
                }
            )
        for c, candidate in enumerate(candidates):
            loss = (preds[candidate] - y[query]) ** 2
            scores[i, a, c] = loss[: len(first)].sum()
            scores[i, b, c] = loss[len(first) :].sum()

    result = np.empty(len(y))
    choices = []
    for omitted, query in enumerate(groups):
        a, b = [i for i in range(3) if i != omitted]
        # Only the two remaining groups contribute to selection. The ordered grid
        # breaks ties with the mean first, then increasing alpha and L1 ratio.
        candidate = candidates[np.argmin(scores[a, b] + scores[b, a])]
        choices.append(candidate)
        fitted = np.concatenate((groups[a], groups[b]))
        fitted = fitted[obs[fitted]]
        x = transforms[3 + omitted]
        if candidate[0] == 0:
            result[query] = y[fitted].mean()
            continue
        for cap in policy.iteration_caps:
            model = ElasticNet(
                alpha=candidate[0],
                l1_ratio=candidate[1],
                tol=policy.tol,
                max_iter=cap,
                selection="cyclic",
            )
            with warnings.catch_warnings(record=True) as flags:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x[fitted], y[fitted])
            if not any(issubclass(w.category, ConvergenceWarning) for w in flags):
                result[query] = model.predict(x[query])
                break
        else:
            raise RuntimeError(f"Nested anchor refit failed for drug {position}, fold {omitted}.")
    if not np.isfinite(result).all():
        raise FloatingPointError(f"Nonfinite out-of-fold predictions for drug {position}.")
    return result, choices


def _initialize_worker(*inputs: Any) -> None:
    """Make shared fitting arrays available to a spawned worker.

    Args:
        *inputs (Any): Transforms, groups, fitting responses, mask, and anchor policy.

    Returns:
        None: Store inputs in the worker process.
    """
    global _WORKER_INPUTS
    _WORKER_INPUTS = inputs


def _fit_worker(position: int) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Fit one treatment using the worker's shared arrays.

    Args:
        position (int): Eligible treatment column.

    Returns:
        tuple: Fitting-cell predictions and the selected penalty pair per omitted group.
    """
    if _WORKER_INPUTS is None:
        raise RuntimeError("PRISM cross-fitting worker was not initialized.")
    with threadpool_limits(limits=1):
        return _fit_column(position, *_WORKER_INPUTS)


def crossfit_anchor(
    expression: np.ndarray,
    groups: tuple[np.ndarray, ...],
    y: np.ndarray,
    mask: np.ndarray,
    policy: ElasticPolicy,
    workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict fitting cells from the other two groups using the saved anchor policy.

    Args:
        expression (np.ndarray): Native-dtype expression for the fitting cell axis.
        groups (tuple[np.ndarray, ...]): Three disjoint row groups covering that axis.
        y (np.ndarray): Fitting response matrix.
        mask (np.ndarray): Boolean fitting observation mask.
        policy (ElasticPolicy): Frozen gene width, penalties, and solver settings.
        workers (int): Number of independent treatment workers.

    Returns:
        tuple[np.ndarray, np.ndarray]: Predictions shaped [fitting cells, treatments]
            and chosen penalties shaped [treatments, omitted groups, 2].
    """
    if (
        len(groups) != 3
        or any(not len(group) for group in groups)
        or not np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(y)))
    ):
        raise ValueError("Expected three nonempty groups partitioning the fitting cells.")
    if (
        expression.shape[0] != len(y)
        or y.shape != mask.shape
        or not np.isfinite(y[mask]).all()
        or workers < 1
        or not policy.include_inner_drug_mean_candidate
    ):
        raise ValueError(
            "Cross-fitting needs aligned fitting arrays and the compound-mean candidate."
        )
    transforms = [_scale_expression(expression, group, policy.preferred_genes) for group in groups]
    transforms.extend(
        _scale_expression(
            expression, np.setdiff1d(np.arange(len(y)), group), policy.preferred_genes
        )
        for group in groups
    )
    inputs = (transforms, groups, y, mask, policy)
    if workers == 1:
        with threadpool_limits(limits=1):
            results = [_fit_column(position, *inputs) for position in range(y.shape[1])]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=inputs,
        ) as pool:
            results = list(pool.map(_fit_worker, range(y.shape[1]), chunksize=2))
    values, selections = zip(*results, strict=True)
    return np.stack(values, axis=1), np.asarray(selections)
