"""Score aligned genetic-perturbation predictions with paired uncertainty."""

import warnings

import numpy as np

from graphperturb.data_loaders.genetic_perturbation import K562PreparedData

LOWER_IS_BETTER: dict[str, bool] = {
    "rmse": True,
    "mae": True,
    "pearson": False,
    "discrimination": False,
    "rmse_target_excluded": True,
    "mae_target_excluded": True,
    "pearson_target_excluded": False,
    "discrimination_target_excluded": False,
    "top_gene_overlap": False,
    "top_gene_direction": False,
    "pearson_delta_ce": False,
    "mae_ce": True,
    "discrimination_l1_ce": False,
}


def error_metrics(
    prediction: np.ndarray, observed: np.ndarray, excluded: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Compute per-perturbation RMSE, MAE and Pearson correlation across genes.

    Args:
        prediction (np.ndarray): Predicted changes ``[P, G]``.
        observed (np.ndarray): Observed changes ``[P, G]``.
        excluded (np.ndarray | None): Per-query gene position to drop, or ``-1`` to keep all.

    Returns:
        dict[str, np.ndarray]: ``rmse``, ``mae`` and ``pearson`` arrays ``[P]``; Pearson is NaN
            when either profile is constant.
    """
    keep = np.ones(prediction.shape, dtype=bool)
    if excluded is not None:
        rows = np.flatnonzero(excluded >= 0)
        keep[rows, excluded[rows]] = False
    count = keep.sum(axis=1)
    residual = np.where(keep, prediction - observed, 0.0)
    rmse = np.sqrt((residual**2).sum(axis=1) / count)
    mae = np.abs(residual).sum(axis=1) / count
    centred_prediction = np.where(
        keep, prediction - (np.where(keep, prediction, 0).sum(1) / count)[:, None], 0.0
    )
    centred_observed = np.where(
        keep, observed - (np.where(keep, observed, 0).sum(1) / count)[:, None], 0.0
    )
    denominator = np.sqrt((centred_prediction**2).sum(1) * (centred_observed**2).sum(1))
    numerator = (centred_prediction * centred_observed).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pearson = np.where(denominator > 0, numerator / denominator, np.nan)
    return {"rmse": rmse, "mae": mae, "pearson": pearson}


def average_rank_discrimination(
    prediction: np.ndarray, candidates: np.ndarray, excluded: np.ndarray | None = None
) -> np.ndarray:
    """Score how well each prediction identifies its own observed response among candidates.

    Distance is the mean absolute difference across genes; the true candidate's rank uses
    average ranks for ties (rank 1 is closest), and the score is ``(N - r) / (N - 1)``.

    Args:
        prediction (np.ndarray): Predicted changes ``[N, G]``; row ``i`` targets candidate ``i``.
        candidates (np.ndarray): Observed changes of the fixed candidate panel ``[N, G]``.
        excluded (np.ndarray | None): Per-query gene dropped from the query and every candidate,
            or ``-1`` to keep all genes.

    Returns:
        np.ndarray: Normalised inverse ranks ``[N]``.
    """
    n = candidates.shape[0]
    scores = np.empty(n)
    for query in range(n):
        gene = -1 if excluded is None else int(excluded[query])
        if gene >= 0:
            keep = np.ones(candidates.shape[1], dtype=bool)
            keep[gene] = False
            distance = np.abs(candidates[:, keep] - prediction[query, keep]).mean(axis=1)
        else:
            distance = np.abs(candidates - prediction[query]).mean(axis=1)
        true = distance[query]
        rank = 1 + np.sum(distance < true) + 0.5 * (np.sum(distance == true) - 1)
        scores[query] = (n - rank) / (n - 1)
    return scores


def top_gene_recovery(
    prediction: np.ndarray, observed: np.ndarray, top: int
) -> dict[str, np.ndarray]:
    """Compare the most strongly changed observed and predicted genes.

    Genes are ranked by absolute change with a stable sort (earlier panel genes first on ties).

    Args:
        prediction (np.ndarray): Predicted changes ``[P, G]``.
        observed (np.ndarray): Observed changes ``[P, G]``.
        top (int): Number of genes.

    Returns:
        dict[str, np.ndarray]: ``top_gene_overlap`` fraction and ``top_gene_direction`` sign
            agreement on the observed top genes, each ``[P]``.
    """
    observed_top = np.argsort(-np.abs(observed), axis=1, kind="stable")[:, :top]
    predicted_top = np.argsort(-np.abs(prediction), axis=1, kind="stable")[:, :top]
    overlap = np.array(
        [np.intersect1d(a, b).size / top for a, b in zip(observed_top, predicted_top, strict=True)]
    )
    rows = np.arange(observed.shape[0])[:, None]
    direction = np.mean(
        np.sign(prediction[rows, observed_top]) == np.sign(observed[rows, observed_top]), axis=1
    )
    return {"top_gene_overlap": overlap, "top_gene_direction": direction}


def cell_eval_metrics(
    prediction: np.ndarray,
    observed: np.ndarray,
    matched_controls: np.ndarray,
    overall_control: np.ndarray,
    query_genes: list[str],
    genes: list[str],
) -> dict[str, np.ndarray]:
    """Compute the cell-eval 0.5.43 pseudobulk Pearson delta, MAE and L1 discrimination.

    Pseudobulk expression is the matched control plus the change. Effects for discrimination
    are absolute deviations from the overall control mean; the gene named like the query's
    perturbation is dropped when present; distances are L1 sums; the rank is the 0-based
    position of the query in ``numpy.argsort`` of the distances; the score is ``1 - rank / N``.

    Args:
        prediction (np.ndarray): Predicted changes ``[N, G]``.
        observed (np.ndarray): Observed changes ``[N, G]``.
        matched_controls (np.ndarray): Cell-weighted matched control means ``[N, G]``.
        overall_control (np.ndarray): Mean over all control cells ``[G]``.
        query_genes (list[str]): Perturbed gene names ``[N]``.
        genes (list[str]): Output gene names ``[G]``.

    Returns:
        dict[str, np.ndarray]: ``pearson_delta_ce``, ``mae_ce`` and ``discrimination_l1_ce``.
    """
    predicted = matched_controls + prediction
    measured = matched_controls + observed
    delta = error_metrics(predicted - overall_control, measured - overall_control)
    mae = np.mean(np.abs(predicted - measured), axis=1)
    real_effects = np.abs(measured - overall_control)
    predicted_effects = np.abs(predicted - overall_control)
    names = np.asarray(genes)
    n = observed.shape[0]
    scores = np.empty(n)
    for query in range(n):
        keep = names != query_genes[query]
        distance = np.abs(real_effects[:, keep] - predicted_effects[query, keep]).sum(axis=1)
        rank = int(np.flatnonzero(np.argsort(distance) == query)[0])
        scores[query] = 1 - rank / n
    return {"pearson_delta_ce": delta["pearson"], "mae_ce": mae, "discrimination_l1_ce": scores}


def perturbation_scores(
    prediction: np.ndarray,
    observed: np.ndarray,
    data: K562PreparedData,
    rows: np.ndarray,
    top_genes: int,
) -> dict[str, np.ndarray]:
    """Compute every per-perturbation comparison and publication-aligned metric for one split.

    Args:
        prediction (np.ndarray): Predicted changes ``[P_split, G]``.
        observed (np.ndarray): Observed changes of the same split ``[P_split, G]``.
        data (K562PreparedData): Prepared inputs.
        rows (np.ndarray): perturbations.parquet rows of the split.
        top_genes (int): Response-ranked gene count.

    Returns:
        dict[str, np.ndarray]: Metric arrays ``[P_split]``.
    """
    target = data.perturbations["target_panel_index"].to_numpy()[rows]
    scores = error_metrics(prediction, observed)
    scores["discrimination"] = average_rank_discrimination(prediction, observed)
    excluded = error_metrics(prediction, observed, target)
    scores.update({f"{name}_target_excluded": value for name, value in excluded.items()})
    scores["discrimination_target_excluded"] = average_rank_discrimination(
        prediction, observed, target
    )
    scores.update(top_gene_recovery(prediction, observed, top_genes))
    scores.update(
        cell_eval_metrics(
            prediction,
            observed,
            data.perturbation_controls[rows],
            data.overall_control_mean,
            [str(gene) for gene in data.perturbations["gene"].to_numpy()[rows]],
            data.genes,
        )
    )
    return scores


def _nanmean(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Average while ignoring undefined values, returning NaN when none are defined.

    Args:
        values (np.ndarray): Values possibly containing NaN.
        axis (int | None): Averaging axis.

    Returns:
        np.ndarray: Mean of defined values.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def _interval(draws: np.ndarray, level: float) -> list[float]:
    """Compute a percentile bootstrap interval.

    Args:
        draws (np.ndarray): Bootstrap statistics.
        level (float): Coverage level.

    Returns:
        list[float]: Lower and upper bounds.
    """
    alpha = 1 - level
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        return [float("nan"), float("nan")]
    return [float(value) for value in np.quantile(finite, [alpha / 2, 1 - alpha / 2])]


def summarise_metric(values: np.ndarray, draws: np.ndarray, level: float) -> dict:
    """Summarise one method's per-perturbation metric with its bootstrap interval.

    Args:
        values (np.ndarray): Per-perturbation values ``[P]``.
        draws (np.ndarray): Shared bootstrap indices ``[B, P]``.
        level (float): Pointwise interval level.

    Returns:
        dict: Mean of defined values, denominators and interval.
    """
    defined = int(np.isfinite(values).sum())
    return {
        "mean": float(_nanmean(values)) if defined else float("nan"),
        "defined": defined,
        "denominator": int(values.size),
        "interval": _interval(_nanmean(values[draws], axis=1), level),
    }


def paired_contrast(
    first: np.ndarray, second: np.ndarray, metric: str, draws: np.ndarray, levels: dict[str, float]
) -> dict:
    """Form a paired contrast whose positive values favour the first method.

    Args:
        first (np.ndarray): First method's per-perturbation values.
        second (np.ndarray): Second method's per-perturbation values.
        metric (str): Metric name, deciding the orientation.
        draws (np.ndarray): Shared bootstrap indices ``[B, P]``.
        levels (dict[str, float]): Interval levels keyed by label.

    Returns:
        dict: Effect estimate, denominators and intervals.
    """
    effect = second - first if LOWER_IS_BETTER[metric] else first - second
    statistics = _nanmean(effect[draws], axis=1)
    defined = int(np.isfinite(effect).sum())
    return {
        "effect": float(_nanmean(effect)) if defined else float("nan"),
        "defined": defined,
        "denominator": int(effect.size),
        "intervals": {label: _interval(statistics, level) for label, level in levels.items()},
        "orientation": "second minus first" if LOWER_IS_BETTER[metric] else "first minus second",
    }
