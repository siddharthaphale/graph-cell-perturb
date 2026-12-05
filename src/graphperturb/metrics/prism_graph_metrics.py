"""Compute equal-drug errors and cell-level ranking metrics on an explicit observation mask."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr


def metrics(
    y: np.ndarray, prediction: np.ndarray, mask: np.ndarray, mean_prediction: Any, broad_ids: Any
) -> Any:
    """Score identical eligible pairs; use average ranks and Broad-ID tie breaks for top20.

    Args:
        y (np.ndarray): Source response values with missing observations retained.
        prediction (np.ndarray): Predictions aligned to the declared cell and drug axes.
        mask (np.ndarray): Boolean finite-observation mask aligned to the response matrix.
        mean_prediction (Any): Fitting-line response mean for each treatment.
        broad_ids (Any): Broad treatment IDs in prediction column order.

    Returns:
        Any: Aggregate, per-cell, and per-drug metric records.
    """
    if (
        y.shape != prediction.shape
        or mask.shape != y.shape
        or not np.array_equal(mask, np.isfinite(y))
    ):
        raise ValueError("Metric inputs must cover exactly the common eligible observation grid.")
    if not np.isfinite(prediction[mask]).all():
        raise ValueError("Predictions must be finite on every common observed pair.")
    count = mask.sum(0)
    if (count == 0).any():
        raise ValueError("Each comparison drug must have validation observations.")
    error = np.where(mask, prediction - y, 0)
    mse_drug = (error**2).sum(0) / count
    baseline_error = np.where(mask, y - mean_prediction[None], 0)
    baseline_mse = np.mean((baseline_error**2).sum(0) / count)
    drug_rows, drug_correlations, concordances = [], [], []
    for j, identifier in enumerate(broad_ids):
        rows = mask[:, j]
        observed, predicted = y[rows, j], prediction[rows, j]
        correlation = (
            float(np.corrcoef(observed, predicted)[0, 1])
            if rows.sum() >= 3 and np.ptp(observed) > 0 and np.ptp(predicted) > 0
            else None
        )
        if correlation is not None and np.isfinite(correlation):
            drug_correlations.append(correlation)
        left, right = np.triu_indices(len(observed), k=1)
        actual_order = np.sign(observed[left] - observed[right])
        comparable = actual_order != 0
        concordance = None
        if comparable.any():
            predicted_order = np.sign(predicted[left] - predicted[right])
            credit = (actual_order == predicted_order) + 0.5 * (predicted_order == 0)
            concordance = float(credit[comparable].mean())
            concordances.append(concordance)
        drug_rows.append(
            {
                "broad_id": identifier,
                "observations": int(rows.sum()),
                "mse": float(mse_drug[j]),
                "pearson": correlation,
                "pair_concordance": concordance,
            }
        )
    correlations, precisions = [], []
    rank_defined = 0
    ids = np.asarray(broad_ids)
    cell_rows = []
    for i in range(len(y)):
        columns = np.flatnonzero(mask[i])
        actual, pred = y[i, columns], prediction[i, columns]
        rho = (
            float(spearmanr(actual, pred).statistic)
            if len(columns) > 1 and np.ptp(actual) > 0 and np.ptp(pred) > 0
            else None
        )
        if rho is not None and np.isfinite(rho):
            correlations.append(rho)
            rank_defined += 1
        precision = None
        if len(columns) >= 20:
            observed_top = columns[np.lexsort((ids[columns], actual))[:20]]
            predicted_top = columns[np.lexsort((ids[columns], pred))[:20]]
            precision = len(set(observed_top) & set(predicted_top)) / 20
            precisions.append(precision)
        cell_rows.append(
            {
                "cell_row": i,
                "observations": len(columns),
                "spearman": rho,
                "precision_at_20": precision,
            }
        )
    summary = {
        "observations": int(mask.sum()),
        "cells": len(y),
        "drugs": y.shape[1],
        "mean_per_drug_mse": float(mse_drug.mean()),
        "drug_balanced_rmse": float(np.sqrt(mse_drug.mean())),
        "drug_balanced_mae": float(np.mean(np.abs(error).sum(0) / count)),
        "pooled_rmse": float(np.sqrt((error**2).sum() / mask.sum())),
        "pooled_mae": float(np.abs(error).sum() / mask.sum()),
        "drug_mean_relative_r2_equal_drug": float(1 - mse_drug.mean() / baseline_mse)
        if baseline_mse > 0
        else None,
        "mean_per_cell_spearman": float(np.mean(correlations)) if correlations else None,
        "mean_per_drug_pearson": float(np.mean(drug_correlations)) if drug_correlations else None,
        "mean_within_drug_pair_concordance": float(np.mean(concordances)) if concordances else None,
        "drugs_with_defined_pair_concordance": len(concordances),
        "drugs_with_defined_pearson": len(drug_correlations),
        "cells_with_defined_spearman": rank_defined,
        "mean_precision_at_20": float(np.mean(precisions)) if precisions else None,
        "cells_with_precision_at_20": len(precisions),
        "uncertainty": "Point estimates from the frozen development-validation split.",
    }
    return summary, cell_rows, drug_rows


def squared_score(y: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> float:
    """Average observed squared error within treatments, then weight treatments equally.

    Args:
        y (np.ndarray): Measured responses shaped [cells, eligible treatments].
        prediction (np.ndarray): Predictions in the same cell and treatment order.
        mask (np.ndarray): Boolean observation mask aligned to the response matrix.

    Returns:
        float: Mean per-treatment MSE over treatments with an observed response.
    """
    count = mask.sum(0)
    valid = count > 0
    error = np.where(mask, y - prediction, 0)
    return float(np.mean((error**2).sum(0)[valid] / count[valid]))
