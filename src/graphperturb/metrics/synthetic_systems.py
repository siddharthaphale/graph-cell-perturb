"""Score response predictions and uncertainty across independent generated systems."""

from collections.abc import Sequence

import numpy as np
from scipy import stats


def row_rmse_values(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Calculate the across-output root mean squared error of every input.

    Args:
        prediction (np.ndarray): Predicted responses [inputs, outputs].
        truth (np.ndarray): Exact responses on the same inputs [inputs, outputs].

    Returns:
        np.ndarray: Per-input RMSE values in float64 [inputs].
    """
    if prediction.shape != truth.shape or prediction.ndim != 2:
        raise ValueError("Predictions and responses must be aligned [inputs, outputs] arrays.")
    difference = prediction.astype(np.float64) - truth.astype(np.float64)
    if not np.isfinite(difference).all():
        raise FloatingPointError("Nonfinite prediction error.")
    return np.sqrt(np.mean(difference**2, axis=1))


def row_rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    """Calculate the equal-input mean of per-input across-output RMSE.

    Args:
        prediction (np.ndarray): Predicted responses [inputs, outputs].
        truth (np.ndarray): Exact responses on the same inputs [inputs, outputs].

    Returns:
        float: Mean-row RMSE.
    """
    return float(row_rmse_values(prediction, truth).mean())


def training_mean_rmse(training_response: np.ndarray, truth: np.ndarray) -> float:
    """Score the predictor equal to the training-subset mean response.

    Args:
        training_response (np.ndarray): Responses of the condition's training rows.
        truth (np.ndarray): Responses of the scored rows [inputs, outputs].

    Returns:
        float: Mean-row RMSE of the constant training-mean prediction.
    """
    mean = training_response.astype(np.float64).mean(axis=0)
    return row_rmse(np.broadcast_to(mean, truth.shape), truth)


def paired_t_interval(differences: Sequence[float], confidence: float) -> dict:
    """Describe system-level values or paired differences with a two-sided t interval.

    Args:
        differences (Sequence[float]): One seed-averaged value or paired difference per
            independent system.
        confidence (float): Two-sided coverage level in (0, 1).

    Returns:
        dict: Count, mean, sample standard deviation, standard error, degrees of freedom,
            interval bounds and the individual differences.
    """
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("A paired t interval needs at least two finite differences.")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must lie strictly between zero and one.")
    mean = float(values.mean())
    deviation = float(values.std(ddof=1))
    error = deviation / np.sqrt(len(values))
    quantile = float(stats.t.ppf(0.5 + confidence / 2, df=len(values) - 1))
    return {
        "systems": len(values),
        "mean": mean,
        "standard_deviation": deviation,
        "standard_error": float(error),
        "degrees_of_freedom": len(values) - 1,
        "confidence": confidence,
        "lower": mean - quantile * float(error),
        "upper": mean + quantile * float(error),
        "differences": values.tolist(),
    }
