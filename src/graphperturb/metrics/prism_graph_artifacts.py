"""Write aligned PRISM development predictions for paired analyses."""

from pathlib import Path
from typing import Any

import numpy as np

from graphperturb.metrics.prism_graph_metrics import metrics
from graphperturb.utils.array_io import write_csv


def prediction_artifacts(
    directory: Path | str, data: Any, prediction: np.ndarray, means: np.ndarray
) -> Any:
    """Score and save validation predictions with their exact benchmark axes and mask.

    Args:
        directory (Path | str): Output directory for the validation artifacts.
        data (Benchmark): Frozen development-validation split and eligible treatment axis.
        prediction (np.ndarray): Predictions shaped [validation cells, eligible treatments].
        means (np.ndarray): Fitting-cell means in the same treatment order.

    Returns:
        dict[str, Any]: Aggregate validation metrics. Per-cell and per-drug metrics,
            observed responses, and predictions are written to the output directory.
    """
    y, mask = data.labels("validation")
    broad = [data.drugs[i]["broad_id"] for i in data.drug_indices]
    summary, cells, drugs = metrics(y, prediction, mask, means, broad)
    for row, index in zip(cells, data.validation, strict=True):
        row["depmap_id"] = data.cells[index]["depmap_id"]
    write_csv(directory / "per_cell_metrics.csv", cells)
    write_csv(directory / "per_drug_metrics.csv", drugs)
    np.savez_compressed(
        directory / "validation_predictions.npz",
        prediction=prediction,
        y=y,
        mask=mask,
        fit_drug_means=means,
        cell_indices=data.validation,
        drug_indices=data.drug_indices,
        depmap_ids=np.asarray([data.cells[i]["depmap_id"] for i in data.validation]),
        broad_ids=np.asarray(broad),
    )
    return summary
