"""Run direct mean-response arms and save selection evidence without outer scoring."""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from graphperturb.data_loaders.response_preparation import (
    load_prepared_mean_response_inputs,
)
from graphperturb.data_loaders.wells import WELL_COLUMNS, build_well_mean_frame
from graphperturb.metrics.drug_response import score_mean_change_predictions
from graphperturb.training.mean_response import (
    MeanResponseFitInputs,
    MeanResponseFitSettings,
    fit_mean_response,
    fit_mean_response_ridge,
    predict_mean_response,
    predict_mean_response_ridge,
    restore_mean_response_model,
    simple_mean_response_predictions,
    validate_mean_response_query,
)
from graphperturb.training.mean_response_information import (
    MeanResponseInformationSettings,
    apply_mean_response_information,
)
from graphperturb.utils.artifacts import write_json
from graphperturb.utils.validation import validate_arguments

FitMethod = Literal[
    "mlp", "mlp_annotations", "graph", "nodewise", "rewired", "ridge", "ridge_annotations"
]


@validate_arguments
def load_mean_response_fitting_inputs(
    prepared: Path,
    *,
    rewired: bool = False,
    information: MeanResponseInformationSettings | None = None,
) -> MeanResponseFitInputs:
    """Restore verified preparation payloads for one fitted arm.

    Args:
        prepared (Path): Complete independently prepared task directory.
        rewired (bool): Select the single declared rewired graph.
        information (MeanResponseInformationSettings | None): Explicit predictor intervention.

    Returns:
        MeanResponseFitInputs: Validated aligned task inputs.
    """
    data, graph, fingerprints, drug_ids, identity = load_prepared_mean_response_inputs(
        prepared, rewired=rewired
    )
    inputs = MeanResponseFitInputs(
        data=data, graph=graph, fingerprints=fingerprints, drug_ids=drug_ids, identity=identity
    )
    if information is not None:
        if rewired and information.graph_seed is not None:
            raise ValueError("Choose either a saved rewire or an explicit new rewire.")
        inputs, _ = apply_mean_response_information(inputs, information)
    return inputs


@validate_arguments
def mean_response_profile_frames(
    inputs: MeanResponseFitInputs,
    indices: np.ndarray,
    prediction: np.ndarray,
    method: str,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build ordered prediction and observation frames for explicitly eligible rows.

    Args:
        inputs (MeanResponseFitInputs): One verified task and gene axis.
        indices (np.ndarray): Population indices authorized for the current partition.
        prediction (np.ndarray): Predicted original-unit changes on these rows.
        method (str): Recorded comparison method.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame]: Prediction and observation profile frames.
    """
    rows = inputs.data.rows[indices.tolist()]
    missing = set(WELL_COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"Prepared populations lack scoring identities: {sorted(missing)}")
    identities = rows.select(WELL_COLUMNS).to_dicts()
    observed = build_well_mean_frame(
        identities, inputs.data.target_change[indices], inputs.data.output_gene_ids
    )
    predicted = build_well_mean_frame(
        [{**row, "method": method} for row in identities], prediction, inputs.data.output_gene_ids
    )
    return predicted, observed


def _save_validation(
    inputs: MeanResponseFitInputs,
    prediction: np.ndarray,
    method: str,
    output: Path,
) -> float:
    """Persist validation predictions and independently scored checkpoint evidence.

    Args:
        inputs (MeanResponseFitInputs): Verified task used by the selected predictor.
        prediction (np.ndarray): Row-ordered validation changes.
        method (str): Declared predictor identifier.
        output (Path): Existing fitted run or fresh reference directory.

    Returns:
        float: Equal-line primary validation RMSE.
    """
    indices = np.flatnonzero(inputs.data.rows["split"].to_numpy() == "validation")
    predicted, observed = mean_response_profile_frames(inputs, indices, prediction, method)
    predicted.write_parquet(output / "validation_predictions.parquet")
    scores = score_mean_change_predictions(predicted, observed)
    for name, frame in scores.items():
        frame.write_parquet(output / f"validation_{name}.parquet")
    return float(scores["overall"]["rmse"][0])


@validate_arguments
def run_mean_response_fit(
    prepared: Path,
    output: Path,
    method: FitMethod,
    settings: MeanResponseFitSettings,
    *,
    device: str,
    information: MeanResponseInformationSettings | None = None,
) -> dict:
    """Fit one arm, verify restoration and save only inner-validation predictions.

    Args:
        prepared (Path): Immutable independently prepared task.
        output (Path): Fresh run directory for one required fitted arm.
        method (FitMethod): Neural family or one of the two selected ridge predictors.
        settings (MeanResponseFitSettings): Frozen fitting recipe.
        device (str): Explicit execution device for neural fitting.
        information (MeanResponseInformationSettings | None): Matched predictor intervention.

    Returns:
        dict: Selected fit evidence and independently evaluated validation RMSE.
    """
    inputs = load_mean_response_fitting_inputs(prepared, rewired=method == "rewired")
    intervention = None
    if information is not None:
        if method == "rewired" and information.graph_seed is not None:
            raise ValueError("Choose either a saved rewire or an explicit new rewire.")
        inputs, intervention = apply_mean_response_information(inputs, information)
    indices = np.flatnonzero(inputs.data.rows["split"].to_numpy() == "validation")
    if method in ("ridge", "ridge_annotations"):
        summary = fit_mean_response_ridge(
            inputs, settings, output, annotations=method == "ridge_annotations"
        )
        prediction = predict_mean_response_ridge(output, inputs, indices)
    else:
        summary = fit_mean_response(inputs, method, settings, output, device=device)
        model, saved_method, saved_settings = restore_mean_response_model(
            output, inputs, device=device
        )
        prediction = predict_mean_response(
            model,
            inputs,
            saved_method,
            indices,
            device=device,
            batch_size=saved_settings.batch_size,
        )
    independently_scored = _save_validation(inputs, prediction, method, output)
    if not np.isclose(independently_scored, summary["best_validation_rmse"], rtol=1e-5, atol=1e-7):
        raise ValueError("Restored validation score differs from the selection criterion.")
    summary["restored_validation_rmse"] = independently_scored
    if intervention is not None:
        write_json(output / "information.json", intervention)
    write_json(output / "summary.json", summary)
    return summary


@validate_arguments
def run_mean_response_references(prepared: Path, output: Path) -> dict[str, float]:
    """Save validation evidence for the task's eligible unfitted references.

    Args:
        prepared (Path): Independently prepared task with fixed fitting exclusions.
        output (Path): Fresh parent directory for reference predictions.

    Returns:
        dict[str, float]: Primary validation score for each eligible simple reference.
    """
    inputs = load_mean_response_fitting_inputs(prepared)
    output.mkdir(parents=True, exist_ok=False)
    indices = np.flatnonzero(inputs.data.rows["split"].to_numpy() == "validation")
    scores = {}
    for method, values in simple_mean_response_predictions(inputs).items():
        destination = output / method
        destination.mkdir()
        scores[method] = _save_validation(inputs, values[indices], method, destination)
    write_json(output / "selection_scores.json", scores)
    return scores


@validate_arguments
def predict_released_mean_response(
    directory: Path,
    fitted_inputs: MeanResponseFitInputs,
    query_inputs: MeanResponseFitInputs,
    indices: np.ndarray,
    *,
    device: str,
) -> np.ndarray:
    """Restore against immutable development data before predicting released outer rows.

    Args:
        directory (Path): Selected fit bound to the original sealed development artifact.
        fitted_inputs (MeanResponseFitInputs): Exact original inputs including any intervention.
        query_inputs (MeanResponseFitInputs): Separate artifact retaining the development prefix.
        indices (np.ndarray): Explicit newly released outer population indices.
        device (str): Neural inference device; unused for ridge.

    Returns:
        np.ndarray: Predictions under frozen axes, preprocessing, and fitted coefficients.
    """
    validate_mean_response_query(fitted_inputs, query_inputs)
    if (
        indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(indices < fitted_inputs.data.rows.height)
        or np.any(indices >= query_inputs.data.rows.height)
    ):
        raise ValueError("Released prediction indices must identify newly appended outer rows.")
    resolved = json.loads((directory / "settings.json").read_text())
    if "annotations" in resolved:
        return predict_mean_response_ridge(
            directory, fitted_inputs, indices, query_inputs=query_inputs
        )
    model, method, settings = restore_mean_response_model(directory, fitted_inputs, device=device)
    return predict_mean_response(
        model, query_inputs, method, indices, device=device, batch_size=settings.batch_size
    )
