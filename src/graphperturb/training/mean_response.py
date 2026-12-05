"""Fit fixed direct mean-response predictors with inner-only model selection."""

import hashlib
import json
import time
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
import torch
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt, model_validator
from scipy.linalg import eigh
from torch import nn

from graphperturb.data_loaders.drug_response import (
    PreparedMeanResponseData,
    mean_response_population_weights,
)
from graphperturb.graphs.expression_biology import ExpressionBiologyGraph
from graphperturb.models.mean_response import (
    GraphMeanResponse,
    GraphMeanResponseSettings,
    MeanResponseMLP,
    MeanResponseMLPInputTransform,
    MeanResponseMLPSettings,
    mlp_input_transform_definition,
)
from graphperturb.utils.artifacts import compute_file_sha256, write_json
from graphperturb.utils.validation import StrictModel, validate_arguments

NeuralMethod = Literal["mlp", "mlp_annotations", "graph", "nodewise", "rewired"]


class MeanResponseFitSettings(StrictModel):
    """Fix one neural schedule and the finite ridge selection grid."""

    seed: NonNegativeInt = 42
    steps: PositiveInt = 10000
    validation_every: PositiveInt = 100
    validation_patience: PositiveInt = 20
    validation_minimum_improvement: Annotated[float, Field(ge=0)] = 1e-5
    learning_rate: PositiveFloat = 0.001
    weight_decay: Annotated[float, Field(ge=0)] = 0.0001
    batch_size: PositiveInt = 64
    gradient_clip: PositiveFloat = 5.0
    feature_scale_floor: PositiveFloat = 0.001
    ridge_penalties: Annotated[list[PositiveFloat], Field(min_length=1)] = Field(
        default_factory=lambda: [0.01, 0.1, 1.0, 10.0, 100.0]
    )
    mlp: MeanResponseMLPSettings = Field(
        default_factory=lambda: MeanResponseMLPSettings(hidden_dim=512)
    )
    graph: GraphMeanResponseSettings = Field(
        default_factory=lambda: GraphMeanResponseSettings(
            response_hidden_dim=512,
            graph={"hidden": 32, "layers": 2, "context_dim": 32, "propagation": "biological"},
        )
    )
    precision: Literal["float32"] = "float32"
    diagnostic_steps: list[NonNegativeInt] = Field(default_factory=list)
    evaluate_fitting: bool = False

    @model_validator(mode="after")
    def validate_schedule(self) -> Self:
        """Reject ambiguous penalty grids and validation beyond the fitting budget.

        Returns:
            Self: Fixed fitting settings.
        """
        if self.validation_every > self.steps:
            raise ValueError("Validation must occur within the fitting budget.")
        if len(set(self.ridge_penalties)) != len(self.ridge_penalties):
            raise ValueError("Ridge penalties must be unique.")
        if self.graph.graph.propagation != "biological":
            raise ValueError("The common recipe must declare biological propagation.")
        if len(set(self.diagnostic_steps)) != len(self.diagnostic_steps) or any(
            step > self.steps for step in self.diagnostic_steps
        ):
            raise ValueError("Diagnostic steps must be unique and within the fitting budget.")
        return self


class MeanResponseFitInputs(StrictModel):
    """Bind one task's controls, public drug features, targets and graph axes."""

    data: PreparedMeanResponseData
    graph: ExpressionBiologyGraph
    fingerprints: np.ndarray
    drug_ids: list[str]
    identity: dict[str, str]
    predictor_control_mean: np.ndarray | None = None
    predictor_control_spread: np.ndarray | None = None

    @model_validator(mode="after")
    def validate_alignment(self) -> Self:
        """Require exact prepared, graph and molecular feature identities.

        Returns:
            Self: Aligned task-specific inputs.
        """
        if self.graph.schema_version != 2:
            raise ValueError("Direct mean-response fitting requires explicit graph gene axes.")
        if self.graph.response_gene_ids != self.data.output_gene_ids:
            raise ValueError("Prepared output genes and graph response genes disagree.")
        if self.graph.drug_ids != self.drug_ids:
            raise ValueError("Fingerprint and graph drug axes must be identical.")
        if not set(self.graph.expression_gene_ids).issubset(self.data.gene_ids):
            raise ValueError("Graph inputs must belong to the measured control axis.")
        if not set(self.data.rows["drug"]).issubset(self.drug_ids):
            raise ValueError("A response population has no public molecular features.")
        if (
            self.fingerprints.ndim != 2
            or self.fingerprints.shape[0] != len(self.drug_ids)
            or self.fingerprints.shape[1] < 1
            or not np.isfinite(self.fingerprints).all()
        ):
            raise ValueError("Fingerprints must be a finite aligned matrix.")
        if not self.identity or any(not value for value in self.identity.values()):
            raise ValueError("Prepared inputs require their recorded source identities.")
        state = (self.predictor_control_mean, self.predictor_control_spread)
        if (state[0] is None) != (state[1] is None):
            raise ValueError("Predictor control mean and spread must be supplied together.")
        if state[0] is not None:
            for value in state:
                if value.shape != self.data.control_mean.shape or not np.isfinite(value).all():
                    raise ValueError("Predictor controls must be finite aligned context arrays.")
            if np.any(state[1] < 0):
                raise ValueError("Predictor control spread cannot be negative.")
        return self


def _graph_identity(graph: ExpressionBiologyGraph) -> str:
    """Digest graph axes, annotations and biological edges independently of audit prose.

    Args:
        graph (ExpressionBiologyGraph): Validated CPU graph.

    Returns:
        str: SHA-256 of the complete computational graph identity.
    """
    digest = hashlib.sha256(
        json.dumps(
            [graph.expression_gene_ids, graph.response_gene_ids, graph.symbols, graph.drug_ids],
            separators=(",", ":"),
        ).encode()
    )
    for value in (graph.expression_index, graph.edge_index, graph.edge_type, graph.drug_targets):
        array = value.numpy()
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _input_identity(inputs: MeanResponseFitInputs) -> dict:
    """Bind fitted artifacts to their prepared data, graph and molecular feature bytes.

    Args:
        inputs (MeanResponseFitInputs): Validated immutable fitting inputs.

    Returns:
        dict: Source identities checked during restoration.
    """
    data = inputs.data
    prepared_digest = hashlib.sha256(data.rows.write_json().encode())
    for value in (
        data.target_change,
        data.control_mean,
        data.control_spread,
        data.control_mean_center,
        data.control_mean_scale,
        data.fitting_weights,
    ):
        prepared_digest.update(str((value.shape, value.dtype)).encode())
        prepared_digest.update(value.tobytes())
    prepared_digest.update(json.dumps(data.gene_ids).encode())
    identity = {
        "task": inputs.data.task,
        "sources": inputs.identity,
        "prepared_source": data.source_identity,
        "prepared_values": prepared_digest.hexdigest(),
        "graph": _graph_identity(inputs.graph),
        "fingerprints": hashlib.sha256(inputs.fingerprints.tobytes()).hexdigest(),
        "input_genes": inputs.graph.expression_gene_ids,
        "output_genes": inputs.data.output_gene_ids,
        "drugs": inputs.drug_ids,
    }
    if inputs.predictor_control_mean is not None:
        digest = hashlib.sha256()
        for value in (inputs.predictor_control_mean, inputs.predictor_control_spread):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
        identity["predictor_controls"] = digest.hexdigest()
    if data.target_control_mean is not None:
        value = data.target_control_mean
        digest = hashlib.sha256(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
        identity["target_controls"] = digest.hexdigest()
    if data.outer_response_status != "included":
        identity["outer_response_status"] = data.outer_response_status
    return identity


def mean_response_features(inputs: MeanResponseFitInputs) -> dict[str, np.ndarray]:
    """Apply training-fitted control transforms and align all public drug inputs.

    Args:
        inputs (MeanResponseFitInputs): Prepared summaries and exact graph/drug axes.

    Returns:
        dict[str, np.ndarray]: Row-aligned float32 graph inputs and two dense feature sets.
    """
    data = inputs.data
    lookup = {gene: i for i, gene in enumerate(data.gene_ids)}
    genes = np.array([lookup[gene] for gene in inputs.graph.expression_gene_ids])
    contexts = data.rows["context_index"].to_numpy()
    drug_lookup = {drug: i for i, drug in enumerate(inputs.drug_ids)}
    drugs = np.array([drug_lookup[drug] for drug in data.rows["drug"]])
    center, scale = data.control_mean_center[genes], data.control_mean_scale[genes]
    control_mean = (
        data.control_mean
        if inputs.predictor_control_mean is None
        else inputs.predictor_control_mean
    )
    control_spread = (
        data.control_spread
        if inputs.predictor_control_spread is None
        else inputs.predictor_control_spread
    )
    mean = ((control_mean[:, genes] - center) / scale)[contexts]
    # A standard deviation is scaled but never translated by a location parameter.
    spread = (control_spread[:, genes] / scale)[contexts]
    fingerprints = inputs.fingerprints[drugs]
    targets = inputs.graph.drug_targets.numpy()[drugs]
    active_targets = np.any(inputs.graph.drug_targets.numpy() != 0, axis=0)
    annotations = np.column_stack([targets[:, active_targets], targets.sum(axis=1) == 0])
    base = np.column_stack([mean, spread, fingerprints])
    return {
        name: np.asarray(value, dtype=np.float32)
        for name, value in {
            "mean": mean,
            "spread": spread,
            "fingerprints": fingerprints,
            "targets": targets,
            "base": base,
            "annotations": np.column_stack([base, annotations]),
        }.items()
    }


def _build_model(
    inputs: MeanResponseFitInputs,
    method: NeuralMethod,
    settings: MeanResponseFitSettings,
    *,
    mlp_input_transform: MeanResponseMLPInputTransform | None = None,
    legacy_mlp_raw_inputs: bool = False,
) -> nn.Module:
    """Construct a fixed model while changing only the declared comparison component.

    Args:
        inputs (MeanResponseFitInputs): Validated task axes and graph.
        method (NeuralMethod): Declared neural arm.
        settings (MeanResponseFitSettings): Frozen common model and optimizer settings.
        mlp_input_transform (MeanResponseMLPInputTransform | None): Fitted or saved MLP
            conditioning; unused by graph models.
        legacy_mlp_raw_inputs (bool): Explicit restoration of a historical raw-input MLP.

    Returns:
        nn.Module: Newly initialized CPU model.
    """
    input_genes = len(inputs.graph.expression_gene_ids)
    output_genes = len(inputs.data.output_gene_ids)
    fingerprint_dim = inputs.fingerprints.shape[1]
    if method in ("mlp", "mlp_annotations"):
        if mlp_input_transform is None and not legacy_mlp_raw_inputs:
            raise ValueError("Current MLP construction requires its fitted input transform.")
        width = 2 * input_genes + fingerprint_dim
        if method == "mlp_annotations":
            width += int((inputs.graph.drug_targets != 0).any(dim=0).sum()) + 1
        return MeanResponseMLP(width, output_genes, settings.mlp, mlp_input_transform)
    graph_settings = settings.graph.model_copy(deep=True)
    graph_settings.graph.propagation = "nodewise" if method == "nodewise" else "biological"
    return GraphMeanResponse(
        input_genes, fingerprint_dim, output_genes, inputs.graph, graph_settings
    )


@validate_arguments
def fit_mean_response_mlp_input_transform(
    features: np.ndarray,
    fitting_weights: np.ndarray,
    continuous_dim: PositiveInt,
    feature_scale_floor: PositiveFloat,
) -> MeanResponseMLPInputTransform:
    """Fit continuous-column conditioning using only positive-weight fitting rows.

    Args:
        features (np.ndarray): Prepared row-aligned dense inputs, continuous columns first.
        fitting_weights (np.ndarray): Nonnegative population weights summing to one;
            validation and outer rows have zero weight.
        continuous_dim (int): Combined control mean and spread width.
        feature_scale_floor (float): Standard deviations below this value are unsupported.

    Returns:
        MeanResponseMLPInputTransform: Frozen means, population scales and active masks;
            binary columns remain identity, and unsupported continuous columns stay zero.
    """
    if (
        features.ndim != 2
        or fitting_weights.shape != (len(features),)
        or continuous_dim > features.shape[1]
        or not np.isfinite(features).all()
        or not np.isfinite(fitting_weights).all()
        or np.any(fitting_weights < 0)
        or not np.isclose(fitting_weights.sum(), 1)
    ):
        raise ValueError("MLP conditioning requires finite aligned features and sum-one weights.")
    eligible = fitting_weights > 0
    weights = fitting_weights[eligible].astype(np.float64)
    values = features[eligible, :continuous_dim].astype(np.float64)
    center = np.zeros(features.shape[1], dtype=np.float32)
    scale = np.ones(features.shape[1], dtype=np.float32)
    active = np.ones(features.shape[1], dtype=bool)
    location = weights @ values
    spread = np.sqrt(weights @ (values - location) ** 2)
    supported = spread >= feature_scale_floor
    center[:continuous_dim] = location
    scale[:continuous_dim] = np.where(supported, spread, 1)
    active[:continuous_dim] = supported
    return MeanResponseMLPInputTransform(
        center=center, scale=scale, active=active, continuous_dim=continuous_dim
    )


def _forward(
    model: nn.Module,
    method: str,
    tensors: dict[str, torch.Tensor],
    indices: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the selected input path on one already validated minibatch.

    Args:
        model (nn.Module): Dense or graph direct-response predictor.
        method (str): Recorded neural arm.
        tensors (dict[str, torch.Tensor]): Device-resident row-aligned input arrays.
        indices (torch.Tensor): Population indices for this minibatch.

    Returns:
        torch.Tensor: Original-unit mean changes.
    """
    if method in ("mlp", "mlp_annotations"):
        key = "base" if method == "mlp" else "annotations"
        return model(tensors[key][indices])
    return model(
        *(tensors[name][indices] for name in ("mean", "spread", "fingerprints", "targets"))
    )


def _device_tensors(inputs: MeanResponseFitInputs, device: str) -> dict[str, torch.Tensor]:
    """Move finite features and original-unit target changes to one device.

    Args:
        inputs (MeanResponseFitInputs): Validated prepared task.
        device (str): Explicit torch device.

    Returns:
        dict[str, torch.Tensor]: Float32 feature and target tensors.
    """
    features = mean_response_features(inputs)
    features["target"] = inputs.data.target_change
    return {
        name: torch.as_tensor(value, dtype=torch.float32, device=device)
        for name, value in features.items()
    }


@validate_arguments
def predict_mean_response(
    model: nn.Module,
    inputs: MeanResponseFitInputs,
    method: NeuralMethod,
    indices: np.ndarray,
    *,
    device: str,
    batch_size: PositiveInt,
) -> np.ndarray:
    """Predict only the explicitly requested population rows from a restored model.

    Args:
        model (nn.Module): Selected fitted predictor.
        inputs (MeanResponseFitInputs): Verified task inputs.
        method (NeuralMethod): Recorded model family.
        indices (np.ndarray): Integer population indices eligible for this operation.
        device (str): Device on which the model runs.
        batch_size (int): Maximum inference populations per call.

    Returns:
        np.ndarray: Float32 original-unit change predictions in requested row order.
    """
    if (
        indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any((indices < 0) | (indices >= inputs.data.rows.height))
    ):
        raise ValueError("Prediction indices must identify prepared populations.")
    tensors = _device_tensors(inputs, device)
    model.to(device).eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = torch.as_tensor(indices[start : start + batch_size], device=device)
            predictions.append(_forward(model, method, tensors, batch).cpu().numpy())
    result = (
        np.concatenate(predictions)
        if predictions
        else np.empty((0, len(inputs.data.output_gene_ids)), dtype=np.float32)
    )
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite predicted expression changes.")
    return result


def _population_rmse(
    model: nn.Module,
    method: NeuralMethod,
    tensors: dict[str, torch.Tensor],
    indices: np.ndarray,
    weights: np.ndarray,
    batch_size: int,
    device: str,
) -> float:
    """Evaluate a complete authorized partition with its population weights.

    Args:
        model (nn.Module): Predictor in evaluation mode.
        method (NeuralMethod): Forward-input family.
        tensors (dict[str, torch.Tensor]): Aligned predictor inputs and outcomes.
        indices (np.ndarray): Fitting or validation population indices.
        weights (np.ndarray): Unit-mass weights aligned with the selected indices.
        batch_size (int): Inference batch size.
        device (str): Predictor device.

    Returns:
        float: Mean population RMSE in original log-expression units.
    """
    squared_errors = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = torch.as_tensor(indices[start : start + batch_size], device=device)
            errors = _forward(model, method, tensors, selected) - tensors["target"][selected]
            squared_errors.append(errors.square().mean(dim=1).cpu().numpy())
    value = float(weights @ np.sqrt(np.concatenate(squared_errors)))
    if not np.isfinite(value):
        raise FloatingPointError("Nonfinite full-partition RMSE.")
    return value


@validate_arguments
def fit_mean_response(
    inputs: MeanResponseFitInputs,
    method: NeuralMethod,
    settings: MeanResponseFitSettings,
    output: Path,
    *,
    device: str,
) -> dict:
    """Fit one required neural arm and retain its validation-selected checkpoint.

    Args:
        inputs (MeanResponseFitInputs): Independently prepared task with frozen memberships.
        method (NeuralMethod): One declared arm, with a rewired graph supplied when needed.
        settings (MeanResponseFitSettings): Frozen finite optimization recipe.
        output (Path): Fresh run directory.
        device (str): Explicit CPU or CUDA allocation.

    Returns:
        dict: Selection, stopping, timing and artifact identity evidence; no outer scores.
    """
    output.mkdir(parents=True, exist_ok=False)
    resolved = {
        "method": method,
        "settings": settings.model_dump(mode="json"),
        "inputs": _input_identity(inputs),
        "device": device,
    }
    mlp_input_transform = None
    if method in ("mlp", "mlp_annotations"):
        resolved["mlp_input_transform"] = mlp_input_transform_definition(
            settings.feature_scale_floor
        )
        features = mean_response_features(inputs)["base" if method == "mlp" else "annotations"]
        mlp_input_transform = fit_mean_response_mlp_input_transform(
            features,
            inputs.data.fitting_weights,
            2 * len(inputs.graph.expression_gene_ids),
            settings.feature_scale_floor,
        )
    write_json(output / "settings.json", resolved)
    torch.manual_seed(settings.seed)
    torch.set_float32_matmul_precision("highest")
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(settings.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    model = _build_model(inputs, method, settings, mlp_input_transform=mlp_input_transform).to(
        device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    tensors = _device_tensors(inputs, device)
    weights = torch.as_tensor(inputs.data.fitting_weights, dtype=torch.float64)
    generator = torch.Generator(device="cpu").manual_seed(settings.seed)
    validation = np.flatnonzero(inputs.data.rows["split"].to_numpy() == "validation")
    validation_weights = mean_response_population_weights(
        inputs.data.rows, inputs.data.rows["split"].to_numpy() == "validation"
    )[validation]
    fitting_indices = np.flatnonzero(inputs.data.fitting_weights > 0)
    best = float("inf")
    stopping_best = float("inf")
    best_step = 0
    stale = 0
    trace = []
    started = time.perf_counter()
    previous_time = started
    previous_step = 0
    validation_seconds = 0.0
    try:
        for step in range(settings.steps + 1):
            if step == 0 and 0 not in settings.diagnostic_steps:
                continue
            loss, gradient_norm = None, None
            if step:
                model.train()
                batch = torch.multinomial(
                    weights, settings.batch_size, replacement=True, generator=generator
                ).to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction = _forward(model, method, tensors, batch)
                loss = (prediction - tensors["target"][batch]).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite fitting loss at update {step}.")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings.gradient_clip, error_if_nonfinite=True
                )
                optimizer.step()
            regular_check = step > 0 and (
                step % settings.validation_every == 0 or step == settings.steps
            )
            if not regular_check and step not in settings.diagnostic_steps:
                continue
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            validation_started = time.perf_counter()
            model.eval()
            rmse = _population_rmse(
                model, method, tensors, validation, validation_weights, settings.batch_size, device
            )
            fitting_rmse = (
                _population_rmse(
                    model,
                    method,
                    tensors,
                    fitting_indices,
                    inputs.data.fitting_weights[fitting_indices],
                    settings.batch_size,
                    device,
                )
                if settings.evaluate_fitting
                else None
            )
            validation_elapsed = time.perf_counter() - validation_started
            validation_seconds += validation_elapsed
            if rmse < best:
                best, best_step = rmse, step
                torch.save(model.state_dict(), output / "best.pt")
            if regular_check:
                if rmse < stopping_best - settings.validation_minimum_improvement:
                    stopping_best, stale = rmse, 0
                else:
                    stale += 1
            elapsed = time.perf_counter() - started
            trace.append(
                {
                    "step": step,
                    "fitting_minibatch_mse": float(loss.detach()) if loss is not None else None,
                    **({"fitting_rmse": fitting_rmse} if settings.evaluate_fitting else {}),
                    "validation_rmse": rmse,
                    "best_validation_rmse": best,
                    "gradient_norm": float(gradient_norm) if gradient_norm is not None else None,
                    "elapsed_seconds": elapsed,
                    "update_seconds": (validation_started - previous_time)
                    / max(1, step - previous_step),
                    "validation_seconds": validation_elapsed,
                }
            )
            pl.DataFrame(trace).write_parquet(output / "training.parquet")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "sampling_rng": generator.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "best_step": best_step,
                    "best_rmse": best,
                    "stopping_best": stopping_best,
                    "stale": stale,
                },
                output / "last.pt",
            )
            print(json.dumps({"method": method, "task": inputs.data.task, **trace[-1]}), flush=True)
            previous_time, previous_step = time.perf_counter(), step
            if stale >= settings.validation_patience:
                break
    except Exception as error:
        write_json(
            output / "failure.json",
            {
                "error_type": type(error).__name__,
                "message": str(error),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        raise
    summary = {
        "method": method,
        "task": inputs.data.task,
        "best_step": best_step,
        "best_validation_rmse": best,
        "completed_steps": step,
        "stopping_reason": "validation_patience"
        if stale >= settings.validation_patience
        else "budget",
        "elapsed_seconds": time.perf_counter() - started,
        "validation_seconds": validation_seconds,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()
        if device.startswith("cuda")
        else 0,
        "best_checkpoint_sha256": compute_file_sha256(output / "best.pt"),
        "settings_sha256": compute_file_sha256(output / "settings.json"),
        "outer_inspected": False,
    }
    write_json(output / "summary.json", summary)
    return summary


@validate_arguments
def restore_mean_response_model(
    directory: Path,
    inputs: MeanResponseFitInputs,
    *,
    device: str,
    legacy_mlp_raw_inputs: bool = False,
) -> tuple[nn.Module, NeuralMethod, MeanResponseFitSettings]:
    """Restore the selected model and reject any changed feature or graph identity.

    Args:
        directory (Path): Completed fitting run.
        inputs (MeanResponseFitInputs): Inputs matching the run's recorded identities.
        device (str): Allowed execution-device override.
        legacy_mlp_raw_inputs (bool): Explicitly permit historical MLP artifacts with no
            transform mapping or buffers; never used for corrected fits or final evaluation.

    Returns:
        tuple[nn.Module, NeuralMethod, MeanResponseFitSettings]: Restored model and saved recipe.
    """
    resolved = json.loads((directory / "settings.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if resolved["inputs"] != _input_identity(inputs):
        raise ValueError("Saved model inputs or graph identity differ from supplied inputs.")
    for name, key in (("best.pt", "best_checkpoint_sha256"), ("settings.json", "settings_sha256")):
        if compute_file_sha256(directory / name) != summary[key]:
            raise ValueError(f"Saved fitted-model checksum mismatch: {name}")
    settings = MeanResponseFitSettings.model_validate(resolved["settings"])
    method = resolved["method"]
    state = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    mlp_input_transform = None
    legacy = False
    if method in ("mlp", "mlp_annotations"):
        if "mlp_input_transform" not in resolved:
            if not legacy_mlp_raw_inputs:
                raise ValueError("Saved MLP lacks its required input transform mapping.")
            if any(name in state for name in ("input_center", "input_scale", "input_active")):
                raise ValueError("Legacy raw MLP restoration cannot accept transformed buffers.")
            legacy = True
        else:
            if resolved["mlp_input_transform"] != mlp_input_transform_definition(
                settings.feature_scale_floor
            ):
                raise ValueError(
                    "Saved MLP input transform mapping differs from the supported recipe."
                )
            required = {
                "input_center": torch.float32,
                "input_scale": torch.float32,
                "input_active": torch.bool,
            }
            for name, dtype in required.items():
                if (
                    name not in state
                    or not isinstance(state[name], torch.Tensor)
                    or state[name].dtype != dtype
                ):
                    raise ValueError(
                        f"Saved MLP input transform buffer is missing or invalid: {name}"
                    )
            mlp_input_transform = MeanResponseMLPInputTransform(
                center=state["input_center"].numpy(),
                scale=state["input_scale"].numpy(),
                active=state["input_active"].numpy(),
                continuous_dim=2 * len(inputs.graph.expression_gene_ids),
            )
            continuous_active = mlp_input_transform.active[: mlp_input_transform.continuous_dim]
            continuous_scale = mlp_input_transform.scale[: mlp_input_transform.continuous_dim]
            if np.any(
                continuous_scale[continuous_active] < np.float32(settings.feature_scale_floor)
            ):
                raise ValueError("Saved MLP contains supported continuous scales below its floor.")
    model = _build_model(
        inputs,
        method,
        settings,
        mlp_input_transform=mlp_input_transform,
        legacy_mlp_raw_inputs=legacy,
    )
    for name, expected in model.named_buffers():
        actual = state[name]
        if expected.is_sparse:
            left, right = expected.coalesce(), actual.coalesce()
            equal = torch.equal(left.indices(), right.indices()) and torch.equal(
                left.values(), right.values()
            )
        else:
            equal = torch.equal(expected, actual)
        if not equal:
            raise ValueError(f"Checkpoint graph buffer differs from its declared graph: {name}")
    model.load_state_dict(state)
    return model.to(device).eval(), method, settings


@validate_arguments
def fit_mean_response_ridge(
    inputs: MeanResponseFitInputs,
    settings: MeanResponseFitSettings,
    output: Path,
    *,
    annotations: bool,
) -> dict:
    """Select one weighted ridge predictor using the fixed inner-validation grid.

    Args:
        inputs (MeanResponseFitInputs): One task's independently prepared inputs.
        settings (MeanResponseFitSettings): Feature floor and finite penalty grid.
        output (Path): Fresh selected-predictor artifact directory.
        annotations (bool): Include public target indicators and missing-target flag.

    Returns:
        dict: Selected penalty, validation criterion and recorded computation time.
    """
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    features = mean_response_features(inputs)["annotations" if annotations else "base"].astype(
        np.float64
    )
    fitting = inputs.data.rows["split"].to_numpy() == "fitting"
    validation = inputs.data.rows["split"].to_numpy() == "validation"
    weights = inputs.data.fitting_weights[fitting]
    center = weights @ features[fitting]
    scale = np.maximum(
        np.sqrt(weights @ (features[fitting] - center) ** 2), settings.feature_scale_floor
    )
    standardized = (features - center) / scale
    validation_weights = mean_response_population_weights(inputs.data.rows, validation)[validation]
    feature_center = weights @ standardized[fitting]
    target_center = weights @ inputs.data.target_change[fitting]
    root_weights = np.sqrt(weights)[:, None]
    design = root_weights * (standardized[fitting] - feature_center)
    response = root_weights * (inputs.data.target_change[fitting] - target_center)
    eigenvalues, eigenvectors = eigh(design @ design.T)
    eigenvalues = np.maximum(eigenvalues, 0)
    response_projection = eigenvectors.T @ response
    validation_projection = ((standardized[validation] - feature_center) @ design.T) @ eigenvectors
    scores = []
    best = float("inf")
    for penalty in settings.ridge_penalties:
        prediction = validation_projection @ (
            response_projection / (eigenvalues[:, None] + penalty)
        )
        prediction += target_center
        rmse = float(
            validation_weights
            @ np.sqrt(np.mean((prediction - inputs.data.target_change[validation]) ** 2, axis=1))
        )
        if not np.isfinite(rmse):
            raise FloatingPointError("Nonfinite ridge validation RMSE.")
        scores.append({"penalty": penalty, "validation_rmse": rmse})
        if rmse < best:
            best, selected = rmse, penalty
    coefficients = (design.T @ eigenvectors) @ (
        response_projection / (eigenvalues[:, None] + selected)
    )
    np.savez_compressed(
        output / "model.npz",
        center=center,
        scale=scale,
        coefficients=coefficients.T,
        intercept=target_center - feature_center @ coefficients,
    )
    resolved = {
        "annotations": annotations,
        "settings": settings.model_dump(mode="json"),
        "inputs": _input_identity(inputs),
        "weight_normalization": "sum_one",
        "solver": "one weighted dual-kernel eigendecomposition shared by all penalties",
    }
    write_json(output / "settings.json", resolved)
    summary = {
        "selected_penalty": selected,
        "best_validation_rmse": best,
        "grid": scores,
        "elapsed_seconds": time.perf_counter() - started,
        "outer_inspected": False,
        "model_sha256": compute_file_sha256(output / "model.npz"),
        "settings_sha256": compute_file_sha256(output / "settings.json"),
    }
    write_json(output / "summary.json", summary)
    return summary


@validate_arguments
def validate_mean_response_query(
    fitted_inputs: MeanResponseFitInputs, query_inputs: MeanResponseFitInputs
) -> None:
    """Require sealed development data to remain unchanged when outer rows are appended.

    Args:
        fitted_inputs (MeanResponseFitInputs): Exact sealed inputs used for fitting/restoration.
        query_inputs (MeanResponseFitInputs): New artifact with appended outer measurements.

    Returns:
        None: Reject changed fitted axes, measurements, transforms, or public feature identities.
    """
    original, query = fitted_inputs.data, query_inputs.data
    if original.outer_response_status != "sealed" or query.outer_response_status != "included":
        raise ValueError("Query prediction requires sealed development and released outer inputs.")
    if original.task != query.task or original.settings != query.settings:
        raise ValueError("Query task and preparation settings must retain the fitted contract.")
    if original.gene_ids != query.gene_ids or original.output_gene_ids != query.output_gene_ids:
        raise ValueError("Query gene axes must exactly retain their fitted order.")
    if (
        fitted_inputs.drug_ids != query_inputs.drug_ids
        or _graph_identity(fitted_inputs.graph) != _graph_identity(query_inputs.graph)
        or not np.array_equal(fitted_inputs.fingerprints, query_inputs.fingerprints)
    ):
        raise ValueError("Query public features and graph must equal the frozen fitting catalog.")
    count = original.rows.height
    if query.rows.height <= count or not original.rows.equals(query.rows.head(count)):
        raise ValueError("Query rows must retain an unchanged development prefix.")
    if set(query.rows.slice(count)["split"]) != {"outer"}:
        raise ValueError("Only outer rows can be appended to frozen development data.")
    if not original.contexts.equals(query.contexts):
        raise ValueError("Query contexts must equal the frozen prediction-time control catalog.")
    for name in ("target_change", "treated_mean", "fitting_weights"):
        if not np.array_equal(getattr(original, name), getattr(query, name)[:count]):
            raise ValueError(f"Query changed development measurements or weights: {name}")
    for name in (
        "control_mean",
        "control_spread",
        "selection_mean",
        "selection_scale",
        "control_mean_center",
        "control_mean_scale",
        "control_spread_center",
        "control_spread_scale",
        "target_center",
        "target_scale",
        "target_control_mean",
    ):
        left, right = getattr(original, name), getattr(query, name)
        if (left is None) != (right is None) or (
            left is not None and not np.array_equal(left, right)
        ):
            raise ValueError(f"Query changed a frozen reference or fitted transform: {name}")
    for name in ("predictor_control_mean", "predictor_control_spread"):
        left, right = getattr(fitted_inputs, name), getattr(query_inputs, name)
        if (left is None) != (right is None) or (
            left is not None and not np.array_equal(left, right)
        ):
            raise ValueError(f"Query changed the declared information intervention: {name}")


@validate_arguments
def predict_mean_response_ridge(
    directory: Path,
    inputs: MeanResponseFitInputs,
    indices: np.ndarray,
    *,
    query_inputs: MeanResponseFitInputs | None = None,
) -> np.ndarray:
    """Restore a selected ridge fit using its own recorded feature transformations.

    Args:
        directory (Path): Completed selected ridge run.
        inputs (MeanResponseFitInputs): Exactly matching prepared task inputs.
        indices (np.ndarray): Integer rows authorized for prediction.
        query_inputs (MeanResponseFitInputs | None): Released outer rows appended to frozen data.

    Returns:
        np.ndarray: Original-unit expression-change predictions.
    """
    resolved = json.loads((directory / "settings.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if resolved["inputs"] != _input_identity(inputs):
        raise ValueError("Ridge inputs differ from the fitted data and feature identity.")
    for name, key in (("model.npz", "model_sha256"), ("settings.json", "settings_sha256")):
        if compute_file_sha256(directory / name) != summary[key]:
            raise ValueError(f"Saved ridge checksum mismatch: {name}")
    if query_inputs is not None:
        validate_mean_response_query(inputs, query_inputs)
        inputs = query_inputs
    if (
        indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any((indices < 0) | (indices >= inputs.data.rows.height))
    ):
        raise ValueError("Ridge prediction indices must identify prepared populations.")
    features = mean_response_features(inputs)["annotations" if resolved["annotations"] else "base"]
    with np.load(directory / "model.npz", allow_pickle=False) as arrays:
        result = ((features[indices] - arrays["center"]) / arrays["scale"]) @ arrays[
            "coefficients"
        ].T
        result += arrays["intercept"]
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite restored ridge prediction.")
    return result


@validate_arguments
def simple_mean_response_predictions(inputs: MeanResponseFitInputs) -> dict[str, np.ndarray]:
    """Construct eligible references using fitting responses and query context only.

    Args:
        inputs (MeanResponseFitInputs): One prepared task with explicit fitting membership.

    Returns:
        dict[str, np.ndarray]: Row-aligned no-change, shared-shift and eligible known-drug shifts.
    """
    data = inputs.data
    fitting = data.rows["split"].to_numpy() == "fitting"
    records = data.rows.to_dicts()
    groups: dict[tuple, list[np.ndarray]] = {}
    for i in np.flatnonzero(fitting):
        row = records[i]
        groups.setdefault((row["cell_line"], row["drug"], row["plate"]), []).append(
            data.target_change[i]
        )
    conditions = {key: np.mean(value, axis=0) for key, value in groups.items()}
    shared = []
    known = []
    for row in records:
        if data.task == "unseen_compound":
            values = [
                value
                for (line, _, plate), value in conditions.items()
                if line == row["cell_line"] and plate == row["plate"]
            ]
            if not values:
                raise ValueError("Shared-shift reference lacks eligible line/plate coverage.")
            shared.append(np.mean(values, axis=0))
        else:
            by_line: dict[str, list[np.ndarray]] = {}
            drug_values = []
            for (line, drug, plate), value in conditions.items():
                if plate == row["plate"]:
                    by_line.setdefault(line, []).append(value)
                    if drug == row["drug"]:
                        drug_values.append(value)
            if not by_line or not drug_values:
                raise ValueError("Transfer references lack eligible line/drug/plate coverage.")
            shared.append(np.mean([np.mean(values, axis=0) for values in by_line.values()], axis=0))
            known.append(np.mean(drug_values, axis=0))
    result = {"no_change": np.zeros_like(data.target_change), "shared_shift": np.stack(shared)}
    if data.task == "unseen_line":
        result["known_drug"] = np.stack(known)
    return result
