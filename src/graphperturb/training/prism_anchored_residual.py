"""Fit fixed PRISM corrections to out-of-fold elastic-net residuals."""

import json
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import torch
from pydantic import Field, PositiveFloat, PositiveInt

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.features.prism_expression import ExpressionTransform, drug_means
from graphperturb.metrics.prism_graph_metrics import metrics
from graphperturb.models.prism_signaling import make_matched_model
from graphperturb.training.prism_crossfit import crossfit_anchor
from graphperturb.training.prism_graph_settings import (
    Digest,
    ElasticPolicy,
    ElasticReferenceSettings,
)
from graphperturb.utils.array_io import load_arrays, sha256, write_json
from graphperturb.utils.validation import StrictModel

ANCHOR = "elastic_net_anchor"
ARMS = ("fingerprint_mlp", "nodewise", "rgcn")
CONTRASTS = (
    ("fingerprint_mlp", ANCHOR),
    ("nodewise", ANCHOR),
    ("rgcn", ANCHOR),
    ("rgcn", "nodewise"),
    ("rgcn", "fingerprint_mlp"),
)


class AnchoredResidualSettings(StrictModel):
    """Declare the frozen fitting groups, correction model, and paired resampling."""

    anchor_config: str = "prism_elastic_net.yaml"
    fit_observations: PositiveInt
    validation_observations: PositiveInt
    inner_tissues: Annotated[list[list[str]], Field(min_length=3, max_length=3)]
    seeds: Annotated[list[int], Field(min_length=1)]
    epochs: PositiveInt = 4
    learning_rate: PositiveFloat = 0.001
    weight_decay: Annotated[float, Field(ge=0)] = 0.0001
    batch_cells: PositiveInt = 16
    context_genes: PositiveInt = 256
    context_components: PositiveInt = 32
    hidden: PositiveInt = 12
    gene_embedding: PositiveInt = 8
    context_width: PositiveInt = 16
    drug_width: PositiveInt = 16
    gate_hidden: PositiveInt = 8
    gate_initial_bias: float = 4.0
    layers: PositiveInt = 2
    residual_scale: PositiveFloat = 0.25
    bootstrap_draws: PositiveInt = 2000
    bootstrap_seed: Annotated[int, Field(ge=0)]
    saved_oof_sha256: Digest
    saved_anchor_sha256: Digest


def _reference_inputs(
    data: Benchmark,
    reference: Path,
    settings: AnchoredResidualSettings,
    anchor: ElasticReferenceSettings,
) -> tuple[Path, tuple[np.ndarray, ...]]:
    """Check that the saved elastic-net reference uses the declared data, grid, and groups.

    Args:
        data (Benchmark): Frozen dataset with fitting and validation axes.
        reference (Path): Completed elastic-net output directory.
        settings (AnchoredResidualSettings): Frozen tissue groups.
        anchor (ElasticReferenceSettings): Expected anchor dataset and solver policy.

    Returns:
        tuple: Validation prediction path and fitting-row positions for the three inner groups.
    """
    if sha256(data.root / "manifest.json") != anchor.dataset_manifest_sha256:
        raise ValueError("Dataset differs from the frozen elastic-net reference.")
    lock = json.loads((reference / "protocol_lock.json").read_text())["plan"]
    recorded_policy = ElasticPolicy.model_validate(lock["elastic_net"])
    descriptions = {"calibration_policy", "nonconvergence_policy"}
    if (
        lock["dataset_manifest_sha256"] != anchor.dataset_manifest_sha256
        or recorded_policy.model_dump(exclude=descriptions)
        != anchor.elastic_net.model_dump(exclude=descriptions)
    ):
        raise ValueError("Saved elastic net uses a different dataset or penalty policy.")
    fitting_tissues = data.groups[data.fit]
    groups = tuple(
        np.flatnonzero(np.isin(fitting_tissues, group)) for group in settings.inner_tissues
    )
    if any(not len(group) for group in groups) or not np.array_equal(
        np.sort(np.concatenate(groups)), np.arange(len(data.fit))
    ):
        raise ValueError("Configured tissue groups must partition the frozen fitting cells.")
    cell_ids = np.asarray([data.cells[i]["depmap_id"] for i in data.fit])
    saved_groups = json.loads((reference / "inner_fold_ids.json").read_text())
    expected_groups = [
        {
            "fold": fold,
            "fit_depmap_ids": cell_ids[np.setdiff1d(np.arange(len(cell_ids)), group)].tolist(),
            "validation_depmap_ids": cell_ids[group].tolist(),
        }
        for fold, group in enumerate(groups)
    ]
    if saved_groups != expected_groups:
        raise ValueError("Saved elastic-net reference uses different fitting-domain folds.")
    path = reference / "expanded_reference/validation_predictions.npz"
    # Read the axis IDs before fitting. Validation labels are read for final scoring.
    with np.load(path, allow_pickle=False) as saved:
        for key, expected in (
            ("cell_indices", data.validation),
            ("drug_indices", data.drug_indices),
            ("depmap_ids", [data.cells[i]["depmap_id"] for i in data.validation]),
            ("broad_ids", [data.drugs[j]["broad_id"] for j in data.drug_indices]),
        ):
            if not np.array_equal(saved[key], expected):
                raise ValueError(f"Elastic-net reference disagrees with frozen {key}.")
    return path, groups


def run_crossfit(
    data: Benchmark,
    reference: Path,
    output: Path,
    settings: AnchoredResidualSettings,
    anchor: ElasticReferenceSettings,
    workers: int,
) -> None:
    """Save nested out-of-fold predictions for every fitting cell and eligible drug.

    Args:
        data (Benchmark): Validated frozen PRISM data.
        reference (Path): Completed elastic-net output directory.
        output (Path): Fresh NPZ output path outside the immutable input directories.
        settings (AnchoredResidualSettings): Declared fitting groups and observation counts.
        anchor (ElasticReferenceSettings): Frozen elastic-net policy and dataset identity.
        workers (int): Number of parallel treatment workers.

    Returns:
        None: Write the out-of-fold predictions, observations, mask, and selected penalties.
    """
    path, groups = _reference_inputs(data, reference, settings, anchor)
    output = output.resolve()
    if (
        output.exists()
        or output.suffix != ".npz"
        or output.is_relative_to(data.root)
        or output.is_relative_to(reference.resolve())
    ):
        raise ValueError("Choose a fresh .npz path outside the dataset and reference run.")
    y, mask = data.labels("fit")
    if int(mask.sum()) != settings.fit_observations:
        raise ValueError("Unexpected number of observed fitting pairs.")
    with np.load(data.root / "data/cell_features.npz", allow_pickle=False) as features:
        expression = features[data.expression_key][data.fit]
    digest = sha256(path)
    predictions, selected = crossfit_anchor(
        expression, groups, y, mask, anchor.elastic_net, workers
    )
    if sha256(path) != digest:
        raise ValueError("The elastic-net prediction archive changed during cross-fitting.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(
            stream,
            prediction=predictions,
            y=y,
            mask=mask,
            fit_indices=data.fit,
            drug_indices=data.drug_indices,
            depmap_ids=np.asarray([data.cells[i]["depmap_id"] for i in data.fit]),
            selected_candidates=selected,
            anchor_sha256=np.asarray(digest),
        )


def _correction_inputs(
    data: Benchmark, settings: AnchoredResidualSettings
) -> tuple[torch.Tensor, ...]:
    """Fit cell preprocessing on fitting expression and assemble the common model inputs.

    Args:
        data (Benchmark): Frozen graph, cell partitions, and eligible treatments.
        settings (AnchoredResidualSettings): Gene and PCA component limits.

    Returns:
        tuple[torch.Tensor, ...]: Node expression, cell context, fingerprints, target
            pooling weights, edges, and relation IDs in benchmark order.
    """
    rows = np.r_[data.fit, data.validation]
    n_fit = len(data.fit)
    # Source precision determines the original variance ranking and scaling.
    with np.load(data.root / "data/cell_features.npz", allow_pickle=False) as features:
        expression = features[data.expression_key][rows]
        node = features["graph_expression"][rows]
    context = ExpressionTransform(settings.context_genes, settings.context_components).fit(
        expression[:n_fit]
    )
    scale = node[:n_fit].std(0)
    scale[scale < np.finfo(np.float32).eps] = 1
    return (
        torch.as_tensor((node - node[:n_fit].mean(0)) / scale, dtype=torch.float32),
        torch.as_tensor(context.context(expression)),
        torch.as_tensor(data.fingerprints[data.drug_indices]),
        torch.as_tensor(data.target_pool()),
        torch.as_tensor(data.edge_index),
        torch.as_tensor(data.edge_type),
    )


def _fit_correction(
    arm: str,
    features: tuple[torch.Tensor, ...],
    y: np.ndarray,
    mask: np.ndarray,
    seed: int,
    settings: AnchoredResidualSettings,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train one correction on the cross-fitted anchor residuals.

    Args:
        arm (str): Fingerprint/context, nodewise target pooling, or static R-GCN arm.
        features (tuple[torch.Tensor, ...]): Aligned feature tensors from fitting cells.
        y (np.ndarray): Fitting responses minus out-of-fold elastic-net predictions.
        mask (np.ndarray): Common observation mask for fitting pairs.
        seed (int): Initialization and batch-order seed.
        settings (AnchoredResidualSettings): Fixed architecture and optimizer settings.

    Returns:
        tuple: Validation corrections and fitting history with the trainable parameter count.
    """
    nodes, context, drugs, targets, edges, relations = features
    arch = "fingerprint_mlp" if arm == "fingerprint_mlp" else "static"
    model = make_matched_model(
        int(nodes.shape[1]),
        int(relations.max()) + 1,
        int(context.shape[1]),
        int(drugs.shape[1]),
        {**settings.model_dump(), "seed": seed},
        arch,
    )
    if arm == "nodewise":
        # Preserve relation IDs, receivers, and message counts. Every message reads
        # the receiver's own state, which removes information flow between proteins.
        edges = edges[1:].expand(2, -1).contiguous()
    weights = torch.as_tensor(mask / mask.sum(axis=0), dtype=torch.float32)
    response = torch.as_tensor(np.where(mask, y, 0), dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    history = []
    for _ in range(settings.epochs):
        total = 0.0
        for idx in torch.randperm(len(y), generator=generator).split(settings.batch_cells):
            optimizer.zero_grad(set_to_none=True)
            pred = model(nodes[idx], context[idx], drugs, targets, edges, relations)[0]
            numerator = ((pred - response[idx]).square() * weights[idx]).sum()
            loss = numerator / weights[idx].sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite correction loss.")
            loss.backward()
            optimizer.step()
            total += float(numerator.detach())
        history.append(total / y.shape[1])
    model.eval()
    with torch.no_grad():
        corrections = np.concatenate(
            [
                model(nodes[idx], context[idx], drugs, targets, edges, relations)[0].numpy()
                for idx in torch.arange(len(y), len(nodes)).split(settings.batch_cells)
            ]
        )
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return corrections, dict(seed=seed, fitting_residual_mse=history, parameters=parameters)


def _paired_mse(
    predictions: dict[str, np.ndarray],
    y: np.ndarray,
    mask: np.ndarray,
    settings: AnchoredResidualSettings,
) -> dict[str, dict[str, Any]]:
    """Resample shared validation lines and paired optimization seeds.

    Args:
        predictions (dict[str, np.ndarray]): Arm arrays shaped [seed slots, cells, treatments].
        y (np.ndarray): Validation responses in the same cell and treatment order.
        mask (np.ndarray): Boolean common observation mask.
        settings (AnchoredResidualSettings): Bootstrap draws and deterministic random seed.

    Returns:
        dict[str, dict[str, Any]]: Candidate-minus-reference MSE and 95% percentile limits.
    """
    rng = np.random.default_rng(settings.bootstrap_seed)
    draws, n_seeds = settings.bootstrap_draws, len(settings.seeds)
    line_weights = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=draws)
    seed_weights = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=draws)
    denominator = line_weights @ mask.astype(float)
    if (denominator <= 0).any():
        raise ValueError("A fixed bootstrap draw has an unobserved treatment.")
    report = {}
    for arm, reference in CONTRASTS:
        delta = np.where(mask, (predictions[arm] - y) ** 2 - (predictions[reference] - y) ** 2, 0)
        # Recompute the denominator for each resample before averaging across drugs.
        values = np.stack([(line_weights @ slot / denominator).mean(1) for slot in delta], axis=1)
        means = np.sum(values * seed_weights, axis=1) / n_seeds
        report[f"{arm}_minus_{reference}"] = {
            "difference": float((delta.sum(1) / mask.sum(0)).mean()),
            "interval_95": np.quantile(means, [0.025, 0.975]).tolist(),
            "training_seed_resampling": n_seeds > 1,
            "training_fits": n_seeds,
            "scope": (
                "Exploratory paired cell and optimization-seed bootstrap."
                if n_seeds > 1 else
                "Paired cell uncertainty conditional on one fit; no optimization-seed uncertainty."
            ),
        }
    return report


def score_corrections(
    data: Benchmark, saved: dict[str, np.ndarray], settings: AnchoredResidualSettings
) -> dict[str, Any]:
    """Score the original or regenerated predictions against the frozen validation grid.

    Args:
        data (Benchmark): Validated PRISM data supplying authoritative responses and IDs.
        saved (dict[str, np.ndarray]): Validation prediction archive with matched arms and axes.
        settings (AnchoredResidualSettings): Seed slots, observation count, and bootstrap policy.

    Returns:
        dict[str, Any]: Mean and per-seed scores with exploratory paired MSE intervals.
    """
    y, mask = data.labels("validation")
    ids = np.asarray([data.drugs[j]["broad_id"] for j in data.drug_indices])
    depmap = np.asarray([data.cells[i]["depmap_id"] for i in data.validation])
    if (
        not np.array_equal(saved["mask"], mask)
        or saved["y"].shape != y.shape
        or not np.array_equal(saved["y"][mask], y[mask])
        or not np.array_equal(saved["broad_ids"], ids)
        or not np.array_equal(saved["depmap_ids"], depmap)
        or int(mask.sum()) != settings.validation_observations
        or (mask.sum(axis=1) < 20).any()
    ):
        raise ValueError("Predictions must match the frozen PRISM validation observations.")
    predictions = {key: saved[key] for key in (ANCHOR, *ARMS)}
    means = drug_means(*data.labels("fit"))
    per_fit = {}
    columns = {
        "equal_drug_mse": "mean_per_drug_mse",
        "within_drug_concordance": "mean_within_drug_pair_concordance",
        "precision_at_20": "mean_precision_at_20",
    }
    for arm, values in predictions.items():
        slots = 1 if arm == ANCHOR else len(settings.seeds)
        if values.shape != (slots, *y.shape):
            raise ValueError(f"Unexpected seed, cell, or treatment axes for {arm}.")
        rows = []
        for prediction in values:
            summary, _, _ = metrics(y, prediction, mask, means, ids)
            rows.append({name: summary[key] for name, key in columns.items()})
        per_fit[arm] = rows
    return {
        "validation_observations": int(mask.sum()),
        "validation_lines": len(y),
        "eligible_drugs": len(ids),
        "scores": {
            arm: {key: float(np.mean([row[key] for row in rows])) for key in columns}
            for arm, rows in per_fit.items()
        },
        "individual_fits": per_fit,
        "paired_mse": _paired_mse(predictions, y, mask, settings),
    }


def run_corrections(
    data: Benchmark,
    reference: Path,
    crossfit: Path,
    output: Path,
    settings: AnchoredResidualSettings,
    anchor: ElasticReferenceSettings,
) -> dict[str, Any]:
    """Train the matched correction arms and evaluate them against the frozen anchor.

    Args:
        data (Benchmark): Validated frozen PRISM dataset.
        reference (Path): Completed elastic-net reference directory.
        crossfit (Path): Out-of-fold fitting prediction archive.
        output (Path): Fresh output directory for validation predictions and metrics.
        settings (AnchoredResidualSettings): Frozen correction and resampling settings.
        anchor (ElasticReferenceSettings): Frozen anchor policy and dataset identity.

    Returns:
        dict[str, Any]: Scores, paired intervals, and fitting summaries.
    """
    path, _ = _reference_inputs(data, reference, settings, anchor)
    output = output.resolve()
    if (
        output.exists()
        or output.is_relative_to(data.root)
        or output.is_relative_to(reference.resolve())
    ):
        raise ValueError("Choose a fresh output directory outside the dataset and reference.")
    archive = load_arrays(crossfit)
    y, mask = data.labels("fit")
    expected = {
        "fit_indices": data.fit,
        "drug_indices": data.drug_indices,
        "depmap_ids": [data.cells[i]["depmap_id"] for i in data.fit],
        "mask": mask,
    }
    if (
        any(not np.array_equal(archive[key], value) for key, value in expected.items())
        or archive["y"].shape != y.shape
        or not np.array_equal(archive["y"][mask], y[mask])
        or archive["prediction"].shape != y.shape
        or not np.isfinite(archive["prediction"]).all()
        or int(mask.sum()) != settings.fit_observations
    ):
        raise ValueError("Out-of-fold predictions disagree with the frozen fitting observations.")
    digest = sha256(path)
    if "anchor_sha256" in archive:
        compatible = archive["anchor_sha256"].item() == digest
    else:
        # The original saved out-of-fold file predates the anchor digest field.
        compatible = (
            digest == settings.saved_anchor_sha256 and sha256(crossfit) == settings.saved_oof_sha256
        )
    if not compatible:
        raise ValueError("Out-of-fold predictions belong to a different elastic-net anchor.")
    residual = np.where(mask, y - archive["prediction"], 0)
    features = _correction_inputs(data, settings)
    corrections, fits = {}, {}
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for arm in ARMS:
            runs = [
                _fit_correction(arm, features, residual, mask, seed, settings)
                for seed in settings.seeds
            ]
            deltas, history = zip(*runs, strict=True)
            corrections[arm] = settings.residual_scale * np.stack(deltas)
            fits[arm] = list(history)
    finally:
        torch.set_num_threads(n_threads)
    # Open saved development-validation labels only after all corrections have fitted.
    if sha256(path) != digest:
        raise ValueError("The elastic-net prediction archive changed during correction fitting.")
    saved = load_arrays(path)
    baseline = saved["prediction"]
    predictions = {key: saved[key] for key in ("y", "mask", "broad_ids", "depmap_ids")}
    predictions[ANCHOR] = baseline[None]
    predictions.update({arm: baseline + values for arm, values in corrections.items()})
    report = score_corrections(data, predictions, settings)
    report.update(
        fitting_oof_anchor_mse=float((np.sum(residual**2, axis=0) / mask.sum(0)).mean()),
        fitting=fits,
        settings=settings.model_dump(),
        anchor_predictions_sha256=digest,
    )
    output.mkdir(parents=True)
    np.savez_compressed(output / "validation_predictions.npz", **predictions)
    write_json(output / "results.json", report)
    return report
