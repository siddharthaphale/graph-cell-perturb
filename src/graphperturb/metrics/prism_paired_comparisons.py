"""Summarize saved PRISM predictions with the original paired cell/seed bootstrap."""

import json
from pathlib import Path
from typing import Annotated, Self

import numpy as np
from pydantic import Field, model_validator
from threadpoolctl import threadpool_limits

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.metrics.prism_graph_metrics import metrics
from graphperturb.utils.array_io import load_arrays, sha256, write_csv, write_json
from graphperturb.utils.validation import StrictModel


class PairedComparisonSettings(StrictModel):
    """Declare all stochastic repeats and contrasts before reading saved scores."""

    seeds: list[Annotated[int, Field(ge=0)]]
    repetitions: Annotated[int, Field(gt=0)]
    seed: Annotated[int, Field(ge=0)]
    contrasts: list[Annotated[list[str], Field(min_length=2, max_length=2)]]

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Provide distinct paired optimization seeds.")
        if not self.contrasts or len({tuple(pair) for pair in self.contrasts}) != len(self.contrasts):
            raise ValueError("Provide a nonempty, unique contrast inventory.")
        if any(a == b for a, b in self.contrasts):
            raise ValueError("A paired contrast must name different methods.")
        return self


def crossed_paired_intervals(
    y: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    repetitions: int,
    seed: int,
) -> dict:
    """Resample validation lines jointly and optimization slots as originally reported.

    Inputs have shape [seeds, lines, drugs]; deterministic references repeat their
    one prediction in each slot. Scores average fits, never ensemble predictions.
    The RNG ordering and percentile calculation match the archived implementation.
    """
    if (
        candidate.shape != reference.shape
        or candidate.ndim != 3
        or candidate.shape[0] < 1
        or candidate.shape[1:] != y.shape
        or mask.shape != y.shape
        or mask.dtype != np.bool_
        or not np.isfinite(y[mask]).all()
        or not np.isfinite(candidate).all()
        or not np.isfinite(reference).all()
        or not mask.sum(0).all()
    ):
        raise ValueError("Paired arrays must share finite predictions and evaluable axes.")
    differences = np.where(mask[None], (candidate - y[None]) ** 2 - (reference - y[None]) ** 2, 0)
    per_seed = (differences.sum(1) / mask.sum(0)[None]).mean(1)
    rng = np.random.default_rng(seed)
    conditional, crossed = np.empty(repetitions), np.empty(repetitions)
    cells, seeds = len(y), len(candidate)
    numeric_mask = mask.astype(np.float64)
    with threadpool_limits(limits=2):
        for draw in range(repetitions):
            sampled_cells = rng.integers(cells, size=cells)
            weights = np.bincount(sampled_cells, minlength=cells).astype(np.float64)
            denominator = weights @ numeric_mask
            if (denominator == 0).any():
                raise ValueError("A bootstrap draw has a drug with no observations; none is dropped.")
            numerator = np.einsum("c,scd->sd", weights, differences)
            values = (numerator / denominator[None]).mean(1)
            conditional[draw] = values.mean()
            if seeds > 1:
                sampled_seeds = rng.integers(seeds, size=seeds)
                crossed[draw] = values[sampled_seeds].mean()
            else:
                crossed[draw] = conditional[draw]
    return {
        "mean_seed_equal_drug_mse_difference": float(per_seed.mean()),
        "per_seed_equal_drug_mse_difference": per_seed.tolist(),
        "conditional_cell_95_ci": np.percentile(conditional, [2.5, 97.5]).tolist(),
        "crossed_seed_cell_95_ci": np.percentile(crossed, [2.5, 97.5]).tolist(),
        "biological_validation_units": cells,
        "paired_training_seeds": seeds,
        "predictions_ensembled": False,
        "scope": "Exploratory percentile intervals; fixed panel and inspected validation tissues.",
    }


def check_prediction_observations(arrays: dict, baseline: dict) -> None:
    """Require identical observations, masks, means and identifiers in every archive."""
    for field in (
        "y", "mask", "cell_indices", "drug_indices", "fit_drug_means", "depmap_ids", "broad_ids"
    ):
        a, b = arrays[field], baseline[field]
        equal = np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fc" else np.array_equal(a, b)
        if not equal:
            raise ValueError(f"Reference observations differ: {field}")
    if arrays["prediction"].shape != baseline["y"].shape or not np.isfinite(arrays["prediction"]).all():
        raise ValueError("Predictions must cover the common observation grid.")


def summarize_saved_comparisons(
    dataset: Path, inputs_path: Path, output: Path, settings: PairedComparisonSettings
) -> dict:
    """Score an explicit model/seed manifest without model selection or fitting.

    The JSON input contains ``dataset_manifest_sha256`` and ``models``. Each
    model maps to a list of ``{seed, predictions, sha256}`` records; deterministic
    references have one record with a null seed. Paths resolve beside this file.
    """
    dataset, inputs_path, output = dataset.resolve(), inputs_path.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(dataset):
        raise FileExistsError("Choose a fresh summary directory outside the dataset.")
    inputs = json.loads(inputs_path.read_text())
    if sha256(dataset / "manifest.json") != inputs["dataset_manifest_sha256"]:
        raise ValueError("Dataset manifest differs from the declared prediction source.")
    data = Benchmark(dataset)
    y, mask = data.labels("validation")
    from graphperturb.features.prism_expression import drug_means

    means = drug_means(*data.labels("fit"))
    baseline = {
        "y": y,
        "mask": mask,
        "fit_drug_means": means,
        "cell_indices": data.validation,
        "drug_indices": data.drug_indices,
        "depmap_ids": np.asarray([data.cells[i]["depmap_id"] for i in data.validation]),
        "broad_ids": np.asarray([data.drugs[i]["broad_id"] for i in data.drug_indices]),
    }
    predictions, counts, rows, identities, fixed = {}, {}, [], {}, {}
    for name, records in inputs["models"].items():
        declared = [record["seed"] for record in records]
        deterministic = declared == [None]
        fixed[name] = deterministic
        if not deterministic and declared != settings.seeds:
            raise ValueError(f"{name}: predictions must follow the complete declared seed order.")
        arrays_by_seed = []
        for record in records:
            path = Path(record["predictions"]).expanduser()
            path = path if path.is_absolute() else inputs_path.parent / path
            path = path.resolve()
            if output.is_relative_to(path.parent) or path.is_relative_to(output):
                raise ValueError("A summary cannot be written within its source artifacts.")
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Saved predictions changed: {name}/{record['seed']}")
            arrays = load_arrays(path)
            check_prediction_observations(arrays, baseline)
            arrays_by_seed.append(arrays["prediction"])
            score = metrics(y, arrays["prediction"], mask, means, baseline["broad_ids"])[0]
            rows.append({
                "model": name,
                "seed": record["seed"],
                "equal_drug_mse": score["mean_per_drug_mse"],
                "within_drug_pair_concordance": score["mean_within_drug_pair_concordance"],
                "mean_precision_at_20": score["mean_precision_at_20"],
            })
            identities[str(path)] = record["sha256"]
        counts[name] = len(records)
        predictions[name] = (
            np.repeat(arrays_by_seed[0][None], len(settings.seeds), axis=0)
            if deterministic else np.stack(arrays_by_seed)
        )
    missing = {name for pair in settings.contrasts for name in pair} - predictions.keys()
    if missing:
        raise ValueError(f"Declared contrasts have missing methods: {sorted(missing)}")
    summaries = []
    for name in predictions:
        selected = [row for row in rows if row["model"] == name]
        summaries.append({
            "model": name, "training_states": counts[name],
            **{metric: float(np.mean([row[metric] for row in selected])) for metric in (
                "equal_drug_mse", "within_drug_pair_concordance", "mean_precision_at_20"
            )},
        })
    contrasts = []
    for candidate, reference in settings.contrasts:
        values = crossed_paired_intervals(
            y, predictions[candidate], predictions[reference], mask, settings.repetitions, settings.seed
        )
        deterministic_pair = fixed[candidate] and fixed[reference]
        cell_only = deterministic_pair or len(settings.seeds) == 1
        values["training_seed_resampling"] = not cell_only
        if deterministic_pair:
            values["paired_training_seeds"] = 1
            values["per_seed_equal_drug_mse_difference"] = values[
                "per_seed_equal_drug_mse_difference"
            ][:1]
            values["scope"] = (
                "Fixed saved references; paired cell uncertainty only. Seed slots repeat "
                "identical predictions and introduce no additional trained models."
            )
        elif cell_only:
            values["scope"] = (
                "Paired validation-cell uncertainty conditional on one saved fit per method; "
                "no optimization-seed uncertainty is estimated."
            )
        contrasts.append({
            "candidate": candidate, "reference": reference,
            "candidate_training_states": counts[candidate],
            "reference_training_states": counts[reference],
            **values,
            "reported_interval": values[
                "conditional_cell_95_ci" if cell_only else "crossed_seed_cell_95_ci"
            ],
        })
    output.mkdir(parents=True)
    write_json(output / "settings.json", settings.model_dump())
    write_json(output / "source_identity.json", {
        "inputs_sha256": sha256(inputs_path),
        "dataset_manifest_sha256": inputs["dataset_manifest_sha256"],
        "prediction_sha256": identities,
        "implementation_sha256": sha256(Path(__file__)),
        "holdout_scored": False,
    })
    write_csv(output / "metrics_by_seed.csv", rows)
    write_csv(output / "summary_by_model.csv", summaries)
    write_json(output / "paired_contrasts.json", contrasts)
    return {"models": summaries, "contrasts": contrasts}
