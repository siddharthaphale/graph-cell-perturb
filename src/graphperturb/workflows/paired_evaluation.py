"""Paired mean-response contrasts and validation-restoration checks."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
from pydantic import Field, NonNegativeFloat

from graphperturb.data_loaders.wells import WELL_COLUMNS
from graphperturb.metrics.drug_response import (
    MeanResponseShuffleSettings,
    build_prediction_shuffle_mappings,
    compare_mean_response_scores,
    score_mean_change_predictions,
    score_prediction_shuffles,
)
from graphperturb.training.mean_response import (
    predict_mean_response,
    predict_mean_response_ridge,
    restore_mean_response_model,
    simple_mean_response_predictions,
)
from graphperturb.training.mean_response_information import (
    MeanResponseInformationSettings,
    apply_mean_response_information,
)
from graphperturb.training.mean_response_workflow import (
    load_mean_response_fitting_inputs,
    mean_response_profile_frames,
)
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.utils.validation import StrictModel

TASKS = ("unseen_compound", "unseen_line")
CORE = (
    "state_absent_targets_absent",
    "state_present_targets_absent",
    "state_absent_targets_present",
    "state_present_targets_present",
)
INFORMATION_ARMS = (*CORE, "state_shuffled_targets_present", "state_present_targets_shuffled")
GRAPH_ARMS = ("correct", "nodewise", "rewire_1", "rewire_2", "rewire_3", "target_shuffled")
VALIDATION_TABLES = (
    "predictions",
    "wells",
    "line_compounds",
    "lines",
    "compounds",
    "overall",
    "candidate_groups",
)


class EvaluationSettings(StrictModel):
    """Record scoring streams, restoration tolerances and interpretation before release."""

    schema_version: str
    master_seed: int
    shuffle_settings: dict[str, MeanResponseShuffleSettings]
    prediction_rtol: NonNegativeFloat
    prediction_atol: NonNegativeFloat
    validation_rtol: NonNegativeFloat
    validation_atol: NonNegativeFloat
    simple_selection: str = ""
    metrics: list[str]
    effect_orientation: str = ""
    claim_definitions: dict[str, str] = Field(default_factory=dict)
    interaction: str = ""
    rewire_comparison: str = ""
    seed_summary: str = ""
    held_group_summary: str = (
        "Held-group effects conditional on the fixed partition, candidate panel and measured wells."
    )
    uncertainty: str = "Descriptive paired optimizer variation; no optimizer confidence interval."
    undefined: str = ""
    outer_scoring_gate: str = ""


def read_json(path: Path) -> dict:
    """Read a required mapping without substituting research defaults.

    Args:
        path (Path): Existing JSON file.

    Returns:
        dict: Saved mapping.
    """
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON mapping: {path}")
    return value


def write_json(path: Path, value: dict) -> None:
    """Create an immutable JSON artifact without replacing an existing file.

    Args:
        path (Path): Fresh artifact path.
        value (dict): Serializable complete record.

    Returns:
        None: Write the new file exclusively.
    """
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def bind(path: Path, hashes: dict[str, str], expected: str | None = None) -> str:
    """Check one file and retain its exact identity for the common freeze.

    Args:
        path (Path): Required existing file.
        hashes (dict[str, str]): Mutable snapshot of previously checked files.
        expected (str | None): Previously recorded digest, if supplied.

    Returns:
        str: Verified SHA256 digest.
    """
    path = path.resolve(strict=True)
    actual = compute_file_sha256(path)
    if expected is not None and actual != expected:
        raise ValueError(f"Recorded checksum mismatch: {path}")
    if str(path) in hashes and hashes[str(path)] != actual:
        raise ValueError(f"Artifact changed during verification: {path}")
    hashes[str(path)] = actual
    return actual


def required_files(job: dict) -> list[Path]:
    """List every selected-model and validation artifact required before restoration.

    Args:
        job (dict): One frozen fitting job.

    Returns:
        list[Path]: Required model, settings, policy and validation files.
    """
    root = Path(job["output"])
    names = ["summary.json", "settings.json", "information.json"]
    names += [f"validation_{name}.parquet" for name in VALIDATION_TABLES]
    names += ["model.npz"] if job["family"] == "ridge" else ["best.pt", "training.parquet"]
    return [root / name for name in names]


def restore_prediction(job: dict, inputs, indices: np.ndarray, device: str) -> np.ndarray:
    """Restore the exact recorded predictor and evaluate explicitly supplied row indices.

    Args:
        job (dict): Frozen job identity and resolved settings.
        inputs (MeanResponseFitInputs): Exact intervention-aware fitting inputs.
        indices (np.ndarray): Rows explicitly authorized by the caller.
        device (str): Device used only for neural inference.

    Returns:
        np.ndarray: Ordered original-unit predicted changes.
    """
    root = Path(job["output"])
    if job["family"] == "ridge":
        return predict_mean_response_ridge(root, inputs, indices)
    model, method, settings = restore_mean_response_model(root, inputs, device=device)
    if method != job["method"] or settings.model_dump(mode="json") != job["settings"]:
        raise ValueError("Restored method or settings differ from the frozen fitting job.")
    return predict_mean_response(
        model, inputs, method, indices, device=device, batch_size=settings.batch_size
    )


def check_job(
    job: dict, inputs, audit: dict, settings: EvaluationSettings, hashes: dict, device: str
) -> dict:
    """Verify completion and replay validation without selecting or scoring outer rows.

    Args:
        job (dict): Required completed fitting job.
        inputs (MeanResponseFitInputs): Exactly reconstructed predictor intervention.
        audit (dict): Recomputed intervention policy and assignments.
        settings (EvaluationSettings): Declared restoration tolerances.
        hashes (dict): Common mutable artifact digest map.
        device (str): Neural restoration device.

    Returns:
        dict: Independently verified validation score and selected-model identities.
    """
    root = Path(job["output"])
    for path in required_files(job):
        bind(path, hashes)
    if (root / "last.pt").exists():
        bind(root / "last.pt", hashes)
    saved, summary = read_json(root / "settings.json"), read_json(root / "summary.json")
    if saved["settings"] != job["settings"] or read_json(root / "information.json") != audit:
        raise ValueError(f"Resolved settings or information policy changed: {job['id']}")
    if summary["outer_inspected"] is not False:
        raise ValueError("A primary fit has already inspected outer responses.")
    bind(root / "settings.json", hashes, summary["settings_sha256"])
    if job["family"] == "ridge":
        if saved["annotations"] != (job["method"] == "ridge_annotations"):
            raise ValueError("Ridge target-annotation identity differs from the declared arm.")
        grid = summary["grid"]
        if [row["penalty"] for row in grid] != job["settings"]["ridge_penalties"]:
            raise ValueError("Ridge did not complete the frozen penalty grid.")
        if any(not np.isfinite(row["validation_rmse"]) for row in grid):
            raise ValueError("Ridge selection contains a nonfinite validation score.")
        if (
            min(grid, key=lambda row: row["validation_rmse"])["penalty"]
            != summary["selected_penalty"]
        ):
            raise ValueError("Ridge selected penalty disagrees with validation evidence.")
        bind(root / "model.npz", hashes, summary["model_sha256"])
    else:
        if (
            saved["method"] != job["method"]
            or summary["method"] != job["method"]
            or summary["task"] != job["task"]
        ):
            raise ValueError("Neural method/task identity differs from its required job.")
        if summary["stopping_reason"] not in {"budget", "validation_patience"}:
            raise ValueError("Neural fit has no eligible completed stopping reason.")
        if not 0 <= summary["best_step"] <= summary["completed_steps"] <= job["settings"]["steps"]:
            raise ValueError("Selected checkpoint lies outside the completed fitting trajectory.")
        if (
            summary["stopping_reason"] == "budget"
            and summary["completed_steps"] != job["settings"]["steps"]
        ):
            raise ValueError("Budget-stopped fit did not reach its declared budget.")
        trace = pl.read_parquet(root / "training.parquet")
        selected = trace.filter(pl.col("step") == summary["best_step"])
        if selected.height != 1 or int(trace["step"].max()) != summary["completed_steps"]:
            raise ValueError("Selected and completed steps are absent from the saved trajectory.")
        if not np.isclose(
            selected["validation_rmse"][0],
            summary["best_validation_rmse"],
            rtol=settings.validation_rtol,
            atol=settings.validation_atol,
        ):
            raise ValueError("Selected trajectory row differs from the recorded best validation.")
        if not np.isclose(
            trace["validation_rmse"].min(),
            summary["best_validation_rmse"],
            rtol=settings.validation_rtol,
            atol=settings.validation_atol,
        ):
            raise ValueError("Selected checkpoint is not the minimum observed validation error.")
        bind(root / "best.pt", hashes, summary["best_checkpoint_sha256"])
    indices = np.flatnonzero(inputs.data.rows["split"].to_numpy() == "validation")
    prediction = restore_prediction(job, inputs, indices, device)
    predicted, observed = mean_response_profile_frames(inputs, indices, prediction, job["method"])
    recorded = pl.read_parquet(root / "validation_predictions.parquet")
    if predicted.columns != recorded.columns or not predicted.select(
        *WELL_COLUMNS, "method"
    ).equals(recorded.select(*WELL_COLUMNS, "method")):
        raise ValueError("Restored validation population/gene axes differ from saved predictions.")
    genes = inputs.data.output_gene_ids
    np.testing.assert_allclose(
        predicted.select(genes).to_numpy(),
        recorded.select(genes).to_numpy(),
        rtol=settings.prediction_rtol,
        atol=settings.prediction_atol,
    )
    scores = score_mean_change_predictions(predicted, observed)
    for name, table in scores.items():
        assert_frame_equal(
            table,
            pl.read_parquet(root / f"validation_{name}.parquet"),
            rel_tol=settings.validation_rtol,
            abs_tol=settings.validation_atol,
        )
    score = float(scores["overall"]["rmse"][0])
    for name in ("best_validation_rmse", "restored_validation_rmse"):
        if not np.isfinite(summary[name]) or not np.isclose(
            score, summary[name], rtol=settings.validation_rtol, atol=settings.validation_atol
        ):
            raise ValueError("Restored validation RMSE differs from its selected evidence.")
    return {
        "job": job,
        "validation_rmse": score,
        "saved_inputs": saved["inputs"],
        "information": audit,
    }


def verify_job(
    job: dict, prepared: Path, output: Path, settings: dict, device: str
) -> tuple[dict, dict[str, str]]:
    """Restore the full selected-validation evidence under declared numerical tolerances.

    Args:
        job (dict): Expanded required method, recipe and information policy.
        prepared (Path): Immutable fitting inputs.
        output (Path): Completed selected-model artifact directory.
        settings (dict): Complete paired-evaluation and numerical qualification settings.
        device (str): Device used only for selected-checkpoint inference.

    Returns:
        tuple[dict, dict[str, str]]: Verified job record and identities of every checked artifact.
    """
    inputs = load_mean_response_fitting_inputs(prepared, rewired=job["method"] == "rewired")
    inputs, audit = apply_mean_response_information(
        inputs, MeanResponseInformationSettings.model_validate(job["information"])
    )
    hashes = {str(prepared / "manifest.json"): compute_file_sha256(prepared / "manifest.json")}
    resolved = {**job, "prepared": str(prepared), "output": str(output)}
    verified = check_job(
        resolved, inputs, audit, EvaluationSettings.model_validate(settings), hashes, device
    )
    return verified, hashes


def simple_order(task: str, index: int) -> list[str]:
    """Declare the eligible simple competitors and stable exact-tie order.

    Args:
        task (str): Transfer task.
        index (int): Paired neural optimization index.

    Returns:
        list[str]: Unfitted, core ridge and core selected-recipe MLP identities.
    """
    references = ["no_change", "shared_shift"] + (["known_drug"] if task == "unseen_line" else [])
    return [f"{task}/reference/{name}" for name in references] + [
        f"{task}/{family}/{arm}/seed_{1 if family == 'ridge' else index + 1}"
        for family in ("ridge", "mlp")
        for arm in CORE
    ]


def contrast_specs(task: str, choices: list[dict]) -> list[dict]:
    """Define signed paired effects without selecting contrasts from outer results.

    Args:
        task (str): Frozen transfer task.
        choices (list[dict]): Three validation-only simple-reference choices.

    Returns:
        list[dict]: Required linear utility contrasts and all model-component identities.
    """
    records = []

    def add(family, name, index, components):
        """Append a fully identified contrast with explicit signed components.

        Args:
            family (str): Compared model family.
            name (str): Scientific contrast name.
            index (int | None): Neural optimization index, or deterministic comparison.
            components (list[tuple[str, float]]): Model identities and utility coefficients.

        Returns:
            None: Extend the fixed contrast list.
        """
        repetition = "deterministic" if index is None else f"seed_{index + 1}"
        records.append(
            {
                "contrast": f"{family}/{name}/{repetition}",
                "family": family,
                "comparison": name,
                "optimization_index": index,
                "components": [
                    {"method": method, "coefficient": coefficient}
                    for method, coefficient in components
                ],
            }
        )

    for family in ("ridge", "mlp"):
        for index in [None] if family == "ridge" else range(len(choices)):
            seed = 1 if index is None else index + 1
            names = {arm: f"{task}/{family}/{arm}/seed_{seed}" for arm in INFORMATION_ARMS}
            for name, reference, model in (
                ("state_effect_targets_absent", CORE[0], CORE[1]),
                ("state_effect_targets_present", CORE[2], CORE[3]),
                ("target_effect_state_absent", CORE[0], CORE[2]),
                ("target_effect_state_present", CORE[1], CORE[3]),
                ("state_correspondence", INFORMATION_ARMS[4], CORE[3]),
                ("target_correspondence", INFORMATION_ARMS[5], CORE[3]),
            ):
                add(family, name, index, [(names[model], 1.0), (names[reference], -1.0)])
            add(
                family,
                "state_target_interaction",
                index,
                [
                    (names[CORE[3]], 1.0),
                    (names[CORE[2]], -1.0),
                    (names[CORE[1]], -1.0),
                    (names[CORE[0]], 1.0),
                ],
            )
            if family == "mlp":
                for arm in (CORE[1], CORE[3]):
                    original = f"{task}/mlp_original_parameters/{arm}/seed_{seed}"
                    add(
                        "mlp",
                        f"selected_vs_original_{arm}",
                        index,
                        [(names[arm], 1.0), (original, -1.0)],
                    )
    for index in range(len(choices)):
        names = {arm: f"{task}/graph/{arm}/seed_{index + 1}" for arm in GRAPH_ARMS}
        for arm in GRAPH_ARMS[1:]:
            add("graph", f"correct_vs_{arm}", index, [(names["correct"], 1.0), (names[arm], -1.0)])
        add(
            "graph",
            "correct_vs_mean_rewired",
            index,
            [(names["correct"], 1.0), *[(names[f"rewire_{i}"], -1 / 3) for i in (1, 2, 3)]],
        )
        for arm in GRAPH_ARMS:
            add(
                "graph",
                f"{arm}_vs_selected_simple",
                index,
                [(names[arm], 1.0), (choices[index]["selected"], -1.0)],
            )
    return records


def linear_contrast(
    wells: pl.DataFrame, spec: dict, metadata: pl.DataFrame
) -> dict[str, pl.DataFrame]:
    """Use the public paired scorer for signed multi-arm metric contrasts.

    Args:
        wells (pl.DataFrame): Complete per-population metrics for every component.
        spec (dict): Fixed zero-sum utility coefficients and contrast identity.
        metadata (pl.DataFrame): Physical-well and biological-origin identities.

    Returns:
        dict[str, pl.DataFrame]: Paired wells, conditions, groups and hierarchical effects.
    """
    positive = sum(item["coefficient"] for item in spec["components"] if item["coefficient"] > 0)
    negative = -sum(item["coefficient"] for item in spec["components"] if item["coefficient"] < 0)
    if positive <= 0 or not np.isclose(positive, negative, rtol=0, atol=1e-12):
        raise ValueError("Paired utility contrasts must have nonzero balanced coefficients.")
    composites = []
    axis = None
    for sign, label in ((1, "component_model"), (-1, "component_reference")):
        frames, weights = [], []
        for item in spec["components"]:
            if sign * item["coefficient"] <= 0:
                continue
            frame = wells.filter(pl.col("method") == item["method"]).sort("well_id")
            if frame.is_empty():
                raise ValueError(f"Missing contrast component: {item['method']}")
            identities = frame.select(*WELL_COLUMNS, "candidate_count")
            if axis is not None and not identities.equals(axis):
                raise ValueError("Contrast components do not share identical scored populations.")
            axis = identities
            frames.append(frame)
            weights.append(sign * item["coefficient"] / positive)
        values = {}
        for metric in ("rmse", "pearson", "reciprocal_rank"):
            value = frames[0][metric] * weights[0]
            for frame, weight in zip(frames[1:], weights[1:], strict=True):
                value = value + frame[metric] * weight
            values[metric] = value.alias(metric)
        composites.append(axis.with_columns(pl.lit(label).alias("method"), *values.values()))
    contrasts = pl.DataFrame(
        [
            {
                "contrast": spec["contrast"],
                "reference_method": "component_reference",
                "model_method": "component_model",
            }
        ]
    )
    tables = compare_mean_response_scores(pl.concat(composites), contrasts, metadata)
    return {
        name: table.with_columns(
            (pl.col("improvement") * positive).alias("improvement"),
            pl.lit(positive).alias("contrast_scale"),
        )
        for name, table in tables.items()
    }


def summarize_values(values: list[float | None], expected: int) -> dict:
    """Summarize paired optimization draws without fabricating deterministic variance.

    Args:
        values (list[float | None]): Every required seed value, including undefined values.
        expected (int): Required independent optimizer draws from the declared plan.

    Returns:
        dict: Raw values, counts and complete-only mean/SD, with no confidence interval.
    """
    if expected < 1 or len(values) != expected or any(
        value is not None and not np.isfinite(value) for value in values
    ):
        raise ValueError("Seed summaries require every finite or explicitly undefined value.")
    defined = sum(value is not None for value in values)
    complete = defined == expected
    return {
        "values": values,
        "expected_n": expected,
        "n": defined,
        "mean": float(np.mean(values)) if complete else None,
        "sd": float(np.std(values, ddof=1)) if complete and expected > 1 else None,
    }


def summarize_contrasts(
    tables: dict[str, pl.DataFrame], specs: list[dict], task: str, metadata: pl.DataFrame
) -> dict:
    """Keep optimization variation separate from all held biological-group effects.

    Args:
        tables (dict[str, pl.DataFrame]): Public paired-score outputs for fixed contrasts.
        specs (list[dict]): Fixed contrast identities and optimizer indices.
        task (str): Transfer axis determining the held biological unit.
        metadata (pl.DataFrame): Drug-parent and related-origin mapping for scored rows.

    Returns:
        dict: Complete seed summaries, held-group values and descriptive group ranges.
    """
    lookup = {item["contrast"]: item for item in specs}
    expected_indices = defaultdict(set)
    for spec in specs:
        expected_indices[spec["family"], spec["comparison"]].add(spec["optimization_index"])
    overall, groups = defaultdict(list), defaultdict(list)
    for row in tables["overall"].iter_rows(named=True):
        spec = lookup[row["contrast"]]
        overall[(spec["family"], spec["comparison"], row["metric"])].append(
            (spec["optimization_index"], row["improvement"])
        )
    kind = "drug" if task == "unseen_compound" else "related_group"
    parent = {}
    if task == "unseen_compound":
        mapping = metadata.select("drug", "chemical_parent_id").unique()
        if (
            mapping["drug"].n_unique() != mapping.height
            or mapping["chemical_parent_id"].n_unique() != mapping.height
        ):
            raise ValueError(
                "Old-cohort held compounds must have one-to-one chemical-parent identities."
            )
        parent = dict(mapping.iter_rows())
    for row in tables["groups"].filter(pl.col("group_type") == kind).iter_rows(named=True):
        spec = lookup[row["contrast"]]
        group = parent[row["group_id"]] if parent else row["group_id"]
        groups[(spec["family"], spec["comparison"], row["metric"], group)].append(
            (spec["optimization_index"], row["improvement"])
        )
    summaries, held = [], []
    for (family, comparison, metric), values in overall.items():
        values.sort(key=lambda item: -1 if item[0] is None else item[0])
        expected = expected_indices[family, comparison]
        if len(values) != len(expected) or {index for index, _ in values} != expected:
            raise ValueError("Contrast summaries require every declared optimization repeat once.")
        summaries.append(
            {
                "family": family,
                "comparison": comparison,
                "metric": metric,
                **summarize_values([value for _, value in values], len(expected)),
            }
        )
    for (family, comparison, metric, group), values in groups.items():
        values.sort(key=lambda item: -1 if item[0] is None else item[0])
        expected = expected_indices[family, comparison]
        if len(values) != len(expected) or {index for index, _ in values} != expected:
            raise ValueError("Held-group summaries require every declared optimization repeat once.")
        held.append(
            {
                "family": family,
                "comparison": comparison,
                "metric": metric,
                "group_type": "chemical_parent" if parent else "related_origin",
                "group_id": group,
                **summarize_values([value for _, value in values], len(expected)),
            }
        )
    ranges = []
    for summary in summaries:
        selected = [
            row["mean"]
            for row in held
            if all(row[key] == summary[key] for key in ("family", "comparison", "metric"))
        ]
        defined = [value for value in selected if value is not None]
        ranges.append(
            {
                **{key: summary[key] for key in ("family", "comparison", "metric")},
                "groups": len(selected),
                "defined_groups": len(defined),
                "minimum": min(defined) if defined else None,
                "maximum": max(defined) if defined else None,
                "descriptive_group_sd": float(np.std(defined, ddof=1))
                if len(defined) == len(selected) and len(defined) > 1
                else None,
            }
        )
    return {"seed_summaries": summaries, "held_group_values": held, "held_group_ranges": ranges}


def save_tables(output: Path, prefix: str, tables: dict[str, pl.DataFrame]) -> None:
    """Save all scored rows and defined counts as separate compact tables.

    Args:
        output (Path): Existing destination directory.
        prefix (str): Scientific table family prefix.
        tables (dict[str, pl.DataFrame]): Complete public scorer results.

    Returns:
        None: Persist each table without omitting unfavorable or undefined rows.
    """
    for name, table in tables.items():
        table.write_parquet(output / f"{prefix}{name}.parquet")


def summarize_methods(overall: list[dict], specificity: list[dict], jobs: list[dict]) -> list[dict]:
    """Describe absolute metrics across neural seeds and deterministic fits separately.

    Args:
        overall (list[dict]): Every method's hierarchical outer metrics.
        specificity (list[dict]): Every method's intact-minus-shuffled retrieval value.
        jobs (list[dict]): Frozen fitted-method identities and optimization indices.

    Returns:
        list[dict]: Complete raw seed values, means, SDs and defined counts by arm.
    """
    identities = {
        job["id"]: (
            job["family"],
            job["arm"],
            job["optimization_index"] if job["family"] != "ridge" else None,
        )
        for job in jobs
    }
    grouped = defaultdict(list)
    for rows, metrics in (
        (overall, ("rmse", "pearson", "mrr")),
        (specificity, ("mrr_specificity",)),
    ):
        for row in rows:
            family, arm, index = identities.get(
                row["method"], ("reference", row["method"].split("/")[-1], None)
            )
            for metric in metrics:
                grouped[(family, arm, metric)].append((index, row[metric]))
    result = []
    for (family, arm, metric), values in grouped.items():
        values.sort(key=lambda item: -1 if item[0] is None else item[0])
        indices = {index for method_family, method_arm, index in identities.values()
                   if method_family == family and method_arm == arm}
        if family == "reference":
            indices = {None}
        if len(values) != len(indices) or {index for index, _ in values} != indices:
            raise ValueError("Method summaries require every declared optimization repeat once.")
        expected = len(indices)
        result.append(
            {
                "family": family,
                "arm": arm,
                "metric": metric,
                **summarize_values([value for _, value in values], expected),
            }
        )
    return result


def evaluate_task(task: str, release: dict, output: Path, device: str) -> dict:
    """Score already released fixed predictors, preserving every paired population.

    Args:
        task (str): Frozen old-cohort transfer task.
        release (dict): Independently verified complete common release.
        output (Path): Fresh per-task scoring directory.
        device (str): Neural inference device.

    Returns:
        dict: Full scalar summaries and separate conditional variation descriptions.
    """
    settings = EvaluationSettings.model_validate(release["settings"])
    jobs = [entry["job"] for entry in release["jobs"].values() if entry["job"]["task"] == task]
    base = load_mean_response_fitting_inputs(Path(jobs[0]["prepared"]))
    indices = np.flatnonzero(base.data.rows["split"].to_numpy() == "outer")
    metadata = base.data.rows[indices.tolist()]
    if not len(indices):
        raise ValueError("No held populations are available for the released task.")
    observed = mean_response_profile_frames(
        base, indices, np.zeros((len(indices), len(base.data.output_gene_ids))), "axis_only"
    )[1]
    mappings = build_prediction_shuffle_mappings(
        observed.select(WELL_COLUMNS).with_columns(pl.lit(task).alias("task")),
        settings.shuffle_settings[task],
    )
    output.mkdir(parents=True, exist_ok=False)
    observed.write_parquet(output / "observed.parquet")
    metadata.write_parquet(output / "population_metadata.parquet")
    mappings.write_parquet(output / "shuffle_mappings.parquet")
    wells, overall, shuffled, specificity = [], [], [], []
    cache = {}
    references = simple_mean_response_predictions(base)
    methods = [(job["id"], job) for job in jobs] + [
        (f"{task}/reference/{name}", name) for name in references
    ]
    for identity, job in methods:
        if isinstance(job, str):
            raw = references[job][indices]
        else:
            key = json.dumps(job["information"], sort_keys=True)
            if key not in cache:
                cache[key] = apply_mean_response_information(
                    base, MeanResponseInformationSettings.model_validate(job["information"])
                )[0]
            raw = restore_prediction(job, cache[key], indices, device)
        predicted, truth = mean_response_profile_frames(base, indices, raw, identity)
        if not truth.equals(observed):
            raise ValueError("Outer scoring changed the common target or population axis.")
        destination = output / "methods" / identity.removeprefix(task + "/")
        destination.mkdir(parents=True)
        predicted.write_parquet(destination / "predictions.parquet")
        scores = score_mean_change_predictions(predicted, observed)
        null = score_prediction_shuffles(predicted, observed, mappings)
        save_tables(destination, "", scores)
        save_tables(destination, "shuffle_", null)
        wells.append(scores["wells"])
        overall.extend(scores["overall"].to_dicts())
        shuffled.extend(null["overall"].to_dicts())
        intact, shuffled_mean = (
            null["original"].row(0, named=True),
            null["overall"].row(0, named=True),
        )
        specificity.append(
            {
                "method": identity,
                "intact_mrr": intact["mrr"],
                "shuffled_mrr": shuffled_mean["mrr"],
                "mrr_specificity": intact["mrr"] - shuffled_mean["mrr"]
                if intact["mrr"] is not None and shuffled_mean["mrr"] is not None
                else None,
            }
        )
    all_wells = pl.concat(wells)
    all_wells.write_parquet(output / "wells.parquet")
    specs = contrast_specs(task, release["simple_choices"][task])
    paired = defaultdict(list)
    for spec in specs:
        for name, table in linear_contrast(all_wells, spec, metadata).items():
            paired[name].append(table)
    tables = {name: pl.concat(parts) for name, parts in paired.items()}
    save_tables(output, "paired_", tables)
    write_json(output / "contrasts.json", {"contrasts": specs})
    support = {
        "populations": metadata.height,
        "physical_treated_wells": metadata.select("plate", "sample").n_unique(),
        "cell_lines": metadata["cell_line"].n_unique(),
        "related_origins": metadata["related_group"].n_unique(),
        "chemical_parents": metadata["chemical_parent_id"].n_unique(),
        "compounds": metadata["drug"].n_unique(),
        "plates": sorted(metadata["plate"].unique()),
        "control_contexts": metadata["context_index"].n_unique(),
        "treated_cells": int(metadata["stored_treated_cells"].sum()),
        "output_genes": len(base.data.output_gene_ids),
    }
    summary = {
        "task": task,
        "support": support,
        "simple_choices": release["simple_choices"][task],
        "overall": overall,
        "method_seed_summaries": summarize_methods(overall, specificity, jobs),
        "shuffle_mean": shuffled,
        "specificity": specificity,
        **summarize_contrasts(tables, specs, task, metadata),
        "uncertainty": settings.uncertainty,
        "group_interpretation": settings.held_group_summary,
    }
    write_json(output / "summary.json", summary)
    return summary
