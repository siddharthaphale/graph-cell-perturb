"""Freeze completed selection evidence before releasing saved mean-response predictors."""

import json
import re
import time
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
from scipy.stats import pearsonr

from graphperturb.data_loaders.response_preparation import (
    MeanResponsePreparationWorkflowSettings,
)
from graphperturb.data_loaders.splits import verify_mean_response_repetitions
from graphperturb.data_loaders.wells import WELL_COLUMNS
from graphperturb.metrics.drug_response import (
    MeanResponseShuffleSettings,
    aggregate_equal_line_scores,
    build_prediction_shuffle_mappings,
    compare_mean_response_scores,
    score_mean_change_predictions,
    score_prediction_shuffles,
)
from graphperturb.metrics.repeated_holdouts import (
    NEURAL_METHODS,
    RIDGE_METHODS,
    SIMPLE_ORDER,
    TASKS,
)
from graphperturb.models.mean_response import mlp_input_transform_definition
from graphperturb.training.mean_response import (
    MeanResponseFitSettings,
    predict_mean_response,
    predict_mean_response_ridge,
    restore_mean_response_model,
    simple_mean_response_predictions,
)
from graphperturb.training.mean_response_workflow import (
    load_mean_response_fitting_inputs,
    mean_response_profile_frames,
)
from graphperturb.utils.artifacts import compute_file_sha256, write_json
from graphperturb.utils.validation import validate_arguments

VALIDATION_TABLES = (
    "predictions",
    "wells",
    "line_compounds",
    "lines",
    "compounds",
    "overall",
    "candidate_groups",
)


def _read_json(path: Path) -> dict:
    """Read one required JSON mapping without filling missing research settings.

    Args:
        path (Path): Existing artifact file.

    Returns:
        dict: Parsed mapping.
    """
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON mapping: {path}")
    return value


def _bind(path: Path, hashes: dict[str, str], expected: str | None = None) -> str:
    """Verify a required file and add its resolved identity to the common freeze.

    Args:
        path (Path): File used by selection or saved-result evaluation.
        hashes (dict[str, str]): Mutable common path-to-checksum mapping.
        expected (str | None): Previously recorded checksum when available.

    Returns:
        str: Verified file checksum.
    """
    path = path.resolve(strict=True)
    checksum = compute_file_sha256(path)
    if expected is not None and checksum != expected:
        raise ValueError(f"Frozen artifact checksum mismatch: {path}")
    if str(path) in hashes and hashes[str(path)] != checksum:
        raise ValueError(f"Artifact changed while freezing: {path}")
    hashes[str(path)] = checksum
    return checksum


def _task_shuffle_settings(values: dict) -> dict[str, MeanResponseShuffleSettings]:
    """Resolve recorded single-stream or task-specific prediction permutations.

    Args:
        values (dict): Complete saved shuffle settings, optionally indexed by task.

    Returns:
        dict[str, MeanResponseShuffleSettings]: Validated settings for each transfer task.
    """
    if set(values) == set(TASKS):
        return {task: MeanResponseShuffleSettings.model_validate(values[task]) for task in TASKS}
    shared = MeanResponseShuffleSettings.model_validate(values)
    return {task: shared for task in TASKS}


def _recipe(path: Path, hashes: dict[str, str]) -> dict:
    """Validate the frozen preparation, fitting and evaluation recipe.

    Args:
        path (Path): Complete numerical recipe written before fitting.
        hashes (dict[str, str]): Common immutable file identities.

    Returns:
        dict: Complete recipe with validated settings preserved.
    """
    _bind(path, hashes)
    recipe = _read_json(path)
    fitting = MeanResponseFitSettings.model_validate(recipe["fit_settings"])
    if recipe.get("mlp_input_transform") != mlp_input_transform_definition(
        fitting.feature_scale_floor
    ):
        raise ValueError("Recipe must declare the exact corrected MLP input transform.")
    _task_shuffle_settings(recipe["shuffle_settings"])
    MeanResponsePreparationWorkflowSettings.model_validate(recipe["preparation_settings"])
    for name in ("design_manifest_sha256", "source_manifest_sha256"):
        if not isinstance(recipe[name], str) or re.fullmatch("[0-9a-f]{64}", recipe[name]) is None:
            raise ValueError(f"Recipe requires a complete {name} identity.")
    return recipe


def _prepared_evidence(root: Path, task: str, recipe: dict, hashes: dict[str, str]) -> dict:
    """Verify preparation metadata and bytes without loading any response arrays.

    Args:
        root (Path): Independently prepared task directory.
        task (str): Required transfer task.
        recipe (dict): Qualified complete preparation recipe.
        hashes (dict[str, str]): Common file identities updated in place.

    Returns:
        dict: Required input identities and reporting source bindings.
    """
    root = root.resolve(strict=True)
    manifest_hash = _bind(root / "manifest.json", hashes)
    payload = _read_json(root / "manifest.json")["sha256"]
    required = {
        "settings.json",
        "input_identities.json",
        "rewire_verification.json",
        "timing.json",
        "fingerprints.npz",
        "graph/graph.npz",
        "graph/manifest.json",
        "rewired/graph.npz",
        "rewired/manifest.json",
        "data/manifest.json",
        "data/settings.json",
        "data/rows.parquet",
        "data/contexts.parquet",
        "data/arrays.npz",
    }
    actual = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and path != root / "manifest.json"
    }
    if not required <= set(payload) or set(payload) != actual:
        raise ValueError("Prepared manifest must cover every required payload exactly.")
    for name, expected in payload.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Prepared payload paths must remain inside their task directory.")
        _bind(root / name, hashes, expected)
    settings = _read_json(root / "settings.json")
    if (
        settings["schema_version"] != "mean_response_workflow_1"
        or settings["task"] != task
        or settings["qualification"] is not False
        or settings["settings"] != recipe["preparation_settings"]
    ):
        raise ValueError("Full preparation differs from the qualified task recipe.")
    data = _read_json(root / "data/settings.json")
    if data["task"] != task or data["settings"] != recipe["preparation_settings"]["preparation"]:
        raise ValueError("Prepared data settings differ from the frozen recipe.")
    if data["settings"]["excluded_treated_drugs"]:
        raise ValueError("Full fits cannot retain qualification-only compound exclusions.")
    validation_populations = (
        pl.read_parquet(root / "data/rows.parquet", columns=WELL_COLUMNS)
        .filter(pl.col("split") == "validation")
        .sort("well_id")
    )
    if (
        validation_populations.is_empty()
        or validation_populations.null_count().to_numpy().any()
        or validation_populations["well_id"].n_unique() != len(validation_populations)
    ):
        raise ValueError("Prepared validation populations require complete unique identities.")
    controls = _read_json(root / "input_identities.json")["query_controls"]
    control_path = Path(controls["path"]).resolve(strict=True)
    _bind(control_path, hashes, controls["sha256"])
    return {
        "root": str(root),
        "query_controls": str(control_path),
        "output_genes": data["output_gene_ids"],
        "validation_populations": validation_populations.to_dicts(),
        "source_identity": data["source_identity"],
        "sources": {
            "workflow_manifest": manifest_hash,
            "data_manifest": hashes[str((root / "data/manifest.json").resolve())],
            "graph_arrays": payload["graph/graph.npz"],
            "fingerprints": payload["fingerprints.npz"],
        },
        "rewired_graph_arrays": payload["rewired/graph.npz"],
    }


def _validation_evidence(
    root: Path, method: str, prepared: dict, hashes: dict[str, str]
) -> tuple[float, pl.DataFrame]:
    """Check saved validation tables and the independent equal-line primary score.

    Args:
        root (Path): One completed arm's artifact directory.
        method (str): Expected method identity.
        prepared (dict): Exact prepared validation populations and output gene order.
        hashes (dict[str, str]): Common file identities updated in place.

    Returns:
        tuple[float, pl.DataFrame]: Primary RMSE and common validation population identities.
    """
    for name in VALIDATION_TABLES:
        _bind(root / f"validation_{name}.parquet", hashes)
    wells = pl.read_parquet(root / "validation_wells.parquet")
    if set(wells["method"]) != {method} or set(wells["split"]) != {"validation"}:
        raise ValueError("Selection evidence must contain only the named validation method.")
    identities = wells.select(WELL_COLUMNS).sort("well_id")
    if identities.to_dicts() != prepared["validation_populations"]:
        raise ValueError(
            "Saved validation populations differ from the exact prepared validation axis."
        )
    aggregated = aggregate_equal_line_scores(wells)["overall"]
    overall = pl.read_parquet(root / "validation_overall.parquet")
    try:
        assert_frame_equal(overall, aggregated, rel_tol=1e-12, abs_tol=1e-12)
    except AssertionError as error:
        raise ValueError(
            "Saved validation summary differs from independent hierarchical scoring."
        ) from error
    predictions = pl.read_parquet(root / "validation_predictions.parquet")
    if (
        set(predictions["method"]) != {method}
        or predictions.columns != [*WELL_COLUMNS, "method", *prepared["output_genes"]]
        or not predictions.select(WELL_COLUMNS).sort("well_id").equals(identities)
    ):
        raise ValueError("Validation predictions and scored population identities disagree.")
    return float(overall["rmse"][0]), identities


def _fit_evidence(
    root: Path, method: str, task: str, prepared: dict, recipe: dict, hashes: dict[str, str]
) -> tuple[dict, pl.DataFrame]:
    """Check selected models, recorded settings and restored validation evidence.

    Args:
        root (Path): One completed fitted arm.
        method (str): Required fitted method.
        task (str): Expected transfer task.
        prepared (dict): Verified preparation identities.
        recipe (dict): Qualified numerical recipe.
        hashes (dict[str, str]): Common file identities updated in place.

    Returns:
        tuple[dict, pl.DataFrame]: Fit record and common validation population identities.
    """
    if (root / "failure.json").exists():
        raise ValueError(f"A failed run cannot enter the choices freeze: {root}")
    _bind(root / "summary.json", hashes)
    summary = _read_json(root / "summary.json")
    _bind(root / "settings.json", hashes, summary["settings_sha256"])
    saved = _read_json(root / "settings.json")
    settings = MeanResponseFitSettings.model_validate(saved["settings"])
    if settings.model_dump(mode="json") != recipe["fit_settings"]:
        raise ValueError("Every fitted arm must use the qualified recorded fitting recipe.")
    if (
        method in ("mlp", "mlp_annotations")
        and saved.get("mlp_input_transform") != recipe["mlp_input_transform"]
    ):
        raise ValueError("Every MLP arm must record the exact corrected MLP input transform.")
    expected_sources = dict(prepared["sources"])
    if method == "rewired":
        expected_sources["graph_arrays"] = prepared["rewired_graph_arrays"]
    identity = saved["inputs"]
    if (
        identity["task"] != task
        or identity["sources"] != expected_sources
        or identity["prepared_source"] != prepared["source_identity"]
        or identity["output_genes"] != prepared["output_genes"]
        or summary["outer_inspected"] is not False
    ):
        raise ValueError("Fitted input identities or outer-inspection status are inconsistent.")
    if method in NEURAL_METHODS:
        if (
            saved["method"] != method
            or summary["method"] != method
            or summary["task"] != task
            or summary["stopping_reason"] not in {"budget", "validation_patience"}
            or not 0 < summary["best_step"] <= summary["completed_steps"] <= settings.steps
        ):
            raise ValueError("Neural arm lacks a completed eligible selected checkpoint.")
        if summary["stopping_reason"] == "budget" and summary["completed_steps"] != settings.steps:
            raise ValueError("Budget completion must reach the declared fitting budget.")
        checkpoint = root / "best.pt"
        _bind(checkpoint, hashes, summary["best_checkpoint_sha256"])
        _bind(root / "training.parquet", hashes)
    else:
        if saved["annotations"] != (method == "ridge_annotations"):
            raise ValueError("Ridge annotation identity differs from its required arm.")
        grid = summary["grid"]
        if [row["penalty"] for row in grid] != settings.ridge_penalties or any(
            not np.isfinite(row["validation_rmse"]) or row["validation_rmse"] < 0 for row in grid
        ):
            raise ValueError("Ridge selection requires the complete fixed penalty grid.")
        selected = min(grid, key=lambda row: row["validation_rmse"])
        if summary["selected_penalty"] != selected["penalty"]:
            raise ValueError("Ridge selection differs from its recorded minimum-validation rule.")
        checkpoint = root / "model.npz"
        _bind(checkpoint, hashes, summary["model_sha256"])
    score, identities = _validation_evidence(root, method, prepared, hashes)
    for name in ("restored_validation_rmse", "best_validation_rmse"):
        if not np.isfinite(summary[name]) or not np.isclose(
            score, summary[name], rtol=1e-5, atol=1e-7
        ):
            raise ValueError("Restored validation evidence disagrees with checkpoint selection.")
    return {
        "root": str(root.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "validation_rmse": score,
        "settings": str((root / "settings.json").resolve()),
        "summary": summary,
    }, identities


@validate_arguments
def freeze_mean_response_choices(
    prepared_roots: dict[str, Path], fit_roots: dict[str, Path], recipe_freeze: Path, output: Path
) -> dict:
    """Freeze both completed transfer comparisons before any outer-response scoring.

    Args:
        prepared_roots (dict[str, Path]): Independently prepared directories for both tasks.
        fit_roots (dict[str, Path]): Task parents containing all seven arms and references.
        recipe_freeze (Path): Frozen numerical recipe and input checksums.
        output (Path): Fresh directory for choices.json; untouched when validation fails.

    Returns:
        dict: Complete immutable paths, selection evidence and fixed-order comparator choices.
    """
    if set(prepared_roots) != set(TASKS) or set(fit_roots) != set(TASKS):
        raise ValueError("A common choices freeze requires exactly both transfer tasks.")
    if output.exists():
        raise FileExistsError(output)
    hashes: dict[str, str] = {}
    recipe = _recipe(recipe_freeze, hashes)
    tasks = {}
    for task in TASKS:
        prepared = _prepared_evidence(prepared_roots[task], task, recipe, hashes)
        methods, axes = {}, []
        for method in (*NEURAL_METHODS, *RIDGE_METHODS):
            methods[method], identity = _fit_evidence(
                fit_roots[task] / method, method, task, prepared, recipe, hashes
            )
            axes.append(identity)
        reference_root = fit_roots[task] / "references"
        _bind(reference_root / "selection_scores.json", hashes)
        references = _read_json(reference_root / "selection_scores.json")
        expected = {"no_change", "shared_shift"} | (
            {"known_drug"} if task == "unseen_line" else set()
        )
        if set(references) != expected:
            raise ValueError(
                "Reference selection evidence must cover exactly the eligible methods."
            )
        for method, declared in references.items():
            score, identity = _validation_evidence(
                reference_root / method, method, prepared, hashes
            )
            if not np.isfinite(declared) or score != declared:
                raise ValueError(
                    "Reference selection score differs from saved validation evidence."
                )
            methods[method] = {
                "root": str((reference_root / method).resolve()),
                "validation_rmse": score,
            }
            axes.append(identity)
        if any(not axis.equals(axes[0]) for axis in axes[1:]):
            raise ValueError(
                "Every required method must share the exact validation population axis."
            )
        order = [method for method in SIMPLE_ORDER if method in methods]
        selected = min(order, key=lambda method: methods[method]["validation_rmse"])
        tasks[task] = {
            "prepared": prepared,
            "fit_root": str(fit_roots[task].resolve()),
            "methods": methods,
            "strongest_simple": selected,
            "simple_selection_order": order,
        }
    # Recheck the entire common snapshot before publishing its release marker.
    for name, expected in list(hashes.items()):
        _bind(Path(name), hashes, expected)
    choices = {
        "schema_version": "mean_response_choices_1",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "outer_scored": False,
        "recipe_freeze": str(recipe_freeze.resolve()),
        "recipe": recipe,
        "tasks": tasks,
        "sha256": dict(sorted(hashes.items())),
        "selection_metric": "equal_line_mean_change_rmse",
        "exact_ties": "first_in_declared_order",
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "choices.json", choices)
    return choices


def _contrasts(methods: list[str], strongest_simple: str) -> pl.DataFrame:
    """Declare paired simple-reference and matched graph/information comparisons.

    Args:
        methods (list[str]): Methods present in the fixed comparison.
        strongest_simple (str): Validation-selected eligible simple method.

    Returns:
        pl.DataFrame: Named reference/model pairs with positive improvements favoring models.
    """
    rows = [
        {
            "contrast": f"{method}_vs_strongest_simple",
            "reference_method": strongest_simple,
            "model_method": method,
        }
        for method in methods
        if method != strongest_simple
    ]
    rows.extend(
        {"contrast": name, "reference_method": reference, "model_method": model}
        for name, reference, model in (
            ("graph_vs_nodewise", "nodewise", "graph"),
            ("graph_vs_rewired", "rewired", "graph"),
            ("mlp_annotation_increment", "mlp", "mlp_annotations"),
            ("ridge_annotation_increment", "ridge", "ridge_annotations"),
        )
    )
    return pl.DataFrame(rows)


def _repeat_agreement(observed: pl.DataFrame, metadata: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Describe same-condition agreement across distinct physical wells without cell resampling.

    Args:
        observed (pl.DataFrame): Original-unit observed changes with ordered gene columns.
        metadata (pl.DataFrame): Population metadata including sample and control context.

    Returns:
        tuple[pl.DataFrame, dict]: Every unordered physical-well pair and descriptive support.
    """
    genes = observed.columns[len(WELL_COLUMNS) :]
    joined = observed.join(
        metadata.select("well_id", "sample", "context_index", "stored_treated_cells"),
        on="well_id",
        validate="1:1",
    )
    keys = ["cell_line", "drug", "dose_um", "exposure_hours"]
    records = []
    for group in joined.partition_by(keys):
        for left, right in combinations(group.sort("plate", "sample").to_dicts(), 2):
            if (left["plate"], left["sample"]) == (right["plate"], right["sample"]):
                raise ValueError("A physical well may contain only one population of a cell line.")
            a, b = np.asarray([left[g] for g in genes]), np.asarray([right[g] for g in genes])
            correlation = float(pearsonr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None
            records.append(
                {
                    **{key: left[key] for key in keys},
                    **{
                        f"{side}_{key}": row[key]
                        for side, row in (("left", left), ("right", right))
                        for key in (
                            "well_id",
                            "sample",
                            "plate",
                            "stored_treated_cells",
                            "context_index",
                        )
                    },
                    "same_plate": left["plate"] == right["plate"],
                    "shared_control_reference": left["context_index"] == right["context_index"],
                    "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
                    "pearson": correlation,
                }
            )
    schema = {
        "cell_line": pl.String,
        "drug": pl.String,
        "dose_um": pl.Float64,
        "exposure_hours": pl.Float64,
        **{
            f"{side}_{key}": dtype
            for side in ("left", "right")
            for key, dtype in (
                ("well_id", pl.String),
                ("sample", pl.String),
                ("plate", pl.String),
                ("stored_treated_cells", pl.Int64),
                ("context_index", pl.Int64),
            )
        },
        "same_plate": pl.Boolean,
        "shared_control_reference": pl.Boolean,
        "rmse": pl.Float64,
        "pearson": pl.Float64,
    }
    pairs = pl.DataFrame(records, schema=schema)
    summary = {
        "pairs": len(pairs),
        "conditions_with_repeats": pairs.select(keys).n_unique() if records else 0,
        "within_plate_pairs": pairs.filter("same_plate").height,
        "across_plate_pairs": pairs.filter(~pl.col("same_plate")).height,
        "shared_control_reference_pairs": pairs.filter("shared_control_reference").height,
        "pearson_defined_pairs": pairs["pearson"].count(),
        "mean_pair_rmse": pairs["rmse"].mean(),
        "mean_pair_pearson": pairs["pearson"].mean(),
        "interpretation": (
            "Descriptive agreement; overlapping pairs and shared controls are dependent. "
            "Not a noise ceiling."
        ),
    }
    return pairs, summary


def _save_tables(output: Path, prefix: str, tables: dict[str, pl.DataFrame]) -> None:
    """Write compact saved-result tables under predictable scientific names.

    Args:
        output (Path): Existing result directory.
        prefix (str): Table family prefix, or an empty string.
        tables (dict[str, pl.DataFrame]): Validated tabular outputs.

    Returns:
        None: Write one Parquet file per table.
    """
    for name, table in tables.items():
        table.write_parquet(output / f"{prefix}{name}.parquet")


def _evaluate_task(
    task: str, choice: dict, output: Path, device: str, shuffle: MeanResponseShuffleSettings
) -> dict:
    """Restore fixed predictors and save one already released outer comparison.

    Args:
        task (str): Frozen transfer task.
        choice (dict): Verified task-specific saved artifact and method identities.
        output (Path): Fresh task result directory.
        device (str): Explicit neural inference device.
        shuffle (MeanResponseShuffleSettings): Frozen evaluation permutation settings.

    Returns:
        dict: Numeric report tables, independent-unit counts and qualified descriptive limits.
    """
    started = time.perf_counter()
    inputs = load_mean_response_fitting_inputs(Path(choice["prepared"]["root"]))
    indices = np.flatnonzero(inputs.data.rows["split"].to_numpy() == "outer")
    if not len(indices):
        raise ValueError("The released task has no outer populations.")
    metadata = inputs.data.rows[indices.tolist()]
    required = {"sample", "related_group", "context_index", "stored_treated_cells"}
    if required - set(metadata.columns):
        raise ValueError("Outer reporting lacks physical-well, origin or control metadata.")
    condition_keys = ["cell_line", "plate", "drug", "dose_um", "exposure_hours", "context_index"]
    unique, inverse, positions = {}, [], []
    for position, key in enumerate(metadata.select(condition_keys).iter_rows()):
        if key not in unique:
            unique[key] = len(positions)
            positions.append(position)
        inverse.append(unique[key])
    unique_indices = indices[np.asarray(positions)]
    references = simple_mean_response_predictions(inputs)
    predictions, observed = [], None
    for method in choice["methods"]:
        root = Path(choice["methods"][method]["root"])
        if method in NEURAL_METHODS:
            arm_inputs = (
                load_mean_response_fitting_inputs(Path(choice["prepared"]["root"]), rewired=True)
                if method == "rewired"
                else inputs
            )
            model, restored_method, settings = restore_mean_response_model(
                root, arm_inputs, device=device
            )
            if restored_method != method:
                raise ValueError("Restored method differs from the common choices freeze.")
            raw = predict_mean_response(
                model,
                arm_inputs,
                method,
                unique_indices,
                device=device,
                batch_size=settings.batch_size,
            )
            del model
        elif method in RIDGE_METHODS:
            raw = predict_mean_response_ridge(root, inputs, unique_indices)
        else:
            raw = references[method][unique_indices]
        predicted, truth = mean_response_profile_frames(inputs, indices, raw[inverse], method)
        if observed is not None and not observed.equals(truth):
            raise ValueError("Methods do not share the exact observed population and gene axes.")
        observed = truth
        predictions.append(predicted)
    predicted = pl.concat(predictions)
    scores = score_mean_change_predictions(predicted, observed)
    contrasts = _contrasts(list(choice["methods"]), choice["strongest_simple"])
    paired = compare_mean_response_scores(scores["wells"], contrasts, metadata)
    mappings = build_prediction_shuffle_mappings(
        observed.select(WELL_COLUMNS).with_columns(pl.lit(task).alias("task")), shuffle
    )
    shuffled = score_prediction_shuffles(predicted, observed, mappings)
    repeat_pairs, repeat_summary = _repeat_agreement(observed, metadata)
    controls = pl.read_csv(choice["prepared"]["query_controls"]).join(
        metadata.select("cell_line", "plate").unique(), on=["cell_line", "plate"], how="semi"
    )
    control_wells = controls.group_by("cell_line", "plate", "sample").len(name="query_cells")
    output.mkdir(parents=True, exist_ok=False)
    _save_tables(
        output,
        "",
        {
            "observed": observed,
            "predictions": predicted,
            "population_metadata": metadata,
            "control_wells": control_wells,
            "contrasts": contrasts,
            "shuffle_mappings": mappings,
            "repeat_agreement": repeat_pairs,
            **scores,
        },
    )
    _save_tables(output, "paired_", paired)
    _save_tables(output, "shuffle_", shuffled)
    support = {
        "populations": len(metadata),
        "physical_treated_wells": metadata.select("plate", "sample").n_unique(),
        "cell_lines": metadata["cell_line"].n_unique(),
        "related_groups": metadata["related_group"].n_unique(),
        "compounds": metadata["drug"].n_unique(),
        "plates": sorted(metadata["plate"].unique().to_list()),
        "treated_cells": metadata["stored_treated_cells"].sum(),
        "control_populations": len(control_wells),
        "physical_control_wells": control_wells.select("plate", "sample").n_unique(),
        "query_control_cells": controls.height,
        "control_contexts": metadata.select("cell_line", "plate").n_unique(),
        "output_genes": len(inputs.data.output_gene_ids),
    }
    summary = {
        "task": task,
        "elapsed_seconds": time.perf_counter() - started,
        "strongest_simple": choice["strongest_simple"],
        "validation_rmse": {
            method: record["validation_rmse"] for method, record in choice["methods"].items()
        },
        "overall": scores["overall"].to_dicts(),
        "paired_overall": paired["overall"].to_dicts(),
        "paired_groups": paired["groups"].to_dicts(),
        "candidate_groups": scores["candidate_groups"].to_dicts(),
        "shuffle_mean": shuffled["overall"].to_dicts(),
        "shuffle_original": shuffled["original"].to_dicts(),
        "repeat_agreement": repeat_summary,
        "support": support,
        "graph_audit": inputs.graph.audit,
        "rewire_verification": _read_json(
            Path(choice["prepared"]["root"]) / "rewire_verification.json"
        ),
    }
    write_json(output / "summary.json", summary)
    return summary


@validate_arguments
def verify_mean_response_choices(freeze: Path) -> dict:
    """Verify every fitted arm and validation choice without loading outer responses.

    Args:
        freeze (Path): Completed choices.json file or its containing directory.

    Returns:
        dict: Complete verified two-task choices and their frozen file identities.
    """
    freeze = freeze / "choices.json" if freeze.is_dir() else freeze
    choices = _read_json(freeze)
    if (
        choices["schema_version"] != "mean_response_choices_1"
        or choices["outer_scored"] is not False
        or set(choices["tasks"]) != set(TASKS)
    ):
        raise ValueError("Evaluation requires the complete unreleased two-task choices freeze.")
    verified: dict[str, str] = {}
    for name, expected in choices["sha256"].items():
        if not Path(name).is_absolute():
            raise ValueError("Frozen artifact paths must be absolute.")
        _bind(Path(name), verified, expected)
    recipe = _recipe(Path(choices["recipe_freeze"]), verified)
    if recipe != choices["recipe"]:
        raise ValueError("Saved recipe must match the complete frozen recipe exactly.")
    # Reconstruct the required snapshot without loading arrays, preventing a truncated
    # or edited choices file from omitting one task's required integrity checks.
    for task in TASKS:
        choice = choices["tasks"][task]
        prepared = _prepared_evidence(Path(choice["prepared"]["root"]), task, recipe, verified)
        if prepared != choice["prepared"]:
            raise ValueError("Frozen preparation identities differ from their recorded evidence.")
        required = set(NEURAL_METHODS) | set(RIDGE_METHODS) | {"no_change", "shared_shift"}
        required |= {"known_drug"} if task == "unseen_line" else set()
        if set(choice["methods"]) != required:
            raise ValueError("The common freeze omits a required fitted or reference arm.")
        for method in (*NEURAL_METHODS, *RIDGE_METHODS):
            record, _ = _fit_evidence(
                Path(choice["methods"][method]["root"]), method, task, prepared, recipe, verified
            )
            if record != choice["methods"][method]:
                raise ValueError("Frozen model selection differs from its recorded evidence.")
        reference_root = Path(choice["fit_root"]) / "references"
        _bind(reference_root / "selection_scores.json", verified)
        declared = _read_json(reference_root / "selection_scores.json")
        for method in required - set(NEURAL_METHODS) - set(RIDGE_METHODS):
            score, _ = _validation_evidence(
                Path(choice["methods"][method]["root"]), method, prepared, verified
            )
            if score != declared[method] or score != choice["methods"][method]["validation_rmse"]:
                raise ValueError("Frozen reference scores differ from their recorded evidence.")
        order = [method for method in SIMPLE_ORDER if method in required]
        if choice["simple_selection_order"] != order or choice["strongest_simple"] != min(
            order, key=lambda method: choice["methods"][method]["validation_rmse"]
        ):
            raise ValueError("Frozen simple comparator differs from its validation-only selection.")
    if verified != choices["sha256"]:
        raise ValueError("The choices freeze does not cover exactly every required artifact.")
    return choices


@validate_arguments
def evaluate_mean_response_choices(
    freeze: Path,
    output: Path,
    device: str,
    shuffle: MeanResponseShuffleSettings | dict[str, MeanResponseShuffleSettings],
) -> dict:
    """Verify both frozen tasks completely before loading and scoring either outer partition.

    Args:
        freeze (Path): Completed choices.json file or its containing directory.
        output (Path): Fresh saved-result directory.
        device (str): Neural inference device; recorded model settings are never overridden.
        shuffle (MeanResponseShuffleSettings | dict[str, MeanResponseShuffleSettings]): Exact
            evaluation controls recorded in the recipe, optionally separate by transfer task.

    Returns:
        dict: Complete numeric report for both fixed, previously inspected outer comparisons.
    """
    started = time.perf_counter()
    started_at_utc = datetime.now(UTC).isoformat()
    freeze = freeze / "choices.json" if freeze.is_dir() else freeze
    if output.exists():
        raise FileExistsError(output)
    choices = verify_mean_response_choices(freeze)
    recipe = choices["recipe"]
    verified = choices["sha256"]
    recorded_shuffle = (
        shuffle.model_dump(mode="json")
        if isinstance(shuffle, MeanResponseShuffleSettings)
        else {task: settings.model_dump(mode="json") for task, settings in shuffle.items()}
    )
    task_shuffles = _task_shuffle_settings(recorded_shuffle)
    if recorded_shuffle != recipe["shuffle_settings"]:
        raise ValueError("Saved-result controls must match the complete frozen recipe exactly.")
    output.mkdir(parents=True, exist_ok=False)
    try:
        tasks = {
            task: _evaluate_task(
                task, choices["tasks"][task], output / task, device, task_shuffles[task]
            )
            for task in TASKS
        }
        summary = {
            "schema_version": "mean_response_report_1",
            "complete": True,
            "started_at_utc": started_at_utc,
            "elapsed_seconds": time.perf_counter() - started,
            "choices": str(freeze.resolve()),
            "choices_sha256": compute_file_sha256(freeze),
            "recipe_freeze_sha256": verified[str(Path(choices["recipe_freeze"]).resolve())],
            "optimization_seed": recipe["fit_settings"]["seed"],
            "shuffle_settings": recorded_shuffle,
            "tasks": tasks,
            "weighting": (
                "Equal wells within line-compound, equal compounds within line, equal lines."
            ),
            "limitations": {
                "previously_inspected": True,
                "confirmatory": False,
                "optimization_seeds": 1,
                "confidence_intervals": None,
                "cell_bootstrap": False,
                "physical_plate_count": len(
                    set().union(*(set(t["support"]["plates"]) for t in tasks.values()))
                ),
                "paired_groups": (
                    "Descriptive common-defined-row improvements, with related groups reported "
                    "without reweighting the primary score."
                ),
                "shuffles": (
                    "Uniform saved-prediction permutations, fixed points allowed, synchronized "
                    "across shared physical-well panels; descriptive means, "
                    "not confidence intervals."
                ),
                "reliability": (
                    "Repeat agreement is descriptive; shared controls, overlapping pairs "
                    "and the two-plate design limit independence."
                ),
            },
        }
        write_json(output / "summary.json", summary)
        return summary
    except Exception as error:
        write_json(output / "failure.json", {"complete": False, "error": str(error)})
        raise


def _verify_choices(design: Path, choices: dict[str, Path]) -> dict:
    """Bind the complete design and all validation-only choices before any outer access.

    Args:
        design (Path): Frozen repeated-partition manifest.
        choices (dict[str, Path]): Choice files indexed by every planned repetition.

    Returns:
        dict: Verified design and choice identities, with distinct recorded seed streams.
    """
    manifest = verify_mean_response_repetitions(design)
    entries = {entry["directory"]: entry for entry in manifest["repetitions"]}
    if set(choices) != set(entries):
        raise ValueError("Outer release requires exactly every frozen repetition.")
    if len({path.resolve() for path in choices.values()}) != len(entries):
        raise ValueError("Each repetition requires its own complete choice file.")
    records = {}
    common_recipe = None
    for name, entry in entries.items():
        path = choices[name].resolve(strict=True)
        choice = verify_mean_response_choices(path)
        recipe = choice["recipe"]
        seeds = entry["seeds"]
        fitting = dict(recipe["fit_settings"])
        del fitting["seed"]
        shared = {
            "fit_settings": fitting,
            "preparation_settings": recipe["preparation_settings"],
            "mlp_input_transform": recipe["mlp_input_transform"],
            "source_manifest_sha256": recipe["source_manifest_sha256"],
        }
        if common_recipe is None:
            common_recipe = shared
        elif shared != common_recipe:
            raise ValueError("Every repetition must retain the same qualified numerical recipe.")
        if recipe["fit_settings"]["seed"] != seeds["optimization"]["seed"]:
            raise ValueError(f"Optimization seed differs from the frozen repetition: {name}")
        expected_shuffle = {
            task: {
                "permutations": manifest["settings"]["prediction_permutations"],
                "seed": seeds["prediction_permutations"][task]["seed"],
            }
            for task in TASKS
        }
        if recipe["shuffle_settings"] != expected_shuffle:
            raise ValueError(f"Permutation streams differ from the frozen repetition: {name}")
        if recipe["design_manifest_sha256"] != entry["artifact_sha256"]["split_assignments.json"]:
            raise ValueError(f"Recipe binds a different partition: {name}")
        for task in TASKS:
            prepared = Path(choice["tasks"][task]["prepared"]["root"])
            identities = json.loads((prepared / "input_identities.json").read_text())
            for field, filename in (
                ("populations", "treatment_conditions.csv"),
                ("compound_memberships", "compound_groups.csv"),
                ("origin_memberships", "cell_line_groups.csv"),
                ("query_controls", "query_control_cells.csv"),
            ):
                if identities[field]["sha256"] != entry["artifact_sha256"][filename]:
                    raise ValueError(f"Prepared {field} differs from frozen {name}/{task}.")
        records[name] = {"path": str(path), "sha256": compute_file_sha256(path)}
    return {
        "design": str(design.resolve()),
        "design_sha256": compute_file_sha256(design),
        "choices": records,
    }


@validate_arguments
def freeze_mean_response_repetition_choices(
    design: Path, choices: dict[str, Path], output: Path
) -> dict:
    """Publish one global release only after all required comparisons are complete.

    Args:
        design (Path): Frozen repeated-partition manifest.
        choices (dict[str, Path]): Both-task selection files for every planned repetition.
        output (Path): Fresh output file for the global release.

    Returns:
        dict: Global release binding every verified repetition and the complete design.
    """
    if output.exists():
        raise FileExistsError(output)
    evidence = _verify_choices(design, choices)
    record = {
        "schema_version": "mean_response_repetition_choices_1",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "outer_scored": False,
        **evidence,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, record)
    return record


@validate_arguments
def verify_mean_response_repetition_choices(freeze: Path) -> dict:
    """Reverify the whole comparison before releasing the first outer partition.

    Args:
        freeze (Path): Global release file produced after all repetition choices.

    Returns:
        dict: Verified global release; errors occur before prediction or outer scoring.
    """
    record = json.loads(freeze.read_text())
    if (
        record["schema_version"] != "mean_response_repetition_choices_1"
        or record["outer_scored"] is not False
    ):
        raise ValueError("A complete unreleased repetition freeze is required.")
    design = Path(record["design"])
    if compute_file_sha256(design) != record["design_sha256"]:
        raise ValueError("The frozen repetition design changed.")
    choices = {}
    for name, identity in record["choices"].items():
        path = Path(identity["path"])
        if compute_file_sha256(path) != identity["sha256"]:
            raise ValueError(f"The frozen repetition choices changed: {name}")
        choices[name] = path
    evidence = _verify_choices(design, choices)
    if any(evidence[key] != record[key] for key in evidence):
        raise ValueError("The global release does not match its complete required evidence.")
    return record


@validate_arguments
def evaluate_mean_response_repetition_choices(freeze: Path, output: Path, device: str) -> dict:
    """Score all frozen repetitions after checking the entire comparison first.

    Args:
        freeze (Path): Global release binding every required fit and selection.
        output (Path): Fresh parent for the repetition-level saved evaluations.
        device (str): Explicit inference device, without fitted-setting overrides.

    Returns:
        dict: Complete two-task reports indexed by frozen repetition identifier.
    """
    if output.exists():
        raise FileExistsError(output)
    record = verify_mean_response_repetition_choices(freeze)
    reports = {}
    for name, identity in record["choices"].items():
        path = Path(identity["path"])
        if compute_file_sha256(path) != identity["sha256"]:
            raise ValueError(f"Choice file changed after common release: {name}")
        choice = json.loads(path.read_text())
        reports[name] = evaluate_mean_response_choices(
            path,
            output / name,
            device,
            shuffle={
                task: MeanResponseShuffleSettings.model_validate(value)
                for task, value in choice["recipe"]["shuffle_settings"].items()
            },
        )
    return reports
