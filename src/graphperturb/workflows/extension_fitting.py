"""Fit declared comparison matrices and verify validation-selected checkpoints."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from graphperturb.training.mean_response import MeanResponseFitSettings
from graphperturb.training.mean_response_information import (
    MeanResponseInformationSettings,
    apply_mean_response_information,
)
from graphperturb.training.mean_response_workflow import (
    load_mean_response_fitting_inputs,
    run_mean_response_fit,
)
from graphperturb.utils.artifacts import compute_file_sha256


def jobs_from_settings(context) -> list[dict]:
    """Validate generated jobs while keeping all non-optimization random streams fixed.

    Args:
        context (ExperimentContext): Validated experiment settings and optional seed override.

    Returns:
        list[dict]: Explicit fitting jobs with portable identities and resolved recipes.
    """
    jobs = deepcopy(context.settings["jobs"])
    for job in jobs:
        if context.seed is not None:
            job["settings"]["seed"] = context.seed + job["optimization_index"]
        MeanResponseFitSettings.model_validate(job["settings"])
        MeanResponseInformationSettings.model_validate(job["information"])
    if len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Every comparison job must have a unique identifier.")
    return jobs


def check_settings(context, jobs: list[dict]) -> dict:
    """Validate complete matrix settings without reading inputs or creating artifacts.

    Args:
        context (ExperimentContext): Parsed scientific configuration.
        jobs (list[dict]): Expanded and validated fitting recipes.

    Returns:
        dict: Counts and the resolved optimisation seeds for the declared experiment.
    """
    from graphperturb.data_loaders.compound_generalisation import (
        ExtensionReleasePlan,
        IndependentControlPreparationSettings,
    )
    from graphperturb.data_loaders.response_preparation import (
        MeanResponsePreparationWorkflowSettings,
    )
    from graphperturb.workflows.paired_evaluation import EvaluationSettings
    from graphperturb.workflows.plate_evaluation import BranchEvaluationSettings
    from graphperturb.workflows.reference_selection import ReferenceSelectionSettings

    settings = context.settings
    if "preparations" in settings:
        preparations = settings["preparations"]
        MeanResponsePreparationWorkflowSettings.model_validate(settings["public_settings"])
        IndependentControlPreparationSettings.model_validate(
            settings["independent_control_settings"]
        )
        ReferenceSelectionSettings.model_validate(settings["reference_selection"])
        for preparation in preparations.values():
            IndependentControlPreparationSettings.model_validate(preparation["settings"])
        ExtensionReleasePlan(
            schema_version="extension_release_plan_1",
            status="frozen_before_fitting",
            cohort_manifest_sha256="0" * 64,
            sealed_outer_sha256="0" * 64,
            source_sha256={"implementation.py": "0" * 64},
            preparation_manifest_sha256={key: "0" * 64 for key in preparations},
            jobs=[
                {key: job[key] for key in ("id", "prepared", "method", "settings", "information")}
                for job in jobs
            ],
            evaluation=settings["evaluation"],
        )
        from graphperturb.workflows.fresh_evaluation import validate_evaluation_settings

        validate_evaluation_settings(settings["evaluation"])
    elif "designs" in settings:
        preparations = {item["id"] for item in settings["designs"]}
        if len(preparations) != len(settings["designs"]):
            raise ValueError("Preparation design identifiers must be unique.")
        BranchEvaluationSettings.model_validate(settings["evaluation"])
    else:
        preparations = set(settings["paths"]["prepared"])
        EvaluationSettings.model_validate(settings["evaluation"])
    if {job["prepared"] for job in jobs} != set(preparations):
        raise ValueError("Fitting jobs must cover exactly the declared preparations.")
    result = {
        "experiment": context.name,
        "preparations": len(preparations),
        "fits": len(jobs),
        "optimization_seeds": sorted({job["settings"]["seed"] for job in jobs}),
    }
    return result


def fit_jobs(context, jobs: list[dict], prepared_locations: dict[str, str] | None = None) -> dict:
    """Fit an explicit matrix against existing development-only preparations.

    Args:
        context (ExperimentContext): Experiment output, runtime and resume settings.
        jobs (list[dict]): Explicit declared model and information interventions.
        prepared_locations (dict[str, str] | None): Existing paths indexed by preparation name.

    Returns:
        dict: Restored validation scores for every completed required fit.
    """
    results = {}
    for job in jobs:
        prepared = (
            context.path(prepared_locations[job["prepared"]])
            if prepared_locations is not None
            else context.output / "prepared" / job["prepared"]
        )
        output = context.output / "fits" / job["id"]
        settings = MeanResponseFitSettings.model_validate(job["settings"])
        information = MeanResponseInformationSettings.model_validate(job["information"])
        if output.exists():
            if not context.resume:
                raise FileExistsError(f"Use --resume to verify completed fits: {output}")
            summary = verify_fit(job, prepared, output, context.device)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            summary = run_mean_response_fit(
                prepared,
                output,
                job["method"],
                settings,
                device=context.device,
                information=information,
            )
        results[job["id"]] = summary["restored_validation_rmse"]
    write_json(context.output / "fit_summary.json", results)
    return results


def verify_fit(job: dict, prepared: Path, output: Path, device: str) -> dict:
    """Restore and independently score validation before reusing a completed model.

    Args:
        job (dict): Expected method, recipe and information intervention.
        prepared (Path): Immutable fitting preparation.
        output (Path): Completed fitting artifact.
        device (str): Inference device for checkpoint restoration.

    Returns:
        dict: Original summary after numerical and identity checks pass.
    """
    import numpy as np

    from graphperturb.metrics.drug_response import score_mean_change_predictions
    from graphperturb.training.mean_response import (
        predict_mean_response,
        predict_mean_response_ridge,
        restore_mean_response_model,
    )
    from graphperturb.training.mean_response_workflow import mean_response_profile_frames

    saved = json.loads((output / "settings.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    method = (
        ("ridge_annotations" if saved["annotations"] else "ridge")
        if "annotations" in saved
        else saved["method"]
    )
    if saved["settings"] != job["settings"] or method != job["method"]:
        raise ValueError(f"Completed fit has different settings: {job['id']}")
    inputs = load_mean_response_fitting_inputs(prepared, rewired=method == "rewired")
    inputs, audit = apply_mean_response_information(
        inputs, MeanResponseInformationSettings.model_validate(job["information"])
    )
    if json.loads((output / "information.json").read_text()) != audit:
        raise ValueError("Saved information intervention differs from its reconstructed inputs.")
    payload, digest = (
        ("model.npz", "model_sha256")
        if method.startswith("ridge")
        else ("best.pt", "best_checkpoint_sha256")
    )
    if compute_file_sha256(output / payload) != summary[digest]:
        raise ValueError("Selected model checksum changed.")
    if compute_file_sha256(output / "settings.json") != summary["settings_sha256"]:
        raise ValueError("Selected settings checksum changed.")
    if summary.get("outer_inspected") is not False:
        raise ValueError("Fitting must not inspect held responses.")
    indices = np.flatnonzero(inputs.data.rows["split"].to_numpy() == "validation")
    if method.startswith("ridge"):
        prediction = predict_mean_response_ridge(output, inputs, indices)
    else:
        model, restored_method, settings = restore_mean_response_model(
            output, inputs, device=device
        )
        prediction = predict_mean_response(
            model, inputs, restored_method, indices, device=device, batch_size=settings.batch_size
        )
    predicted, observed = mean_response_profile_frames(inputs, indices, prediction, method)
    score = float(score_mean_change_predictions(predicted, observed)["overall"]["rmse"][0])
    if not np.isclose(score, summary["restored_validation_rmse"], rtol=1e-5, atol=1e-7):
        raise ValueError("Restored validation score changed.")
    return summary


def write_json(path: Path, value: dict) -> None:
    """Write a finite scientific record without replacing incompatible existing results.

    Args:
        path (Path): Destination file.
        value (dict): Complete serializable record.

    Returns:
        None: Save formatted JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise FileExistsError(f"Existing scientific result differs: {path}")
        return
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
