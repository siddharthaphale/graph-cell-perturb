"""Matched input-information and optimisation comparisons on inspected holdouts."""

import json
from pathlib import Path

import numpy as np

from graphperturb.metrics.drug_response import score_mean_change_predictions
from graphperturb.training.mean_response import simple_mean_response_predictions
from graphperturb.training.mean_response_workflow import (
    load_mean_response_fitting_inputs,
    mean_response_profile_frames,
)
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.workflows import paired_evaluation
from graphperturb.workflows.extension_fitting import (
    check_settings,
    fit_jobs,
    jobs_from_settings,
    write_json,
)


def freeze(context, jobs: list[dict]) -> dict:
    """Verify all matched models and select eligible simple references on validation.

    Args:
        context (ExperimentContext): Fitted artifact paths and fixed paired-scoring settings.
        jobs (list[dict]): Complete matched model matrix.

    Returns:
        dict: Frozen choices and exact artifact identities before held scoring.
    """
    locations = context.settings["paths"]["prepared"]
    resolved, scores, hashes = {}, {}, {}
    for job in jobs:
        prepared = context.path(locations[job["task"]])
        output = context.output / "fits" / job["id"]
        verified, identities = paired_evaluation.verify_job(
            job, prepared, output, context.settings["evaluation"], context.device
        )
        scores[job["id"]] = verified["validation_rmse"]
        resolved[job["id"]] = verified
        hashes.update(identities)
    choices = {}
    for task, location in locations.items():
        inputs = load_mean_response_fitting_inputs(context.path(location))
        indices = np.flatnonzero(inputs.data.rows["split"].to_numpy() == "validation")
        for name, prediction in simple_mean_response_predictions(inputs).items():
            method = f"{task}/reference/{name}"
            predicted, observed = mean_response_profile_frames(
                inputs, indices, prediction[indices], method
            )
            scores[method] = float(
                score_mean_change_predictions(predicted, observed)["overall"]["rmse"][0]
            )
        choices[task] = []
        for index in range(context.settings["repeats"]):
            candidates = paired_evaluation.simple_order(task, index)
            values = {name: scores[name] for name in candidates}
            if not all(np.isfinite(value) for value in values.values()):
                raise ValueError("Every selected reference requires finite validation evidence.")
            choices[task].append(
                {
                    "optimization_index": index,
                    "selected": min(values, key=values.get),
                    "candidates": candidates,
                    "validation_scores": values,
                }
            )
    result = {
        "jobs": resolved,
        "simple_choices": choices,
        "settings": context.settings["evaluation"],
        "artifact_sha256": hashes,
    }
    write_json(context.output / "choices.json", result)
    return result


def evaluate(context) -> dict:
    """Evaluate fixed paired contrasts without changing any fitting or selection choice.

    Args:
        context (ExperimentContext): Complete validation-verified fitted comparison.

    Returns:
        dict: Held-response contrasts and separate optimiser and biological-group summaries.
    """
    release = json.loads((context.output / "choices.json").read_text())
    for name, digest in release["artifact_sha256"].items():
        if compute_file_sha256(Path(name)) != digest:
            raise ValueError("Frozen comparison artifact changed.")
    output = context.output / "evaluation"
    if output.exists():
        raise FileExistsError(output)
    results = {
        task: paired_evaluation.evaluate_task(task, release, output / task, context.device)
        for task in context.settings["paths"]["prepared"]
    }
    write_json(output / "summary.json", results)
    return results


def run(context) -> dict:
    """Fit, verify or evaluate the complete matched information comparison.

    Args:
        context (ExperimentContext): Parsed stage and experiment settings.

    Returns:
        dict: Results from the requested scientific stage.
    """
    jobs = jobs_from_settings(context)
    checked = check_settings(context, jobs)
    if context.stage == "check":
        print(json.dumps(checked, indent=2))
        return checked
    context.begin()
    result = {}
    if context.stage in {"fit", "run"}:
        result = fit_jobs(context, jobs, context.settings["paths"]["prepared"])
    if context.stage in {"freeze", "run"}:
        result = freeze(context, jobs)
    if context.stage in {"evaluate", "run"}:
        completed = context.output / "evaluation" / "summary.json"
        result = (
            json.loads(completed.read_text())
            if context.resume and completed.exists()
            else evaluate(context)
        )
    return result
