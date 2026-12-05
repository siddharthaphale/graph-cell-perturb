"""Validation-only learning-rate, regularisation and checkpoint diagnostics."""

import json

from graphperturb.training.mean_response import MeanResponseFitSettings
from graphperturb.training.mean_response_workflow import run_mean_response_fit
from graphperturb.workflows.extension_fitting import write_json


def run(context) -> dict:
    """Fit every declared recipe and retain complete validation trajectories.

    Args:
        context (ExperimentContext): Prepared development paths, methods and fitting recipes.

    Returns:
        dict: Every method/recipe validation score and selected checkpoint step.
    """
    repeats = context.settings["repeats"]
    recipes = {}
    for recipe, values in context.settings["recipes"].items():
        first_seed = values["seed"] if context.seed is None else context.seed
        for repeat in range(repeats):
            identity = recipe if repeats == 1 else f"{recipe}/repeat_{repeat + 1:03d}"
            recipes[identity] = MeanResponseFitSettings.model_validate(
                {**values, "seed": first_seed + repeat}
            )
    if not recipes or not context.settings["methods"]:
        raise ValueError("Declare at least one diagnostic recipe and method.")
    if set(context.settings["methods"]) - {"mlp", "mlp_annotations"}:
        raise ValueError("Optimisation diagnostics support the two declared MLP variants.")
    if context.stage == "check":
        result = {
            "experiment": context.name,
            "fits": len(context.settings["paths"]["prepared"])
            * len(context.settings["methods"])
            * len(recipes),
            "optimization_seeds": sorted({settings.seed for settings in recipes.values()}),
        }
        print(json.dumps(result, indent=2))
        return result
    context.begin()
    results = {}
    for task, path in context.settings["paths"]["prepared"].items():
        for method in context.settings["methods"]:
            for recipe, settings in recipes.items():
                identity = f"{task}/{method}/{recipe}"
                output = context.output / "fits" / identity
                if output.exists():
                    if not context.resume:
                        raise FileExistsError(output)
                    saved = json.loads((output / "settings.json").read_text())
                    summary = json.loads((output / "summary.json").read_text())
                    if (
                        saved["settings"] != settings.model_dump(mode="json")
                        or saved["method"] != method
                    ):
                        raise ValueError("Existing diagnostic has a different method or recipe.")
                    if (
                        "restored_validation_rmse" not in summary
                        or summary.get("outer_inspected") is not False
                    ):
                        raise ValueError("Existing diagnostic lacks valid restoration evidence.")
                else:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    summary = run_mean_response_fit(
                        context.path(path),
                        output,
                        method,
                        settings,
                        device=context.device,
                    )
                results[identity] = {
                    key: summary[key]
                    for key in (
                        "best_step",
                        "best_validation_rmse",
                        "restored_validation_rmse",
                        "completed_steps",
                    )
                }
    write_json(context.output / "summary.json", results)
    return results
