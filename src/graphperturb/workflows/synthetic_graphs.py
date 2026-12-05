"""Run the complete six-predictor synthetic comparison from one configuration."""

import json
from copy import deepcopy

from graphperturb.training.synthetic_graph_comparison import (
    SyntheticComparisonSettings,
    develop,
    evaluate,
    freeze,
    make_jobs,
    score,
)


def run(context) -> None:
    """Qualify every predictor before fitting and scoring fresh generated systems.

    Args:
        context (ExperimentContext): Validated command, locations and runtime preferences.

    Returns:
        None: Save requested stages and print a compact summary.
    """
    runtime = context.settings["runtime"]
    if runtime["device"] not in ("cpu", "auto"):
        raise ValueError("The synthetic comparison supports CPU execution only.")
    runtime["device"] = "cpu"
    design = deepcopy(context.settings["design"])
    if context.seed is not None:
        design["systems"]["seeds"]["optimization_seed"] = context.seed
    settings = SyntheticComparisonSettings.model_validate(design)
    workers = context.settings["runtime"]["workers"]
    if (
        not isinstance(workers, int)
        or isinstance(workers, bool)
        or not 1 <= workers <= settings.systems.max_workers
    ):
        raise ValueError("Workers must be an integer within the configured maximum.")
    if context.stage == "check":
        result = {
            "development_fits": len(make_jobs(settings, "development", context.output)),
            "evaluation_fits": settings.systems.seeds.evaluation_systems
            * len(settings.laws)
            * 6
            * settings.systems.seeds.optimizer_seeds_per_system,
        }
    else:
        context.begin()
        development = context.output / "development"
        procedure = context.output / "procedure.json"
        evaluation = context.output / "evaluation"
        result = {}
        stages = (
            ("develop", "freeze", "evaluate", "score")
            if context.stage == "run"
            else (context.stage,)
        )
        for stage in stages:
            if stage == "develop":
                result = develop(settings, development, workers)
                result = {key: result[key] for key in ("selection", "workers", "seconds")}
            elif stage == "freeze":
                if context.resume and procedure.exists():
                    result = json.loads(procedure.read_text())
                else:
                    result = freeze(settings, development, procedure)
                result = {key: result[key] for key in ("qualified", "cap", "learning_rates")}
            elif stage == "evaluate":
                result = evaluate(settings, json.loads(procedure.read_text()), evaluation, workers)
            else:
                result = score(settings, evaluation)
                result = {
                    key: result[key] for key in ("absolute", "contrasts", "neighbour_criterion_met")
                }
    print(json.dumps(result, indent=2, allow_nan=False))
