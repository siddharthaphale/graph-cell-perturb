"""Compare mean-response predictors on repeated Tahoe compound and cell-line holdouts."""

import json

from graphperturb.data_loaders.response_preparation import (
    MeanResponsePreparationInputs,
    MeanResponsePreparationWorkflowSettings,
    prepare_mean_response_workflow,
)
from graphperturb.data_loaders.splits import (
    MeanResponseRepetitionSettings,
    freeze_mean_response_repetitions,
    materialize_frozen_mean_response_repetitions,
    verify_mean_response_repetitions,
)
from graphperturb.metrics.repeated_holdouts import MeanResponseRepetitionSummarySettings
from graphperturb.training.mean_response import (
    MeanResponseFitSettings,
    mlp_input_transform_definition,
)
from graphperturb.training.mean_response_workflow import (
    run_mean_response_fit,
    run_mean_response_references,
)
from graphperturb.utils.artifacts import compute_file_sha256, write_json
from graphperturb.utils.experiment import ExperimentContext
from graphperturb.workflows.drug_response_scoring import (
    NEURAL_METHODS,
    RIDGE_METHODS,
    TASKS,
    evaluate_mean_response_repetition_choices,
    freeze_mean_response_choices,
    freeze_mean_response_repetition_choices,
)
from graphperturb.workflows.repeated_evaluation import summarize


def validate(context: ExperimentContext) -> tuple:
    """Validate the numerical recipe without reading expression or allocating models.

    Args:
        context (ExperimentContext): Resolved experiment configuration.

    Returns:
        tuple: Repetition, preparation, fitting and summary settings.
    """
    settings = context.settings
    repetitions = MeanResponseRepetitionSettings.model_validate(settings["repetitions"])
    if context.seed is not None:
        repetitions = repetitions.model_copy(update={"optimization_seed": context.seed})
    preparation = MeanResponsePreparationWorkflowSettings.model_validate(settings["preparation"])
    fitting = MeanResponseFitSettings.model_validate(settings["fit"])
    summary = MeanResponseRepetitionSummarySettings.model_validate(settings["summary"])
    if summary.expected_repetitions != repetitions.repetitions:
        raise ValueError("Summary must include every declared holdout.")
    frozen = materialize_frozen_mean_response_repetitions(
        context.path(settings["paths"]["original_design"]),
        context.path(settings["paths"]["frozen_design"]),
    )
    recorded = MeanResponseRepetitionSettings.model_validate(frozen["settings"])
    fixed_fields = {"optimization_seed", "repetitions"}
    if repetitions.repetitions > recorded.repetitions or repetitions.model_dump(
        exclude=fixed_fields
    ) != recorded.model_dump(exclude=fixed_fields):
        raise ValueError("Partition settings must match the committed frozen design.")
    return repetitions, preparation, fitting, summary


def _extraction_digest(context: ExperimentContext) -> str:
    """Verify the extraction receipt against the committed cells and source release.

    Args:
        context (ExperimentContext): Experiment data locations.

    Returns:
        str: Recorded extraction digest after checking current bytes and source identities.
    """
    from graphperturb.data_loaders.source_files import TAHOE_REVISION

    paths = context.settings["paths"]
    frozen_path = context.path(paths["original_design"]) / "cohort.json"
    frozen = json.loads(frozen_path.read_text())
    receipt = json.loads(context.path(paths["extraction_manifest"]).read_text())
    if (
        receipt["schema_version"] != "frozen_development_extraction_1"
        or frozen["source_revision"] != TAHOE_REVISION
        or receipt["source_provenance"]["revision"] != TAHOE_REVISION
        or receipt["frozen_manifest_sha256"] != compute_file_sha256(frozen_path)
    ):
        raise ValueError("Extraction receipt does not match the frozen source release.")
    checks = (
        (
            "selected_cells",
            "selected_cells_sha256",
            frozen["artifact_sha256"]["selected_cells.parquet"],
        ),
        (
            "gene_metadata",
            "gene_metadata_sha256",
            frozen["source_file_sha256"]["gene_metadata.parquet"],
        ),
        ("shard_index", "shard_index_sha256", frozen["source_file_sha256"]["shard_index.parquet"]),
    )
    for location, field, expected in checks:
        if (
            receipt[field] != expected
            or compute_file_sha256(context.path(paths[location])) != expected
        ):
            raise ValueError(f"Extraction receipt has different frozen {location} identities.")
    digest = receipt["cells_sha256"]
    if compute_file_sha256(context.path(paths["extraction"])) != digest:
        raise ValueError("Extracted expression changed after its completed receipt.")
    return digest


def _prepare(
    context: ExperimentContext, design: dict, settings: MeanResponsePreparationWorkflowSettings
) -> None:
    """Prepare each task independently using the immutable expression extraction.

    Args:
        context (ExperimentContext): Run and input paths.
        design (dict): Verified repeated split records.
        settings (MeanResponsePreparationWorkflowSettings): Fitting-only transforms.

    Returns:
        None: Write independent prepared tasks to the configured data directory.
    """
    paths = context.settings["paths"]
    extraction = context.path(paths["extraction"])
    digest = _extraction_digest(context)
    membership_cache = context.path(paths["membership_cache"])
    materialize_frozen_mean_response_repetitions(
        context.path(paths["original_design"]),
        context.path(paths["frozen_design"]),
        membership_cache,
    )
    for entry in design["repetitions"]:
        name = entry["directory"]
        members = membership_cache / name
        for filename in (
            "treatment_conditions.csv",
            "query_control_cells.csv",
            "compound_groups.csv",
            "cell_line_groups.csv",
        ):
            if compute_file_sha256(members / filename) != entry["artifact_sha256"][filename]:
                raise ValueError(f"Partition differs from the committed holdout: {name}/{filename}")
        inputs = MeanResponsePreparationInputs(
            extraction=extraction,
            selected_cells=context.path(paths["selected_cells"]),
            populations=members / "treatment_conditions.csv",
            query_controls=members / "query_control_cells.csv",
            gene_metadata=context.path(paths["gene_metadata"]),
            compound_memberships=members / "compound_groups.csv",
            origin_memberships=members / "cell_line_groups.csv",
            data_root=context.path(paths["data_root"]),
            registry=context.path(paths["registry"]),
            expected_extraction_sha256=digest,
        )
        for task in TASKS:
            prepare_mean_response_workflow(
                inputs, settings, context.path(paths["prepared"]) / name / task, task
            )


def _fit(
    context: ExperimentContext,
    design: dict,
    preparation: MeanResponsePreparationWorkflowSettings,
    fitting: MeanResponseFitSettings,
) -> None:
    """Fit all declared methods and bind their settings before any outer scoring.

    Args:
        context (ExperimentContext): Run locations and device.
        design (dict): Complete split and random-stream records.
        preparation (MeanResponsePreparationWorkflowSettings): Shared preparation recipe.
        fitting (MeanResponseFitSettings): Shared optimizer settings.

    Returns:
        None: Save all fits and repetition-specific frozen recipes.
    """
    for entry in design["repetitions"]:
        name = entry["directory"]
        fit = fitting.model_copy(update={"seed": entry["seeds"]["optimization"]["seed"]})
        recipe = {
            "fit_settings": fit.model_dump(mode="json"),
            "preparation_settings": preparation.model_dump(mode="json"),
            "mlp_input_transform": mlp_input_transform_definition(fit.feature_scale_floor),
            "shuffle_settings": {
                task: {
                    "permutations": design["settings"]["prediction_permutations"],
                    "seed": entry["seeds"]["prediction_permutations"][task]["seed"],
                }
                for task in TASKS
            },
            "design_manifest_sha256": entry["artifact_sha256"]["split_assignments.json"],
            "source_manifest_sha256": compute_file_sha256(
                context.path(context.settings["paths"]["registry"])
            ),
        }
        recipe_path = context.output / "recipes" / f"{name}.json"
        if recipe_path.exists():
            raise FileExistsError(recipe_path)
        recipe_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(recipe_path, recipe)
        for task in TASKS:
            prepared = context.path(context.settings["paths"]["prepared"]) / name / task
            fits = context.output / "fits" / name / task
            run_mean_response_references(prepared, fits / "references")
            for method in (*RIDGE_METHODS, *NEURAL_METHODS):
                run_mean_response_fit(
                    prepared,
                    fits / method,
                    method,
                    fit,
                    device="cpu" if method in RIDGE_METHODS else context.device,
                )


def _freeze(context: ExperimentContext, design: dict) -> None:
    """Freeze every validation choice together before releasing the outer partitions.

    Args:
        context (ExperimentContext): Prepared data and fit locations.
        design (dict): Required repetition entries.

    Returns:
        None: Save per-repetition choices and their common release.
    """
    choices = {}
    for entry in design["repetitions"]:
        name = entry["directory"]
        destination = context.output / "choices" / name
        freeze_mean_response_choices(
            {
                task: context.path(context.settings["paths"]["prepared"]) / name / task
                for task in TASKS
            },
            {task: context.output / "fits" / name / task for task in TASKS},
            context.output / "recipes" / f"{name}.json",
            destination,
        )
        choices[name] = destination / "choices.json"
    freeze_mean_response_repetition_choices(
        context.output / "design/manifest.json",
        choices,
        context.output / "choices/global_release.json",
    )


def run(context: ExperimentContext) -> None:
    """Execute the requested fixed comparison stage.

    Args:
        context (ExperimentContext): CLI context with validated paths and overrides.

    Returns:
        None: Save preparation, fits, frozen evaluation or summary artifacts.
    """
    repetitions, preparation, fitting, summary = validate(context)
    if context.stage == "check":
        print(
            json.dumps(
                {
                    "repetitions": repetitions.repetitions,
                    "tasks": list(TASKS),
                    "methods": list((*RIDGE_METHODS, *NEURAL_METHODS)),
                    "optimization_seed_override": context.seed,
                },
                indent=2,
            )
        )
        return
    context.begin()
    design_path = context.output / "design/manifest.json"
    if not design_path.exists():
        design = freeze_mean_response_repetitions(
            context.path(context.settings["paths"]["original_design"]),
            repetitions,
            design_path.parent,
        )
    else:
        design = verify_mean_response_repetitions(design_path)
        if MeanResponseRepetitionSettings.model_validate(design["settings"]) != repetitions:
            raise ValueError("Saved design settings differ from this run.")
    write_json(context.output / "analysis_settings.json", summary.model_dump(mode="json"))
    stages = (
        ("prepare", "fit", "freeze", "evaluate", "summarize")
        if context.stage == "run"
        else (context.stage,)
    )
    for stage in stages:
        if stage == "prepare":
            _prepare(context, design, preparation)
        elif stage == "fit":
            _fit(context, design, preparation, fitting)
        elif stage == "freeze":
            _freeze(context, design)
        elif stage == "evaluate":
            evaluate_mean_response_repetition_choices(
                context.output / "choices/global_release.json",
                context.output / "evaluation",
                context.device,
            )
        else:
            summarize(context.output, context.output / "summary")
