"""Independent-control and control-role reversal experiments."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from graphperturb.data_loaders.compound_generalisation import (
    IndependentControlPreparationSettings,
    prepare_independent_control_data,
    save_extension_model_inputs,
)
from graphperturb.data_loaders.response_preparation import MeanResponsePreparationWorkflowSettings
from graphperturb.data_loaders.splits import (
    materialize_frozen_mean_response_repetitions,
)
from graphperturb.metrics.drug_response import score_mean_change_predictions
from graphperturb.training.mean_response_workflow import (
    load_mean_response_fitting_inputs,
    mean_response_profile_frames,
)
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.workflows import paired_evaluation, plate_evaluation
from graphperturb.workflows.control_preparation import combine_controls, design_metadata
from graphperturb.workflows.extension_fitting import (
    check_settings,
    fit_jobs,
    jobs_from_settings,
    write_json,
)


def prepare(context) -> dict:
    """Prepare paired independent, coupled or source-plate controls from fixed memberships.

    Args:
        context (ExperimentContext): Source paths, physical-well budgets and declared designs.

    Returns:
        dict: Every prepared design and its verified manifest identity.
    """
    paths, hashes, cache = context.settings["paths"], {}, {}
    previous = context.output / "preparation.json"
    if context.resume and previous.exists():
        record = json.loads(previous.read_text())
        if set(record) != {design["id"] for design in context.settings["designs"]}:
            raise ValueError("Completed preparation inventory differs from the declared design.")
        for key, digest in record.items():
            destination = context.output / "prepared" / key
            if compute_file_sha256(destination / "manifest.json") != digest:
                raise ValueError("Completed preparation manifest changed.")
            load_mean_response_fitting_inputs(destination)
        return record
    membership_cache = context.path(paths["membership_cache"])
    split_design = materialize_frozen_mean_response_repetitions(
        context.path(paths["original_design"]),
        context.path(paths["frozen_design"]),
        membership_cache,
    )
    first_holdout = membership_cache / split_design["repetitions"][0]["directory"]
    extraction = context.path(paths["extraction"])
    extraction_hash = compute_file_sha256(extraction)
    genes = pl.read_parquet(context.path(paths["gene_metadata"])).sort("token_id")
    controls = pl.read_csv(context.path(paths["control_roles"]))
    compounds = pl.read_csv(first_holdout / "compound_groups.csv")
    for design in context.settings["designs"]:
        task, source_plate = design["task"], design["source_plate"]
        base_path = context.path(paths["base_prepared"][task])
        recorded = json.loads((base_path / "settings.json").read_text())
        workflow = MeanResponsePreparationWorkflowSettings.model_validate(recorded["settings"])
        original = load_mean_response_fitting_inputs(base_path)
        rows, selected = design_metadata(
            pl.read_csv(first_holdout / "treatment_conditions.csv"),
            pl.read_parquet(context.path(paths["selected_cells"])),
            pl.read_csv(first_holdout / "query_control_cells.csv"),
            task,
            context.settings["cells_per_well"],
            source_plate,
        )
        # Preserve the corrected biological-origin identities in the common preparation.
        lineage = original.data.rows.select("cell_line", "lineage").unique()
        rows = rows.drop("lineage", strict=False).join(
            lineage, on="cell_line", how="left", validate="m:1", maintain_order="left"
        )
        if rows.select("lineage", "related_group").null_count().to_numpy().any():
            raise ValueError("Every physical population requires its recorded origin identity.")
        key = (task, source_plate)
        if key not in cache:
            cache.clear()
            paired = []
            for swap in (False, True):
                settings = IndependentControlPreparationSettings(
                    preparation=workflow.preparation.model_copy(
                        update={
                            "query_cells_per_well": context.settings["cells_per_well"],
                            "control_wells_per_context": 1,
                        }
                    ),
                    fitting_cells_per_population=context.settings["cells_per_well"],
                    evaluation_cells_per_population=context.settings["cells_per_well"],
                    reference_cells_per_well=context.settings["cells_per_well"],
                    minimum_treated_availability=context.settings["cells_per_well"],
                    control_role_swap=swap,
                    output_gene_ids=original.data.output_gene_ids if source_plate is None else None,
                )
                paired.append(
                    prepare_independent_control_data(
                        extraction,
                        selected,
                        rows,
                        controls,
                        genes["ensembl_id"].to_list(),
                        task,
                        settings,
                        extraction_hash,
                        "included",
                    )
                )
            cache[key] = paired
        pair = cache[key]
        first, second = (
            pair[int(design["control_role_swap"])],
            pair[int(not design["control_role_swap"])],
        )
        data = (
            first.model_copy(deep=True)
            if design["control_mode"] == "independent"
            else combine_controls(first, second, design["control_mode"])
        )
        data.source_identity.update(
            design=design, treated_cells_per_population=context.settings["cells_per_well"]
        )
        result = save_extension_model_inputs(
            data,
            compounds,
            genes,
            context.path(paths["data_root"]),
            context.path(paths["registry"]),
            workflow.model_copy(update={"preparation": data.settings}),
            context.output / "prepared" / design["id"],
        )
        hashes[design["id"]] = result["manifest_sha256"]
    write_json(context.output / "preparation.json", hashes)
    return hashes


def freeze(context, jobs: list[dict]) -> dict:
    """Restore every validation and select simple references before held scoring.

    Args:
        context (ExperimentContext): Completed comparison artifacts and fixed evaluation settings.
        jobs (list[dict]): Exact required model matrix.

    Returns:
        dict: Frozen fitted jobs, reference choices and scoring settings.
    """
    resolved, scores, identities = {}, {}, {}
    for job in jobs:
        prepared, output = (
            context.output / "prepared" / job["prepared"],
            context.output / "fits" / job["id"],
        )
        verified, hashes = paired_evaluation.verify_job(
            job, prepared, output, context.settings["evaluation"]["scoring"], context.device
        )
        resolved[job["id"]] = verified
        scores[job["id"]] = verified["validation_rmse"]
        identities.update(hashes)
    choices = {}
    for design in context.settings["designs"]:
        identity = design["id"]
        base = load_mean_response_fitting_inputs(context.output / "prepared" / identity)
        indices = np.flatnonzero(base.data.rows["split"].to_numpy() == "validation")
        references = plate_evaluation.branch_reference_predictions(base, design["source_plate"])
        for name, prediction in references.items():
            method = f"{identity}/reference/{name}"
            predicted, observed = mean_response_profile_frames(
                base, indices, prediction[indices], method
            )
            scores[method] = float(
                score_mean_change_predictions(predicted, observed)["overall"]["rmse"][0]
            )
        choices[identity] = []
        for index in range(context.settings["repeats"]):
            ordered = plate_evaluation.simple_order(design, index)
            values = {name: scores[name] for name in ordered}
            if not all(np.isfinite(value) for value in values.values()):
                raise ValueError("Every eligible reference requires finite validation RMSE.")
            choices[identity].append(
                {
                    "optimization_index": index,
                    "selected": min(values, key=values.get),
                    "candidates": ordered,
                    "validation_scores": values,
                }
            )
    result = {
        "jobs": resolved,
        "simple_choices": choices,
        "settings": context.settings["evaluation"],
        "artifact_sha256": identities,
    }
    write_json(context.output / "choices.json", result)
    return result


def evaluate(context) -> dict:
    """Apply the original paired contrast definitions to independently frozen models.

    Args:
        context (ExperimentContext): Completed choices and scientific design.

    Returns:
        dict: Per-design scores, paired effects and control-orientation sensitivity.
    """
    release = json.loads((context.output / "choices.json").read_text())
    for name, digest in release["artifact_sha256"].items():
        if compute_file_sha256(Path(name)) != digest:
            raise ValueError("A frozen input or selected model changed before evaluation.")
    output = context.output / "evaluation"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    designs, reports, control_tables = {}, {}, {}
    for design in context.settings["designs"]:
        identity = design["id"]
        domains = plate_evaluation.score_design(
            design, release, output / "designs" / identity, context.device
        )
        designs[identity] = domains
        if design["source_plate"] is None:
            continue
        wells, metadata, audit = plate_evaluation.pair_plate_domains(
            domains["source_plate_held"], domains["target_plate_held"]
        )
        lookup = {job["id"]: job for job in domains["source_plate_held"]["jobs"]}
        specifications = []
        for method in sorted(domains["source_plate_held"]["wells"]["method"].unique()):
            job = lookup.get(method)
            family = job["family"] if job else "reference"
            index = job["optimization_index"] if job and family != "ridge" else None
            arm = job["arm"] if job else method.rsplit("/", 1)[-1]
            specifications.append(
                plate_evaluation.specification(
                    family,
                    f"{arm}_target_minus_source",
                    index,
                    [(method + "/target", 1), (method + "/source", -1)],
                )
            )
        destination = output / "plate_transfer" / identity
        _, reports[identity] = plate_evaluation.paired_report(
            wells, specifications, metadata, design["task"], destination
        )
        audit.write_parquet(destination / "physical_pairing.parquet")
    tasks = sorted(
        {design["task"] for design in context.settings["designs"] if design["source_plate"] is None}
    )
    for task in tasks:
        for orientation in (0, 1):
            prefix = f"{task}/control/swap_{orientation}"
            independent = designs[prefix + "/independent"]["held"]
            coupled = designs[prefix + "/coupled"]["held"]
            plate_evaluation.require_same_target(independent["observed"], coupled["observed"])
            for key in ("metadata", "mappings", "candidates"):
                if not independent[key].equals(coupled[key]):
                    raise ValueError(f"Paired controls have different {key}.")
            tables, reports[prefix] = plate_evaluation.paired_report(
                pl.concat([independent["wells"], coupled["wells"]]),
                plate_evaluation.control_specs(task, orientation, context.settings["repeats"]),
                independent["metadata"],
                task,
                output / "control_effects" / prefix,
            )
            control_tables[task, orientation] = tables
        reports[f"{task}/orientation_sensitivity"] = plate_evaluation.orientation_sensitivity(
            control_tables[task, 0],
            control_tables[task, 1],
            plate_evaluation.control_specs(task, 0, context.settings["repeats"]),
            task,
            designs[f"{task}/control/swap_0/independent"]["held"]["metadata"],
            output / "orientation_sensitivity" / task,
        )
    result = {
        "paired_reports": reports,
        "design_summaries": {
            name: {domain: values["summary"] for domain, values in domains.items()}
            for name, domains in designs.items()
        },
    }
    write_json(output / "summary.json", result)
    return result


def run(context) -> dict:
    """Run preparation, model fitting, validation freezing or held scoring.

    Args:
        context (ExperimentContext): Parsed experiment invocation.

    Returns:
        dict: Results from the selected stage.
    """
    jobs = jobs_from_settings(context)
    checked = check_settings(context, jobs)
    if context.stage == "check":
        print(json.dumps(checked, indent=2))
        return checked
    context.begin()
    result = {}
    if context.stage in {"prepare", "run"}:
        result = prepare(context)
    if context.stage in {"fit", "run"}:
        result = fit_jobs(context, jobs)
    if context.stage in {"freeze", "run"}:
        result = freeze(context, jobs)
    if context.stage in {"evaluate", "run"}:
        completed = context.output / "evaluation" / "summary.json"
        if context.resume and completed.exists():
            result = json.loads(completed.read_text())
        else:
            result = evaluate(context)
    return result
