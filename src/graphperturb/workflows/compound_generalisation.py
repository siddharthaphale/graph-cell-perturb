"""Additional-compound generalisation with independently sampled control wells."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import polars as pl

from graphperturb.data_loaders.compound_generalisation import (
    ExtensionOuterReleaseInputs,
    ExtensionReleaseFreeze,
    ExtensionReleasePlan,
    IndependentControlPreparationSettings,
    append_released_extension_outer,
    extension_artifact_hashes,
    prepare_frozen_extension_development,
    save_extension_model_inputs,
    save_released_extension_inputs,
    verify_extension_release,
)
from graphperturb.data_loaders.response_preparation import MeanResponsePreparationWorkflowSettings
from graphperturb.training.mean_response import MeanResponseFitInputs, validate_mean_response_query
from graphperturb.training.mean_response_information import (
    MeanResponseInformationSettings,
    apply_mean_response_information,
)
from graphperturb.training.mean_response_workflow import (
    load_mean_response_fitting_inputs,
    mean_response_profile_frames,
    predict_released_mean_response,
)
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.workflows import fresh_evaluation
from graphperturb.workflows.extension_fitting import (
    check_settings,
    fit_jobs,
    jobs_from_settings,
    verify_fit,
    write_json,
)


def prepare(context) -> dict:
    """Prepare all development inputs using a common fitting-only output-gene panel.

    Args:
        context (ExperimentContext): Portable input paths and declared preparation settings.

    Returns:
        dict: Identities of all sealed preparations, with no held expression inspected.
    """
    settings, paths = context.settings, context.settings["paths"]
    previous = context.output / "preparation.json"
    if context.resume and previous.exists():
        record = json.loads(previous.read_text())
        if set(record["preparation_manifest_sha256"]) != set(settings["preparations"]):
            raise ValueError("Completed preparation inventory differs from the declared design.")
        for key, digest in record["preparation_manifest_sha256"].items():
            destination = context.output / "prepared" / key
            if compute_file_sha256(destination / "manifest.json") != digest:
                raise ValueError("Completed preparation manifest changed.")
            load_mean_response_fitting_inputs(destination)
        return record
    cohort = context.path(paths["cohort"])
    extraction = context.path(paths["extraction"])
    gene_metadata = context.path(paths["gene_metadata"])
    extraction_hash = compute_file_sha256(extraction)
    panel_settings = deepcopy(settings["independent_control_settings"])
    panel_settings.update(
        {
            key: settings["gene_panel"][key]
            for key in (
                "fitting_cells_per_population",
                "minimum_treated_availability",
                "control_role_swap",
            )
        }
    )
    panel = prepare_frozen_extension_development(
        cohort,
        extraction,
        extraction_hash,
        gene_metadata,
        IndependentControlPreparationSettings.model_validate(panel_settings),
        settings["gene_panel"]["fitting_compound_groups"],
        settings["gene_panel"]["fitting_origins"],
    )
    genes = pl.read_parquet(gene_metadata).sort("token_id")
    compounds = pl.read_csv(cohort / "compound_groups.csv")
    hashes = {}
    for key, specification in settings["preparations"].items():
        destination = context.output / "prepared" / key
        preparation = IndependentControlPreparationSettings.model_validate(
            {**specification["settings"], "output_gene_ids": panel.output_gene_ids}
        )
        data = prepare_frozen_extension_development(
            cohort,
            extraction,
            extraction_hash,
            gene_metadata,
            preparation,
            specification["fitting_compound_groups"],
            specification["fitting_origins"],
        )
        public = MeanResponsePreparationWorkflowSettings.model_validate(
            {**settings["public_settings"], "preparation": data.settings}
        )
        if destination.exists():
            raise FileExistsError(f"Preparation requires a fresh directory: {destination}")
        manifest = save_extension_model_inputs(
            data,
            compounds,
            genes,
            context.path(paths["data_root"]),
            context.path(paths["registry"]),
            public,
            destination,
        )
        hashes[key] = manifest["manifest_sha256"]
    result = {"preparation_manifest_sha256": hashes, "output_gene_ids": panel.output_gene_ids}
    write_json(context.output / "preparation.json", result)
    return result


def bind_plan(context, jobs: list[dict]) -> ExtensionReleasePlan:
    """Record required fits and input identities before any model training.

    Args:
        context (ExperimentContext): Explicit experiment inputs and output location.
        jobs (list[dict]): Complete optimisation matrix.

    Returns:
        ExtensionReleasePlan: Immutable fitting and held-response release prerequisites.
    """
    paths = context.settings["paths"]
    prepared = context.output / "prepared"
    source_root = Path(__file__).resolve().parents[3]
    source_files = [Path(__file__).resolve(), Path(__file__).with_name("fresh_evaluation.py")]
    # Hash identities only; no held expression decoding or summary is performed here.
    plan = ExtensionReleasePlan(
        schema_version="extension_release_plan_1",
        status="frozen_before_fitting",
        cohort_manifest_sha256=compute_file_sha256(context.path(paths["cohort"]) / "cohort.json"),
        sealed_outer_sha256=compute_file_sha256(context.path(paths["sealed_outer"])),
        source_sha256={
            str(path.relative_to(source_root)): compute_file_sha256(path) for path in source_files
        },
        preparation_manifest_sha256={
            key: compute_file_sha256(prepared / key / "manifest.json")
            for key in context.settings["preparations"]
        },
        jobs=[
            {key: job[key] for key in ("id", "prepared", "method", "settings", "information")}
            for job in jobs
        ],
        evaluation=context.settings["evaluation"],
    )
    destination = context.output / "plan.json"
    if destination.exists():
        previous = ExtensionReleasePlan.model_validate_json(destination.read_text())
        if previous != plan:
            raise ValueError("Existing pre-fit plan differs from current settings or inputs.")
    else:
        write_json(destination, plan.model_dump(mode="json"))
    return plan


def release(context, jobs: list[dict]) -> dict:
    """Verify all selected validations before creating separate held-response query copies.

    Args:
        context (ExperimentContext): Existing fitting artifacts and sealed count inputs.
        jobs (list[dict]): Complete matrix originally declared before fitting.

    Returns:
        dict: Verified selected-model and query-artifact identities.
    """
    plan_path = context.output / "plan.json"
    plan = ExtensionReleasePlan.model_validate_json(plan_path.read_text())
    expected_jobs = [
        {key: job[key] for key in ("id", "prepared", "method", "settings", "information")}
        for job in jobs
    ]
    if [job.model_dump(mode="json") for job in plan.jobs] != expected_jobs:
        raise ValueError("Release jobs differ from the pre-fit plan.")
    restored, inventories = {}, {}
    for job in jobs:
        directory = context.output / "fits" / job["id"]
        summary = verify_fit(
            job, context.output / "prepared" / job["prepared"], directory, context.device
        )
        restored[job["id"]] = summary["restored_validation_rmse"]
        inventories[job["id"]] = extension_artifact_hashes(directory)
    frozen = ExtensionReleaseFreeze(
        schema_version="extension_release_freeze_1",
        status="all_required_fits_restored_validation_verified",
        plan_sha256=compute_file_sha256(plan_path),
        job_artifact_sha256=inventories,
        restored_validation_rmse=restored,
    )
    release_path = context.output / "release.json"
    if release_path.exists():
        if ExtensionReleaseFreeze.model_validate_json(release_path.read_text()) != frozen:
            raise ValueError("Completed-model identities changed after release.")
    else:
        write_json(release_path, frozen.model_dump(mode="json"))
    # Select simple references on validation before any query file is opened.
    choices = select_references(context, jobs)
    write_json(context.output / "reference_selection.json", choices)
    paths, queries = context.settings["paths"], {}
    for key in context.settings["preparations"]:
        destination = context.output / "query" / key
        if destination.exists():
            if not context.resume:
                raise FileExistsError(destination)
            queries[key] = compute_file_sha256(destination / "manifest.json")
            continue
        inputs = ExtensionOuterReleaseInputs(
            cohort=context.path(paths["cohort"]),
            sealed_outer=context.path(paths["sealed_outer"]),
            plan=plan_path,
            expected_plan_sha256=compute_file_sha256(plan_path),
            release=release_path,
            expected_release_sha256=compute_file_sha256(release_path),
            source_root=Path(__file__).resolve().parents[3],
            prepared_root=context.output / "prepared",
            fit_root=context.output / "fits",
            prepared=key,
        )
        query = append_released_extension_outer(inputs)
        result = save_released_extension_inputs(
            context.output / "prepared" / key, query, destination
        )
        queries[key] = result["query_manifest_sha256"]
    result = {
        "queries": queries,
        "plan_sha256": compute_file_sha256(plan_path),
        "release_sha256": compute_file_sha256(release_path),
        "reference_selection_sha256": compute_file_sha256(
            context.output / "reference_selection.json"
        ),
    }
    write_json(context.output / "release_complete.json", result)
    return result


def select_references(context, jobs: list[dict]) -> dict:
    """Select a simple family and arm by validation RMSE averaged across optimisation seeds.

    Args:
        context (ExperimentContext): Declared preparations and completed fits.
        jobs (list[dict]): All fitted candidates with fixed ordering.

    Returns:
        dict: One selected family and arm per preparation, with all paired seed identities.
    """
    from graphperturb.metrics.drug_response import score_mean_change_predictions

    choices = {}
    for key in context.settings["preparations"]:
        original = load_mean_response_fitting_inputs(context.output / "prepared" / key)
        indices = np.flatnonzero(original.data.rows["split"].to_numpy() == "validation")
        reference_scores = {}
        for name, value in (
            ("no_change", np.zeros_like(original.data.target_center)),
            ("pooled_training_mean", original.data.target_center),
        ):
            prediction = np.broadcast_to(value, (len(indices), len(value))).copy()
            predicted, observed = mean_response_profile_frames(original, indices, prediction, name)
            reference_scores[f"{key}/reference/{name}/seed_0"] = float(
                score_mean_change_predictions(predicted, observed)["overall"]["rmse"][0]
            )
        from graphperturb.workflows.reference_selection import (
            ReferenceSelectionSettings,
            candidate_records,
        )

        plan = ExtensionReleasePlan.model_validate_json((context.output / "plan.json").read_text())
        restored = {
            job["id"]: json.loads(
                (context.output / "fits" / job["id"] / "summary.json").read_text()
            )["restored_validation_rmse"]
            for job in jobs
        }
        candidates = candidate_records(
            plan,
            key,
            ReferenceSelectionSettings.model_validate(context.settings["reference_selection"]),
            restored,
            {name.rsplit("/", 2)[1]: value for name, value in reference_scores.items()},
        )
        choices[key] = {
            "candidates": candidates,
            "selected": min(candidates, key=lambda item: item["mean_validation_rmse"])["id"],
        }
    return {"selections": choices}


def evaluate(context, jobs: list[dict]) -> dict:
    """Score fixed models with the original parent hierarchy and paired bootstrap.

    Args:
        context (ExperimentContext): Released query inputs and predeclared scoring settings.
        jobs (list[dict]): Fully completed model matrix.

    Returns:
        dict: Primary held-compound contrast and complete scoring table inventory.
    """
    output = context.output / "evaluation"
    if output.exists():
        raise FileExistsError(output)
    envelope = json.loads((context.output / "release_complete.json").read_text())
    if (
        compute_file_sha256(context.output / "reference_selection.json")
        != envelope["reference_selection_sha256"]
    ):
        raise ValueError("Validation-selected reference identities changed after release.")
    paths = context.settings["paths"]
    verify_extension_release(
        ExtensionOuterReleaseInputs(
            cohort=context.path(paths["cohort"]),
            sealed_outer=context.path(paths["sealed_outer"]),
            plan=context.output / "plan.json",
            expected_plan_sha256=envelope["plan_sha256"],
            release=context.output / "release.json",
            expected_release_sha256=envelope["release_sha256"],
            source_root=Path(__file__).resolve().parents[3],
            prepared_root=context.output / "prepared",
            fit_root=context.output / "fits",
            prepared=next(iter(context.settings["preparations"])),
        )
    )
    if set(envelope["queries"]) != set(context.settings["preparations"]):
        raise ValueError("Every declared preparation requires its released query identity.")
    for key, digest in envelope["queries"].items():
        if compute_file_sha256(context.output / "query" / key / "manifest.json") != digest:
            raise ValueError("Released query manifest changed.")
    choices = json.loads((context.output / "reference_selection.json").read_text())
    matrix = context.settings
    tables = []
    output.mkdir(parents=True)
    for key in matrix["preparations"]:
        original = load_mean_response_fitting_inputs(context.output / "prepared" / key)
        query = load_mean_response_fitting_inputs(context.output / "query" / key)
        validate_mean_response_query(original, query)
        identity = query.data.source_identity.get("outer_release", {})
        if (
            identity.get("plan_sha256") != envelope["plan_sha256"]
            or identity.get("release_sha256") != envelope["release_sha256"]
        ):
            raise ValueError("A query belongs to another model release or scientific plan.")
        indices = np.arange(original.data.rows.height, query.data.rows.height)
        rows = query.data.rows[indices.tolist()]
        fitting_origins = set(original.data.rows.filter(pl.col("split") == "fitting")["cell_line"])
        for job in (entry for entry in jobs if entry["prepared"] == key):
            fitted, _ = apply_mean_response_information(
                original, MeanResponseInformationSettings.model_validate(job["information"])
            )
            fitted_query = MeanResponseFitInputs.model_validate(
                {**fitted.model_dump(), "data": query.data}
            )
            prediction = predict_released_mean_response(
                context.output / "fits" / job["id"],
                fitted,
                fitted_query,
                indices,
                device=context.device,
            )
            predicted, observed = mean_response_profile_frames(
                fitted_query, indices, prediction, job["id"]
            )
            destination = output / "predictions" / job["id"]
            destination.mkdir(parents=True)
            predicted.write_parquet(destination / "outer_predictions.parquet")
            tables.append(
                fresh_evaluation.score_profiles(
                    predicted,
                    observed,
                    rows,
                    matrix,
                    job["id"],
                    fitting_origins,
                    job["settings"]["seed"],
                )
            )
        for reference in matrix["unfitted_references"]:
            value = (
                np.zeros_like(original.data.target_center)
                if reference == "no_change"
                else original.data.target_center
            )
            prediction = np.broadcast_to(value, (len(indices), len(value))).copy()
            identity = f"{key}/reference/{reference}/seed_0"
            predicted, observed = mean_response_profile_frames(query, indices, prediction, identity)
            tables.append(
                fresh_evaluation.score_profiles(
                    predicted, observed, rows, matrix, identity, fitting_origins, None
                )
            )
    wells = pl.concat(tables)
    plan = ExtensionReleasePlan.model_validate_json((context.output / "plan.json").read_text())
    wells = fresh_evaluation.selected_reference_rows(wells, choices, plan)
    wells.write_parquet(output / "well_scores.parquet")
    available_curves = {key.split("/")[1] for key in matrix["preparations"]}
    specifications = [
        spec
        for spec in fresh_evaluation.contrast_specifications(context.settings["repeats"])
        if all(term[0] in available_curves for term in spec["terms"])
    ]
    specifications += fresh_evaluation.selected_reference_specifications(matrix)
    raw = fresh_evaluation.paired_well_effects(wells, specifications)
    summaries = fresh_evaluation.summarize_parent_effects(raw, matrix)
    for name, table in summaries.items():
        table.write_parquet(output / f"{name}.parquet")
    primary = (
        summaries["effect_summary"]
        .filter(pl.col("primary") & (pl.col("metric") == "rmse") & (pl.col("stratum") == "all"))
        .to_dicts()
    )
    result = {"fitted_jobs": len(jobs), "primary": primary}
    write_json(output / "summary.json", result)
    write_json(output / "contrast_specifications.json", {"contrasts": specifications})
    return result


def run(context) -> dict:
    """Dispatch independent preparation, fitting, release and held evaluation stages.

    Args:
        context (ExperimentContext): Parsed experiment invocation.

    Returns:
        dict: Result of the requested stage or complete workflow.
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
        bind_plan(context, jobs)
        result = fit_jobs(context, jobs)
    if context.stage in {"release", "run"}:
        result = release(context, jobs)
    if context.stage in {"evaluate", "run"}:
        result = evaluate(context, jobs)
    return result
