"""Paired plate-transfer and independent-control evaluation."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from graphperturb.data_loaders.wells import WELL_COLUMNS
from graphperturb.metrics.drug_response import (
    build_prediction_shuffle_mappings,
    score_mean_change_predictions,
    score_prediction_shuffles,
)
from graphperturb.training.mean_response import (
    MeanResponseFitInputs,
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
from graphperturb.utils.validation import StrictModel
from graphperturb.workflows import paired_evaluation as primary

CORE = primary.CORE
GRAPHS = ("correct", "nodewise", "rewire_1", "rewire_2", "rewire_3")
MATCH = ["cell_line", "lineage", "split", "drug", "dose_um", "exposure_hours"]


class BranchEvaluationSettings(StrictModel):
    """Bind branch interpretation and the unchanged qualified primary scorer."""

    schema_version: str
    scoring: primary.EvaluationSettings
    plate_effect: str = ""
    control_effect: str = ""
    orientation_sensitivity: str = ""
    candidate_policy: str = ""
    simple_selection: str = ""
    uncertainty: str = "Fixed plate and control-well comparisons; no population confidence interval."
    outer_gate: str = ""


def simple_order(design: dict, index: int) -> list[str]:
    """Declare eligible simple competitors with a deterministic exact-tie order.

    Args:
        design (dict): Plate or control preparation identity.
        index (int): Paired optimizer index.

    Returns:
        list[str]: Eligible unfitted, deterministic ridge and core MLP identities.
    """
    identity = design["id"]
    references = ["no_change", "shared_shift"] + (
        ["known_drug"] if design["task"] == "unseen_line" else []
    )
    arms = CORE if design["source_plate"] is not None else CORE[2:]
    return [f"{identity}/reference/{name}" for name in references] + [
        f"{identity}/{family}/{arm}/seed_{1 if family == 'ridge' else index + 1}"
        for family in ("ridge", "mlp")
        for arm in arms
    ]


def require_same_target(first: pl.DataFrame, second: pl.DataFrame) -> None:
    """Require identical observed genes, populations and values for paired information arms.

    Args:
        first (pl.DataFrame): Ordered observed response profiles.
        second (pl.DataFrame): Paired response profiles.

    Returns:
        None: Reject changed references, axes, genes or response values.
    """
    if not first.equals(second):
        raise ValueError(
            "Coupled/independent comparisons require exactly identical target profiles."
        )


def branch_reference_predictions(
    inputs: MeanResponseFitInputs, source_plate: str | None
) -> dict[str, np.ndarray]:
    """Apply source-fitted references to both plates or preserve ordinary control references.

    Args:
        inputs (MeanResponseFitInputs): Prepared rows with explicit fitting membership.
        source_plate (str | None): Declared fitting plate, or None for control designs.

    Returns:
        dict[str, np.ndarray]: Original-row-aligned eligible reference predictions.
    """
    if source_plate is None:
        return simple_mean_response_predictions(inputs)
    if not isinstance(source_plate, str) or not source_plate.strip():
        raise ValueError("Plate references require an explicit nonblank source plate.")
    rows = inputs.data.rows
    fitting_plates = set(rows.filter(pl.col("split") == "fitting")["plate"])
    if fitting_plates != {source_plate}:
        raise ValueError("Plate references require fitting rows only on the declared source plate.")
    if set(rows.filter(pl.col("split") == "validation")["plate"]) - {source_plate}:
        raise ValueError("Plate reference selection requires validation on the source plate.")
    # The public reference helper reads only fitting target changes and query identities.
    # Redirect its plate lookup in an ephemeral reference view, retaining every array,
    # split and line/drug identity. This reuses its exact population→condition→line
    # hierarchy and applies the same source reference on both physical query plates.
    reference_data = inputs.data.model_copy(
        update={"rows": rows.with_columns(pl.lit(source_plate).alias("plate"))}
    )
    reference_inputs = inputs.model_copy(update={"data": reference_data})
    return simple_mean_response_predictions(reference_inputs)


def specification(
    family: str, comparison: str, index: int | None, components: list[tuple[str, float]]
) -> dict:
    """Construct one prespecified linear utility effect.

    Args:
        family (str): Fitted family or deterministic reference.
        comparison (str): Scientific contrast label.
        index (int | None): Optimization draw or deterministic marker.
        components (list[tuple[str, float]]): Method names and signed coefficients.

    Returns:
        dict: Qualified primary paired-scorer specification.
    """
    repeat = "deterministic" if index is None else f"seed_{index + 1}"
    return {
        "contrast": f"{family}/{comparison}/{repeat}",
        "family": family,
        "comparison": comparison,
        "optimization_index": index,
        "components": [
            {"method": method, "coefficient": coefficient} for method, coefficient in components
        ],
    }


def design_specs(design: dict, choices: list[dict]) -> list[dict]:
    """Declare within-domain information and connectivity effects without outer selection.

    Args:
        design (dict): One fixed preparation design.
        choices (list[dict]): Frozen eligible simple choices for all declared repeats.

    Returns:
        list[dict]: All required linear contrasts.
    """
    result = []
    identity = design["id"]
    plate = design["source_plate"] is not None
    for family in ("ridge", "mlp"):
        for index in [None] if family == "ridge" else range(len(choices)):
            seed = 1 if index is None else index + 1
            names = {arm: f"{identity}/{family}/{arm}/seed_{seed}" for arm in CORE}
            contrasts = [("state_effect_targets_present", CORE[3], CORE[2])]
            if plate:
                contrasts += [
                    ("state_effect_targets_absent", CORE[1], CORE[0]),
                    ("target_effect_state_absent", CORE[2], CORE[0]),
                    ("target_effect_state_present", CORE[3], CORE[1]),
                ]
            for name, model, reference in contrasts:
                result.append(
                    specification(family, name, index, [(names[model], 1), (names[reference], -1)])
                )
            if plate:
                result.append(
                    specification(
                        family,
                        "state_target_interaction",
                        index,
                        [
                            (names[CORE[3]], 1),
                            (names[CORE[2]], -1),
                            (names[CORE[1]], -1),
                            (names[CORE[0]], 1),
                        ],
                    )
                )
            if family == "mlp":
                result.append(
                    specification(
                        family,
                        "full_vs_selected_simple",
                        index,
                        [(names[CORE[3]], 1), (choices[index]["selected"], -1)],
                    )
                )
    if plate:
        for index in range(len(choices)):
            names = {arm: f"{identity}/graph/{arm}/seed_{index + 1}" for arm in GRAPHS}
            for arm in GRAPHS[1:]:
                result.append(
                    specification(
                        "graph",
                        f"correct_vs_{arm}",
                        index,
                        [(names["correct"], 1), (names[arm], -1)],
                    )
                )
            result.append(
                specification(
                    "graph",
                    "correct_vs_mean_rewired",
                    index,
                    [(names["correct"], 1), *[(names[f"rewire_{i}"], -1 / 3) for i in (1, 2, 3)]],
                )
            )
            for arm in GRAPHS:
                result.append(
                    specification(
                        "graph",
                        f"{arm}_vs_selected_simple",
                        index,
                        [(names[arm], 1), (choices[index]["selected"], -1)],
                    )
                )
    return result


def control_specs(task: str, orientation: int, repeats: int = 1) -> list[dict]:
    """Specify each state benefit and its coupled-minus-independent difference.

    Args:
        task (str): Frozen held biological axis.
        orientation (int): Fixed control-well reference orientation, zero or one.
        repeats (int): Declared paired neural optimization count.

    Returns:
        list[dict]: Paired effects on an identical target within this orientation.
    """
    result = []
    for family in ("ridge", "mlp"):
        for index in [None] if family == "ridge" else range(repeats):
            seed = 1 if index is None else index + 1
            names = {
                (
                    mode,
                    state,
                ): (
                    f"{task}/control/swap_{orientation}/{mode}/{family}/"
                    f"state_{state}_targets_present/seed_{seed}"
                )
                for mode in ("independent", "coupled")
                for state in ("present", "absent")
            }
            for mode in ("independent", "coupled"):
                result.append(
                    specification(
                        family,
                        f"{mode}_state_benefit",
                        index,
                        [(names[mode, "present"], 1), (names[mode, "absent"], -1)],
                    )
                )
            result.append(
                specification(
                    family,
                    "coupled_minus_independent_state_benefit",
                    index,
                    [
                        (names["coupled", "present"], 1),
                        (names["coupled", "absent"], -1),
                        (names["independent", "present"], -1),
                        (names["independent", "absent"], 1),
                    ],
                )
            )
    return result


def summarize_effects(
    tables: dict[str, pl.DataFrame], specs: list[dict], task: str, metadata: pl.DataFrame
) -> dict:
    """Retain all seed and biological-group effects without treating fixed factors as replicates.

    Args:
        tables (dict[str, pl.DataFrame]): Public paired population, group and overall tables.
        specs (list[dict]): Complete contrast identities and optimizer indices.
        task (str): Held-parent or held-origin task.
        metadata (pl.DataFrame): Exact biological grouping metadata.

    Returns:
        dict: All values, complete-only seed SD and descriptive held-group ranges.
    """
    # The primary summary treats only ridge as deterministic. Use a private family alias
    # for unfitted references, then restore its literal scientific name in returned rows.
    aliases = {}
    mapped = []
    for spec in specs:
        family = spec["family"]
        key = (family, spec["comparison"])
        if spec["optimization_index"] is None and family != "ridge":
            alias = f"__{family}__/{spec['comparison']}"
            aliases[("ridge", alias)] = key
            mapped.append({**spec, "family": "ridge", "comparison": alias})
        else:
            mapped.append(spec)
    result = primary.summarize_contrasts(tables, mapped, task, metadata)
    for records in result.values():
        for row in records:
            key = (row["family"], row["comparison"])
            if key in aliases:
                row["family"], row["comparison"] = aliases[key]
    return result


def paired_report(
    wells: pl.DataFrame, specs: list[dict], metadata: pl.DataFrame, task: str, output: Path
) -> tuple[dict, dict]:
    """Persist every prespecified paired effect and its hierarchical summaries.

    Args:
        wells (pl.DataFrame): Scores for all required component methods.
        specs (list[dict]): Fixed balanced utility contrasts.
        metadata (pl.DataFrame): Common exact population identities.
        task (str): Held biological unit.
        output (Path): New paired-report directory.

    Returns:
        tuple[dict, dict]: Complete paired tables and scalar summaries.
    """
    parts = defaultdict(list)
    for spec in specs:
        for name, table in primary.linear_contrast(wells, spec, metadata).items():
            parts[name].append(table)
    tables = {name: pl.concat(values) for name, values in parts.items()}
    summary = summarize_effects(tables, specs, task, metadata)
    output.mkdir(parents=True, exist_ok=False)
    primary.save_tables(output, "paired_", tables)
    primary.write_json(output / "contrasts.json", {"contrasts": specs})
    primary.write_json(output / "summary.json", summary)
    return tables, summary


def pair_plate_domains(
    source: dict, target: dict
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Align same-checkpoint source and target metrics by biological treatment condition.

    Args:
        source (dict): Source-held scores, metadata and candidate panel.
        target (dict): Target-held scores, metadata and candidate panel.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]: Canonical paired metrics, metadata
            and explicit original source/target well, sample and plate identities.
    """
    panels = [
        item["candidates"].drop("plate").sort("split", "cell_line") for item in (source, target)
    ]
    if not panels[0].equals(panels[1]):
        raise ValueError("Source/target retrieval candidate panels differ.")
    frames = []
    for name, item in (("source", source), ("target", target)):
        metadata = item["metadata"]
        if (
            metadata.select(MATCH).n_unique() != metadata.height
            or metadata["plate"].n_unique() != 1
        ):
            raise ValueError(
                "Plate transfer requires one population per matched condition per plate."
            )
        frames.append(
            metadata.select(
                *MATCH,
                "related_group",
                "chemical_parent_id",
                *(pl.col(key).alias(f"{name}_{key}") for key in ("well_id", "sample", "plate")),
            )
        )
    keys = [*MATCH, "related_group", "chemical_parent_id"]
    if (
        frames[0].join(frames[1], on=keys, how="anti").height
        or frames[1].join(frames[0], on=keys, how="anti").height
    ):
        raise ValueError("Source and target held biological/treatment identities differ.")
    audit = (
        frames[0].join(frames[1], on=keys, validate="1:1").sort(keys).with_row_index("pair_index")
    )
    audit = audit.with_columns(
        pl.concat_str(pl.lit("paired_condition_"), pl.col("pair_index")).alias("well_id"),
        pl.lit("paired_source_target").alias("plate"),
        pl.concat_str("source_sample", "target_sample", separator=" <-> ").alias("sample"),
    )
    paired = []
    for name, item in (("source", source), ("target", target)):
        mapping = audit.select(
            pl.col(f"{name}_well_id").alias("original_well_id"), "well_id", "plate"
        )
        frame = (
            item["wells"]
            .rename({"well_id": "original_well_id"})
            .drop("plate")
            .join(mapping, on="original_well_id", validate="m:1")
        )
        if frame.height != item["wells"].height:
            raise ValueError("Plate pairing lost scored populations.")
        paired.append(
            frame.drop("original_well_id").with_columns(
                (pl.col("method") + f"/{name}").alias("method")
            )
        )
    return (
        pl.concat(paired),
        audit.select(*WELL_COLUMNS, "sample", "related_group", "chemical_parent_id"),
        audit,
    )


def score_design(design: dict, release: dict, output: Path, device: str) -> dict:
    """Score every frozen method separately on each declared held evaluation domain.

    Args:
        design (dict): Frozen preparation definition.
        release (dict): Fully verified common release.
        output (Path): New per-design report destination.
        device (str): Inference device.

    Returns:
        dict: Per-domain metrics and targets needed for prespecified paired diagnostics.
    """
    identity, task = design["id"], design["task"]
    jobs = [
        entry["job"] for entry in release["jobs"].values() if entry["job"]["design_id"] == identity
    ]
    base = load_mean_response_fitting_inputs(Path(jobs[0]["prepared"]))
    settings = BranchEvaluationSettings.model_validate(release["settings"])
    outer = base.data.rows.filter(pl.col("split") == "outer")
    domains = (
        ("source_plate_held", "target_plate_held")
        if design["source_plate"] is not None
        else ("held",)
    )
    result = {}
    references = branch_reference_predictions(base, design["source_plate"])
    for domain in domains:
        mask = base.data.rows["split"].to_numpy() == "outer"
        if domain != "held":
            mask &= base.data.rows["evaluation_domain"].to_numpy() == domain
        indices = np.flatnonzero(mask)
        if not len(indices):
            raise ValueError("A required held evaluation domain is empty.")
        metadata = base.data.rows[indices.tolist()]
        observed = mean_response_profile_frames(
            base, indices, np.zeros((len(indices), len(base.data.output_gene_ids))), "axis_only"
        )[1]
        mappings = build_prediction_shuffle_mappings(
            observed.select(WELL_COLUMNS).with_columns(pl.lit(task).alias("task")),
            settings.scoring.shuffle_settings[task],
        )
        destination = output / domain
        destination.mkdir(parents=True, exist_ok=False)
        observed.write_parquet(destination / "observed.parquet")
        metadata.write_parquet(destination / "population_metadata.parquet")
        mappings.write_parquet(destination / "shuffle_mappings.parquet")
        wells, overall, specificity, shuffled = [], [], [], []
        methods = [(job["id"], job) for job in jobs] + [
            (f"{identity}/reference/{name}", name) for name in references
        ]
        cache, candidates = {}, None
        for method, job in methods:
            if isinstance(job, str):
                raw = references[job][indices]
            else:
                key = json.dumps(job["information"], sort_keys=True)
                if key not in cache:
                    cache[key] = apply_mean_response_information(
                        base, MeanResponseInformationSettings.model_validate(job["information"])
                    )[0]
                raw = primary.restore_prediction(job, cache[key], indices, device)
            predicted, truth = mean_response_profile_frames(base, indices, raw, method)
            require_same_target(observed, truth)
            scores = score_mean_change_predictions(predicted, observed)
            if candidates is not None and not candidates.equals(scores["candidate_groups"]):
                raise ValueError("Method-specific candidate panel changed.")
            candidates = scores["candidate_groups"]
            null = score_prediction_shuffles(predicted, observed, mappings)
            method_path = destination / "methods" / method.removeprefix(identity + "/")
            method_path.mkdir(parents=True)
            predicted.write_parquet(method_path / "predictions.parquet")
            primary.save_tables(method_path, "", scores)
            primary.save_tables(method_path, "shuffle_", null)
            wells.append(scores["wells"])
            overall.extend(scores["overall"].to_dicts())
            shuffled.extend(null["overall"].to_dicts())
            intact, average = null["original"]["mrr"][0], null["overall"]["mrr"][0]
            specificity.append(
                {
                    "method": method,
                    "intact_mrr": intact,
                    "shuffled_mrr": average,
                    "mrr_specificity": intact - average
                    if intact is not None and average is not None
                    else None,
                }
            )
        all_wells = pl.concat(wells)
        all_wells.write_parquet(destination / "wells.parquet")
        specs = design_specs(design, release["simple_choices"][identity])
        _, paired = paired_report(all_wells, specs, metadata, task, destination / "contrasts")
        support = {
            "populations": metadata.height,
            "plates": sorted(metadata["plate"].unique()),
            "physical_wells": metadata.select("plate", "sample").n_unique(),
            "chemical_parents": metadata["chemical_parent_id"].n_unique(),
            "related_origins": metadata["related_group"].n_unique(),
            "output_genes": len(base.data.output_gene_ids),
        }
        summary = {
            "design": identity,
            "domain": domain,
            "support": support,
            "overall": overall,
            "method_seed_summaries": primary.summarize_methods(overall, specificity, jobs),
            "specificity": specificity,
            "shuffle_mean": shuffled,
            "paired": paired,
            "simple_choices": release["simple_choices"][identity],
            "uncertainty": settings.uncertainty,
        }
        primary.write_json(destination / "summary.json", summary)
        result[domain] = {
            "wells": all_wells,
            "metadata": metadata,
            "observed": observed,
            "mappings": mappings,
            "candidates": candidates,
            "summary": summary,
            "jobs": jobs,
        }
    if sum(value["metadata"].height for value in result.values()) != outer.height:
        raise ValueError("Declared domains do not exhaust held populations.")
    return result


def orientation_sensitivity(
    first: dict, second: dict, specs: list[dict], task: str, metadata: pl.DataFrame, output: Path
) -> dict:
    """Compare already paired state benefits across two fixed reference orientations.

    Args:
        first (dict): Orientation-zero paired effect tables.
        second (dict): Orientation-one paired effect tables.
        specs (list[dict]): Common contrast identities; components remain orientation-specific.
        task (str): Held biological grouping.
        metadata (pl.DataFrame): Shared physical-population axes.
        output (Path): New sensitivity-only report directory.

    Returns:
        dict: Separate orientation values and their paired difference, never a batch CI.
    """
    left, right = first["wells"], second["wells"]
    excluded = {"reference_value", "model_value", "improvement", "reference_method", "model_method"}
    keys = [column for column in left.columns if column not in excluded]
    left = left.select(*keys, pl.col("improvement").alias("orientation_0"))
    right = right.select(*keys, pl.col("improvement").alias("orientation_1"))
    if left.join(right, on=keys, how="anti").height or right.join(left, on=keys, how="anti").height:
        raise ValueError("Reference orientations have different effect populations.")
    paired = left.join(right, on=keys, validate="1:1").with_columns(
        (pl.col("orientation_1") - pl.col("orientation_0")).alias("improvement")
    )
    tables = aggregate_effect_differences(paired)
    summary = summarize_effects(tables, specs, task, metadata)
    output.mkdir(parents=True, exist_ok=False)
    primary.save_tables(output, "orientation_1_minus_0_", tables)
    primary.write_json(
        output / "summary.json",
        {
            "interpretation": (
                "Paired sensitivity to fixed reference orientation; targets differ across "
                "orientations; no independent replication."
            ),
            **summary,
        },
    )
    return summary


def aggregate_effect_differences(paired: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Average already paired utility differences using the public scorer's exact hierarchy.

    Args:
        paired (pl.DataFrame): One nullable difference per contrast, population and metric.

    Returns:
        dict[str, pl.DataFrame]: Population, condition, held-group and equal-line summaries.
    """
    base = ["contrast", "split", "metric"]
    conditions = paired.group_by(
        *base, "cell_line", "related_group", "drug", "dose_um", "exposure_hours"
    ).agg(
        pl.col("improvement").mean(),
        pl.len().alias("populations"),
        pl.col("improvement").count().alias("paired_defined"),
    )
    lines = conditions.group_by(*base, "cell_line", "related_group").agg(
        pl.col("improvement").mean(), pl.col("populations", "paired_defined").sum()
    )
    overall = lines.group_by(base).agg(
        pl.col("improvement").mean(),
        pl.col("populations", "paired_defined").sum(),
        pl.col("improvement").count().alias("defined_lines"),
        pl.len().alias("lines"),
    )
    compounds = conditions.group_by(*base, "drug").agg(
        pl.col("improvement").mean(), pl.col("populations", "paired_defined").sum()
    )
    origins = lines.group_by(*base, "related_group").agg(
        pl.col("improvement").mean(), pl.col("populations", "paired_defined").sum()
    )
    groups = pl.concat(
        [
            frame.select(
                *base,
                pl.lit(kind).alias("group_type"),
                pl.col(column).alias("group_id"),
                "improvement",
                "populations",
                "paired_defined",
            )
            for frame, kind, column in (
                (lines, "cell_line", "cell_line"),
                (compounds, "drug", "drug"),
                (origins, "related_group", "related_group"),
            )
        ]
    )
    return {
        "wells": paired.sort(*base, "well_id"),
        "line_compounds": conditions.sort(*base, "cell_line", "drug", "dose_um", "exposure_hours"),
        "groups": groups.sort(*base, "group_type", "group_id"),
        "overall": overall.sort(base),
    }
