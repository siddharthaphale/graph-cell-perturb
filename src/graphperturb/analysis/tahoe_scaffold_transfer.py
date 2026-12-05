"""Analyse compound interventions and training-coverage comparisons."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D

from graphperturb.plot_style import WIDTH
from graphperturb.utils.artifacts import compute_file_sha256


def read_json(path: Path):
    """Read saved JSON without accepting nonstandard nonfinite constants.

    Args:
        path (Path): Existing metadata file.

    Returns:
        object: Decoded JSON value.
    """

    def invalid(value: str):
        """Reject a nonfinite JSON constant.

        Args:
            value (str): Invalid numerical token.

        Returns:
            None: Raise a descriptive error.
        """
        raise ValueError(f"Nonfinite JSON constant: {value}")

    return json.loads(path.read_text(), parse_constant=invalid)


METRICS = ("rmse", "pearson", "mrr")


STRATA = ("all", "trained_by_smaller_origin_subset", "omitted_by_smaller_origin_subset")


FRESH_SCOPE = (
    "Paired chemical-parent bootstrap 95% interval, conditional on fixed 22 origins, plate, "
    "control wells, candidate panel and fitted recipe; "
    "secondary intervals are pointwise exploratory."
)


def complete(values: list) -> float | None:
    """Average all declared values only when every member is finite and defined.

    Args:
        values (list): Declared aggregation members, including nulls.

    Returns:
        float | None: Equal-weight complete-support mean.
    """
    if not values:
        raise ValueError("An aggregation has no declared support.")
    if any(value is not None and not math.isfinite(value) for value in values):
        raise ValueError("Nonfinite score must be explicitly undefined, never silently excluded.")
    return mean(values) if all(value is not None for value in values) else None


def same(actual, expected) -> None:
    """Check saved numerical summaries without replacing them.

    Args:
        actual (object): Saved nullable scalar.
        expected (object): Independently derived nullable scalar.

    Returns:
        None: Raise on missingness or numerical disagreement.
    """
    if (actual is None) != (expected is None) or (
        actual is not None and not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-11)
    ):
        raise ValueError("Saved summary differs from its declared complete-support members.")


def unique(rows: list[dict], keys: list[str]) -> dict:
    """Index distinct declared identities, refusing duplicates.

    Args:
        rows (list[dict]): Saved rows.
        keys (list[str]): Unique identity fields.

    Returns:
        dict: Tuple-keyed rows.
    """
    result = {tuple(row[key] for key in keys): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicated report identities: {keys}")
    return result


def fresh_effects(
    specs: list[dict], tables: dict[str, list[dict]], parents: list[str]
) -> list[dict]:
    """Preserve every registered contrast and its saved conditional parent bounds.

    Args:
        specs (list[dict]): Scorer-bound registered contrast specifications.
        tables (dict[str, list[dict]]): Saved effect, parent, seed and orientation tables.
        parents (list[str]): Exact frozen chemical-parent panel.

    Returns:
        list[dict]: Deterministic complete effect records with raw group/replicate values.
    """
    specifications = unique(specs, ["contrast"])
    expected = {
        (spec["contrast"], metric, stratum)
        for spec in specs
        for metric in METRICS
        for stratum in (STRATA if spec["origin_term"] is not None else ("all",))
    }
    keys = ["contrast", "metric", "stratum"]
    summaries = unique(tables["effect_summary"], keys)
    if set(summaries) != expected:
        raise ValueError("Missing or extra registered fresh metric/stratum contrast.")
    indexes = {}
    for table, field in (
        ("parent_effects", "chemical_parent_id"),
        ("seed_effects", "seed_index"),
        ("orientation_effects", "orientation"),
    ):
        indexes[table] = unique(tables[table], [*keys, field])
    result = []
    for key in sorted(expected):
        row = summaries[key]
        spec = specifications[(key[0],)]
        if row["primary"] != spec["primary"]:
            raise ValueError("Saved primary-contrast identity changed.")
        groups = [indexes["parent_effects"][(*key, parent)] for parent in parents]
        seeds = [indexes["seed_effects"][(*key, index)] for index in range(1, spec["seeds"] + 1)]
        orientations = [indexes["orientation_effects"][(*key, index)] for index in (0, 1)]
        values = [item["improvement"] for item in groups]
        seed_values = [item["improvement"] for item in seeds]
        if any(
            item["replicates"] != 2 * spec["seeds"]
            or item["expected_replicates"] != 2 * spec["seeds"]
            for item in groups
        ):
            raise ValueError("Fresh effects lost a declared optimizer/control assignment.")
        same(row["improvement"], complete(values))
        same(
            row["optimization_seed_sd"],
            stdev(seed_values)
            if len(seed_values) > 1 and complete(seed_values) is not None
            else None,
        )
        if (
            row["parents"] != len(parents)
            or row["defined_parents"] != sum(x is not None for x in values)
            or row["optimization_seeds"] != spec["seeds"]
        ):
            raise ValueError("Fresh effect denominators changed.")
        if row["improvement"] is None and any(row[name] is not None for name in ("lower", "upper")):
            raise ValueError("Incomplete parent effects cannot carry a complete-panel interval.")
        is_primary = bool(spec["primary"] and key[1:] == ("rmse", "all"))
        result.append(
            {
                **row,
                "primary_inference": is_primary,
                "uncertainty_kind": "paired_parent_bootstrap_95pct",
                "uncertainty_label": FRESH_SCOPE,
                "optimization_values": seed_values,
                "orientation_values": [item["improvement"] for item in orientations],
                "parent_values": [
                    {
                        "chemical_parent_id": item["chemical_parent_id"],
                        "value": item["improvement"],
                        "defined_replicates": item["defined_replicates"],
                        "replicates": item["replicates"],
                    }
                    for item in groups
                ],
            }
        )
    if sum(row["primary_inference"] for row in result) != 1:
        raise ValueError("Exactly one prespecified primary RMSE/all inference is required.")
    for table, field in (
        ("parent_effects", "chemical_parent_id"),
        ("seed_effects", "seed_index"),
        ("orientation_effects", "orientation"),
    ):
        expected_count = sum(
            len(parents)
            if field == "chemical_parent_id"
            else (2 if field == "orientation" else specifications[(key[0],)]["seeds"])
            for key in expected
        )
        if len(indexes[table]) != expected_count:
            raise ValueError("Unexpected effect support rows.")
    return result


def fresh_absolute(wells: list[dict], matrix: dict, choices: dict) -> tuple[list[dict], list[dict]]:
    """Aggregate score-only rows with equal wells, origins, parents and fixed replicates.

    Args:
        wells (list[dict]): Saved scalar well metrics and identities, never expression profiles.
        matrix (dict): Frozen scientific job, support and curve settings.
        choices (dict): Validation-only reference selections.

    Returns:
        tuple[list[dict], list[dict]]: Absolute summaries and exact reference aliases.
    """
    evaluation = matrix["evaluation"]
    repeats = matrix.get("repeats", 3)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("The frozen matrix must declare a positive optimization repeat count.")
    parents = evaluation["outer_parents"]
    preparations = set(matrix["preparations"])
    fitted_jobs = {job["id"]: job for job in matrix["jobs"]}
    expected_jobs = set(fitted_jobs)
    expected_jobs |= {
        f"{prep}/reference/{arm}/seed_0"
        for prep in preparations
        for arm in matrix["unfitted_references"]
    }
    expected_jobs |= {
        f"{prep}/selected_simple/validation_selected/seed_{index}"
        for prep in preparations
        for index in range(1, repeats + 1)
    }
    by_job = defaultdict(list)
    for row in wells:
        by_job[row["job"]].append(row)
    if set(by_job) != expected_jobs or set(choices["selections"]) != preparations:
        raise ValueError("Fresh score jobs or selected preparations differ from frozen matrix.")
    panel = {
        r["cell_line"]: r["parents"]
        for r in evaluation["supporting_metrics"]["all_origin_candidate_counts"]
    }
    mrr_origins = set(evaluation["supporting_metrics"]["mrr_origins"])
    axes = None
    scalar = defaultdict(dict)
    aliases = []
    for job in sorted(by_job):
        rows = by_job[job]
        identity = unique(rows, ["well_id"])
        current = sorted(
            (r["well_id"], r["chemical_parent_id"], r["cell_line"], r["sample"]) for r in rows
        )
        if len(identity) != evaluation["outer_rows"] or (axes is not None and current != axes):
            raise ValueError(
                "Fresh recipes must retain the identical frozen well/parent/origin axes."
            )
        axes = current
        actual_panel = defaultdict(set)
        for row in rows:
            actual_panel[row["cell_line"]].add(row["chemical_parent_id"])
            if row["mrr_eligible"] != (row["cell_line"] in mrr_origins):
                raise ValueError("Fixed-panel MRR eligibility changed.")
        if {line: len(group) for line, group in actual_panel.items()} != panel or sorted(
            {r["chemical_parent_id"] for r in rows}
        ) != parents:
            raise ValueError("Frozen candidate/parent panel changed.")
        orientation, curve, family, arm, repeat = job.split("/")
        orientation, seed = (
            int(orientation.removeprefix("swap_")),
            int(repeat.removeprefix("seed_")),
        )
        if any(
            (r["orientation"], r["curve"], r["family"], r["arm"], r["seed_index"])
            != (orientation, curve, family, arm, seed)
            for r in rows
        ):
            raise ValueError("Saved job factors differ from their exact identity.")
        if family != "selected_simple":
            expected_seed = None if family == "reference" else fitted_jobs[job]["settings"]["seed"]
            if any(row["optimization_seed"] != expected_seed for row in rows):
                raise ValueError("Saved numerical optimization seed differs from frozen job.")
        if family == "selected_simple":
            choice = choices["selections"][f"swap_{orientation}/{curve}"]
            selected = next(
                item for item in choice["candidates"] if item["id"] == choice["selected"]
            )
            source = (
                f"swap_{orientation}/{curve}/reference/{selected['arm']}/seed_0"
                if selected["family"] == "reference"
                else selected["job_ids"][seed - 1 if selected["family"] == "mlp" else 0]
            )
            paired = f"swap_{orientation}/{curve}/graph/correct/seed_{seed}"
            expected_alias = (source, selected["family"] != "mlp", paired)
            if any(
                (
                    r["reference_source_job"],
                    r["reference_reused_across_graph_seeds"],
                    r["paired_graph_job"],
                )
                != expected_alias
                for r in rows
            ):
                raise ValueError("Selected-reference alias lost its frozen source identity.")
            source_rows = {r["well_id"]: r for r in by_job[source]}
            if any(
                any(r[metric] != source_rows[r["well_id"]][metric] for metric in METRICS)
                for r in rows
            ):
                raise ValueError("Selected-reference alias scores differ from their exact source.")
            aliases.append(
                {
                    "job": job,
                    "reference_source_job": source,
                    "reference_reused_across_graph_seeds": expected_alias[1],
                    "paired_graph_job": paired,
                    "selected_candidate": choice["selected"],
                }
            )
            continue
        for metric in METRICS:
            origin = defaultdict(list)
            for row in rows:
                if metric != "mrr" or row["mrr_eligible"]:
                    origin[row["chemical_parent_id"], row["cell_line"]].append(row[metric])
            parent_origins = defaultdict(list)
            for (parent, _), values in origin.items():
                parent_origins[parent].append(complete(values))
            if set(parent_origins) != set(parents):
                raise ValueError("Every metric requires the frozen parent panel.")
            values = {parent: complete(parent_origins[parent]) for parent in parents}
            scalar[curve, family, arm, metric][orientation, seed] = values
    absolute = []
    for (curve, family, arm, metric), replicates in sorted(scalar.items()):
        seeds = (
            (0,) if family == "reference"
            else (1,) if family == "ridge"
            else tuple(range(1, repeats + 1))
        )
        if set(replicates) != {(orientation, seed) for orientation in (0, 1) for seed in seeds}:
            raise ValueError("Absolute summaries require all fixed optimizer/control assignments.")
        parent_values = [
            complete([replicates[o, s][parent] for o in (0, 1) for s in seeds])
            for parent in parents
        ]
        seed_values = [
            complete([complete([replicates[o, s][parent] for o in (0, 1)]) for parent in parents])
            for s in seeds
        ]
        value = complete(parent_values)
        absolute.append(
            {
                "curve": curve,
                "family": family,
                "arm": arm,
                "metric": metric,
                "value": value,
                "parents": len(parents),
                "defined_parents": sum(x is not None for x in parent_values),
                "seed_indices": list(seeds),
                "optimization_values": seed_values,
                "optimization_sd": stdev(seed_values)
                if len(seeds) > 1 and complete(seed_values) is not None
                else None,
                "parent_values": [
                    {"chemical_parent_id": p, "value": v}
                    for p, v in zip(parents, parent_values, strict=True)
                ],
                "uncertainty_kind": "descriptive_no_interval",
                "uncertainty_label": (
                    "Complete-support descriptive absolute metric; fixed control "
                    "orientations averaged; optimizer SD is not a confidence interval."
                ),
                "candidate_scope": "fixed_complete_panel_origins"
                if metric == "mrr"
                else "all_eligible_observed_origins",
            }
        )
    return absolute, aliases


def curve_records(absolute: list[dict], matrix: dict) -> list[dict]:
    """Map fixed recipe coordinates without interpolating curves or constructing intervals.

    Args:
        absolute (list[dict]): Complete absolute method summaries.
        matrix (dict): Frozen preparation settings.

    Returns:
        list[dict]: Fixed-coordinate RMSE records, including undefined values.
    """
    index = unique(absolute, ["curve", "family", "arm", "metric"])
    recipes = (
        ("ridge", "base", "state_present_targets_absent"),
        ("ridge", "annotations", "state_present_targets_present"),
        ("ridge", "target_null", "target_null"),
        ("mlp", "annotations", "state_present_targets_present"),
        ("graph", "correct", "correct"),
    )
    result = []
    for axis, curves in (
        ("fitting_compounds", ("compounds_8", "compounds_16", "compounds_32", "primary")),
        ("fitting_origins", ("origins_6", "origins_12", "primary")),
        ("cells_per_condition", ("depth_64", "depth_128", "depth_256", "depth_512")),
    ):
        for curve in curves:
            if f"swap_0/{curve}" not in matrix["preparations"]:
                continue
            prep = matrix["preparations"][f"swap_0/{curve}"]
            x = (
                prep["settings"]["fitting_cells_per_population"]
                if axis == "cells_per_condition"
                else prep["fitting_compound_groups" if axis == "fitting_compounds" else "fitting_origins"]
            )
            for family, arm, primary_arm in recipes:
                row = index[curve, family, primary_arm if curve == "primary" else arm, "rmse"]
                result.append({**row, "axis": axis, "x": x, "recipe": f"{family}/{arm}"})
    return sorted(result, key=lambda row: (row["axis"], row["recipe"], row["x"]))


def missing_evaluation_files(directory: Path) -> list[str]:
    """List artifacts still needed before a released compound comparison can be analysed.

    Args:
        directory (Path): Selected experiment run directory.

    Returns:
        list[str]: Missing completed-score filenames; an empty list permits validation.
    """
    names = (
        "summary.json",
        "contrast_specifications.json",
        "well_scores.parquet",
        "effect_summary.parquet",
        "parent_effects.parquet",
        "seed_effects.parquet",
        "orientation_effects.parquet",
    )
    return [name for name in names if not (directory / "evaluation" / name).is_file()]


def summarize_experiment(directory: Path) -> dict:
    """Validate a completed experiment and project its saved scores for figures.

    Args:
        directory (Path): Run directory containing settings, release and evaluation records.

    Returns:
        dict: Complete paired effects, descriptive curves and contributing file identities.
    """
    evaluation = directory / "evaluation"
    completion = read_json(evaluation / "summary.json")
    if (
        not isinstance(completion, dict)
        or type(completion.get("fitted_jobs")) is not int
        or completion["fitted_jobs"] < 0
        or not isinstance(completion.get("primary"), list)
    ):
        raise ValueError("Expected a completed compound-evaluation summary.")
    settings = read_json(directory / "resolved_settings.json")["settings"]
    plan = read_json(directory / "plan.json")
    release = read_json(directory / "release_complete.json")
    for name, key in (
        ("plan.json", "plan_sha256"),
        ("release.json", "release_sha256"),
        ("reference_selection.json", "reference_selection_sha256"),
    ):
        if compute_file_sha256(directory / name) != release[key]:
            raise ValueError(f"The saved evaluation release identity changed: {name}.")
    if plan["evaluation"] != settings["evaluation"]:
        raise ValueError("Saved scoring settings differ from the pre-fit evaluation design.")
    matrix = {**settings, "jobs": plan["jobs"]}
    specifications = read_json(evaluation / "contrast_specifications.json")["contrasts"]
    table_names = ("effect_summary", "parent_effects", "seed_effects", "orientation_effects")
    tables = {
        name: pl.read_parquet(evaluation / f"{name}.parquet").to_dicts() for name in table_names
    }
    effects = fresh_effects(specifications, tables, matrix["evaluation"]["outer_parents"])
    absolute, aliases = fresh_absolute(
        pl.read_parquet(evaluation / "well_scores.parquet").to_dicts(),
        matrix,
        read_json(directory / "reference_selection.json"),
    )
    names = (
        "resolved_settings.json",
        "plan.json",
        "release.json",
        "release_complete.json",
        "reference_selection.json",
        "evaluation/contrast_specifications.json",
        "evaluation/well_scores.parquet",
        *(f"evaluation/{name}.parquet" for name in table_names),
    )
    return {
        "schema_version": "compound_response_figures_1",
        "source_sha256": {name: compute_file_sha256(directory / name) for name in names},
        "contrasts": effects,
        "absolute_metrics": absolute,
        "curves": curve_records(absolute, matrix),
        "selected_reference_aliases": aliases,
        "optimization_repeats": matrix.get("repeats", 3),
        "support": matrix["evaluation"],
    }


SCHEMA = "compound_response_figures_1"


def load_results(path: Path) -> dict:
    """Read complete paired-compound effects and descriptive coverage curves.

    Args:
        path (Path): Summary produced from the experiment's saved evaluation tables.

    Returns:
        dict: Explicit effect records, preserving undefined results and saved intervals.
    """
    data = json.loads(path.read_text())
    if data.get("schema_version") == "extension_numerical_companion_1":
        branches = data["results"]["branches"]
        if not {"primary", "fresh", "plate"}.issubset(branches):
            raise ValueError("The published companion must retain all completed Tahoe branches.")
        fresh = branches["fresh"]
        return {**fresh, "additional_contrasts": fresh["contrasts"]}
    if data.get("schema_version") != SCHEMA:
        raise ValueError("Expected the compound-response figure schema.")
    if not isinstance(data.get("contrasts"), list) or not isinstance(data.get("curves"), list):
        raise ValueError("Compound figures require explicit contrast and curve lists.")
    return {**data, "additional_contrasts": data["contrasts"]}


def draw_forest(axis, rows: list[dict], colors: dict, letter: str) -> None:
    """Draw saved effects and their declared intervals without estimating uncertainty.

    Args:
        axis (Axes): Destination panel.
        rows (list[dict]): Labeled effects with family, interval and optional seed values.
        colors (dict): Shared semantic palette.
        letter (str): Panel reference for the external caption.

    Returns:
        None: Draw every row, including explicitly undefined values.
    """
    family_colors = {"graph": "proposed", "mlp": "control", "ridge": "reference"}
    extent = [0.0]
    for y, row in enumerate(rows):
        color = colors[family_colors[row["family"]]]
        values = row.get("values", [])
        optimizer_values = values if len(values) > 1 else []
        for value, offset in zip(
            optimizer_values, np.linspace(-0.12, 0.12, len(optimizer_values)), strict=True
        ):
            if value is not None:
                axis.plot(value, y + offset, "o", color=color, markersize=2.6, alpha=0.65)
                extent.append(value)
        if row["mean"] is None:
            axis.text(
                0.97,
                y,
                "undefined",
                transform=axis.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=7,
                color=colors["muted"],
            )
            continue
        lower, upper = row["lower"], row["upper"]
        if lower is not None:
            axis.hlines(y, lower, upper, color=color, linewidth=1.2)
            axis.vlines([lower, upper], y - 0.05, y + 0.05, color=color, linewidth=0.8)
            extent.extend((lower, upper))
        axis.plot(row["mean"], y, row.get("marker", "s"), color=color, markersize=4, zorder=4)
        extent.append(row["mean"])
    span = max(extent) - min(extent) or 1e-6
    axis.set_xlim(min(extent) - 0.15 * span, max(extent) + 0.15 * span)
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_yticks(range(len(rows)), [row["label"] for row in rows])
    axis.axvline(0, color=colors["rule"], linewidth=0.9, zorder=0)
    axis.set_box_aspect(1 / 1.4)
    axis.set_xlabel("RMSE improvement")
    axis.locator_params(axis="x", nbins=3)
    axis.tick_params(axis="y", length=0)
    axis.spines[["left", "top", "right"]].set_visible(False)
    axis.grid(axis="x", alpha=0.5)
    axis.set_title(letter, loc="left")


def fresh_record(data: dict, contrast: str, family: str, label: str, stratum: str = "all") -> dict:
    """Read one saved fresh-parent interval under its original inference identity.

    Args:
        data (dict): Saved paired-compound contrast records.
        contrast (str): Declared contrast identifier.
        family (str): Model family for the shared palette.
        label (str): Reader-facing comparison label.
        stratum (str): All origins or one fixed coverage stratum.

    Returns:
        dict: Forest-plot values copied without changing numerical estimates.
    """
    row = selected(data["additional_contrasts"], contrast=contrast, metric="rmse", stratum=stratum)
    if row["parents"] != 17 or row["uncertainty_kind"] != "paired_parent_bootstrap_95pct":
        raise ValueError("Fresh panels require the saved 17-parent paired bootstrap intervals")
    if row["primary_inference"] is not (contrast == "mlp_target_correspondence"):
        raise ValueError("The target-correspondence MLP contrast remains the sole primary result")
    values = [row[key] for key in ("improvement", "lower", "upper")]
    numerical(values)
    if any(value is None for value in values):
        if any(value is not None for value in values):
            raise ValueError("Undefined effects must retain undefined interval endpoints")
    elif values[1] > values[2]:
        raise ValueError("Saved parent interval endpoints are reversed")
    return {
        "family": family,
        "label": label,
        "mean": values[0],
        "lower": values[1],
        "upper": values[2],
    }


def draw_information(data: dict, colors: dict):
    """Separate primary target correspondence, state availability and state correspondence.

    Args:
        data (dict): Saved paired-compound contrast records.
        colors (dict): Shared semantic palette.

    Returns:
        Figure: Three panels with distinct scales and saved chemical-parent intervals.
    """
    figure = plt.figure(figsize=(WIDTH, 4.7), layout="constrained")
    grid = figure.add_gridspec(2, 2)
    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[1, 0]),
    ]
    for axis, suffix, letter in zip(
        axes,
        ("target_correspondence", "state_with_targets", "state_correspondence"),
        "ABC",
        strict=True,
    ):
        rows = [
            fresh_record(
                data,
                f"{family}_{suffix}",
                family,
                "MLP · primary"
                if suffix == "target_correspondence" and family == "mlp"
                else "MLP"
                if family == "mlp"
                else "Ridge",
            )
            for family in ("mlp", "ridge")
        ]
        draw_forest(axis, rows, colors, letter)
    return figure


def _selected_reference_label(data: dict) -> str:
    """Name a reference family only when every primary alias supports that label.

    Args:
        data (dict): Saved compound summaries with optional verified reference aliases.

    Returns:
        str: Uniform selected family, or a generic label when identity is incomplete.
    """
    fallback = "Selected simple reference"
    aliases = data.get("selected_reference_aliases")
    if not isinstance(aliases, list):
        return fallback
    repeats = data.get("optimization_repeats", 3)
    if type(repeats) is not int or repeats < 1:
        return fallback
    expected = {
        f"swap_{orientation}/primary/selected_simple/validation_selected/seed_{seed}"
        for orientation in (0, 1)
        for seed in range(1, repeats + 1)
    }
    primary = [row for row in aliases if isinstance(row, dict) and row.get("job") in expected]
    if len(primary) != len(expected) or {row["job"] for row in primary} != expected:
        return fallback
    families = set()
    for row in primary:
        job = row["job"].split("/")
        source = row.get("reference_source_job")
        if not isinstance(source, str):
            return fallback
        parts = source.split("/")
        if len(parts) != 5 or parts[:2] != job[:2] or parts[2] not in {"ridge", "mlp"}:
            return fallback
        family = parts[2]
        if (
            not parts[3]
            or parts[4] != (job[4] if family == "mlp" else "seed_1")
            or row.get("paired_graph_job") != f"{'/'.join(job[:2])}/graph/correct/{job[4]}"
            or row.get("reference_reused_across_graph_seeds") is not (family == "ridge")
        ):
            return fallback
        families.add(family)
    return (
        {"ridge": "Selected ridge", "mlp": "Selected MLP"}[families.pop()]
        if len(families) == 1
        else fallback
    )


def draw_fresh_edges(data: dict, colors: dict):
    """Separate the selected-reference gap from smaller matched graph-control effects.

    Args:
        data (dict): Saved paired-compound contrast records.
        colors (dict): Shared semantic palette.

    Returns:
        Figure: Two graph comparison panels with distinct scales and saved paired intervals.
    """
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), layout="constrained")
    rows = [
        fresh_record(
            data,
            "primary_graph_correct_versus_selected_simple",
            "graph",
            _selected_reference_label(data),
        )
    ]
    draw_forest(axes[0], rows, colors, "A")
    rows = [fresh_record(data, name, "graph", label) for name, label in FRESH_COMPARISONS]
    draw_forest(axes[1], rows, colors, "B")
    return figure


FRESH_COMPARISONS = (
    ("graph_correct_versus_nodewise", "Nodewise"),
    ("graph_correct_versus_mean_rewires", "Rewired (mean)"),
    ("graph_correct_versus_target_null", "Shuffled targets"),
)


def selected(rows: list[dict], **conditions) -> dict:
    """Require exactly one declared display row without selecting by its outcome.

    Args:
        rows (list[dict]): Qualified adapter records.
        **conditions (object): Fixed identity fields and required values.

    Returns:
        dict: The uniquely matching fixed comparison.
    """
    matches = [
        row for row in rows if all(row.get(key) == value for key, value in conditions.items())
    ]
    if len(matches) != 1:
        raise ValueError(f"Exactly one predefined figure comparison is required: {conditions}")
    return matches[0]


def numerical(values: list) -> None:
    """Reject nonfinite plotting values without silently dropping negative or undefined results.

    Args:
        values (list): Nullable saved estimates, endpoints or fixed replicate values.

    Returns:
        None: Raise if a defined value is not a finite number.
    """
    if any(
        value is not None and (type(value) not in (int, float) or not math.isfinite(value))
        for value in values
    ):
        raise ValueError("Plot values must be finite numbers or explicit nulls")


RECIPES = (
    ("ridge/base", "Ridge base", "reference", ":", "o"),
    ("ridge/annotations", "Ridge + annotations", "reference", "-", "s"),
    ("ridge/target_null", "Ridge shuffled targets", "reference", "--", "x"),
    ("mlp/annotations", "MLP + annotations", "control", "-", "D"),
    ("graph/correct", "Biological graph", "proposed", "-", "^"),
)


AXES = (
    ("fitting_compounds", "Training compounds", (8, 16, 32, 51)),
    ("fitting_origins", "Training cell lines", (6, 12, 22)),
    ("cells_per_condition", "Treated cells per population", (64, 128, 256, 512)),
)


def finite(value) -> bool:
    """Accept only finite numeric display values.

    Args:
        value (object): Saved nullable scalar.

    Returns:
        bool: Whether the value is a finite number rather than a boolean.
    """
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def prepare_coverage(data: dict) -> dict:
    """Validate the fixed origin-coverage display without adding confidence bands.

    Args:
        data (dict): Complete paired effects and absolute curve coordinates.

    Returns:
        dict: Every predefined origin-coverage coordinate, including undefined values.
    """
    rows = [row for row in data["curves"] if row["axis"] == "fitting_origins"]
    curves = {(row["recipe"], row["x"]): row for row in rows}
    expected = {(recipe, x) for recipe, *_ in RECIPES for x in (6, 12, 22)}
    if len(curves) != len(rows) or set(curves) != expected:
        raise ValueError("Coverage requires all 15 exact origin-coverage coordinates.")
    for row in curves.values():
        if row["uncertainty_kind"] != "descriptive_no_interval" or any(
            name in row for name in ("lower", "upper")
        ):
            raise ValueError("Absolute coverage curves must not carry confidence bands.")
        if row["value"] is not None and not finite(row["value"]):
            raise ValueError("Curve values must be finite or explicitly undefined.")
    return {"curves": list(curves.values())}


def draw_origin_coverage(data: dict, colors: dict):
    """Show origin coverage and the saved paired effects within fixed origin strata.

    Args:
        data (dict): Saved paired-compound contrasts and absolute coverage curves.
        colors (dict): Shared semantic palette.

    Returns:
        Figure: Absolute origin-coverage curves and pointwise paired parent intervals.
    """
    coverage = prepare_coverage(data)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), layout="constrained")
    lookup = {(row["axis"], row["recipe"], row["x"]): row for row in coverage["curves"]}
    handles = []
    levels = (6, 12, 22)
    for recipe, label, color, line, marker in RECIPES:
        values = [lookup["fitting_origins", recipe, level]["value"] for level in levels]
        (handle,) = axes[0].plot(
            levels,
            [np.nan if value is None else value for value in values],
            color=colors[color],
            linestyle=line,
            marker=marker,
            markersize=3.5,
            linewidth=1.1,
            label=label,
        )
        handles.append(handle)
    axes[0].set_xticks(levels)
    axes[0].set_xlabel("Training cell lines")
    axes[0].set_ylabel("Response RMSE")
    axes[0].margins(x=0.06, y=0.10)
    axes[0].grid(axis="y", alpha=0.5)
    axes[0].set_title("A", loc="left")
    axes[0].legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.15, 1.12),
        ncol=2,
        frameon=False,
        fontsize=6.7,
        columnspacing=1.0,
        handlelength=1.7,
    )
    recipes = (
        ("mlp_annotations", "mlp", "MLP"),
        ("ridge_annotations", "ridge", "Ridge"),
        ("graph_correct", "graph", "Graph"),
    )
    strata = (
        ("omitted_by_smaller_origin_subset", -0.12, "s", "Previously omitted"),
        ("trained_by_smaller_origin_subset", 0.12, "o", "Already represented"),
    )
    extent = [0.0]
    for index, (recipe, family, _label) in enumerate(recipes):
        color = colors[{"mlp": "control", "ridge": "reference", "graph": "proposed"}[family]]
        for stratum, offset, marker, _stratum_label in strata:
            row = fresh_record(data, f"coverage_{recipe}_origins_6_to_full", family, "", stratum)
            if row["mean"] is None:
                axes[1].text(
                    0.97,
                    index + offset,
                    "undefined",
                    transform=axes[1].get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=6,
                    color=colors["muted"],
                )
                continue
            y = index + offset
            axes[1].hlines(y, row["lower"], row["upper"], color=color, linewidth=1.2)
            axes[1].vlines(
                [row["lower"], row["upper"]], y - 0.04, y + 0.04, color=color, linewidth=0.8
            )
            axes[1].plot(
                row["mean"],
                y,
                marker=marker,
                color=color,
                linestyle="none",
                markersize=4,
                markerfacecolor="none" if marker == "o" else color,
            )
            extent.extend((row["lower"], row["upper"], row["mean"]))
    axes[1].axvline(0, color=colors["rule"], linewidth=0.9, zorder=0)
    axes[1].set_yticks(range(3), [recipe[2] for recipe in recipes])
    axes[1].set_ylim(2.5, -0.5)
    axes[1].set_xlabel("RMSE improvement: 6 → 22 cell lines")
    axes[1].tick_params(axis="y", length=0)
    axes[1].grid(axis="x", alpha=0.5)
    span = max(extent) - min(extent) or 1e-6
    axes[1].set_xlim(min(extent) - 0.08 * span, max(extent) + 0.08 * span)
    axes[1].set_title("B", loc="left")
    axes[1].legend(
        handles=[
            Line2D(
                [],
                [],
                marker=marker,
                color=colors["ink"],
                linestyle="none",
                markersize=4,
                markerfacecolor="none" if marker == "o" else colors["ink"],
                label=label,
            )
            for _, _, marker, label in strata
        ],
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.12),
        frameon=False,
        fontsize=6.7,
    )
    for axis in axes:
        axis.set_box_aspect(1 / 1.4)
        axis.spines[["top", "right"]].set_visible(False)
        axis.locator_params(axis="y" if axis is axes[0] else "x", nbins=4)
    axes[1].spines["left"].set_visible(False)
    return figure


def draw_training_coverage(data: dict, colors: dict):
    """Show all saved training-size curves without inventing confidence bands.

    Args:
        data (dict): Published or native compound summary containing absolute curves.
        colors (dict): Shared semantic colours.

    Returns:
        Figure: Compound count, cell-line count and cell-depth panels.
    """
    figure, axes = plt.subplots(3, 1, figsize=(WIDTH, 8.0))
    for axis, (name, label, levels) in zip(axes, AXES, strict=True):
        rows = [row for row in data["curves"] if row["axis"] == name]
        lookup = {(row["recipe"], row["x"]): row for row in rows}
        expected = {(recipe, level) for recipe, *_ in RECIPES for level in levels}
        if len(rows) != len(lookup) or set(lookup) != expected:
            raise ValueError(f"Incomplete saved training-coverage grid for {name}.")
        for recipe, method, role, line, marker in RECIPES:
            records = [lookup[recipe, level] for level in levels]
            if any(row["uncertainty_kind"] != "descriptive_no_interval" for row in records):
                raise ValueError("Coverage curves must retain descriptive uncertainty semantics.")
            values = [row["value"] for row in records]
            numerical(values)
            axis.plot(
                levels, [np.nan if value is None else value for value in values],
                label=method, color=colors[role], linestyle=line, marker=marker,
            )
        axis.set_xticks(levels)
        axis.set_xlabel(label)
        axis.set_ylabel("Response RMSE")
    axes[0].legend(ncols=2)
    return figure
