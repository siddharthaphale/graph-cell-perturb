"""Summarize independent fixed-cohort repetitions and observed across-plate retrieval."""

import math
from typing import Annotated

import numpy as np
import polars as pl
from pydantic import Field
from scipy.stats import t

from graphperturb.data_loaders.wells import TREATMENT_COLUMNS, WELL_COLUMNS
from graphperturb.metrics.drug_response import (
    GROUP_COLUMNS,
    METRICS,
    MeanResponseShuffleSettings,
    _mean_defined,
    _profiles,
    _reciprocal_ranks,
)
from graphperturb.utils.validation import StrictModel, validate_arguments

TASKS = ("unseen_compound", "unseen_line")
NEURAL_METHODS = ("mlp", "mlp_annotations", "graph", "nodewise", "rewired")
RIDGE_METHODS = ("ridge", "ridge_annotations")
SIMPLE_ORDER = (
    "no_change",
    "shared_shift",
    "known_drug",
    "ridge",
    "ridge_annotations",
    "mlp",
    "mlp_annotations",
)
CONTRASTS = {
    "graph_vs_nodewise": ("nodewise", "graph"),
    "graph_vs_rewired": ("rewired", "graph"),
    "mlp_annotation_increment": ("mlp", "mlp_annotations"),
    "ridge_annotation_increment": ("ridge", "ridge_annotations"),
}


class MeanResponseRepetitionSummarySettings(StrictModel):
    """Declare the complete repetition count and pointwise interval coverage."""

    expected_repetitions: Annotated[int, Field(ge=1)]
    confidence_level: Annotated[float, Field(gt=0, lt=1)]


def _number(value: object, name: str) -> float | None:
    """Check a saved metric without coercing missing values or booleans.

    Args:
        value (object): Saved nullable scalar.
        name (str): Context for validation errors.

    Returns:
        float | None: Finite scalar or explicit missing value.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite or null.")
    return float(value)


def _estimate(values: list[float | None], settings: MeanResponseRepetitionSummarySettings) -> dict:
    """Estimate a complete-repetition mean and pointwise conditional Student interval.

    Args:
        values (list[float | None]): One ordered scalar per complete repetition.
        settings (MeanResponseRepetitionSummarySettings): Declared count and coverage.

    Returns:
        dict: All values, defined count, sample SD and approximate interval; missing values
            withhold every aggregate instead of selecting successful repetitions.
    """
    values = [_number(value, "Repetition metric") for value in values]
    repetitions = settings.expected_repetitions
    if len(values) != repetitions:
        raise ValueError("Exactly the declared repetition count is required.")
    count = sum(value is not None for value in values)
    result = dict(values=values, n=count, expected_n=repetitions)
    if count != repetitions:
        return {**result, "mean": None, "sd": None, "ci_lower": None, "ci_upper": None}
    mean = float(np.mean(values))
    if repetitions == 1:
        return {**result, "mean": mean, "sd": None, "ci_lower": None, "ci_upper": None}
    sd = float(np.std(values, ddof=1))
    half_width = float(
        t.ppf((1 + settings.confidence_level) / 2, repetitions - 1) * sd / math.sqrt(repetitions)
    )
    return {
        **result,
        "mean": mean,
        "sd": sd,
        "ci_lower": mean - half_width,
        "ci_upper": mean + half_width,
    }


def _indexed(rows: list[dict], keys: tuple[str, ...], context: str) -> dict[tuple, dict]:
    """Require unique complete keys in a saved result table.

    Args:
        rows (list[dict]): JSON-compatible table records.
        keys (tuple[str, ...]): Required unique identifying columns.
        context (str): Table name for errors.

    Returns:
        dict[tuple, dict]: Records indexed by their complete unique identities.
    """
    result = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        if any(value is None for value in key) or key in result:
            raise ValueError(f"{context} requires complete unique identities.")
        result[key] = row
    return result


def _task_records(
    task: str, records: list[dict], permutations: list[int]
) -> tuple[list[str], list[dict]]:
    """Validate the complete model matrix, selection and paired saved records.

    Args:
        task (str): Transfer task.
        records (list[dict]): Complete existing task summaries.
        permutations (list[int]): Frozen permutation counts per repetition.

    Returns:
        tuple[list[str], list[dict]]: Fixed methods and validated indexed records.
    """
    order = [name for name in SIMPLE_ORDER if name != "known_drug" or task == "unseen_line"]
    methods = sorted(set(order) | set(NEURAL_METHODS) | set(RIDGE_METHODS))
    indexed = []
    for record, draws in zip(records, permutations, strict=True):
        if record["task"] != task:
            raise ValueError("Task identities must match their report keys.")
        overall = _indexed(record["overall"], ("method", "split"), "Overall scores")
        if set(overall) != {(name, "outer") for name in methods}:
            raise ValueError("Every repetition needs the exact complete outer model matrix.")
        validation = record["validation_rmse"]
        if set(validation) != set(methods):
            raise ValueError("Every contender needs a validation score before reference selection.")
        for value in validation.values():
            if _number(value, "Validation RMSE") is None or value < 0:
                raise ValueError("Validation RMSE must be finite and nonnegative.")
        selected = min(order, key=lambda name: validation[name])
        if record["strongest_simple"] != selected:
            raise ValueError(
                "Simple reference must follow validation eligibility and fixed tie order."
            )
        populations = {row["populations"] for row in overall.values()}
        if (
            len(populations) != 1
            or type(next(iter(populations))) is not int
            or next(iter(populations)) <= 0
        ):
            raise ValueError("All methods require identical nonempty population support.")
        for row in overall.values():
            for metric in METRICS:
                value = _number(row[metric], metric)
                if metric == "rmse" and (value is None or value < 0):
                    raise ValueError("Every fitted arm needs a finite nonnegative outer RMSE.")
                if metric == "pearson" and value is not None and not -1 <= value <= 1:
                    raise ValueError("Pearson must lie in [-1, 1].")
                if metric == "mrr" and (value is None or not 0 < value <= 1):
                    raise ValueError("All required retrieval groups must be assessable.")
            for name in ("pearson_defined", "ranked_populations"):
                count = row[name]
                if type(count) is not int or not 0 <= count <= row["populations"]:
                    raise ValueError("Defined-score counts must be valid integers.")
            if row["ranked_populations"] != row["populations"]:
                raise ValueError("Required outer retrieval populations must all be ranked.")
            if (row["pearson"] is None) != (row["pearson_defined"] == 0):
                raise ValueError("Pearson values and defined-population counts disagree.")
        pairs = _indexed(record["paired_overall"], ("contrast", "metric"), "Paired scores")
        expected = {
            **CONTRASTS,
            **{
                f"{name}_vs_strongest_simple": (selected, name)
                for name in methods
                if name != selected
            },
        }
        if set(pairs) != {(name, metric) for name in expected for metric in METRICS}:
            raise ValueError("Saved paired contrasts must cover the exact required matrix.")
        for (name, metric), pair in pairs.items():
            reference, model = expected[name]
            if (pair["reference_method"], pair["model_method"], pair["split"]) != (
                reference,
                model,
                "outer",
            ):
                raise ValueError("Paired contrast methods or partition do not match selection.")
            value = _number(pair["improvement"], "Paired improvement")
            if pair["populations"] != next(iter(populations)):
                raise ValueError("Paired scores must retain complete population support.")
            if type(pair["paired_defined"]) is not int or not (
                0 <= pair["paired_defined"] <= pair["populations"]
            ):
                raise ValueError("Paired defined counts must be valid integers.")
            if metric != "pearson" and pair["paired_defined"] != pair["populations"]:
                raise ValueError("Every primary and retrieval contrast must be fully paired.")
            if pair["paired_defined"] == pair["populations"]:
                left, right = overall[reference, "outer"][metric], overall[model, "outer"][metric]
                if left is None or right is None:
                    raise ValueError("A complete paired metric requires both absolute metrics.")
                expected_value = left - right if metric == "rmse" else right - left
                if value is None or not math.isclose(value, expected_value, abs_tol=1e-12):
                    raise ValueError("Paired improvement disagrees with complete overall scores.")
        shuffled = _indexed(record["shuffle_mean"], ("method", "split"), "Shuffle means")
        original = _indexed(record["shuffle_original"], ("method", "split"), "Shuffle originals")
        if set(shuffled) != set(overall) or set(original) != set(overall):
            raise ValueError("Original and shuffled scores must cover every outer method.")
        for key, row in shuffled.items():
            if row["permutations"] != draws or not row["assessable"]:
                raise ValueError("Every method requires the frozen assessable permutations.")
            if row["populations"] != overall[key]["populations"] or any(
                row[count] != row["populations"]
                for count in ("ranked_populations_min", "ranked_populations_max")
            ):
                raise ValueError("Every shuffle must retain all ranked populations.")
            if original[key]["populations"] != overall[key]["populations"] or not math.isclose(
                original[key]["mrr"], overall[key]["mrr"], abs_tol=1e-12
            ):
                raise ValueError("Specificity requires intact and shuffled identical populations.")
            value = _number(row["mrr"], "Shuffled MRR")
            if value is None or not 0 < value <= 1:
                raise ValueError("Shuffled MRR must be defined for every method.")
        indexed.append(
            {"overall": overall, "paired": pairs, "shuffle": shuffled, "selected": selected}
        )
    return methods, indexed


@validate_arguments
def summarize_mean_response_repetitions(
    reports: dict[str, dict],
    diagnostics: dict[str, dict],
    settings: MeanResponseRepetitionSummarySettings,
) -> dict:
    """Summarize all declared paired reports without reading or modifying artifacts.

    Args:
        reports (dict[str, dict]): Fresh repetition IDs mapped to mean_response_report_1 reports.
            The caller binds these IDs to the global freeze and excludes the initial study.
        diagnostics (dict[str, dict]): Same IDs, each mapping both task names to the summary
            returned by score_across_plate_retrieval, evaluated only after outer release.
        settings (MeanResponseRepetitionSummarySettings): Required repetition count and
            pointwise confidence level, supplied from the frozen analysis settings.

    Returns:
        dict: JSON-safe figure and table contract with conditional pointwise intervals,
            original repetition records, selection frequencies and explicit undefined counts.
    """
    if len(reports) != settings.expected_repetitions or set(diagnostics) != set(reports):
        raise ValueError("Exactly the declared matching report and diagnostic IDs are required.")
    ids = sorted(reports)
    if any(not name for name in ids):
        raise ValueError("Repetition identities must be nonempty.")
    hashes = []
    declared_shuffles = {}
    for name in ids:
        report = reports[name]
        if report["schema_version"] != "mean_response_report_1" or report["complete"] is not True:
            raise ValueError("Only complete saved mean-response reports can be summarized.")
        if set(report["tasks"]) != set(TASKS) or set(diagnostics[name]) != set(TASKS):
            raise ValueError("Every repetition requires both complete transfer tasks.")
        shuffles = report["shuffle_settings"]
        shuffles = shuffles if set(shuffles) == set(TASKS) else dict.fromkeys(TASKS, shuffles)
        declared_shuffles[name] = {
            task: MeanResponseShuffleSettings.model_validate(shuffles[task]) for task in TASKS
        }
        hashes.append(report["choices_sha256"])
    if len(set(hashes)) != settings.expected_repetitions or any(not value for value in hashes):
        raise ValueError("Each repetition must bind a distinct choices freeze.")
    tasks = {}
    for task in TASKS:
        records = [reports[name]["tasks"][task] for name in ids]
        draws = [declared_shuffles[name][task].permutations for name in ids]
        methods, indexed = _task_records(task, records, draws)
        counts = {
            row["candidate_count"] for record in records for row in record["candidate_groups"]
        }
        if len(counts) != 1:
            raise ValueError("All repetitions require a common task-specific candidate count.")
        candidate_count = counts.pop()
        if any(
            not row["assessable"] or row["candidate_count"] < 2
            for record in records
            for row in record["candidate_groups"]
        ) or any(not record["candidate_groups"] for record in records):
            raise ValueError("Every repetition must retain assessable candidate support.")
        overview = {}
        paired = {}
        names = [*CONTRASTS, *(f"{name}_vs_strongest_simple" for name in methods)]
        for name in names:
            paired[name] = {}
            for metric in METRICS:
                values = []
                for record in indexed:
                    if name == f"{record['selected']}_vs_strongest_simple":
                        row = record["overall"][record["selected"], "outer"]
                        value = (
                            0.0
                            if metric != "pearson" or (row["pearson_defined"] == row["populations"])
                            else None
                        )
                    else:
                        row = record["paired"][name, metric]
                        value = (
                            row["improvement"]
                            if row["paired_defined"] == (row["populations"])
                            else None
                        )
                    values.append(value)
                paired[name][metric] = _estimate(values, settings)
        for method in methods:
            overview[method] = {"rmse_improvement": paired[f"{method}_vs_strongest_simple"]["rmse"]}
            for metric in METRICS:
                values = []
                for record in indexed:
                    row = record["overall"][method, "outer"]
                    values.append(
                        None
                        if metric == "pearson" and (row["pearson_defined"] != row["populations"])
                        else row[metric]
                    )
                overview[method][metric] = _estimate(values, settings)
        empirical = [diagnostics[name][task] for name in ids]
        for diagnostic, permutations in zip(empirical, draws, strict=True):
            if diagnostic["schema_version"] != "mean_response_across_plate_1":
                raise ValueError("Empirical retrieval requires the saved across-plate schema.")
            if diagnostic["task"] != task or diagnostic["permutations"] != permutations:
                raise ValueError(
                    "Empirical retrieval must match task and frozen permutation count."
                )
            for metric in ("intact_mrr", "shuffled_mrr", "specificity"):
                _number(diagnostic[metric], metric)
            if diagnostic["complete"] is True:
                if any(
                    diagnostic[name] is None
                    for name in ("intact_mrr", "shuffled_mrr", "specificity")
                ):
                    raise ValueError("A complete empirical diagnostic requires all three metrics.")
                if not math.isclose(
                    diagnostic["specificity"],
                    diagnostic["intact_mrr"] - diagnostic["shuffled_mrr"],
                    abs_tol=1e-12,
                ):
                    raise ValueError(
                        "Empirical specificity disagrees with intact and shuffled MRR."
                    )
            elif any(
                diagnostic[name] is not None
                for name in ("intact_mrr", "shuffled_mrr", "specificity")
            ):
                raise ValueError("Incomplete empirical diagnostics must withhold pooled estimates.")
        selections = [record["selected"] for record in indexed]
        tasks[task] = {
            "candidate_count": candidate_count,
            "overview": overview,
            "paired": paired,
            "contrasts": {
                name: paired[name]["rmse"] for name in [*CONTRASTS, "graph_vs_strongest_simple"]
            },
            "specificity": {
                method: _estimate(
                    [
                        record["overall"][method, "outer"]["mrr"]
                        - record["shuffle"][method, "outer"]["mrr"]
                        for record in indexed
                    ],
                    settings,
                )
                for method in methods
            },
            "empirical_specificity": _estimate([row["specificity"] for row in empirical], settings),
            "empirical_retrieval": {
                metric: _estimate([row[metric] for row in empirical], settings)
                for metric in ("intact_mrr", "shuffled_mrr")
            },
            "selected_simple": {
                "choices": selections,
                "frequencies": {
                    method: selections.count(method) for method in SIMPLE_ORDER if method in methods
                },
            },
            "repetition_records": records,
            "empirical_records": empirical,
        }
    return {
        "schema_version": "mean_response_repetitions_1",
        "complete": True,
        "repetition_ids": ids,
        "choices_sha256": dict(zip(ids, hashes, strict=True)),
        "interval": {
            "level": settings.confidence_level,
            "pointwise": True,
            "degrees_of_freedom": (
                settings.expected_repetitions - 1 if settings.expected_repetitions > 1 else None
            ),
            "standard_deviation_ddof": 1 if settings.expected_repetitions > 1 else None,
            "method": (
                "Student t Monte Carlo mean" if settings.expected_repetitions > 1
                else "Single repetition; no across-repetition interval"
            ),
            "conditional_on": "Observed cohort and frozen recipe",
            "random_factors": ["grouped partition", "optimization seed"],
            "specificity_additional_random_factor": "finite prediction permutations",
            "biological_generalization": False,
            "future_run_range": False,
        },
        "tasks": tasks,
    }


def _hierarchical_mrr(values: np.ndarray, identities: pl.DataFrame) -> np.ndarray:
    """Average retrieval arrays over wells, compounds and lines without pooling cells.

    Args:
        values (np.ndarray): Nullable-as-NaN scores [draws, populations].
        identities (pl.DataFrame): Aligned complete well identities.

    Returns:
        np.ndarray: One equal-line mean per draw, retaining all-undefined draws as NaN.
    """
    rows = identities.with_row_index("position")
    lines = []
    for line in rows.partition_by("cell_line"):
        conditions = [
            _mean_defined(values[:, group["position"].to_numpy()], 1)
            for group in line.partition_by(TREATMENT_COLUMNS)
        ]
        lines.append(_mean_defined(np.stack(conditions, axis=1), 1))
    return _mean_defined(np.stack(lines, axis=1), 1)


@validate_arguments
def score_across_plate_retrieval(
    observed_changes: pl.DataFrame,
    mappings: pl.DataFrame,
    *,
    shuffle_range_level: Annotated[float, Field(gt=0, lt=1)],
) -> dict:
    """Retrieve drugs across exactly two plates using each plate's own observed changes.

    Args:
        observed_changes (pl.DataFrame): WELL_COLUMNS followed by fitting-selected genes.
            Values must already subtract each population's own matched plate control; no
            source-plate control is subtracted again. Source repeats are averaged equally.
        mappings (pl.DataFrame): Frozen task-specific synchronized compound permutations
            used for fitted models. Candidates remain the complete target-plate panel.
        shuffle_range_level (float): Central mass for the descriptive permutation range,
            not confidence coverage for an expected performance.

    Returns:
        dict: Population, directional and permutation tables plus a JSON-safe summary.
            Missing source conditions remain counted; incomplete diagnostics have no pooled
            estimate. This observed-response diagnostic is neither a model nor a noise ceiling.
    """
    if observed_changes.columns[: len(WELL_COLUMNS)] != WELL_COLUMNS:
        raise ValueError("Observed changes require ordered identity columns before genes.")
    genes = observed_changes.columns[len(WELL_COLUMNS) :]
    fake = observed_changes.select(*WELL_COLUMNS, pl.lit("observed").alias("method"), *genes)
    _profiles(fake, observed_changes)
    plates = sorted(observed_changes["plate"].unique().to_list())
    if len(plates) != 2 or observed_changes["split"].n_unique() != 1:
        raise ValueError("Across-plate retrieval requires exactly two plates and one partition.")
    required = [
        "task",
        "permutation",
        *GROUP_COLUMNS,
        "recipient_drug",
        "donor_drug",
        "candidate_count",
    ]
    if set(required) - set(mappings.columns) or mappings.is_empty():
        raise ValueError("Diagnostic retrieval requires complete frozen permutation mappings.")
    if mappings.select(required).null_count().to_numpy().any() or mappings["task"].n_unique() != 1:
        raise ValueError("Permutation identities must be complete and task-specific.")
    if not mappings.schema["permutation"].is_integer():
        raise ValueError("Permutation indices must be integers.")
    permutations = sorted(mappings["permutation"].unique().to_list())
    if permutations != list(range(len(permutations))):
        raise ValueError("Permutation indices must be contiguous from zero.")
    observed = observed_changes.sort("well_id").with_row_index("position")
    candidates = observed.group_by(*GROUP_COLUMNS, *TREATMENT_COLUMNS).agg(pl.col(genes).mean())
    grouped = observed.partition_by(GROUP_COLUMNS)
    expected = {
        tuple(group.select(GROUP_COLUMNS).row(0))
        for group in grouped
        if group["drug"].n_unique() >= 2
    }
    if set(mappings.select(GROUP_COLUMNS).unique().iter_rows()) != expected:
        raise ValueError("Mappings must retain exactly the target plate's assessable panels.")
    intact = np.full((1, len(observed)), np.nan)
    shuffled = np.full((len(permutations), len(observed)), np.nan)
    support, panels = [], {}
    for group in grouped:
        key = tuple(group.select(GROUP_COLUMNS).row(0))
        target = candidates.filter(
            *(pl.col(c) == v for c, v in zip(GROUP_COLUMNS, key, strict=True))
        ).sort("drug")
        source_plate = next(plate for plate in plates if plate != key[2])
        source = candidates.filter(
            pl.col("split") == key[0],
            pl.col("cell_line") == key[1],
            pl.col("plate") == source_plate,
        )
        drugs = target["drug"].to_list()
        source_vectors = {
            row["drug"]: [row[g] for g in genes] for row in source.iter_rows(named=True)
        }
        rank_matrix = np.full((len(drugs), len(drugs)), np.nan)
        available = [i for i, drug in enumerate(drugs) if drug in source_vectors]
        if len(drugs) >= 2 and available:
            rank_matrix[available] = _reciprocal_ranks(
                np.asarray([source_vectors[drugs[i]] for i in available]),
                target.select(genes).to_numpy(),
            )
        donor_indices = None
        if len(drugs) >= 2:
            selected = mappings.filter(
                *(pl.col(c) == v for c, v in zip(GROUP_COLUMNS, key, strict=True))
            ).sort("permutation", "recipient_drug")
            if (
                selected["recipient_drug"].to_list() != drugs * len(permutations)
                or (
                    selected["permutation"].to_list()
                    != np.repeat(permutations, len(drugs)).tolist()
                )
                or selected["candidate_count"].to_list() != [len(drugs)] * len(selected)
            ):
                raise ValueError("Every target panel needs complete compound permutations.")
            donors = selected["donor_drug"].to_numpy().reshape(len(permutations), len(drugs))
            if not np.array_equal(np.sort(donors, axis=1), np.broadcast_to(drugs, donors.shape)):
                raise ValueError("Donors must be permutations of the complete target panel.")
            panel = (key[0], key[2], tuple(drugs))
            if panel in panels and not np.array_equal(panels[panel], donors):
                raise ValueError("Physical-well panels require synchronized mappings across lines.")
            panels[panel] = donors
            donor_indices = np.asarray([[drugs.index(drug) for drug in row] for row in donors])
        for row in group.iter_rows(named=True):
            own, position = drugs.index(row["drug"]), row["position"]
            intact[0, position] = rank_matrix[own, own]
            if donor_indices is not None:
                shuffled[:, position] = rank_matrix[donor_indices[:, own], own]
            support.append(
                {
                    **{c: row[c] for c in WELL_COLUMNS},
                    "source_plate": source_plate,
                    "candidate_count": len(drugs),
                    "source_available": row["drug"] in source_vectors,
                }
            )
    wells = (
        pl.DataFrame(support)
        .sort("well_id")
        .with_columns(pl.Series("reciprocal_rank", intact[0], nan_to_null=True))
    )
    original_mean = _hierarchical_mrr(intact, observed.select(WELL_COLUMNS))[0]
    shuffled_means = _hierarchical_mrr(shuffled, observed.select(WELL_COLUMNS))
    complete = bool(np.isfinite(intact).all() and np.isfinite(shuffled).all())
    directions = []
    direction_draws = []
    for plate in plates:
        positions = observed.filter(pl.col("plate") == plate)["position"].to_numpy()
        identities = observed[positions.tolist()].select(WELL_COLUMNS)
        values = _hierarchical_mrr(shuffled[:, positions], identities)
        value = _hierarchical_mrr(intact[:, positions], identities)[0]
        defined = int(np.isfinite(intact[:, positions]).sum())
        directions.append(
            {
                "source_plate": next(p for p in plates if p != plate),
                "target_plate": plate,
                "populations": len(positions),
                "ranked_populations": defined,
                "missing_populations": len(positions) - defined,
                "mean_defined_mrr": float(value) if np.isfinite(value) else None,
            }
        )
        direction_draws.extend(
            {"target_plate": plate, "permutation": i, "mrr": float(v) if np.isfinite(v) else None}
            for i, v in enumerate(values)
        )
    mean_shuffle = float(np.mean(shuffled_means)) if complete else None
    original = float(original_mean) if complete else None
    summary = {
        "schema_version": "mean_response_across_plate_1",
        "task": mappings["task"][0],
        "complete": complete,
        "populations": len(observed),
        "source_missing_populations": int((~wells["source_available"]).sum()),
        "ranked_populations": int(np.isfinite(intact).sum()),
        "candidate_counts": sorted(wells["candidate_count"].unique().to_list()),
        "permutations": len(permutations),
        "intact_mrr": original,
        "shuffled_mrr": mean_shuffle,
        "specificity": original - mean_shuffle if complete else None,
        "shuffle_range_level": shuffle_range_level,
        "shuffle_range": np.quantile(
            shuffled_means, [(1 - shuffle_range_level) / 2, (1 + shuffle_range_level) / 2]
        ).tolist()
        if complete
        else None,
        "directions": directions,
        "interpretation": (
            "Observed across-plate identity diagnostic; not a predictor or noise ceiling."
        ),
    }
    return {
        "summary": summary,
        "wells": wells,
        "directions": pl.DataFrame(directions),
        "permutations": pl.DataFrame(
            {"permutation": permutations, "mrr": pl.Series(shuffled_means, nan_to_null=True)}
        ),
        "direction_permutations": pl.DataFrame(direction_draws),
    }
