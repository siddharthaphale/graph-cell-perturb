"""Held-compound evaluation with complete-support paired-parent uncertainty."""

from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from graphperturb.metrics.drug_response import score_mean_change_predictions
from graphperturb.utils.validation import StrictModel


class ParentBootstrapSettings(StrictModel):
    """Fix the whole-parent resampling stream and interval definition."""

    draws: PositiveInt
    interval: Annotated[list[float], Field(min_length=2, max_length=2)]
    pairing: str = ""
    quantile_method: Literal["linear"]
    seed: NonNegativeInt
    unit: Literal["chemical_parent"]

    @model_validator(mode="after")
    def validate_interval(self) -> Self:
        """Require ordered, interior bootstrap quantiles.

        Returns:
            Self: Valid fixed interval settings.
        """
        if not 0 < self.interval[0] < self.interval[1] < 1:
            raise ValueError("Bootstrap interval quantiles must increase strictly inside (0, 1).")
        return self


class CandidateSupport(StrictModel):
    """Record each fixed origin's available held-compound candidates."""

    cell_line: str
    parents: PositiveInt


class SupportingMetricSettings(StrictModel):
    """Keep fixed retrieval eligibility and descriptive metric definitions together."""

    all_origin_candidate_counts: list[CandidateSupport]
    mrr: str = ""
    mrr_origins: list[str]
    optional_all_origin_mrr: str = ""
    pearson: str = ""


class FreshEvaluationSettings(StrictModel):
    """Bind the held parent panel and its unchanged complete-support uncertainty."""

    bootstrap: ParentBootstrapSettings
    curves: str = ""
    outer_origins: PositiveInt
    outer_parents: list[str]
    outer_rows: PositiveInt
    parent_key: Literal["chemical_parent_id"]
    primary_contrast: dict
    supporting_metrics: SupportingMetricSettings

    @model_validator(mode="after")
    def validate_candidate_panel(self) -> Self:
        """Require the frozen parent and origin lists used by the scientific scorer.

        Returns:
            Self: Coherent fixed retrieval and bootstrap support.
        """
        if self.outer_parents != sorted(set(self.outer_parents)) or len(self.outer_parents) != 17:
            raise ValueError("The retained evaluation requires 17 distinct sorted held parents.")
        rows = self.supporting_metrics.all_origin_candidate_counts
        counts = {row.cell_line: row.parents for row in rows}
        if len(counts) != len(rows) or len(counts) != self.outer_origins:
            raise ValueError("Candidate support must cover every distinct held origin once.")
        complete = self.supporting_metrics.mrr_origins
        if len(complete) != 20 or len(set(complete)) != 20:
            raise ValueError(
                "The retained MRR comparison requires 20 fixed complete-panel origins."
            )
        if any(counts.get(origin) != 17 for origin in complete):
            raise ValueError("Every MRR-eligible origin must contain all 17 held parents.")
        return self


def validate_evaluation_settings(settings: dict) -> FreshEvaluationSettings:
    """Validate scientific scoring settings before reading any measured responses.

    Args:
        settings (dict): Complete held-compound evaluation configuration.

    Returns:
        FreshEvaluationSettings: Validated support and bootstrap definition.
    """
    return FreshEvaluationSettings.model_validate(settings)


def coordinates(job_id: str) -> dict:
    """Parse the fixed job identifier into explicit pairing and reporting factors.

    Args:
        job_id (str): Exact preparation/family/arm/seed job identifier.

    Returns:
        dict: Control assignment, preparation, family, arm and seed index.
    """
    swap, curve, family, arm, seed = job_id.split("/")
    return {
        "orientation": int(swap.removeprefix("swap_")),
        "curve": curve,
        "family": family,
        "arm": arm,
        "seed_index": int(seed.removeprefix("seed_")),
    }


def score_profiles(
    predicted: pl.DataFrame,
    observed: pl.DataFrame,
    rows: pl.DataFrame,
    matrix: dict,
    job_id: str,
    fitting_origins: set[str],
    seed_value: int | None,
) -> pl.DataFrame:
    """Reuse established metrics with exact held-parent and fixed-retrieval eligibility checks.

    Args:
        predicted (pl.DataFrame): Complete saved outer predictions for one method.
        observed (pl.DataFrame): Matching outer target profiles.
        rows (pl.DataFrame): Frozen outer population identities and chemical parents.
        matrix (dict): Accepted scientific evaluation contract.
        job_id (str): Required scientific job or declared unfitted-reference identifier.
        fitting_origins (set[str]): Origins actually represented by fitting responses.
        seed_value (int | None): Actual optimization seed, absent for unfitted references.

    Returns:
        pl.DataFrame: All raw well scores, nullable fixed-panel MRR and declared factors.
    """
    evaluation = matrix["evaluation"]
    if (
        rows.height != evaluation["outer_rows"]
        or rows["cell_line"].n_unique() != evaluation["outer_origins"]
        or sorted(rows["chemical_parent_id"].unique()) != evaluation["outer_parents"]
    ):
        raise ValueError("Outer population, origin or parent eligibility changed.")
    if set(rows["split"]) != {"outer"} or rows["well_id"].n_unique() != rows.height:
        raise ValueError("Scoring requires distinct frozen outer wells only.")
    scores = score_mean_change_predictions(predicted, observed)
    groups = scores["candidate_groups"]
    expected = {
        row["cell_line"]: row["parents"]
        for row in evaluation["supporting_metrics"]["all_origin_candidate_counts"]
    }
    actual = dict(groups.select("cell_line", "candidate_count").iter_rows())
    if actual != expected or groups.height != len(expected):
        raise ValueError("Retrieval candidates changed from their metadata-only freeze.")
    complete = evaluation["supporting_metrics"]["mrr_origins"]
    if any(actual[line] != 17 for line in complete) or len(complete) != 20:
        raise ValueError("Primary supporting MRR requires 17 candidates in 20 fixed origins.")
    factors = coordinates(job_id)
    return (
        scores["wells"]
        .join(rows.select("well_id", "chemical_parent_id", "sample"), on="well_id", validate="1:1")
        .with_columns(
            pl.col("reciprocal_rank").alias("descriptive_all_origin_reciprocal_rank"),
            pl.when(pl.col("cell_line").is_in(complete))
            .then(pl.col("reciprocal_rank"))
            .otherwise(None)
            .alias("mrr"),
            pl.col("cell_line").is_in(complete).alias("mrr_eligible"),
            pl.col("cell_line").is_in(sorted(fitting_origins)).alias("origin_in_fitting"),
            *(pl.lit(value).alias(name) for name, value in factors.items()),
            pl.lit(seed_value, dtype=pl.Int64).alias("optimization_seed"),
            pl.lit(job_id).alias("job"),
        )
    )


def contrast_specifications(repeats: int = 1) -> list[dict]:
    """Declare primary, secondary and recipe-scaling contrasts without observing scores.

    Args:
        repeats (int): Paired neural optimization repeats, separate from fixed graph rewires.

    Returns:
        list[dict]: Utility-scale linear contrasts; positive effects favor the stated model.
    """
    contrasts = []

    def add(
        name: str,
        terms: list[tuple],
        seeds: int,
        primary: bool = False,
        origin_term: int | None = None,
    ) -> None:
        """Append one explicitly paired contrast.

        Args:
            name (str): Stable comparison identity.
            terms (list[tuple]): Curve, family, arm and utility coefficient tuples.
            seeds (int): Required paired seed count.
            primary (bool): Whether this is the single prespecified primary claim.
            origin_term (int | None): Smaller-origin recipe used to define descriptive strata.

        Returns:
            None: Extend the frozen list of deterministic comparisons.
        """
        contrasts.append(
            {
                "contrast": name,
                "terms": terms,
                "seeds": seeds,
                "primary": primary,
                "origin_term": origin_term,
            }
        )

    for family, seeds in (("mlp", repeats), ("ridge", 1)):
        correct = ("primary", family, "state_present_targets_present", 1.0)
        add(
            f"{family}_target_correspondence",
            [correct, ("primary", family, "target_null", -1.0)],
            seeds,
            primary=family == "mlp",
        )
        add(
            f"{family}_state_correspondence",
            [correct, ("primary", family, "state_null", -1.0)],
            seeds,
        )
        arms = {
            "00": "state_absent_targets_absent",
            "10": "state_present_targets_absent",
            "01": "state_absent_targets_present",
            "11": "state_present_targets_present",
        }
        for name, plus, minus in (
            ("state_without_targets", "10", "00"),
            ("state_with_targets", "11", "01"),
            ("targets_without_state", "01", "00"),
            ("targets_with_state", "11", "10"),
        ):
            add(
                f"{family}_{name}",
                [("primary", family, arms[plus], 1.0), ("primary", family, arms[minus], -1.0)],
                seeds,
            )
        add(
            f"{family}_supplied_feature_interaction",
            [
                ("primary", family, arms[key], weight)
                for key, weight in (("11", 1.0), ("01", -1.0), ("10", -1.0), ("00", 1.0))
            ],
            seeds,
        )
    for arm in ("nodewise", "target_null"):
        add(
            f"graph_correct_versus_{arm}",
            [("primary", "graph", "correct", 1.0), ("primary", "graph", arm, -1.0)],
            repeats,
        )
    add(
        "graph_correct_versus_mean_rewires",
        [
            ("primary", "graph", "correct", 1.0),
            *[("primary", "graph", f"rewire_{index}", -1 / 3) for index in (1, 2, 3)],
        ],
        repeats,
    )
    recipes = [
        ("ridge", "base", "state_present_targets_absent", 1),
        ("ridge", "annotations", "state_present_targets_present", 1),
        ("ridge", "target_null", "target_null", 1),
        ("mlp", "annotations", "state_present_targets_present", repeats),
        ("graph", "correct", "correct", repeats),
    ]
    for family, arm, primary_arm, seeds in recipes:
        for smaller in ("compounds_8", "compounds_16", "compounds_32", "origins_6", "origins_12"):
            add(
                f"coverage_{family}_{arm}_{smaller}_to_full",
                [("primary", family, primary_arm, 1.0), (smaller, family, arm, -1.0)],
                seeds,
                origin_term=1 if smaller.startswith("origins_") else None,
            )
        for depth in (64, 128, 256):
            add(
                f"depth_{family}_{arm}_{depth}_to_512",
                [("depth_512", family, arm, 1.0), (f"depth_{depth}", family, arm, -1.0)],
                seeds,
            )
    return contrasts


def selected_reference_specifications(matrix: dict) -> list[dict]:
    """Declare secondary correct-graph comparisons against each frozen selected simple recipe.

    Args:
        matrix (dict): Unchanged scientific preparation and fitting matrix.

    Returns:
        list[dict]: Declared curve comparisons with both control assignments and paired repeats.
    """
    curves = sorted({key.split("/")[-1] for key in matrix["preparations"]})
    return [
        {
            "contrast": f"{curve}_graph_correct_versus_selected_simple",
            "terms": [
                (curve, "graph", "correct", 1.0),
                (curve, "selected_simple", "validation_selected", -1.0),
            ],
            "seeds": matrix["repeats"],
            "primary": False,
            "origin_term": 0 if curve.startswith("origins_") else None,
        }
        for curve in curves
    ]


def paired_well_effects(wells: pl.DataFrame, specifications: list[dict]) -> pl.DataFrame:
    """Pair all metrics at the physical-well level before any averaging or resampling.

    Args:
        wells (pl.DataFrame): Complete raw scored jobs, with seed/orientation and parent identities.
        specifications (list[dict]): Predeclared linear contrasts on metric utility.

    Returns:
        pl.DataFrame: Raw paired effects with complete-component null propagation.
    """
    records = []
    for specification in specifications:
        terms = specification["terms"]
        for orientation in (0, 1):
            for seed in range(1, specification["seeds"] + 1):
                joined = None
                for index, (curve, family, arm, _) in enumerate(terms):
                    job = f"swap_{orientation}/{curve}/{family}/{arm}/seed_{seed}"
                    frame = wells.filter(pl.col("job") == job).sort("well_id")
                    if not frame.height or frame["well_id"].n_unique() != frame.height:
                        raise ValueError(f"Missing or duplicated paired score rows: {job}")
                    if joined is None:
                        joined = frame.select(
                            "well_id", "chemical_parent_id", "cell_line", "sample", "mrr_eligible"
                        )
                    elif joined["well_id"].to_list() != frame["well_id"].to_list():
                        raise ValueError(
                            "Every contrast component must retain exactly the same wells."
                        )
                    joined = joined.join(
                        frame.select(
                            "well_id",
                            *(
                                pl.col(metric).alias(f"{metric}_{index}")
                                for metric in ("rmse", "pearson", "mrr")
                            ),
                            pl.col("origin_in_fitting").alias(f"origin_in_fitting_{index}"),
                        ),
                        on="well_id",
                        validate="1:1",
                        maintain_order="left",
                    )
                origin_term = specification["origin_term"]
                origin_stratum = (
                    pl.lit("all")
                    if origin_term is None
                    else pl.when(pl.col(f"origin_in_fitting_{origin_term}"))
                    .then(pl.lit("trained_by_smaller_origin_subset"))
                    .otherwise(pl.lit("omitted_by_smaller_origin_subset"))
                )
                positive = sum(weight for *_, weight in terms if weight > 0)
                negative = -sum(weight for *_, weight in terms if weight < 0)
                for metric in ("rmse", "pearson", "mrr"):
                    defined = pl.all_horizontal(
                        [pl.col(f"{metric}_{index}").is_not_null() for index in range(len(terms))]
                    )
                    direction = -1 if metric == "rmse" else 1
                    improvement = direction * pl.sum_horizontal(
                        [
                            weight * pl.col(f"{metric}_{index}")
                            for index, (*_, weight) in enumerate(terms)
                        ]
                    )
                    reference = (
                        pl.sum_horizontal(
                            [
                                -weight * pl.col(f"{metric}_{index}")
                                for index, (*_, weight) in enumerate(terms)
                                if weight < 0
                            ]
                        )
                        if np.isclose(positive, 1) and np.isclose(negative, 1)
                        else pl.lit(None, dtype=pl.Float64)
                    )
                    model = (
                        pl.sum_horizontal(
                            [
                                weight * pl.col(f"{metric}_{index}")
                                for index, (*_, weight) in enumerate(terms)
                                if weight > 0
                            ]
                        )
                        if np.isclose(positive, 1) and np.isclose(negative, 1)
                        else pl.lit(None, dtype=pl.Float64)
                    )
                    records.append(
                        joined.with_columns(
                            pl.lit(specification["contrast"]).alias("contrast"),
                            pl.lit(specification["primary"]).alias("primary"),
                            pl.lit(metric).alias("metric"),
                            pl.lit(orientation).alias("orientation"),
                            pl.lit(seed).alias("seed_index"),
                            pl.lit(2 * specification["seeds"]).alias("expected_replicates"),
                            origin_stratum.alias("origin_stratum"),
                            (pl.col("mrr_eligible") if metric == "mrr" else pl.lit(True)).alias(
                                "eligible"
                            ),
                            pl.when(defined).then(improvement).otherwise(None).alias("improvement"),
                            pl.when(defined)
                            .then(reference)
                            .otherwise(None)
                            .alias("reference_value"),
                            pl.when(defined).then(model).otherwise(None).alias("model_value"),
                        ).select(
                            "well_id",
                            "chemical_parent_id",
                            "cell_line",
                            "sample",
                            "contrast",
                            "primary",
                            "metric",
                            "orientation",
                            "seed_index",
                            "expected_replicates",
                            "origin_stratum",
                            "eligible",
                            "improvement",
                            "reference_value",
                            "model_value",
                        )
                    )
    return pl.concat(records)


def complete_mean(column: str) -> pl.Expr:
    """Return an average only when the entire declared aggregation group is defined.

    Args:
        column (str): Nullable numerical score column.

    Returns:
        pl.Expr: Nullable complete-support mean, never imputing or silently dropping values.
    """
    return (
        pl.when(pl.col(column).count() == pl.len())
        .then(pl.col(column).mean())
        .otherwise(None)
        .alias(column)
    )


def summarize_parent_effects(raw: pl.DataFrame, matrix: dict) -> dict[str, pl.DataFrame]:
    """Average paired wells, origins and fixed replicates before resampling whole parents.

    Args:
        raw (pl.DataFrame): All paired well effects with explicit eligibility and nulls.
        matrix (dict): Frozen parent panel and bootstrap settings.

    Returns:
        dict[str, pl.DataFrame]: Raw hierarchical effects, seed/orientation summaries and intervals.
    """
    eligible = raw.filter(pl.col("eligible"))
    strata = pl.concat(
        [
            eligible.with_columns(pl.lit("all").alias("stratum")),
            eligible.filter(pl.col("origin_stratum") != "all").with_columns(
                pl.col("origin_stratum").alias("stratum")
            ),
        ]
    )
    base = ["contrast", "primary", "metric", "stratum"]
    replicate = [*base, "orientation", "seed_index", "expected_replicates"]
    metrics = ("improvement", "reference_value", "model_value")
    origin = strata.group_by(*replicate, "chemical_parent_id", "cell_line").agg(
        *(complete_mean(name) for name in metrics),
        pl.len().alias("eligible_wells"),
        pl.col("improvement").count().alias("defined_wells"),
    )
    parent_replicate = origin.group_by(*replicate, "chemical_parent_id").agg(
        *(complete_mean(name) for name in metrics),
        pl.len().alias("eligible_origins"),
        pl.col("improvement").count().alias("defined_origins"),
        pl.col("eligible_wells", "defined_wells").sum(),
    )
    parents = parent_replicate.group_by(*base, "chemical_parent_id").agg(
        *(complete_mean(name) for name in metrics),
        pl.len().alias("replicates"),
        pl.col("expected_replicates").first(),
        pl.col("improvement").count().alias("defined_replicates"),
    )
    if parents.filter(pl.col("replicates") != pl.col("expected_replicates")).height:
        raise ValueError("Parent summaries require every declared seed and control assignment.")
    seed_parents = parent_replicate.group_by(*base, "seed_index", "chemical_parent_id").agg(
        complete_mean("improvement"), pl.len().alias("orientations")
    )
    if seed_parents.filter(pl.col("orientations") != 2).height:
        raise ValueError("Seed summaries require both independent-control assignments.")
    seed_summary = seed_parents.group_by(*base, "seed_index").agg(
        complete_mean("improvement"),
        pl.len().alias("parents"),
        pl.col("improvement").count().alias("defined_parents"),
    )
    orientation_parents = parent_replicate.group_by(*base, "orientation", "chemical_parent_id").agg(
        complete_mean("improvement")
    )
    orientation_summary = orientation_parents.group_by(*base, "orientation").agg(
        complete_mean("improvement"),
        pl.len().alias("parents"),
        pl.col("improvement").count().alias("defined_parents"),
    )
    frozen_parents = matrix["evaluation"]["outer_parents"]
    bootstrap = matrix["evaluation"]["bootstrap"]
    draws = np.random.default_rng(bootstrap["seed"]).integers(
        0, len(frozen_parents), size=(bootstrap["draws"], len(frozen_parents))
    )
    summaries = []
    for group in parents.partition_by(base, maintain_order=True):
        group = group.sort("chemical_parent_id")
        if group["chemical_parent_id"].to_list() != frozen_parents:
            raise ValueError(
                "Every reported contrast/stratum requires the exact held parent panel."
            )
        key = group.select(base).row(0, named=True)
        values, reference = group["improvement"].to_numpy(), group["reference_value"].to_numpy()
        finite = np.isfinite(values)
        mean = lower = upper = relative = relative_lower = relative_upper = None
        if finite.all():
            mean = float(values.mean())
            simulated = values[draws].mean(axis=1)
            lower, upper = (
                float(value)
                for value in np.quantile(
                    simulated, bootstrap["interval"], method=bootstrap["quantile_method"]
                )
            )
            if key["metric"] == "rmse" and np.isfinite(reference).all() and reference.mean() > 0:
                relative = float(100 * mean / reference.mean())
                denominators = reference[draws].mean(axis=1)
                if (denominators > 0).all():
                    relative_lower, relative_upper = (
                        float(value)
                        for value in np.quantile(
                            100 * simulated / denominators,
                            bootstrap["interval"],
                            method=bootstrap["quantile_method"],
                        )
                    )
        selected = seed_summary.filter(
            pl.all_horizontal([pl.col(name) == value for name, value in key.items()])
        )["improvement"].to_numpy()
        seed_sd = (
            float(np.std(selected, ddof=1))
            if len(selected) > 1 and np.isfinite(selected).all()
            else None
        )
        summaries.append(
            {
                **key,
                "improvement": mean,
                "lower": lower,
                "upper": upper,
                "defined_parents": int(finite.sum()),
                "parents": len(frozen_parents),
                "available_parent_mean": float(values[finite].mean()) if finite.any() else None,
                "relative_rmse_improvement_percent": relative,
                "relative_lower": relative_lower,
                "relative_upper": relative_upper,
                "optimization_seed_sd": seed_sd,
                "optimization_seeds": len(selected),
                "bootstrap_draws": bootstrap["draws"],
                "interval_scope": "conditional_on_fixed_origins_controls_and_recipe",
                "confirmatory_benefit_supported": bool(lower > 0)
                if key["primary"] and key["metric"] == "rmse" and lower is not None
                else None,
            }
        )
    summary = pl.DataFrame(summaries, infer_schema_length=None)
    primary = summary.filter(
        pl.col("primary") & (pl.col("metric") == "rmse") & (pl.col("stratum") == "all")
    )
    if primary.height != 1 or primary["defined_parents"][0] != len(frozen_parents):
        raise ValueError("The sole primary RMSE contrast requires all held parents and replicates.")
    return {
        "paired_wells": raw,
        "origin_seed_orientation_effects": origin,
        "parent_seed_orientation_effects": parent_replicate,
        "parent_effects": parents,
        "seed_effects": seed_summary,
        "orientation_effects": orientation_summary,
        "effect_summary": summary,
    }


def selected_reference_rows(wells: pl.DataFrame, choices: dict, plan) -> pl.DataFrame:
    """Alias chosen simple predictions for paired graph effects without fitting or ensembling.

    Args:
        wells (pl.DataFrame): All raw fitted and unfitted-reference score rows.
        choices (dict): Verified frozen per-preparation validation-only choices.
        plan (ExtensionReleasePlan): Exact paired fitting identities and optimization seeds.

    Returns:
        DataFrame: Original scores plus explicitly labeled source-linked selected-reference rows.
    """
    jobs = {job.id: job for job in plan.jobs}
    wells = wells.with_columns(
        pl.lit(None, dtype=pl.String).alias("reference_source_job"),
        pl.lit(None, dtype=pl.Boolean).alias("reference_reused_across_graph_seeds"),
        pl.lit(None, dtype=pl.String).alias("paired_graph_job"),
    )
    frames = [wells]
    for prepared, selection in choices["selections"].items():
        chosen = next(
            item for item in selection["candidates"] if item["id"] == selection["selected"]
        )
        indices = sorted(
            int(job.id.rsplit("seed_", 1)[1])
            for job in plan.jobs
            if job.id.startswith(f"{prepared}/graph/correct/seed_")
        )
        if not indices or indices != list(range(1, len(indices) + 1)):
            raise ValueError("The graph requires consecutive declared optimization repeats.")
        if chosen["family"] == "mlp" and chosen["seed_indices"] != indices:
            raise ValueError("A selected MLP must retain every paired optimization repeat.")
        for index in indices:
            graph_id = f"{prepared}/graph/correct/seed_{index}"
            if graph_id not in jobs:
                raise ValueError(
                    "Every selected-reference effect needs its exact paired graph job."
                )
            if chosen["family"] == "reference":
                source = f"{prepared}/reference/{chosen['arm']}/seed_0"
            else:
                source = chosen["job_ids"][index - 1 if chosen["family"] == "mlp" else 0]
            if (
                chosen["family"] == "mlp"
                and jobs[source].settings["seed"] != jobs[graph_id].settings["seed"]
            ):
                raise ValueError("Selected MLP and graph optimization seeds must remain paired.")
            frame = wells.filter(pl.col("job") == source)
            if not frame.height:
                raise ValueError(f"Selected reference scores are missing: {source}")
            frames.append(
                frame.with_columns(
                    pl.lit(source).alias("reference_source_job"),
                    pl.lit(chosen["family"] != "mlp").alias("reference_reused_across_graph_seeds"),
                    pl.lit(graph_id).alias("paired_graph_job"),
                    pl.lit(f"{prepared}/selected_simple/validation_selected/seed_{index}").alias(
                        "job"
                    ),
                    pl.lit("selected_simple").alias("family"),
                    pl.lit("validation_selected").alias("arm"),
                    pl.lit(index, dtype=wells.schema["seed_index"]).alias("seed_index"),
                )
            )
    return pl.concat(frames)
