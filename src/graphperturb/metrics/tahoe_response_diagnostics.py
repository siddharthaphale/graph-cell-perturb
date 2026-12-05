"""Compare saved signed mean responses and describe target-neighbour coverage."""

from collections import deque
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
from pydantic import Field, model_validator
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata, spearmanr, t

from graphperturb.data_loaders.wells import (
    TREATMENT_COLUMNS,
    WELL_COLUMNS,
)
from graphperturb.metrics.drug_response import GROUP_COLUMNS, _profiles
from graphperturb.utils.validation import StrictModel, validate_arguments

METRICS = [
    "rmse",
    "mse",
    "pearson_delta",
    "discrimination",
    "response_overlap",
    "response_direction",
    "response_spearman",
]


class MeanResponseDiagnosticSettings(StrictModel):
    """Declare response-ranked gene recovery and fixed-panel uncertainty controls."""

    top_genes: Annotated[int, Field(ge=2)]
    confidence_level: Annotated[float, Field(gt=0, lt=1)]
    expected_repetitions: Annotated[int, Field(ge=1)]
    bootstrap_draws: Annotated[int, Field(gt=0)]
    bootstrap_seed: Annotated[int, Field(ge=0)]


class MeanResponseDiagnosticSource(StrictModel):
    """Bind an existing prediction panel to its original reporting factors."""

    name: str
    cohort: Literal["repeated", "fresh"]
    task: Literal["unseen_compound", "unseen_line"]
    predictions: Path
    observed: Path
    shuffle_mappings: Path | None
    metadata: Path | None
    repetition: str | None
    orientation: int | None
    seed_index: int | None
    method: str | None
    eligible_ranking_lines: list[str] | None

    @model_validator(mode="after")
    def validate_factors(self) -> Self:
        """Require explicit factors rather than treating seeds as independent datasets.

        Returns:
            Self: Source with unambiguous repeated-panel or fresh-parent factors.
        """
        if not self.name.strip():
            raise ValueError("Source names must be nonblank.")
        if self.cohort == "repeated":
            if self.repetition is None or self.shuffle_mappings is None:
                raise ValueError("Repeated panels require repetition and frozen shuffle mappings.")
            if any(x is not None for x in (self.orientation, self.seed_index, self.method)):
                raise ValueError("Repeated panel methods retain their saved identities.")
        elif self.metadata is None or any(
            x is None for x in (self.orientation, self.seed_index, self.method)
        ):
            raise ValueError("Fresh panels require metadata, orientation, seed and method.")
        return self


class TargetDistanceInputs(StrictModel):
    """Bind a frozen graph and fitting drug identities to a diagnostic panel."""

    name: str
    graph: Path
    compounds: Path
    fitting_rows: Path
    source_names: list[str]
    reference_method: str
    model_method: str


class MeanResponseDiagnosticInputs(StrictModel):
    """List exact sources and graph diagnostics without discovering research artifacts."""

    sources: Annotated[list[MeanResponseDiagnosticSource], Field(min_length=1)]
    target_distances: list[TargetDistanceInputs]

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        """Require unique source names and resolvable diagnostic references.

        Returns:
            Self: Inputs whose diagnostic panels refer only to explicitly bound sources.
        """
        names = [source.name for source in self.sources]
        if len(set(names)) != len(names):
            raise ValueError("Prediction source names must be unique.")
        if any(set(item.source_names) - set(names) for item in self.target_distances):
            raise ValueError("Target diagnostics reference an unknown prediction source.")
        factors = [
            (s.task, s.method, s.orientation, s.seed_index)
            for s in self.sources
            if s.cohort == "fresh"
        ]
        if len(set(factors)) != len(factors):
            raise ValueError("Fresh sources must identify distinct method/seed/control factors.")
        return self


def _top_indices(values: np.ndarray, count: int) -> np.ndarray:
    """Rank absolute changes with the fixed saved gene order resolving boundary ties.

    Args:
        values (np.ndarray): Signed changes with rows for populations and columns for genes.
        count (int): Number of ranked genes to retain.

    Returns:
        np.ndarray: Row-wise gene indices, using stable saved-panel tie resolution.
    """
    return np.argsort(-np.abs(values), axis=1, kind="stable")[:, :count]


@validate_arguments
def score_response_diagnostics(
    predicted: pl.DataFrame, observed: pl.DataFrame, settings: MeanResponseDiagnosticSettings
) -> pl.DataFrame:
    """Score signed control-subtracted means on unchanged within-context candidate panels.

    Args:
        predicted (pl.DataFrame): Existing well-profile predictions, with method identities.
        observed (pl.DataFrame): Matching original-unit signed mean changes.
        settings (MeanResponseDiagnosticSettings): Explicit response-ranked gene count.

    Returns:
        pl.DataFrame: One row per well and method, including normalized L1 rank and support.
    """
    profiles = _profiles(predicted, observed)
    genes = profiles.gene_ids
    if settings.top_genes > len(genes):
        raise ValueError("The declared response-ranked gene count exceeds the saved gene panel.")
    observed = observed.sort("well_id")
    truth = observed.select(genes).to_numpy()
    truth_top = _top_indices(truth, settings.top_genes)
    candidates = observed.group_by(*GROUP_COLUMNS, *TREATMENT_COLUMNS).agg(pl.col(genes).mean())
    frames = []
    for method in predicted.sort("method", "well_id").partition_by("method"):
        estimate = method.select(genes).to_numpy()
        predicted_top = _top_indices(estimate, settings.top_genes)
        mse = np.square(estimate - truth).mean(axis=1)
        correlations = np.full(len(truth), np.nan)
        defined = (np.ptp(estimate, axis=1) > 0) & (np.ptp(truth, axis=1) > 0)
        correlations[defined] = pearsonr(estimate[defined], truth[defined], axis=1).statistic
        overlaps, directions, spearmans = [], [], []
        for row, selected in enumerate(truth_top):
            overlaps.append(len(set(selected) & set(predicted_top[row])) / settings.top_genes)
            left, right = estimate[row, selected], truth[row, selected]
            directions.append(float(np.mean(np.sign(left) == np.sign(right))))
            spearmans.append(
                float(spearmanr(left, right).statistic)
                if np.ptp(left) > 0 and np.ptp(right) > 0
                else None
            )
        frame = method.select(*WELL_COLUMNS, "method").with_columns(
            pl.Series("rmse", np.sqrt(mse)),
            pl.Series("mse", mse),
            pl.Series("pearson_delta", correlations, nan_to_null=True),
            pl.Series("response_overlap", overlaps),
            pl.Series("response_direction", directions),
            pl.Series("response_spearman", spearmans, dtype=pl.Float64),
        )
        rankings = []
        for group in method.partition_by(GROUP_COLUMNS):
            identity = group.row(0, named=True)
            choices = candidates.filter(
                *(pl.col(key) == identity[key] for key in GROUP_COLUMNS)
            ).sort(TREATMENT_COLUMNS)
            count = len(choices)
            own = {key: i for i, key in enumerate(choices.select(TREATMENT_COLUMNS).iter_rows())}
            positions = [own[key] for key in group.select(TREATMENT_COLUMNS).iter_rows()]
            distances = cdist(
                group.select(genes).to_numpy(), choices.select(genes).to_numpy(), metric="cityblock"
            )
            ranks = rankdata(distances, method="average", axis=1)[np.arange(len(group)), positions]
            discrimination = (
                (count - ranks) / (count - 1) if count > 1 else np.full(len(group), np.nan)
            )
            rankings.append(
                group.select("well_id").with_columns(
                    pl.lit(count).alias("candidate_count"),
                    pl.Series("rank", ranks),
                    pl.Series("discrimination", discrimination, nan_to_null=True),
                )
            )
        frames.append(frame.join(pl.concat(rankings), on="well_id", validate="1:1"))
    return pl.concat(frames).sort("method", "well_id")


def aggregate_response_diagnostics(
    wells: pl.DataFrame, factors: list[str]
) -> dict[str, pl.DataFrame]:
    """Preserve equal wells, equal compounds within lines, and equal lines.

    Args:
        wells (pl.DataFrame): Validated per-well diagnostic metrics.
        factors (list[str]): Reporting identities, including method and split.

    Returns:
        dict[str, pl.DataFrame]: Condition, line, compound and overall metrics and support.
    """
    metrics = [name for name in METRICS if name in wells.columns]
    condition_keys = [*factors, "cell_line", *TREATMENT_COLUMNS]
    conditions = wells.group_by(condition_keys).agg(
        pl.col(metrics).mean(),
        pl.len().alias("populations"),
        *(pl.col(name).count().alias(f"{name}_defined") for name in metrics),
    )
    lines = conditions.group_by(*factors, "cell_line").agg(
        pl.col(metrics).mean(),
        pl.col("populations").sum(),
        pl.len().alias("conditions"),
    )
    overall = lines.group_by(factors).agg(
        pl.col(metrics).mean(),
        pl.col("populations", "conditions").sum(),
        pl.len().alias("lines"),
    )
    compounds = conditions.group_by(*factors, *TREATMENT_COLUMNS).agg(
        pl.col(metrics).mean(),
        pl.col("populations").sum(),
        pl.len().alias("lines"),
    )
    return {
        "line_compounds": conditions,
        "lines": lines,
        "compounds": compounds,
        "overall": overall,
    }


@validate_arguments
def score_discrimination_shuffles(
    predicted: pl.DataFrame, observed: pl.DataFrame, mappings: pl.DataFrame
) -> pl.DataFrame:
    """Reuse saved donor permutations without refitting or constructing predicted cells.

    Args:
        predicted (pl.DataFrame): Complete saved mean changes for all methods.
        observed (pl.DataFrame): Aligned original signed mean changes.
        mappings (pl.DataFrame): Previously frozen uniform compound permutation table.

    Returns:
        pl.DataFrame: Per-method, per-permutation equal-line discrimination and intact scores.
    """
    profiles = _profiles(predicted, observed)
    genes = profiles.gene_ids
    required = ["permutation", *GROUP_COLUMNS, "recipient_drug", "donor_drug", "candidate_count"]
    if (
        set(required) - set(mappings.columns)
        or mappings.select(required).null_count().to_numpy().any()
    ):
        raise ValueError("Frozen shuffle mappings require complete declared axes.")
    permutations = sorted(mappings["permutation"].unique().to_list())
    if not permutations or permutations != list(range(len(permutations))):
        raise ValueError("Frozen permutation IDs must be contiguous from zero.")
    group_keys = {
        tuple(g.select(GROUP_COLUMNS).row(0))
        for g in observed.partition_by(GROUP_COLUMNS)
        if g["drug"].n_unique() > 1
    }
    if set(mappings.select(GROUP_COLUMNS).unique().iter_rows()) != group_keys:
        raise ValueError("Shuffle mappings must cover exactly the assessable candidate groups.")
    frames = []
    synchronized = {}
    for method in predicted.partition_by("method"):
        rows = []
        for group in observed.partition_by(GROUP_COLUMNS):
            identity = group.row(0, named=True)
            drugs = sorted(group["drug"].unique().to_list())
            count = len(drugs)
            if count < 2:
                continue
            select = [pl.col(key) == identity[key] for key in GROUP_COLUMNS]
            candidates = group.group_by("drug").agg(pl.col(genes).mean()).sort("drug")
            estimates = method.filter(*select)
            for drug_group in estimates.partition_by("drug"):
                values = drug_group.select(genes).to_numpy()
                if not np.array_equal(values, np.broadcast_to(values[0], values.shape)):
                    raise ValueError(
                        "Saved repeated predictions must agree within each donor condition."
                    )
            donors = estimates.group_by("drug").agg(pl.col(genes).first()).sort("drug")
            distances = cdist(
                donors.select(genes).to_numpy(),
                candidates.select(genes).to_numpy(),
                metric="cityblock",
            )
            utility = (count - rankdata(distances, method="average", axis=1)) / (count - 1)
            mapping = mappings.filter(*select).sort("permutation", "recipient_drug")
            if (
                mapping["recipient_drug"].to_list() != drugs * len(permutations)
                or mapping["permutation"].to_list() != np.repeat(permutations, count).tolist()
                or mapping["candidate_count"].to_list() != [count] * len(mapping)
            ):
                raise ValueError("Every saved permutation must cover the fixed recipient panel.")
            donor_names = mapping["donor_drug"].to_numpy().reshape(len(permutations), count)
            if not np.array_equal(
                np.sort(donor_names, axis=1), np.broadcast_to(drugs, donor_names.shape)
            ):
                raise ValueError("Every saved donor map must be a permutation of its panel.")
            panel = (identity["split"], identity["plate"], tuple(drugs))
            if panel in synchronized and not np.array_equal(synchronized[panel], donor_names):
                raise ValueError("Shared physical panels require synchronized saved permutations.")
            synchronized[panel] = donor_names
            lookup = {drug: i for i, drug in enumerate(drugs)}
            donor_indices = np.asarray([[lookup[drug] for drug in row] for row in donor_names])
            values = utility[donor_indices, np.arange(count)]
            rows.append(
                pl.DataFrame(
                    {
                        "permutation": np.repeat(permutations, count),
                        "cell_line": [identity["cell_line"]] * (len(permutations) * count),
                        "split": [identity["split"]] * (len(permutations) * count),
                        "drug": drugs * len(permutations),
                        "discrimination": values.ravel(),
                        "intact_discrimination": np.tile(np.diag(utility), len(permutations)),
                        "population_count": np.tile(
                            group.group_by("drug").len().sort("drug")["len"].to_numpy(),
                            len(permutations),
                        ),
                    }
                )
            )
        if rows:
            conditions = (
                pl.concat(rows)
                .group_by("permutation", "split", "cell_line", "drug")
                .agg(
                    *(
                        (
                            (pl.col(metric) * pl.col("population_count")).sum()
                            / pl.col("population_count").sum()
                        ).alias(metric)
                        for metric in ("discrimination", "intact_discrimination")
                    )
                )
            )
            result = (
                conditions.group_by("permutation", "split", "cell_line")
                .agg(pl.col("discrimination", "intact_discrimination").mean())
                .group_by("permutation", "split")
                .agg(pl.col("discrimination", "intact_discrimination").mean())
            )
            frames.append(result.with_columns(pl.lit(method["method"][0]).alias("method")))
    if not frames:
        raise ValueError("No assessable candidate panel remains for specificity.")
    return pl.concat(frames).with_columns(
        (pl.col("intact_discrimination") - pl.col("discrimination")).alias("specificity")
    )


@validate_arguments
def target_neighbour_distances(
    symbols: list[str],
    edge_index: np.ndarray,
    drug_ids: list[str],
    drug_targets: np.ndarray,
    fitting_drugs: list[str],
    query_drugs: list[str],
    annotations: pl.DataFrame,
) -> pl.DataFrame:
    """Describe minimum undirected target distances using one sparse multi-source traversal.

    Args:
        symbols (list[str]): Frozen graph-node identities.
        edge_index (np.ndarray): Biological edge endpoints with shape [2, edges].
        drug_ids (list[str]): Frozen annotation-matrix drug order.
        drug_targets (np.ndarray): Binary drug-by-node target indicators.
        fitting_drugs (list[str]): Compounds with eligible fitting responses.
        query_drugs (list[str]): Held-out compounds to describe.
        annotations (pl.DataFrame): Original drug and targets columns for missingness reporting.

    Returns:
        pl.DataFrame: Target coverage, connected fractions, nearest distances and explicit status.
    """
    nodes = len(symbols)
    if len(set(symbols)) != nodes or len(set(drug_ids)) != len(drug_ids):
        raise ValueError("Graph nodes and drugs must have unique identities.")
    if (
        edge_index.ndim != 2
        or edge_index.shape[0] != 2
        or not np.issubdtype(edge_index.dtype, np.integer)
    ):
        raise ValueError("Graph edges require integer [2, edges] endpoints.")
    if edge_index.size and (edge_index.min() < 0 or edge_index.max() >= nodes):
        raise ValueError("Graph edges must reference valid nodes.")
    if drug_targets.shape != (len(drug_ids), nodes) or not np.isin(drug_targets, [0, 1]).all():
        raise ValueError("Binary target annotations must align with drugs and graph nodes.")
    if set(fitting_drugs) & set(query_drugs) or set(fitting_drugs + query_drugs) - set(drug_ids):
        raise ValueError("Fitting and query drugs must be disjoint known graph compounds.")
    if set(("drug", "targets")) - set(annotations.columns) or annotations["drug"].n_unique() != len(
        annotations
    ):
        raise ValueError("Original annotations require unique drugs and target strings.")
    raw = dict(annotations.select("drug", "targets").iter_rows())
    if set(query_drugs) - set(raw):
        raise ValueError("Original target annotations must cover every query compound.")
    index = {drug: i for i, drug in enumerate(drug_ids)}
    fitting = drug_targets[[index[drug] for drug in fitting_drugs]].any(axis=0)
    adjacency = [[] for _ in symbols]
    for left, right in edge_index.T:
        adjacency[left].append(right)
        adjacency[right].append(left)
    distance = np.full(nodes, -1, dtype=np.int64)
    distance[fitting] = 0
    pending = deque(np.flatnonzero(fitting).tolist())
    while pending:
        node = pending.popleft()
        for neighbour in adjacency[node]:
            if distance[neighbour] == -1:
                distance[neighbour] = distance[node] + 1
                pending.append(neighbour)
    records = []
    for drug in query_drugs:
        targets = np.flatnonzero(drug_targets[index[drug]])
        reachable = distance[targets][distance[targets] >= 0]
        annotated = len({token.strip() for token in (raw[drug] or "").split(",") if token.strip()})
        status = (
            "missing_annotation"
            if not annotated
            else "no_mapped_targets"
            if not len(targets)
            else "no_fitting_targets"
            if not fitting.any()
            else "disconnected"
            if not len(reachable)
            else "connected"
        )
        records.append(
            {
                "drug": drug,
                "annotated_targets": annotated,
                "mapped_targets": len(targets),
                "reachable_targets": len(reachable),
                "status": status,
                "target_mapping_fraction": len(targets) / annotated if annotated else None,
                "target_connected_fraction": len(reachable) / len(targets)
                if len(targets)
                else None,
                "nearest_training_target_distance": int(reachable.min())
                if len(reachable)
                else None,
                "shared_training_targets": int((distance[targets] == 0).sum()),
                "training_target_nodes": int(fitting.sum()),
            }
        )
    return pl.DataFrame(
        records,
        schema_overrides={
            "nearest_training_target_distance": pl.Int64,
            "target_mapping_fraction": pl.Float64,
            "target_connected_fraction": pl.Float64,
        },
    )


def _interval(values: np.ndarray, settings: MeanResponseDiagnosticSettings) -> dict:
    """Summarize paired partition values without claiming biological replication.

    Args:
        values (np.ndarray): One scalar per required repeated partition.
        settings (MeanResponseDiagnosticSettings): Required count and interval coverage.

    Returns:
        dict: Values, mean, sample SD and conditional pointwise Student interval.
    """
    complete = len(values) == settings.expected_repetitions and np.isfinite(values).all()
    result = {
        "values": [float(v) if np.isfinite(v) else None for v in values],
        "n": int(np.isfinite(values).sum()),
        "expected_n": settings.expected_repetitions,
    }
    if not complete:
        return {**result, "mean": None, "sd": None, "ci_lower": None, "ci_upper": None}
    mean = float(values.mean())
    if len(values) == 1:
        return {**result, "mean": mean, "sd": None, "ci_lower": None, "ci_upper": None}
    sd = float(values.std(ddof=1))
    half = float(
        t.ppf((1 + settings.confidence_level) / 2, len(values) - 1) * sd / np.sqrt(len(values))
    )
    return {**result, "mean": mean, "sd": sd, "ci_lower": mean - half, "ci_upper": mean + half}


def summarize_repeated_diagnostics(
    overall: pl.DataFrame,
    shuffles: pl.DataFrame,
    wells: pl.DataFrame,
    settings: MeanResponseDiagnosticSettings,
) -> dict:
    """Report all fixed methods and paired graph contrasts across complete repetitions.

    Args:
        overall (pl.DataFrame): Equal-line metrics indexed by repetition, task and method.
        shuffles (pl.DataFrame): Frozen-permutation scores with the same reporting factors.
        wells (pl.DataFrame): Per-well scores used to pair common-defined metric support.
        settings (MeanResponseDiagnosticSettings): Required repetition count and intervals.

    Returns:
        dict: Absolute metrics, paired effects and intact-minus-shuffled specificity.
    """
    report = {}
    for task_frame in overall.partition_by("task"):
        task = task_frame["task"][0]
        repetitions = sorted(task_frame["repetition"].unique().to_list())
        if len(repetitions) != settings.expected_repetitions:
            raise ValueError("Repeated diagnostics require every declared partition.")
        methods = sorted(task_frame["method"].unique().to_list())
        indexed = {}
        for method in methods:
            frame = task_frame.filter(pl.col("method") == method).sort("repetition")
            if frame["repetition"].to_list() != repetitions:
                raise ValueError("Every method must retain exactly the same complete repetitions.")
            indexed[method] = {metric: frame[metric].to_numpy() for metric in METRICS}
        absolute = {
            method: {metric: _interval(values, settings) for metric, values in metrics.items()}
            for method, metrics in indexed.items()
        }
        paired = {}
        for reference in ("ridge", "ridge_annotations", "nodewise", "rewired"):
            if reference in indexed and "graph" in indexed:
                effects = {}
                panel = wells.filter((pl.col("task") == task) & (pl.col("cohort") == "repeated"))
                for metric in METRICS:
                    axes = ["repetition", *WELL_COLUMNS]
                    graph = panel.filter(pl.col("method") == "graph").select(*axes, metric)
                    baseline = panel.filter(pl.col("method") == reference).select(*axes, metric)
                    rows = graph.join(
                        baseline, on=axes, suffix="_reference", validate="1:1"
                    ).with_columns(
                        (
                            (pl.col(metric) - pl.col(metric + "_reference"))
                            * (-1 if metric in ("rmse", "mse") else 1)
                        ).alias("effect")
                    )
                    conditions = rows.group_by("repetition", "cell_line", *TREATMENT_COLUMNS).agg(
                        pl.col("effect").mean()
                    )
                    lines = conditions.group_by("repetition", "cell_line").agg(
                        pl.col("effect").mean()
                    )
                    values = (
                        lines.group_by("repetition").agg(pl.col("effect").mean()).sort("repetition")
                    )
                    support = (
                        rows.group_by("repetition")
                        .agg(pl.col("effect").count().alias("defined"), pl.len().alias("total"))
                        .sort("repetition")
                    )
                    effects[metric] = {
                        **_interval(values["effect"].to_numpy(), settings),
                        "paired_defined_populations": support["defined"].to_list(),
                        "populations": support["total"].to_list(),
                    }
                paired[f"graph_vs_{reference}"] = effects
        specificity = {}
        if not shuffles.is_empty():
            means = (
                shuffles.filter(pl.col("task") == task)
                .group_by("repetition", "method")
                .agg(pl.col("specificity").mean())
            )
            for method in methods:
                frame = means.filter(pl.col("method") == method).sort("repetition")
                if frame["repetition"].to_list() != repetitions:
                    raise ValueError("Specificity must retain every repeated partition.")
                specificity[method] = _interval(frame["specificity"].to_numpy(), settings)
        report[task] = {"absolute": absolute, "paired": paired, "specificity": specificity}
    return report


def _complete_mean(metric: str) -> pl.Expr:
    """Withhold a metric average when any eligible component is undefined.

    Args:
        metric (str): Nullable metric column to average.

    Returns:
        pl.Expr: Strict complete-component mean expression.
    """
    return (
        pl.when(pl.col(metric).count() == pl.len())
        .then(pl.col(metric).mean())
        .otherwise(None)
        .alias(metric)
    )


def _fresh_parent_scores(wells: pl.DataFrame) -> pl.DataFrame:
    """Average eligible physical wells and origins for each fixed model and chemical parent.

    Args:
        wells (pl.DataFrame): Scores with explicit ranking eligibility and fitted-model factors.

    Returns:
        pl.DataFrame: Parent metrics with undefined eligible components propagated as null.
    """
    keys = ["task", "method", "orientation", "seed_index", "chemical_parent_id"]
    parents = wells.select(keys).unique()
    for metric in METRICS:
        eligible = wells.filter("ranking_eligible") if metric == "discrimination" else wells
        origins = eligible.group_by(*keys, "cell_line").agg(_complete_mean(metric))
        metric_parents = origins.group_by(keys).agg(_complete_mean(metric))
        parents = parents.join(metric_parents, on=keys, how="left", validate="1:1")
    return parents


def _source_factors(source: MeanResponseDiagnosticSource) -> list[pl.Expr]:
    """Attach recorded scientific factors without combining independent fitted models.

    Args:
        source (MeanResponseDiagnosticSource): Explicit saved artifact binding.

    Returns:
        list[pl.Expr]: Typed constant factor expressions for saved tables.
    """
    return [
        pl.lit(value, dtype=pl.Int64 if key in ("orientation", "seed_index") else pl.String).alias(
            key
        )
        for key, value in {
            "source": source.name,
            "cohort": source.cohort,
            "task": source.task,
            "repetition": source.repetition,
            "orientation": source.orientation,
            "seed_index": source.seed_index,
        }.items()
    ]


def summarize_fresh_diagnostics(
    wells: pl.DataFrame, settings: MeanResponseDiagnosticSettings
) -> tuple[dict, pl.DataFrame]:
    """Average fixed seeds and control assignments, then bootstrap chemical parents.

    Args:
        wells (pl.DataFrame): Fresh per-well scores with parent, orientation and seed factors.
        settings (MeanResponseDiagnosticSettings): Explicit paired-parent bootstrap controls.

    Returns:
        tuple[dict, pl.DataFrame]: Parent-weighted absolute and paired summaries and parent scores.
    """
    factor_support = wells.select("task", "method", "orientation", "seed_index").unique()
    for group in factor_support.partition_by("task", "method"):
        if sorted(group["orientation"].unique().to_list()) != [0, 1]:
            raise ValueError("Fresh methods require both original control orientations.")
        seed_sets = [sorted(x["seed_index"].to_list()) for x in group.partition_by("orientation")]
        if seed_sets[0] != seed_sets[1]:
            raise ValueError("Fresh methods require the same seeds in both control orientations.")
    axes = ["well_id", "chemical_parent_id", "cell_line", *TREATMENT_COLUMNS, "ranking_eligible"]
    for task_wells in wells.partition_by("task"):
        expected = None
        for factor in task_wells.partition_by("method", "orientation", "seed_index"):
            identity = factor.select(axes).sort("well_id")
            if identity["well_id"].n_unique() != len(identity):
                raise ValueError("Every fresh fixed model must contain unique well identities.")
            if expected is None:
                expected = identity
            elif not identity.equals(expected):
                raise ValueError(
                    "Fresh fixed models must retain identical complete well and parent axes."
                )
    seeds = _fresh_parent_scores(wells)
    orientations = seeds.group_by("task", "method", "orientation", "chemical_parent_id").agg(
        *(_complete_mean(metric) for metric in METRICS)
    )
    parents = orientations.group_by("task", "method", "chemical_parent_id").agg(
        *(_complete_mean(metric) for metric in METRICS)
    )
    report = {}
    for task in parents["task"].unique().sort():
        panel = parents.filter(pl.col("task") == task)
        parent_ids = sorted(panel["chemical_parent_id"].unique().to_list())
        methods = sorted(panel["method"].unique().to_list())
        rng = np.random.default_rng(settings.bootstrap_seed)
        resamples = rng.integers(len(parent_ids), size=(settings.bootstrap_draws, len(parent_ids)))
        indexed = {}
        for method in methods:
            frame = panel.filter(pl.col("method") == method).sort("chemical_parent_id")
            if frame["chemical_parent_id"].to_list() != parent_ids:
                raise ValueError("Fresh methods require the same complete chemical-parent panel.")
            indexed[method] = {metric: frame[metric].to_numpy() for metric in METRICS}

        def estimate(
            values: np.ndarray,
            parent_ids: list[str] = parent_ids,
            resamples: np.ndarray = resamples,
        ) -> dict:
            """Compute one fixed-parent estimate with shared bootstrap draws.

            Args:
                values (np.ndarray): Parent scores or paired effects in common parent order.
                parent_ids (list[str]): Fixed chemical-parent identities for this task.
                resamples (np.ndarray): Shared paired-parent bootstrap indices.

            Returns:
                dict: Parent values and percentile interval, withheld if any parent is undefined.
            """
            result = {
                "parents": parent_ids,
                "values": [float(x) if np.isfinite(x) else None for x in values],
                "n": int(np.isfinite(values).sum()),
            }
            if not np.isfinite(values).all():
                return {**result, "mean": None, "ci_lower": None, "ci_upper": None}
            alpha = (1 - settings.confidence_level) / 2
            lower, upper = np.quantile(values[resamples].mean(axis=1), [alpha, 1 - alpha])
            return {
                **result,
                "mean": float(values.mean()),
                "ci_lower": float(lower),
                "ci_upper": float(upper),
            }

        absolute = {
            method: {metric: estimate(value) for metric, value in scores.items()}
            for method, scores in indexed.items()
        }
        paired = {}
        graph = "graph/correct"
        if graph in indexed:
            for method in methods:
                if method == graph:
                    continue
                paired[f"{graph}_vs_{method}"] = {
                    metric: estimate(
                        (indexed[graph][metric] - indexed[method][metric])
                        * (-1 if metric in ("rmse", "mse") else 1)
                    )
                    for metric in METRICS
                }
        report[task] = {
            "absolute": absolute,
            "paired": paired,
            "fixed_factors": factor_support.filter(pl.col("task") == task)
            .sort("method", "orientation", "seed_index")
            .to_dicts(),
            "weighting": (
                "Equal wells within condition; equal origins within parent; equal recorded seeds "
                "and control orientations; equal chemical parents."
            ),
            "interval": (
                "Paired chemical-parent percentile bootstrap conditional on fixed origins, "
                "seeds and control assignments; pointwise, descriptive."
            ),
        }
    return report, parents



@validate_arguments
def observed_across_plate_profiles(observed: pl.DataFrame) -> pl.DataFrame:
    """Assign opposite-plate observed changes to the same target-plate compound identities.

    Args:
        observed (pl.DataFrame): Signed changes already using each observation's own plate controls.

    Returns:
        pl.DataFrame: Empirical opposite-plate vectors in the saved prediction-profile schema.
    """
    plates = sorted(observed["plate"].unique().to_list())
    if len(plates) != 2 or observed["split"].n_unique() != 1:
        raise ValueError("Observed across-plate diagnostics require two plates and one partition.")
    genes = observed.columns[len(WELL_COLUMNS) :]
    keys = ["split", "cell_line", "plate", *TREATMENT_COLUMNS]
    source = (
        observed.group_by(keys)
        .agg(pl.col(genes).mean())
        .with_columns(
            pl.when(pl.col("plate") == plates[0])
            .then(pl.lit(plates[1]))
            .otherwise(pl.lit(plates[0]))
            .alias("plate")
        )
    )
    paired = observed.select(WELL_COLUMNS).join(source, on=keys, how="left", validate="m:1")
    if paired.select(genes).null_count().to_numpy().any():
        raise ValueError(
            "Across-plate reporting requires every target condition on the other plate."
        )
    return paired.select(*WELL_COLUMNS, pl.lit("observed_across_plate").alias("method"), *genes)
