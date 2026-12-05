"""Score fixed mean-change predictions with equal-well, compound, and line weighting."""

import json
from typing import Annotated

import numpy as np
import polars as pl
from pydantic import Field
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata
from sklearn.metrics import root_mean_squared_error

from graphperturb.data_loaders.wells import (
    TREATMENT_COLUMNS,
    WELL_COLUMNS,
    WellMeanProfiles,
    well_random_generator,
)
from graphperturb.utils.validation import StrictModel, validate_arguments

METRICS = ["rmse", "pearson", "mrr"]
GROUP_COLUMNS = ["split", "cell_line", "plate"]


class MeanResponseShuffleSettings(StrictModel):
    """Require explicit permutation count and evaluation seed."""

    permutations: Annotated[int, Field(gt=0)]
    seed: Annotated[int, Field(ge=0)]


def _profiles(predicted: pl.DataFrame, observed: pl.DataFrame) -> WellMeanProfiles:
    """Validate complete prediction coverage and fixed treatment axes.

    Args:
        predicted (pl.DataFrame): Existing well-profile format with method identities.
        observed (pl.DataFrame): Existing well-profile format with observed changes.

    Returns:
        WellMeanProfiles: Finite, completely aligned mean-change profiles.
    """
    if observed.is_empty() or predicted.is_empty():
        raise ValueError("Mean-change evaluation requires nonempty profiles.")
    if observed.columns[: len(WELL_COLUMNS)] != WELL_COLUMNS:
        raise ValueError("Observed profiles require ordered identity columns before genes.")
    for frame, columns in ((observed, WELL_COLUMNS), (predicted, [*WELL_COLUMNS, "method"])):
        if set(columns) - set(frame.columns):
            raise ValueError("Profiles require the complete well and method identity columns.")
        if frame.select(columns).null_count().to_numpy().any():
            raise ValueError("Profile identities must be complete.")
    profiles = WellMeanProfiles(predicted=predicted, observed=observed)
    if observed.select("dose_um", "exposure_hours").unique().height != 1:
        raise ValueError("A mean-response comparison requires one dose and exposure.")
    if predicted.group_by("method").len()["len"].min() != observed.height:
        raise ValueError("Every method must predict exactly the complete observed population set.")
    return profiles


def _profile_scores(predicted: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Calculate row RMSE and Pearson, leaving constant-vector correlations undefined.

    Args:
        predicted (np.ndarray): Finite aligned predictions [populations, genes].
        observed (np.ndarray): Finite aligned observations [populations, genes].

    Returns:
        np.ndarray: RMSE and Pearson columns; undefined Pearson values are NaN.
    """
    rmse = root_mean_squared_error(observed.T, predicted.T, multioutput="raw_values")
    if not np.isfinite(rmse).all():
        raise FloatingPointError("Mean-change errors must remain finite.")
    correlation = np.full(len(predicted), np.nan)
    defined = (np.ptp(predicted, axis=1) > 0) & (np.ptp(observed, axis=1) > 0)
    if predicted.shape[1] > 1 and defined.any():
        correlation[defined] = pearsonr(predicted[defined], observed[defined], axis=1).statistic
        if not np.isfinite(correlation[defined]).all():
            raise FloatingPointError("Nonconstant mean-change profiles produced undefined Pearson.")
    return np.column_stack((rmse, correlation))


def _reciprocal_ranks(predicted: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Rank finite Euclidean distances with exact ties averaged before reciprocation.

    Args:
        predicted (np.ndarray): Predicted change vectors [predictions, genes].
        candidates (np.ndarray): Observed candidate mean changes [candidates, genes].

    Returns:
        np.ndarray: Reciprocal ranks of every candidate for each prediction.
    """
    distances = cdist(predicted, candidates)
    if not np.isfinite(distances).all():
        raise FloatingPointError("Mean-change retrieval distances must remain finite.")
    return 1 / rankdata(distances, method="average", axis=1)


def _support() -> list[pl.Expr]:
    """Describe population support without treating missing secondary scores as zero.

    Returns:
        list[pl.Expr]: Population and defined-secondary population counts.
    """
    return [
        pl.len().alias("populations"),
        pl.col("pearson").count().alias("pearson_defined"),
        pl.col("mrr").count().alias("ranked_populations"),
    ]


def _aggregate(wells: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Aggregate already validated metric rows over the specified hierarchy.

    Args:
        wells (pl.DataFrame): Per-population rows with rmse, pearson, and mrr columns.

    Returns:
        dict[str, pl.DataFrame]: Condition, line, compound, and overall summaries.
    """
    base = ["method", "split"]
    condition_keys = [*base, "cell_line", *TREATMENT_COLUMNS]
    conditions = wells.group_by(condition_keys).agg(pl.col(METRICS).mean(), *_support())
    counts = ["populations", "pearson_defined", "ranked_populations"]
    lines = conditions.group_by(*base, "cell_line").agg(
        pl.col(METRICS).mean(),
        pl.col(counts).sum(),
        pl.len().alias("conditions"),
        pl.col("pearson").count().alias("pearson_defined_conditions"),
        pl.col("mrr").count().alias("ranked_conditions"),
    )
    overall = lines.group_by(base).agg(
        pl.col(METRICS).mean(),
        pl.col(*counts, "conditions", "pearson_defined_conditions", "ranked_conditions").sum(),
        pl.len().alias("lines"),
        pl.col("pearson").count().alias("pearson_defined_lines"),
        pl.col("mrr").count().alias("ranked_lines"),
    )
    compounds = conditions.group_by(*base, *TREATMENT_COLUMNS).agg(
        pl.col(METRICS).mean(), pl.col(counts).sum(), pl.len().alias("lines")
    )
    return {
        "line_compounds": conditions.sort(condition_keys),
        "lines": lines.sort(*base, "cell_line"),
        "compounds": compounds.sort(*base, *TREATMENT_COLUMNS),
        "overall": overall.sort(base),
    }


@validate_arguments
def aggregate_equal_line_scores(wells: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Average population metrics over wells, compounds, and lines, with defined counts.

    Args:
        wells (pl.DataFrame): One score per method and population, including WELL_COLUMNS,
            rmse, nullable pearson, nullable reciprocal_rank, and candidate_count.

    Returns:
        dict[str, pl.DataFrame]: Equal-line summaries; undefined secondary means remain null.
    """
    required = [*WELL_COLUMNS, "method", "rmse", "pearson", "reciprocal_rank", "candidate_count"]
    if missing := set(required) - set(wells.columns):
        raise ValueError(f"Mean-response scores lack columns {sorted(missing)}.")
    if wells.is_empty() or wells.select("method", "well_id").n_unique() != len(wells):
        raise ValueError("Scores require exactly one row per method and population.")
    identities = wells.select(WELL_COLUMNS).unique()
    if identities["well_id"].n_unique() != len(identities) or wells.group_by("method").len()[
        "len"
    ].min() != len(identities):
        raise ValueError("Every method's scores must cover identical complete population axes.")
    if (
        wells.select(*WELL_COLUMNS, "method", "rmse", "candidate_count")
        .null_count()
        .to_numpy()
        .any()
    ):
        raise ValueError("Identity, RMSE, and candidate counts must be complete.")
    for column in ("rmse", "pearson", "reciprocal_rank"):
        if not np.isfinite(wells[column].drop_nulls().to_numpy()).all():
            raise ValueError("Metric values must be finite or explicitly null.")
    if (wells["rmse"] < 0).any() or (wells["candidate_count"] < 1).any():
        raise ValueError("RMSE must be nonnegative and candidate counts positive.")
    if not wells.schema["candidate_count"].is_integer():
        raise ValueError("Candidate counts must be integers.")
    if (wells["pearson"].drop_nulls().abs() > 1).any():
        raise ValueError("Defined Pearson correlations must lie between minus one and one.")
    ranks = wells["reciprocal_rank"].drop_nulls()
    if (ranks <= 0).any() or (ranks > 1).any():
        raise ValueError("Defined reciprocal ranks must lie in (0, 1].")
    if wells.filter((pl.col("candidate_count") < 2) != pl.col("reciprocal_rank").is_null()).height:
        raise ValueError("Retrieval must be undefined exactly for singleton candidate groups.")
    return _aggregate(wells.rename({"reciprocal_rank": "mrr"}))


@validate_arguments
def score_mean_change_predictions(
    predicted: pl.DataFrame, observed: pl.DataFrame
) -> dict[str, pl.DataFrame]:
    """Score complete saved mean changes using partition-specific retrieval candidates.

    Args:
        predicted (pl.DataFrame): WELL_COLUMNS, method, then ordered gene predictions.
        observed (pl.DataFrame): WELL_COLUMNS, then the same ordered gene observations.

    Returns:
        dict[str, pl.DataFrame]: Population scores, hierarchical summaries, and candidate groups.
    """
    profiles = _profiles(predicted, observed)
    genes = profiles.gene_ids
    observed = observed.sort("well_id")
    candidates = observed.group_by(*GROUP_COLUMNS, *TREATMENT_COLUMNS).agg(pl.col(genes).mean())
    tables = []
    for predictions in predicted.sort("method", "well_id").partition_by("method"):
        scores = _profile_scores(
            predictions.select(genes).to_numpy(), observed.select(genes).to_numpy()
        )
        rows = predictions.select(*WELL_COLUMNS, "method").with_columns(
            pl.Series("rmse", scores[:, 0]),
            pl.Series("pearson", scores[:, 1], nan_to_null=True),
        )
        ranks = []
        for group in predictions.partition_by(GROUP_COLUMNS):
            context = group.row(0, named=True)
            choices = candidates.filter(
                *(pl.col(name) == context[name] for name in GROUP_COLUMNS)
            ).sort(TREATMENT_COLUMNS)
            count = len(choices)
            reciprocal = np.full(len(group), np.nan)
            if count > 1:
                order = {
                    key: i for i, key in enumerate(choices.select(TREATMENT_COLUMNS).iter_rows())
                }
                own = [order[key] for key in group.select(TREATMENT_COLUMNS).iter_rows()]
                reciprocal = _reciprocal_ranks(
                    group.select(genes).to_numpy(), choices.select(genes).to_numpy()
                )[np.arange(len(group)), own]
            ranks.append(
                group.select("well_id").with_columns(
                    pl.lit(count).alias("candidate_count"),
                    pl.Series("reciprocal_rank", reciprocal, nan_to_null=True),
                )
            )
        tables.append(rows.join(pl.concat(ranks), on="well_id", validate="1:1"))
    wells = pl.concat(tables).sort("method", "well_id")
    groups = (
        candidates.group_by(GROUP_COLUMNS)
        .agg(pl.col("drug").sort().alias("candidate_drugs"), pl.len().alias("candidate_count"))
        .with_columns((pl.col("candidate_count") >= 2).alias("assessable"))
    )
    return {
        "wells": wells,
        **aggregate_equal_line_scores(wells),
        "candidate_groups": groups.sort(GROUP_COLUMNS),
    }


@validate_arguments
def build_prediction_shuffle_mappings(
    identities: pl.DataFrame, settings: MeanResponseShuffleSettings
) -> pl.DataFrame:
    """Freeze uniform compound permutations shared across methods and physical-well panels.

    Args:
        identities (pl.DataFrame): One row per population with task, split, cell_line, plate,
            drug, and well_id. A single task is required.
        settings (MeanResponseShuffleSettings): Explicit count and random seed.

    Returns:
        pl.DataFrame: Per-permutation recipient-to-donor maps, synchronized across lines
            with the same partition, plate, and compound set. Singletons have no mappings.
    """
    required = ["task", *GROUP_COLUMNS, "drug", "well_id"]
    if set(required) - set(identities.columns):
        raise ValueError("Shuffle identities require task, partition, line, plate, drug, and well.")
    if identities.is_empty() or identities.select(required).null_count().to_numpy().any():
        raise ValueError("Shuffle identities must be nonempty and complete.")
    if identities["task"].n_unique() != 1 or identities["well_id"].n_unique() != len(identities):
        raise ValueError("Shuffle identities require one task and unique populations.")
    task = identities["task"][0]
    records = []
    for group in identities.partition_by(GROUP_COLUMNS):
        row = group.row(0, named=True)
        drugs = sorted(group["drug"].unique().to_list())
        if len(drugs) < 2:
            continue
        # Omitting line from this stream synchronizes lines sharing a physical-well panel.
        stream = json.dumps([task, row["split"], row["plate"], drugs], separators=(",", ":"))
        rng = well_random_generator(settings.seed, stream, "mean_response_prediction_shuffle")
        for permutation in range(settings.permutations):
            for recipient, donor in zip(drugs, rng.permutation(drugs), strict=True):
                records.append(
                    {
                        "task": task,
                        "permutation": permutation,
                        **{name: row[name] for name in GROUP_COLUMNS},
                        "recipient_drug": recipient,
                        "donor_drug": donor,
                        "candidate_count": len(drugs),
                    }
                )
    schema = {
        "task": pl.String,
        "permutation": pl.Int64,
        **dict.fromkeys(GROUP_COLUMNS, pl.String),
        "recipient_drug": pl.String,
        "donor_drug": pl.String,
        "candidate_count": pl.Int64,
    }
    return pl.DataFrame(records, schema=schema).sort(
        "permutation", *GROUP_COLUMNS, "recipient_drug"
    )


def _mean_defined(values: np.ndarray, axis: int) -> np.ndarray:
    """Average finite metric entries without warning or filling wholly undefined groups.

    Args:
        values (np.ndarray): Metric values with NaN for undefined secondary scores.
        axis (int): Averaging axis.

    Returns:
        np.ndarray: Means, with NaN when no entries are defined.
    """
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(
        np.nansum(values, axis=axis), count, out=np.full(count.shape, np.nan), where=count > 0
    )


@validate_arguments
def score_prediction_shuffles(
    predicted: pl.DataFrame, observed: pl.DataFrame, mappings: pl.DataFrame
) -> dict[str, pl.DataFrame]:
    """Score frozen compound permutations using cached vector comparisons and fixed observations.

    Args:
        predicted (pl.DataFrame): Complete deterministic mean changes in well-profile format.
        observed (pl.DataFrame): Matching observed changes in well-profile format.
        mappings (pl.DataFrame): Frozen complete mappings from build_prediction_shuffle_mappings.

    Returns:
        dict[str, pl.DataFrame]: Per-permutation scores, their descriptive mean, and original
            scores on the same assessable populations. Singleton groups are excluded from
            all shuffled metrics; wholly unassessable inputs have null summaries.
    """
    profiles = _profiles(predicted, observed)
    genes = profiles.gene_ids
    required = [
        "task",
        "permutation",
        *GROUP_COLUMNS,
        "recipient_drug",
        "donor_drug",
        "candidate_count",
    ]
    if set(required) - set(mappings.columns):
        raise ValueError("Shuffle mappings lack their required axes.")
    observed = observed.sort("well_id").with_row_index("position")
    groups = observed.partition_by(GROUP_COLUMNS)
    expected_groups = {
        tuple(group.select(GROUP_COLUMNS).row(0))
        for group in groups
        if group["drug"].n_unique() > 1
    }
    if set(mappings.select(GROUP_COLUMNS).unique().iter_rows()) != expected_groups:
        raise ValueError("Shuffle mappings must cover exactly the assessable observed groups.")
    if mappings.is_empty():
        summary = (
            predicted.group_by("method", "split")
            .agg(pl.len().alias("populations"))
            .with_columns(
                *(pl.lit(None, dtype=pl.Float64).alias(name) for name in METRICS),
                pl.lit(0).alias("permutations"),
                pl.lit(False).alias("assessable"),
            )
            .sort("method", "split")
        )
        for name in ("rmse_defined", "pearson_defined", "ranked_populations"):
            summary = summary.with_columns(
                pl.lit(0).alias(f"{name}_min"), pl.lit(0).alias(f"{name}_max")
            )
        original = summary.select("method", "split", *METRICS).with_columns(
            pl.lit(0).alias("populations")
        )
        return {
            "permutations": summary.head(0)
            .drop("permutations")
            .with_columns(pl.lit(None, dtype=pl.Int64).alias("permutation")),
            "overall": summary,
            "original": original,
        }
    if mappings.select(required).null_count().to_numpy().any() or mappings["task"].n_unique() != 1:
        raise ValueError("Shuffle mappings must be complete and belong to one task.")
    if not mappings.schema["permutation"].is_integer():
        raise ValueError("Permutation indices must be integers.")
    permutations = sorted(mappings["permutation"].unique().to_list())
    if permutations != list(range(len(permutations))):
        raise ValueError("Permutation indices must be contiguous from zero.")
    donor_indices = {}
    panels = {}
    for group in groups:
        key = tuple(group.select(GROUP_COLUMNS).row(0))
        drugs = sorted(group["drug"].unique().to_list())
        if len(drugs) < 2:
            continue
        selected = mappings.filter(
            *(pl.col(name) == value for name, value in zip(GROUP_COLUMNS, key, strict=True))
        ).sort("permutation", "recipient_drug")
        if (
            selected["recipient_drug"].to_list() != drugs * len(permutations)
            or selected["permutation"].to_list() != np.repeat(permutations, len(drugs)).tolist()
            or selected["candidate_count"].to_list() != [len(drugs)] * len(selected)
        ):
            raise ValueError("Every shuffle must be a complete compound permutation.")
        donors = selected["donor_drug"].to_numpy().reshape(len(permutations), len(drugs))
        if not np.array_equal(np.sort(donors, axis=1), np.broadcast_to(drugs, donors.shape)):
            raise ValueError("Every shuffle must be a complete compound permutation.")
        indices = np.asarray([[drugs.index(drug) for drug in row] for row in donors])
        panel = (key[0], key[2], tuple(drugs))
        if panel in panels and not np.array_equal(panels[panel], indices):
            raise ValueError(
                "Lines sharing a physical-well panel require synchronized permutations."
            )
        panels[panel] = indices
        donor_indices[key] = indices
    records = []
    for predictions in predicted.sort("method", "well_id").partition_by("method"):
        method = predictions["method"][0]
        values = np.full((len(permutations), len(observed), 3), np.nan)
        for group in groups:
            key = tuple(group.select(GROUP_COLUMNS).row(0))
            if key not in donor_indices:
                continue
            drugs = sorted(group["drug"].unique().to_list())
            predicted_group = predictions.filter(
                *(pl.col(name) == value for name, value in zip(GROUP_COLUMNS, key, strict=True))
            )
            donors = []
            for drug in drugs:
                repeats = predicted_group.filter(pl.col("drug") == drug).select(genes).to_numpy()
                if not np.array_equal(repeats, np.broadcast_to(repeats[0], repeats.shape)):
                    raise ValueError(
                        "Repeated predictions must be identical within line, plate, and drug."
                    )
                donors.append(repeats[0])
            donors = np.stack(donors)
            candidates = (
                group.group_by("drug")
                .agg(pl.col(genes).mean())
                .sort("drug")
                .select(genes)
                .to_numpy()
            )
            ranks = _reciprocal_ranks(donors, candidates)
            own = np.asarray([drugs.index(drug) for drug in group["drug"]])
            truth = group.select(genes).to_numpy()
            cache = np.stack(
                [_profile_scores(np.broadcast_to(donor, truth.shape), truth) for donor in donors]
            )
            selected = donor_indices[key][:, own]
            values[:, group["position"].to_numpy(), :2] = cache[selected, np.arange(len(group))]
            values[:, group["position"].to_numpy(), 2] = ranks[selected, own]
        for split in observed["split"].unique().sort():
            split_rows = observed.filter(pl.col("split") == split)
            line_means = []
            for line in split_rows.partition_by("cell_line"):
                condition_means = [
                    _mean_defined(values[:, condition["position"].to_numpy()], 1)
                    for condition in line.partition_by(TREATMENT_COLUMNS)
                ]
                line_means.append(_mean_defined(np.stack(condition_means, axis=1), 1))
            overall = _mean_defined(np.stack(line_means, axis=1), 1)
            positions = split_rows["position"].to_numpy()
            defined = np.isfinite(values[:, positions]).sum(axis=1)
            for permutation, scores, counts in zip(permutations, overall, defined, strict=True):
                records.append(
                    {
                        "task": mappings["task"][0],
                        "method": method,
                        "split": split,
                        "permutation": permutation,
                        **dict(zip(METRICS, scores, strict=True)),
                        "populations": len(split_rows),
                        "rmse_defined": counts[0],
                        "pearson_defined": counts[1],
                        "ranked_populations": counts[2],
                    }
                )
    table = (
        pl.DataFrame(records)
        .with_columns(pl.col(METRICS).fill_nan(None))
        .sort("method", "split", "permutation")
    )
    summary = (
        table.group_by("task", "method", "split")
        .agg(
            pl.col(METRICS).mean(),
            pl.len().alias("permutations"),
            pl.col("populations").first(),
            *(
                expression
                for name in ("rmse_defined", "pearson_defined", "ranked_populations")
                for expression in (
                    pl.col(name).min().alias(f"{name}_min"),
                    pl.col(name).max().alias(f"{name}_max"),
                )
            ),
        )
        .with_columns((pl.col("rmse_defined_max") > 0).alias("assessable"))
        .sort("method", "split")
    )
    eligible = pl.concat([group for group in groups if group["drug"].n_unique() > 1]).drop(
        "position"
    )
    original = score_mean_change_predictions(
        predicted.join(eligible.select("well_id"), on="well_id", how="semi"), eligible
    )["overall"]
    return {"permutations": table, "overall": summary, "original": original}


@validate_arguments
def compare_mean_response_scores(
    wells: pl.DataFrame, contrasts: pl.DataFrame, population_metadata: pl.DataFrame
) -> dict[str, pl.DataFrame]:
    """Report paired improvements and descriptive groups on common defined populations.

    Args:
        wells (pl.DataFrame): Population scores returned by score_mean_change_predictions.
        contrasts (pl.DataFrame): Unique contrast, reference_method, and model_method rows.
        population_metadata (pl.DataFrame): Unique well_id, sample, and related_group rows.

    Returns:
        dict[str, pl.DataFrame]: Paired population, condition, group, and overall tables.
            Positive improvements favor the model for every metric; no intervals are fitted.
    """
    aggregate_equal_line_scores(wells)
    required = {"contrast", "reference_method", "model_method"}
    if required - set(contrasts.columns) or contrasts.is_empty():
        raise ValueError("Contrasts require names and both method identities.")
    if contrasts.select(sorted(required)).null_count().to_numpy().any() or contrasts[
        "contrast"
    ].n_unique() != len(contrasts):
        raise ValueError("Contrasts require complete unique names.")
    if {"well_id", "sample", "related_group"} - set(population_metadata.columns):
        raise ValueError("Population metadata require well_id, sample, and related_group.")
    metadata = population_metadata.select("well_id", "sample", "related_group")
    if (
        metadata["well_id"].n_unique() != len(metadata)
        or metadata.null_count().to_numpy().any()
        or set(metadata["well_id"]) != set(wells["well_id"])
    ):
        raise ValueError("Reporting metadata must align exactly with the scored populations.")
    rows = []
    for contrast in contrasts.iter_rows(named=True):
        reference = wells.filter(pl.col("method") == contrast["reference_method"]).sort("well_id")
        model = wells.filter(pl.col("method") == contrast["model_method"]).sort("well_id")
        if reference.is_empty() or not reference.select(WELL_COLUMNS).equals(
            model.select(WELL_COLUMNS)
        ):
            raise ValueError("Paired methods require identical population identities and metadata.")
        for source, metric, direction in (
            ("rmse", "rmse", -1),
            ("pearson", "pearson", 1),
            ("reciprocal_rank", "mrr", 1),
        ):
            rows.append(
                reference.select(WELL_COLUMNS).with_columns(
                    *(pl.lit(contrast[name]).alias(name) for name in sorted(required)),
                    pl.lit(metric).alias("metric"),
                    reference[source].alias("reference_value"),
                    model[source].alias("model_value"),
                    (direction * (model[source] - reference[source])).alias("improvement"),
                )
            )
    paired = pl.concat(rows).join(metadata, on="well_id", validate="m:1")
    if (
        paired.group_by("cell_line").agg(pl.col("related_group").n_unique())["related_group"].max()
        != 1
    ):
        raise ValueError("Each cell line must have exactly one related-origin group.")
    base = ["contrast", "reference_method", "model_method", "split", "metric"]
    conditions = paired.group_by(*base, "cell_line", "related_group", *TREATMENT_COLUMNS).agg(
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
        "line_compounds": conditions.sort(*base, "cell_line", *TREATMENT_COLUMNS),
        "groups": groups.sort(*base, "group_type", "group_id"),
        "overall": overall.sort(base),
    }
