"""Matched control-well and source-plate preparation operations."""

from collections import Counter

import numpy as np
import polars as pl

from graphperturb.data_loaders.drug_response import PreparedMeanResponseData, _weighted_center_scale

TASKS = ("unseen_compound", "unseen_line")


def design_metadata(
    populations: pl.DataFrame,
    selection: pl.DataFrame,
    query: pl.DataFrame,
    task: str,
    depth: int,
    source_plate: str | None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Freeze biological exclusions and exact cell identities for a comparison.

    Args:
        populations (pl.DataFrame): Original repeated-partition biological memberships.
        selection (pl.DataFrame): Original ranked extracted cell identities.
        query (pl.DataFrame): Frozen control-cell identities, with original sample ranks.
        task (str): Held chemical-parent or related-origin axis.
        depth (int): Equal treated and per-well control cell budget.
        source_plate (str | None): Sole fitting/validation plate, or both plates.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame]: Eligible population rows and exact selected IDs.
    """
    if task not in TASKS or depth < 1:
        raise ValueError("Declare a supported biological task and positive cell budget.")
    role = f"{task}_split"
    group = "chemical_parent_id" if task == "unseen_compound" else "related_group"
    if populations.group_by(group).agg(pl.col(role).n_unique()).filter(pl.col(role) != 1).height:
        raise ValueError("A biological group crosses original fitting/held partitions.")
    rows = populations.with_columns(pl.col(role).alias("split"))
    if source_plate is not None:
        if source_plate not in set(rows["plate"]):
            raise ValueError("Source plate is absent.")
        rows = rows.filter((pl.col("plate") == source_plate) | (pl.col("split") == "outer"))
    rows = rows.with_columns(
        pl.col("stored_treated_cells").alias("cells"),
        pl.format("{}|{}", "sample", "cell_line").alias("well_id"),
        pl.lit(24.0).alias("exposure_hours"),
        pl.when(pl.col("split") != "outer")
        .then(pl.lit("development"))
        .when(pl.lit(source_plate is None))
        .then(pl.lit("both_plates"))
        .when(pl.col("plate") == (source_plate or ""))
        .then(pl.lit("source_plate_held"))
        .otherwise(pl.lit("target_plate_held"))
        .alias("evaluation_domain"),
    ).sort("cell_line", "drug", "plate", "sample")
    if rows["cells"].min() < depth:
        raise ValueError("Equal cell budget exceeds retained treated availability.")
    keys = ["cell_line", "plate", "sample"]
    columns = ["BARCODE_SUB_LIB_ID", *keys, "nested_rank", "split"]
    treated = (
        selection.join(rows.select(*keys, "split"), on=keys, how="inner", validate="m:1")
        .filter(pl.col("sample_rank") <= depth)
        .with_columns(pl.col("sample_rank").cast(pl.Int64).alias("nested_rank"))
        .select(columns)
    )
    controls = (
        query.join(rows.select("cell_line", "plate").unique(), on=["cell_line", "plate"])
        .filter(pl.col("sample_rank") <= depth)
        .with_columns(
            pl.col("sample_rank").cast(pl.Int64).alias("nested_rank"),
            pl.lit("control").alias("split"),
        )
        .select(columns)
    )
    for frame in (treated, controls):
        counts = frame.group_by(keys).len()["len"]
        if len(counts) == 0 or set(counts) != {depth}:
            raise ValueError("Frozen identities do not cover every exact cell budget.")
    if treated.select(keys).n_unique() != rows.height:
        raise ValueError("A treated population is missing its retained cells.")
    if (
        controls.group_by("cell_line", "plate")
        .agg(pl.col("sample").n_unique())
        .filter(pl.col("sample") != 2)
        .height
    ):
        raise ValueError("Each context requires exactly two retained physical control wells.")
    selected = pl.concat([treated, controls]).sort("BARCODE_SUB_LIB_ID")
    if selected["BARCODE_SUB_LIB_ID"].n_unique() != selected.height:
        raise ValueError("Treated and control selections overlap or duplicate identities.")
    return rows, selected


def combine_controls(
    first: PreparedMeanResponseData,
    reverse: PreparedMeanResponseData,
    mode: str,
) -> PreparedMeanResponseData:
    """Build matched same-well or pooled controls from two independently prepared roles.

    Args:
        first (PreparedMeanResponseData): State A and target-reference B data.
        reverse (PreparedMeanResponseData): State B and target-reference A data.
        mode (str): Same-reference-well state, or equal-cell pooled controls.

    Returns:
        PreparedMeanResponseData: Validated data with training-only recomputed state scales.
    """
    if mode not in {"coupled", "pooled"}:
        raise ValueError("Control combination must be coupled or pooled.")
    if (
        first.gene_ids != reverse.gene_ids
        or first.output_gene_ids != reverse.output_gene_ids
        or not first.rows.equals(reverse.rows)
        or not np.array_equal(first.treated_mean, reverse.treated_mean)
        or not np.array_equal(first.target_control_mean, reverse.control_mean)
        or not np.array_equal(reverse.target_control_mean, first.control_mean)
    ):
        raise ValueError(
            "Control reversals must retain identical cells/genes/rows and exchange wells."
        )
    values = dict(first.__dict__)
    contexts = first.contexts
    if mode == "coupled":
        mean, spread = reverse.control_mean.copy(), reverse.control_spread.copy()
        contexts = contexts.with_columns(
            pl.col("target_reference_sample").alias("state_input_sample")
        )
        settings = first.settings
    else:
        mean = (first.control_mean + reverse.control_mean) / 2
        second = (
            first.control_spread**2
            + first.control_mean**2
            + reverse.control_spread**2
            + reverse.control_mean**2
        ) / 2
        spread = np.sqrt(np.maximum(second - mean**2, 0))
        contexts = contexts.with_columns(
            pl.concat_str("state_input_sample", "target_reference_sample", separator="+").alias(
                "state_input_sample"
            )
        ).with_columns(pl.col("state_input_sample").alias("target_reference_sample"))
        settings = first.settings.model_copy(update={"control_wells_per_context": 2})
    fitting_contexts = set(first.rows.filter(pl.col("split") == "fitting")["context_index"])
    counts = Counter(
        row["cell_line"]
        for row in contexts.iter_rows(named=True)
        if row["context_index"] in fitting_contexts
    )
    weights = np.asarray(
        [
            1 / (len(counts) * counts[row["cell_line"]])
            if row["context_index"] in fitting_contexts
            else 0.0
            for row in contexts.iter_rows(named=True)
        ]
    )
    center, scale = _weighted_center_scale(mean, weights, settings.minimum_scale)
    spread_center, spread_scale = _weighted_center_scale(spread, weights, settings.minimum_scale)
    outputs = [first.gene_ids.index(gene) for gene in first.output_gene_ids]
    target = first.treated_mean - mean[first.rows["context_index"].to_numpy()][:, outputs]
    target_center, target_scale = _weighted_center_scale(
        target, first.fitting_weights, settings.minimum_scale
    )
    values.update(
        settings=settings,
        contexts=contexts,
        control_mean=mean,
        control_spread=spread,
        target_control_mean=None,
        target_change=target,
        control_mean_center=center,
        control_mean_scale=scale,
        control_spread_center=spread_center,
        control_spread_scale=spread_scale,
        target_center=target_center,
        target_scale=target_scale,
        source_identity={
            **first.source_identity,
            "control_mode": mode,
            "state_reference_relation": "same sampled cells",
            "paired_roles": True,
        },
    )
    result = PreparedMeanResponseData.model_validate(values)
    if mode == "coupled" and not np.array_equal(result.target_change, first.target_change):
        raise ValueError("Coupled and independent arms must have byte-identical target changes.")
    return result
