"""Read frozen Tahoe predictions and write signed-response diagnostics without refitting."""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from graphperturb.data_loaders.drug_response import load_prepared_mean_response
from graphperturb.data_loaders.wells import WELL_COLUMNS, build_well_mean_frame
from graphperturb.metrics.tahoe_response_diagnostics import (
    METRICS,
    MeanResponseDiagnosticInputs,
    MeanResponseDiagnosticSettings,
    TargetDistanceInputs,
    _complete_mean,
    _fresh_parent_scores,
    _interval,
    _source_factors,
    aggregate_response_diagnostics,
    observed_across_plate_profiles,
    score_discrimination_shuffles,
    score_response_diagnostics,
    summarize_fresh_diagnostics,
    summarize_repeated_diagnostics,
    target_neighbour_distances,
)
from graphperturb.utils.artifacts import compute_file_sha256, write_json
from graphperturb.utils.configuration_io import read_configuration
from graphperturb.utils.validation import validate_arguments


def read_diagnostic_inputs(path: Path) -> MeanResponseDiagnosticInputs:
    """Resolve exact saved-prediction locations beside an explicit inputs YAML.

    Args:
        path (Path): YAML enumerating every saved panel and fixed graph binding.

    Returns:
        MeanResponseDiagnosticInputs: Validated absolute file and directory bindings.
    """
    path = path.expanduser().resolve()
    values = read_configuration(path)
    for group, fields in (
        ("sources", ("predictions", "observed", "shuffle_mappings", "metadata")),
        ("target_distances", ("graph", "compounds", "fitting_rows")),
    ):
        for record in values[group]:
            for field in fields:
                if record[field] is not None:
                    location = Path(record[field]).expanduser()
                    record[field] = (
                        location if location.is_absolute() else path.parent / location
                    ).resolve()
    return MeanResponseDiagnosticInputs.model_validate(values)


def _run_target_diagnostic(
    inputs: TargetDistanceInputs, wells: pl.DataFrame, output: Path, hashes: dict[str, str]
) -> dict:
    """Join fixed graph-versus-ridge effects to frozen target-distance metadata.

    Args:
        inputs (TargetDistanceInputs): Exact graph, compound eligibility and scored source bindings.
        wells (pl.DataFrame): Already scored saved-prediction panels.
        output (Path): Existing fresh output directory.
        hashes (dict[str, str]): Source identity mapping extended with graph and annotation files.

    Returns:
        dict: Descriptive unit-level associations with explicit missingness and support.
    """
    for path in (
        inputs.graph / "manifest.json",
        inputs.graph / "graph.npz",
        inputs.compounds,
        inputs.fitting_rows,
    ):
        hashes[str(path)] = compute_file_sha256(path)
    manifest = json.loads((inputs.graph / "manifest.json").read_text())
    compounds = pl.read_csv(inputs.compounds)
    selected = wells.filter(pl.col("source").is_in(inputs.source_names))
    if set(selected["task"].unique()) != {"unseen_compound"}:
        raise ValueError("Target-distance analysis requires unseen-compound predictions only.")
    fitting = sorted(
        pl.read_parquet(inputs.fitting_rows)
        .filter(pl.col("split") == "fitting")["drug"]
        .unique()
        .to_list()
    )
    query = sorted(selected["drug"].unique().to_list())
    with np.load(inputs.graph / "graph.npz", allow_pickle=False) as arrays:
        distances = target_neighbour_distances(
            manifest["symbols"],
            arrays["edge_index"],
            manifest["drug_ids"],
            arrays["drug_targets"],
            fitting,
            query,
            compounds,
        )
    unit_scores = selected.group_by("source", "method", "drug", "cell_line").agg(
        pl.col(METRICS).mean()
    )
    per_model = unit_scores.group_by("source", "method", "drug").agg(pl.col(METRICS).mean())
    means = per_model.group_by("method", "drug").agg(pl.col(METRICS).mean())
    reference = means.filter(pl.col("method") == inputs.reference_method).drop("method")
    model = means.filter(pl.col("method") == inputs.model_method).drop("method")
    if sorted(reference["drug"].to_list()) != query or sorted(model["drug"].to_list()) != query:
        raise ValueError("The fixed graph and ridge comparison must cover every query compound.")
    effects = [
        (
            (pl.col(metric + "_model") - pl.col(metric)) * (-1 if metric in ("rmse", "mse") else 1)
        ).alias(f"{metric}_gain")
        for metric in METRICS
    ]
    paired = (
        reference.join(model, on="drug", suffix="_model", validate="1:1")
        .select("drug", *effects)
        .join(distances, on="drug", validate="1:1")
    )
    paired.write_parquet(output / f"{inputs.name}_target_distance.parquet")
    per_model.write_parquet(output / f"{inputs.name}_target_distance_model_scores.parquet")
    associations = []
    for predictor in (
        "nearest_training_target_distance",
        "mapped_targets",
        "target_connected_fraction",
    ):
        for metric in ("rmse", "discrimination"):
            frame = paired.select(predictor, f"{metric}_gain").drop_nulls()
            x, y = frame[predictor].to_numpy(), frame[f"{metric}_gain"].to_numpy()
            correlation = (
                float(spearmanr(x, y).statistic)
                if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0
                else None
            )
            associations.append(
                {
                    "predictor": predictor,
                    "metric": metric,
                    "compounds": len(frame),
                    "spearman": correlation,
                }
            )
    return {
        "name": inputs.name,
        "graph_model": inputs.model_method,
        "reference": inputs.reference_method,
        "compounds": len(paired),
        "statuses": paired.group_by("status").len().to_dicts(),
        "associations": associations,
        "units": paired.to_dicts(),
        "interpretation": (
            "Exploratory association on inspected compounds; fixed seeds/control assignments "
            "averaged as scores, not prediction ensembles. Undirected union of retained biological "
            "relations; disconnected and missing annotations remain explicit. No causal "
            "attribution "
            "or uncertainty calibration."
        ),
    }


def run_mean_response_diagnostics(
    inputs: MeanResponseDiagnosticInputs, settings: MeanResponseDiagnosticSettings, output: Path
) -> dict:
    """Rescore explicitly bound saved panels and preserve settings and source identities.

    Args:
        inputs (MeanResponseDiagnosticInputs): Exact saved prediction and diagnostic sources.
        settings (MeanResponseDiagnosticSettings): Explicit metric and uncertainty controls.
        output (Path): Fresh output directory.

    Returns:
        dict: Completed diagnostic summary with source checksums and elapsed time.
    """
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    all_wells, all_overall, all_shuffles, hashes = [], [], [], {}
    output.mkdir(parents=True)
    for source in inputs.sources:
        for path in (source.predictions, source.observed, source.shuffle_mappings, source.metadata):
            if path is not None:
                hashes[str(path)] = compute_file_sha256(path)
        predicted, observed = pl.read_parquet(source.predictions), pl.read_parquet(source.observed)
        if source.method is not None:
            if predicted["method"].n_unique() != 1:
                raise ValueError("A fresh source binds exactly one fitted model or reference.")
            predicted = predicted.with_columns(pl.lit(source.method).alias("method"))
        wells = score_response_diagnostics(predicted, observed, settings)
        wells = wells.with_columns((pl.col("candidate_count") > 1).alias("ranking_eligible"))
        if source.eligible_ranking_lines is not None:
            if set(source.eligible_ranking_lines) - set(wells["cell_line"].unique()):
                raise ValueError("Frozen ranking-eligible lines must all be represented.")
            wells = wells.with_columns(
                pl.when(pl.col("cell_line").is_in(source.eligible_ranking_lines))
                .then(pl.col("discrimination"))
                .otherwise(None)
                .alias("discrimination"),
                (
                    pl.col("ranking_eligible")
                    & pl.col("cell_line").is_in(source.eligible_ranking_lines)
                ).alias("ranking_eligible"),
            )
        if source.metadata is not None:
            metadata = pl.read_parquet(source.metadata)
            wells = wells.join(
                metadata.select("well_id", "chemical_parent_id"),
                on="well_id",
                how="left",
                validate="m:1",
            )
            if wells["chemical_parent_id"].null_count():
                raise ValueError("Fresh parent identities must cover every scored population.")
        wells = wells.with_columns(_source_factors(source))
        tables = aggregate_response_diagnostics(wells, ["source", "method", "split"])
        if source.cohort == "fresh":
            parents = _fresh_parent_scores(wells).with_columns(
                pl.lit(source.name).alias("source"), pl.lit("outer").alias("split")
            )
            tables["parents"] = parents
            tables["overall"] = parents.group_by("source", "method", "split").agg(
                *(_complete_mean(metric) for metric in METRICS), pl.len().alias("parents")
            )
        destination = output / source.name
        destination.mkdir(parents=True)
        wells.write_parquet(destination / "wells.parquet")
        for name, frame in tables.items():
            frame.write_parquet(destination / f"{name}.parquet")
        all_wells.append(wells)
        all_overall.append(tables["overall"].with_columns(_source_factors(source)))
        if source.shuffle_mappings is not None:
            if source.eligible_ranking_lines is not None:
                raise ValueError("Restricted fresh ranking panels have no frozen shuffle contract.")
            shuffles = score_discrimination_shuffles(
                predicted, observed, pl.read_parquet(source.shuffle_mappings)
            )
            shuffles = shuffles.with_columns(_source_factors(source))
            shuffles.write_parquet(destination / "shuffle_permutations.parquet")
            all_shuffles.append(shuffles)
    wells = pl.concat(all_wells, how="diagonal_relaxed")
    overall = pl.concat(all_overall, how="diagonal_relaxed")
    shuffles = pl.concat(all_shuffles, how="diagonal_relaxed") if all_shuffles else pl.DataFrame()
    overall.write_parquet(output / "overall.parquet")
    repeated = overall.filter(pl.col("cohort") == "repeated")
    fresh = wells.filter(pl.col("cohort") == "fresh")
    fresh_report = {}
    if not fresh.is_empty():
        fresh_report, parents = summarize_fresh_diagnostics(fresh, settings)
        parents.write_parquet(output / "fresh_parent_scores.parquet")
    target_reports = [
        _run_target_diagnostic(item, wells, output, hashes) for item in inputs.target_distances
    ]
    summary = {
        "schema_version": "saved_mean_response_diagnostics_1",
        "complete": True,
        "settings": settings.model_dump(mode="json"),
        "inputs": inputs.model_dump(mode="json"),
        "sha256": hashes,
        "repeated": summarize_repeated_diagnostics(repeated, shuffles, wells, settings)
        if not repeated.is_empty()
        else {},
        "fresh": fresh_report,
        "target_distances": target_reports,
        "metric_definition": {
            "discrimination": "(candidate_count - average_exact_tie_L1_rank)/(candidate_count-1)",
            "candidate_panel": (
                "Saved split, cell line and plate; observations averaged within treatment."
            ),
            "response_overlap": (
                "Absolute-change top-k intersection/k; stable saved-gene-order tie breaks; not DE."
            ),
            "response_direction": (
                "Sign agreement on observed absolute-change top-k; zero has sign zero."
            ),
            "response_spearman": (
                "Signed-change Spearman on observed absolute-change top-k; constants undefined."
            ),
            "specificity": (
                "Intact minus mean frozen-permutation discrimination; same candidate panels."
            ),
        },
        "limitations": (
            "Previously inspected panels; conditional partition intervals, not biological "
            "replication. No fitting or cell-level DE inference."
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(output / "summary.json", summary)
    return summary


@validate_arguments
def prepare_observed_responses(prepared: Path, output: Path) -> dict:
    """Expose already released signed query means without loading models or resampling controls.

    Args:
        prepared (Path): Saved query data directory with its original checksum manifest.
        output (Path): Fresh destination for outer observation and metadata tables.

    Returns:
        dict: Original source identity, exported axes and file hashes.
    """
    if output.exists():
        raise FileExistsError(output)
    data = load_prepared_mean_response(prepared)
    if data.outer_response_status != "included" or "outer_release" not in data.source_identity:
        raise ValueError("Observation export requires an already released query artifact.")
    indices = np.flatnonzero(data.rows["split"].to_numpy() == "outer")
    if not len(indices):
        raise ValueError("The saved released query contains no outer populations.")
    metadata = data.rows[indices.tolist()]
    observed = build_well_mean_frame(
        metadata.select(WELL_COLUMNS).to_dicts(), data.target_change[indices], data.output_gene_ids
    )
    output.mkdir(parents=True)
    observed.write_parquet(output / "observed.parquet")
    metadata.write_parquet(output / "population_metadata.parquet")
    report = {
        "prepared": str(prepared),
        "manifest_sha256": compute_file_sha256(prepared / "manifest.json"),
        "source_identity": data.source_identity,
        "populations": len(indices),
        "genes": data.output_gene_ids,
        "sha256": {
            name: compute_file_sha256(output / name)
            for name in ("observed.parquet", "population_metadata.parquet")
        },
    }
    write_json(output / "summary.json", report)
    return report


def run_across_plate_discrimination(
    inputs: MeanResponseDiagnosticInputs, settings: MeanResponseDiagnosticSettings, output: Path
) -> dict:
    """Describe empirical across-plate discrimination using previously frozen permutations.

    Args:
        inputs (MeanResponseDiagnosticInputs): Explicit complete repeated-panel source bindings.
        settings (MeanResponseDiagnosticSettings): Metric definitions and partition intervals.
        output (Path): Fresh result destination, separate from fitted-predictor rescoring.

    Returns:
        dict: Conditional repeated-panel estimates, both directions and fixed source identities.
    """
    if output.exists():
        raise FileExistsError(output)
    if any(source.cohort != "repeated" for source in inputs.sources):
        raise ValueError("Across-plate diagnostics require repeated two-plate panels only.")
    output.mkdir(parents=True)
    records, direction_records, hashes = [], [], {}
    started = time.perf_counter()
    for source in inputs.sources:
        observed = pl.read_parquet(source.observed)
        mappings = pl.read_parquet(source.shuffle_mappings)
        for path in (source.observed, source.shuffle_mappings):
            hashes[str(path)] = compute_file_sha256(path)
        profiles = observed_across_plate_profiles(observed)
        scores = score_response_diagnostics(profiles, observed, settings)
        if scores["discrimination"].null_count():
            raise ValueError("Every declared empirical candidate panel must be assessable.")
        intact = aggregate_response_diagnostics(scores, ["method", "split"])["overall"][
            "discrimination"
        ][0]
        shuffled = score_discrimination_shuffles(profiles, observed, mappings)
        shuffle_mean = shuffled["discrimination"].mean()
        if not np.allclose(shuffled["intact_discrimination"].to_numpy(), intact, atol=1e-12):
            raise ValueError("Empirical intact and shuffled scores must retain identical support.")
        record = {
            "task": source.task,
            "repetition": source.repetition,
            "intact_discrimination": intact,
            "shuffled_discrimination": shuffle_mean,
            "specificity": intact - shuffle_mean,
            "populations": len(scores),
        }
        records.append(record)
        destination = output / source.name
        destination.mkdir(parents=True)
        scores.write_parquet(destination / "wells.parquet")
        shuffled.write_parquet(destination / "shuffle_permutations.parquet")
        plates = sorted(observed["plate"].unique().to_list())
        for target_plate in plates:
            frame = scores.filter(pl.col("plate") == target_plate)
            direction = aggregate_response_diagnostics(frame, ["method", "split"])["overall"]
            direction_records.append(
                {
                    "task": source.task,
                    "repetition": source.repetition,
                    "source_plate": next(p for p in plates if p != target_plate),
                    "target_plate": target_plate,
                    "populations": len(frame),
                    "discrimination": direction["discrimination"][0],
                }
            )
    raw = pl.DataFrame(records)
    directions = pl.DataFrame(direction_records)
    raw.write_parquet(output / "repetitions.parquet")
    directions.write_parquet(output / "directions.parquet")
    tasks = {}
    for group in raw.partition_by("task"):
        group = group.sort("repetition")
        if (
            group["repetition"].n_unique() != settings.expected_repetitions
            or len(group) != settings.expected_repetitions
        ):
            raise ValueError(
                "Empirical summaries require every fixed repeated partition exactly once."
            )
        tasks[group["task"][0]] = {
            metric: _interval(group[metric].to_numpy(), settings)
            for metric in ("intact_discrimination", "shuffled_discrimination", "specificity")
        }
    report = {
        "schema_version": "observed_across_plate_discrimination_1",
        "complete": True,
        "tasks": tasks,
        "sha256": hashes,
        "settings": settings.model_dump(mode="json"),
        "directions": direction_records,
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": (
            "Observed-response identity diagnostic, not a fitted predictor or noise ceiling. "
            "Each source observation already subtracts its own matched plate control. "
            "Equal source wells; complete target-plate candidates; signed L1 average-tie "
            "normalized ranks; both directions and original frozen shuffles. Conditional "
            "partition intervals do not establish biological or plate-population inference."
        ),
    }
    write_json(output / "summary.json", report)
    return report
