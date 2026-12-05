"""Build frozen-repetition uncertainty and observed-response diagnostics from saved outputs."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from graphperturb.data_loaders.splits import verify_mean_response_repetitions
from graphperturb.metrics.repeated_holdouts import (
    MeanResponseRepetitionSummarySettings,
    score_across_plate_retrieval,
    summarize_mean_response_repetitions,
)
from graphperturb.utils.artifacts import compute_file_sha256, write_json
from graphperturb.workflows.drug_response_scoring import (
    TASKS,
    verify_mean_response_repetition_choices,
)


def summarize(root: Path, output: Path) -> None:
    """Summarize all frozen scores with independent-holdout uncertainty.

    Args:
        root (Path): Completed repeated-comparison run.
        output (Path): Fresh destination for summary tables.

    Returns:
        None: Save the complete score and uncertainty report.
    """
    if output.exists():
        raise FileExistsError(output)
    design_path = root / "design/manifest.json"
    design = verify_mean_response_repetitions(design_path)
    release_path = root / "choices/global_release.json"
    release = verify_mean_response_repetition_choices(release_path)
    if release["design_sha256"] != compute_file_sha256(design_path):
        raise ValueError("Saved scores must retain the exact globally released design.")
    settings_path = root / "analysis_settings.json"
    settings = MeanResponseRepetitionSummarySettings.model_validate_json(settings_path.read_text())
    if settings.expected_repetitions != design["settings"]["repetitions"]:
        raise ValueError("The analysis must contain the complete planned repetition matrix.")
    reports, diagnostics, evidence = {}, {}, {}
    for entry in design["repetitions"]:
        name = entry["directory"]
        folder = root / "evaluation" / name
        report_path = folder / "summary.json"
        report = json.loads(report_path.read_text())
        if report["choices_sha256"] != release["choices"][name]["sha256"]:
            raise ValueError(f"Saved report differs from the common release: {name}")
        if report["optimization_seed"] != entry["seeds"]["optimization"]["seed"]:
            raise ValueError(f"Saved report uses a different optimization seed: {name}")
        if datetime.fromisoformat(report["started_at_utc"]) < datetime.fromisoformat(
            release["frozen_at_utc"]
        ):
            raise ValueError("Outer scoring started before the all-repetition release.")
        evidence[str(report_path.relative_to(root))] = compute_file_sha256(report_path)
        diagnostics[name] = {}
        for task in TASKS:
            if report["shuffle_settings"][task] != {
                "permutations": design["settings"]["prediction_permutations"],
                "seed": entry["seeds"]["prediction_permutations"][task]["seed"],
            }:
                raise ValueError(f"Saved shuffles differ from their frozen stream: {name}/{task}")
            directory = folder / task
            result = score_across_plate_retrieval(
                pl.read_parquet(directory / "observed.parquet"),
                pl.read_parquet(directory / "shuffle_mappings.parquet"),
                shuffle_range_level=settings.confidence_level,
            )
            destination = output / "diagnostics" / name / task
            destination.mkdir(parents=True, exist_ok=False)
            for table_name, frame in result.items():
                if isinstance(frame, pl.DataFrame):
                    frame.write_parquet(destination / f"{table_name}.parquet")
            write_json(destination / "summary.json", result["summary"])
            diagnostics[name][task] = result["summary"]
            permutations = pl.read_parquet(directory / "shuffle_permutations.parquet")
            ranges = []
            for method in sorted(permutations["method"].unique()):
                values = permutations.filter(pl.col("method") == method)["mrr"].to_numpy()
                if (
                    len(values) != design["settings"]["prediction_permutations"]
                    or not np.isfinite(values).all()
                ):
                    raise ValueError("Supporting shuffle ranges require all frozen draws.")
                lower, upper = np.quantile(
                    values,
                    [(1 - settings.confidence_level) / 2, (1 + settings.confidence_level) / 2],
                )
                ranges.append(
                    {
                        "method": method,
                        "level": settings.confidence_level,
                        "lower": float(lower),
                        "upper": float(upper),
                        "permutations": len(values),
                        "interpretation": (
                            "Conditional permutation variability, not a confidence interval."
                        ),
                    }
                )
            report["tasks"][task]["shuffle_mrr_ranges"] = ranges
            for filename in (
                "observed.parquet",
                "shuffle_mappings.parquet",
                "shuffle_permutations.parquet",
            ):
                path = directory / filename
                evidence[str(path.relative_to(root))] = compute_file_sha256(path)
        reports[name] = report
        print(json.dumps({"event": "diagnostic_completed", "repetition": name}), flush=True)
    result = summarize_mean_response_repetitions(reports, diagnostics, settings)
    for task in TASKS:
        result["tasks"][task]["outer_selection_frequencies"] = [
            row for row in design["coverage"] if row["task"] == task
        ]
    result["provenance"] = {
        "global_release_sha256": compute_file_sha256(release_path),
        "design_sha256": compute_file_sha256(design_path),
        "analysis_settings_sha256": compute_file_sha256(settings_path),
        "source_artifact_sha256": evidence,
    }
    write_json(output / "summary.json", result)
    print(json.dumps({"event": "summary_completed", "repetitions": len(reports)}), flush=True)
