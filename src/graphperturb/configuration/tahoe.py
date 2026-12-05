"""Compact Tahoe fitting, extraction and saved-prediction analysis settings."""

import json
from pathlib import Path
from typing import Annotated

from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt

from graphperturb.training.mean_response import MeanResponseFitSettings
from graphperturb.utils.paths import PROJECT_ROOT, REPOSITORY_DATA_DIR, RUNS_DIR
from graphperturb.utils.validation import StrictModel


class FittingOptions(StrictModel):
    """Expose the model and optimization choices shared by Tahoe comparisons."""

    seed: NonNegativeInt = 42
    repeats: PositiveInt = 1
    steps: PositiveInt = 10000
    learning_rate: PositiveFloat = 0.001
    weight_decay: Annotated[float, Field(ge=0)] = 0.0001
    batch_size: PositiveInt = 64
    graph_hidden_dim: PositiveInt = 32
    response_hidden_dim: PositiveInt = 512
    output_genes: PositiveInt = 2000
    confidence_level: Annotated[float, Field(gt=0, lt=1)] = 0.95


class OptimizationOptions(FittingOptions):
    """Vary rates and regularization against the same validation-only inputs."""

    learning_rates: list[PositiveFloat] = Field(default_factory=lambda: [0.001, 0.0001])
    weight_decays: list[Annotated[float, Field(ge=0)]] = Field(
        default_factory=lambda: [0.0001, 0.01]
    )
    methods: list[str] = Field(default_factory=lambda: ["mlp", "mlp_annotations"])


class ExtractionOptions(StrictModel):
    """Keep local storage and resource budgets independent of frozen cohort identity."""

    data_root: str = str(REPOSITORY_DATA_DIR)
    workers: PositiveInt = 8
    development_byte_cap: PositiveInt = 64424509440
    additional_byte_cap: PositiveInt = 17179869184
    partition_batch_size: PositiveInt = 4096


class DiagnosticOptions(StrictModel):
    """Choose saved-repetition support and resampling precision explicitly."""

    seed: NonNegativeInt = 42
    repeats: PositiveInt = 1
    top_genes: Annotated[int, Field(ge=2)] = 50
    confidence_level: Annotated[float, Field(gt=0, lt=1)] = 0.95
    bootstrap_draws: PositiveInt = 10000


def preparation_settings(output_genes: int = 2000) -> dict:
    """Return the shared Tahoe preparation and annotation recipe."""
    return {
        "exposure_hours": 24.0,
        "preparation": {
            "output_genes": output_genes, "normalization_total": 10000.0,
            "minimum_scale": 0.001, "batch_size": 4096, "query_cells_per_well": 128,
            "control_wells_per_context": 2, "excluded_treated_drugs": [],
        },
        "network_audit": {
            "network": {
                "datasets": ["omnipath"], "organism": 9606, "min_curation_effort": 0,
                "conflict_rule": "consensus", "keep_self_loops": False,
            },
            "target_delimiter": ",",
        },
        "graph": {"node_budget": 2500, "connector_hops": 1},
        "fingerprints": {"bits": 1024, "radius": 2},
        "rewire": {"seed": 101, "attempts_per_edge": 10},
    }


def fitting_settings(options: FittingOptions) -> dict:
    """Apply compact model overrides to the single typed fitting recipe."""
    return MeanResponseFitSettings.model_validate({
        "seed": options.seed,
        "steps": options.steps,
        "validation_every": min(100, options.steps),
        "learning_rate": options.learning_rate,
        "weight_decay": options.weight_decay,
        "batch_size": options.batch_size,
        "mlp": {"hidden_dim": options.response_hidden_dim},
        "graph": {
            "response_hidden_dim": options.response_hidden_dim,
            "graph": {
                "hidden": options.graph_hidden_dim, "layers": 2, "context_dim": 32,
                "propagation": "biological",
            },
        },
    }).model_dump(mode="json")


def _benchmark(options: FittingOptions) -> dict:
    """Select a fixed prefix of the released holdouts, keeping split seeds immutable."""
    cohort = REPOSITORY_DATA_DIR / "drug_response"
    frozen = cohort / "repeated_holdouts.json"
    repetitions = json.loads(frozen.read_text())["settings"]
    count = options.repeats
    if count > repetitions["repetitions"]:
        raise ValueError("Requested more holdouts than the committed frozen design contains.")
    repetitions = {
        **repetitions, "repetitions": count,
        "optimization_seed": options.seed,
    }
    return {
        "runtime": {"device": "auto", "output_root": str(RUNS_DIR)},
        "paths": {
            "original_design": str(cohort), "frozen_design": str(frozen),
            "membership_cache": str(REPOSITORY_DATA_DIR / "prepared/benchmark_splits"),
            "prepared": str(REPOSITORY_DATA_DIR / "prepared/repeated_holdouts"),
            "extraction": str(REPOSITORY_DATA_DIR / "raw/tahoe/cells.parquet"),
            "extraction_manifest": str(REPOSITORY_DATA_DIR / "raw/tahoe/extraction_manifest.json"),
            "shard_index": str(cohort / "expression_shards.parquet"),
            "selected_cells": str(cohort / "selected_cells.parquet"),
            "gene_metadata": str(REPOSITORY_DATA_DIR / "raw/tahoe/gene_metadata.parquet"),
            "registry": str(REPOSITORY_DATA_DIR / "source_registry.json"),
            "data_root": str(REPOSITORY_DATA_DIR),
        },
        "repetitions": repetitions,
        "preparation": preparation_settings(options.output_genes),
        "fit": fitting_settings(options),
        "summary": {"expected_repetitions": count, "confidence_level": options.confidence_level},
    }


def _optimization(options: OptimizationOptions) -> dict:
    """Build rate and regularization comparisons without repeated recipe dictionaries."""
    if len(set(options.learning_rates)) != len(options.learning_rates) or len(
        set(options.weight_decays)
    ) != len(options.weight_decays):
        raise ValueError("Optimization grids must contain distinct values.")
    if not options.learning_rates or not options.weight_decays:
        raise ValueError("Optimization grids must be nonempty.")
    base = fitting_settings(options)
    base.update(
        diagnostic_steps=[step for step in (0, 1, 10, 25, 50, 100) if step <= options.steps],
        evaluate_fitting=True,
    )
    recipes = {}
    for index, rate in enumerate(options.learning_rates):
        label = "original" if index == 0 else f"learning_rate_{rate:g}"
        recipes[label] = {**base, "learning_rate": rate, "weight_decay": options.weight_decays[0]}
    for decay in options.weight_decays[1:]:
        label = f"weight_decay_{decay:g}"
        recipes[label] = {**base, "learning_rate": options.learning_rates[0], "weight_decay": decay}
    return {
        "runtime": {"device": "auto", "output_root": str(RUNS_DIR)},
        "paths": {"prepared": {
            task: str(REPOSITORY_DATA_DIR / "prepared/repeated_holdouts/repetition_001" / task)
            for task in ("unseen_compound", "unseen_line")
        }},
        "seed": options.seed, "repeats": options.repeats,
        "methods": options.methods, "recipes": recipes,
    }


def resolve_settings(name: str, values: dict) -> dict:
    """Expand one known compact settings schema; unknown fields remain errors."""
    if name == "data_preparation":
        options = ExtractionOptions.model_validate(values)
        data = Path(options.data_root).expanduser()
        data = data if data.is_absolute() else PROJECT_ROOT / data
        return {
            "registry": str(REPOSITORY_DATA_DIR / "source_registry.json"),
            "data_root": str(data),
            "datasets": ["tahoe_100m", "hgnc_gene_aliases", "omnipath_interactions"],
            "shard_index": str(REPOSITORY_DATA_DIR / "drug_response/expression_shards.parquet"),
            "development_cohort": str(REPOSITORY_DATA_DIR / "drug_response"),
            "additional_cohort": str(REPOSITORY_DATA_DIR / "compound_generalisation"),
            "development_output": str(data / "raw/tahoe"),
            "additional_output": str(data / "processed/additional_compounds"),
            "development": {
                "workers": options.workers, "byte_cap": options.development_byte_cap,
                "expected_leading_token": None,
            },
            "additional": {
                "workers": options.workers, "byte_cap": options.additional_byte_cap,
                "partition_batch_size": options.partition_batch_size,
                "expected_leading_token": None,
            },
        }
    if name == "tahoe_response_diagnostics":
        options = DiagnosticOptions.model_validate(values)
        return {
            "top_genes": options.top_genes, "confidence_level": options.confidence_level,
            "expected_repetitions": options.repeats,
            "bootstrap_draws": options.bootstrap_draws,
            "bootstrap_seed": options.seed,
        }
    if name == "generalisation_benchmark":
        options = FittingOptions.model_validate(values)
        return _benchmark(options)
    if name == "optimisation":
        unused = values.keys() & {"learning_rate", "weight_decay", "output_genes", "confidence_level"}
        if unused:
            raise ValueError(
                f"Optimization uses prepared inputs and rate/decay grids; unsupported options: {sorted(unused)}."
            )
        options = OptimizationOptions.model_validate(values)
        return _optimization(options)
    raise ValueError(f"Unknown Tahoe experiment: {name!r}.")
