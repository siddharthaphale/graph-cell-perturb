"""Build Tahoe comparison matrices from compact experimental choices.

Job identities and information interventions are derived from the scientific design,
never copied from an enumerated configuration. One seed controls independently
derived fitting, intervention and evaluation random streams.
"""

import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt

from graphperturb.training.mean_response import MeanResponseFitSettings
from graphperturb.utils.paths import PROJECT_ROOT
from graphperturb.utils.validation import StrictModel


class ExtensionSettings(StrictModel):
    """Expose inputs, optimization and uncertainty budgets, not generated job records."""

    seed: NonNegativeInt = 42
    repeats: PositiveInt = 1
    steps: PositiveInt = 10000
    batch_size: PositiveInt = 64
    learning_rate: PositiveFloat = 0.001
    mlp_learning_rate: PositiveFloat = 0.0001
    weight_decay: float = Field(default=0.0001, ge=0)
    hidden_dim: PositiveInt = 512
    genes: PositiveInt = 2000
    cells_per_well: PositiveInt = 128
    bootstrap_draws: PositiveInt = 10000
    permutations: PositiveInt = 1000
    data_root: str = "data"
    device: str = "auto"
    output_root: str = "results/runs"


def _path(value: str) -> str:
    """Resolve configured locations from the checkout, even for a copied YAML."""
    path = Path(value).expanduser()
    return str(path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve())


def _streams(seed: int, repeats: int) -> dict:
    """Keep interventions fixed while varying paired optimizer initialization."""
    controls = (("rewires", 3), ("information", 1), ("bootstrap", 1), ("permutations", 2))
    streams = {
        name: [int(value) for value in stream.generate_state(count)]
        for (name, count), stream in zip(
            controls, np.random.SeedSequence(seed).spawn(len(controls)), strict=True
        )
    }
    return {"optimization": list(range(seed, seed + repeats)), **streams}


def _fit(options: ExtensionSettings, family: str) -> dict:
    """Share model defaults and apply the configured family-specific learning rate."""
    rate = options.learning_rate if family in {"graph", "mlp_original_parameters"} else options.mlp_learning_rate
    settings = MeanResponseFitSettings(
        steps=options.steps, batch_size=options.batch_size, learning_rate=rate,
        weight_decay=options.weight_decay,
        diagnostic_steps=[step for step in (0, 1, 10, 25, 50, 100) if step <= options.steps],
        validation_every=min(100, options.steps), evaluate_fitting=True,
        mlp={"hidden_dim": options.hidden_dim},
        graph={"response_hidden_dim": options.hidden_dim,
               "graph": {"hidden": 32, "layers": 2, "context_dim": 32, "propagation": "biological"}},
    )
    return settings.model_dump()


def _core_arms(family: str) -> list[tuple]:
    """Enumerate the two-by-two state/annotation comparison in its fixed order."""
    return [
        (family, f"state_{state}_targets_{target}", family + ("_annotations" if target == "present" else ""),
         "observed" if state == "present" else "absent", "observed", None)
        for state, target in (("absent", "absent"), ("present", "absent"),
                              ("absent", "present"), ("present", "present"))
    ]


def _graph_arms(streams: dict, *, fresh: bool, target_null: bool = True) -> list[tuple]:
    """Keep the biological graph, nodewise control and three fixed rewires paired."""
    arms = [("graph", "correct", "graph", "observed", "observed", None),
            ("graph", "nodewise", "nodewise", "observed", "observed", None)]
    arms.extend(("graph", f"rewire_{i}", "graph", "observed", "observed", seed)
                for i, seed in enumerate(streams["rewires"], 1))
    if target_null:
        arms.append(("graph", "target_null" if fresh else "target_shuffled", "graph", "observed", "shuffled", None))
    return arms


def _jobs(prefix: str, task: str, arms: list[tuple], streams: dict,
          options: ExtensionSettings) -> list[dict]:
    """Expand paired repeats once; keep deterministic ridge at a single fit."""
    jobs = []
    for family, arm, method, state, targets, graph_seed in arms:
        seeds = streams["optimization"][:1] if family == "ridge" else streams["optimization"]
        for index, seed in enumerate(seeds):
            jobs.append({
                "id": f"{prefix}/{family}/{arm}/seed_{index + 1}",
                "prepared": prefix, "task": task, "family": family, "arm": arm,
                "optimization_index": index, "method": method,
                "settings": {**_fit(options, family), "seed": seed},
                "information": {"state": state, "targets": targets,
                                "seed": streams["information"][0], "graph_seed": graph_seed,
                                "target_attempts_per_edge": 100, "graph_attempts_per_edge": 20},
            })
    return jobs


def _scoring(options: ExtensionSettings, streams: dict) -> dict:
    """Keep numeric scoring parameters separate from explanatory protocol prose."""
    seeds = streams["permutations"]
    return {
        "schema_version": "information_ablation_evaluation_1", "master_seed": options.seed,
        "shuffle_settings": {task: {"permutations": options.permutations, "seed": seed}
                             for task, seed in zip(("unseen_compound", "unseen_line"), seeds, strict=True)},
        "prediction_rtol": 1e-4, "prediction_atol": 2e-6,
        "validation_rtol": 1e-5, "validation_atol": 1e-7, "metrics": ["rmse", "pearson", "mrr"],
    }


def _old_cohort(name: str, options: ExtensionSettings, streams: dict, data: Path) -> dict:
    """Generate old-cohort information, physical-control or plate-transfer designs."""
    tasks = ("unseen_compound", "unseen_line")
    prepared = {task: str(data / "prepared/repeated_holdouts/repetition_001" / task) for task in tasks}
    scoring = _scoring(options, streams)
    if name == "information_ablation":
        jobs = []
        for task in tasks:
            arms = []
            for family in ("ridge", "mlp"):
                arms.extend(_core_arms(family))
                arms.extend([
                    (family, "state_shuffled_targets_present", family + "_annotations", "shuffled", "observed", None),
                    (family, "state_present_targets_shuffled", family + "_annotations", "observed", "shuffled", None),
                ])
            arms.extend(("mlp_original_parameters", arm, method, state, targets, seed)
                        for _, arm, method, state, targets, seed in _core_arms("mlp") if state == "observed")
            arms.extend(_graph_arms(streams, fresh=False))
            jobs.extend(_jobs(task, task, arms, streams, options))
        return {"paths": {"prepared": prepared}, "jobs": jobs, "evaluation": scoring}
    designs, jobs = [], []
    for task in tasks:
        factors = [(False, "pooled", plate) for plate in ("plate6", "plate14")] if name == "plate_transfer" else [
            (swap, mode, None) for swap in (False, True) for mode in ("independent", "coupled")
        ]
        for swap, mode, plate in factors:
            identity = f"{task}/plate/{plate}" if plate else f"{task}/control/swap_{int(swap)}/{mode}"
            designs.append({"id": identity, "task": task, "source_plate": plate,
                            "control_mode": mode, "control_role_swap": swap})
            arms = [arm for family in ("ridge", "mlp") for arm in _core_arms(family)
                    if plate is not None or arm[2].endswith("_annotations")]
            if plate:
                arms.extend(_graph_arms(streams, fresh=False, target_null=False))
            jobs.extend(_jobs(identity, task, arms, streams, options))
    paths = {"original_design": str(data / "drug_response"),
             "frozen_design": str(data / "drug_response/repeated_holdouts.json"),
             "membership_cache": str(data / "prepared/benchmark_splits"),
             "extraction": str(data / "raw/tahoe/cells.parquet"),
             "selected_cells": str(data / "drug_response/selected_cells.parquet"),
             "control_roles": str(data / "compound_generalisation/control_well_roles.csv"),
             "gene_metadata": str(data / "raw/tahoe/gene_metadata.parquet"),
             "registry": str(data / "source_registry.json"), "data_root": str(data), "base_prepared": prepared}
    return {"paths": paths, "cells_per_well": options.cells_per_well, "designs": designs,
            "jobs": jobs, "evaluation": {"schema_version": "plate_control_evaluation_1", "scoring": scoring}}


def _reference_settings(repeats: int) -> dict:
    """Generate ordered validation-only candidates, excluding shuffled controls."""
    def candidates(curves: bool) -> list[dict]:
        """Retain the original exact-tie order for core and coverage comparisons."""
        arms = [("reference", arm) for arm in ("no_change", "pooled_training_mean")]
        if curves:
            arms.extend([("ridge", "base"), ("ridge", "annotations"), ("mlp", "annotations")])
        else:
            arms.extend((family, arm[1]) for family in ("ridge", "mlp")
                        for arm in _core_arms(family))
        return [{"id": f"{family}/{arm}", "family": family, "arm": arm,
                 "job_suffix": None if family == "reference" else f"{family}/{arm}/seed_{{seed}}",
                 "seed_indices": [] if family == "reference" else [1] if family == "ridge" else list(range(1, repeats + 1))}
                for family, arm in arms]
    return {"schema_version": "fresh_simple_reference_selection_1", "metric": "restored_validation_rmse",
            "aggregation": "arithmetic_mean_across_declared_optimization_seeds",
            "tie_rule": "first_in_declared_order_for_exact_float_tie",
            "eligible_primary": candidates(False), "eligible_curves": candidates(True)}


def _fresh(name: str, options: ExtensionSettings, streams: dict, data: Path) -> dict:
    """Bind generated fresh-compound preparations to response-free cohort metadata."""
    from graphperturb.configuration.tahoe import preparation_settings

    cohort = data / "compound_generalisation"
    with (cohort / "treatment_conditions.csv").open(newline="") as stream:
        outer = [row for row in csv.DictReader(stream) if row["split"] == "outer" and int(row["cells"]) >= 128]
    parents = sorted({row["chemical_parent_id"] for row in outer})
    origins = sorted({row["cell_line"] for row in outer})
    support = [{"cell_line": origin, "parents": len({row["chemical_parent_id"] for row in outer if row["cell_line"] == origin})}
               for origin in origins]
    public = preparation_settings(output_genes=options.genes)
    independent = {"preparation": {**public["preparation"], "control_wells_per_context": 1},
                   "fitting_cells_per_population": 128, "evaluation_cells_per_population": 128,
                   "reference_cells_per_well": 128, "minimum_treated_availability": 128,
                   "control_role_swap": False, "output_gene_ids": None}
    levels = [("primary", 51, 22, 128, 128)]
    if name == "training_coverage":
        levels.extend((f"compounds_{n}", n, 22, 128, 128) for n in (8, 16, 32))
        levels.extend((f"origins_{n}", 51, n, 128, 128) for n in (6, 12))
        levels.extend((f"depth_{n}", 51, 22, n, 512) for n in (64, 128, 256, 512))
    preparations, jobs = {}, []
    for swap in (False, True):
        for curve, compounds, lines, depth, availability in levels:
            identity = f"swap_{int(swap)}/{curve}"
            preparations[identity] = {
                "curve": curve, "fitting_compound_groups": compounds, "fitting_origins": lines,
                "settings": {**deepcopy(independent), "control_role_swap": swap,
                             "fitting_cells_per_population": depth, "minimum_treated_availability": availability},
            }
            if curve == "primary":
                arms = []
                for family in ("ridge", "mlp"):
                    arms.extend(_core_arms(family))
                    arms.extend([(family, "state_null", family + "_annotations", "shuffled", "observed", None),
                                 (family, "target_null", family + "_annotations", "observed", "shuffled", None)])
                arms.extend(_graph_arms(streams, fresh=True))
            else:
                arms = [("ridge", "base", "ridge", "observed", "observed", None),
                        ("ridge", "annotations", "ridge_annotations", "observed", "observed", None),
                        ("ridge", "target_null", "ridge_annotations", "observed", "shuffled", None),
                        ("mlp", "annotations", "mlp_annotations", "observed", "observed", None),
                        ("graph", "correct", "graph", "observed", "observed", None)]
            jobs.extend(_jobs(identity, "unseen_compound", arms, streams, options))
    paths = {"cohort": str(cohort), "data_root": str(data), "registry": str(data / "source_registry.json"),
             "extraction": str(data / "processed/additional_compounds/development/cells.parquet"),
             "partition_receipt": str(data / "processed/additional_compounds/partition_receipt.json"),
             "sealed_outer": str(data / "processed/additional_compounds/sealed_outer/cells.parquet"),
             "gene_metadata": str(data / "raw/tahoe/gene_metadata.parquet")}
    evaluation = {"bootstrap": {"draws": options.bootstrap_draws, "interval": [0.025, 0.975],
                                 "quantile_method": "linear", "seed": streams["bootstrap"][0], "unit": "chemical_parent"},
                  "outer_origins": len(origins), "outer_parents": parents, "outer_rows": len(outer),
                  "parent_key": "chemical_parent_id",
                  "primary_contrast": {"family": "mlp", "metric": "rmse", "preparation": "primary",
                                       "correct_arm": "state_present_targets_present", "null_arm": "target_null",
                                       "benefit_direction": "null_minus_correct_positive"},
                  "supporting_metrics": {"all_origin_candidate_counts": support,
                                         "mrr_origins": [row["cell_line"] for row in support if row["parents"] == len(parents)]}}
    return {"paths": paths, "preparations": preparations, "jobs": jobs, "public_settings": public,
            "independent_control_settings": independent,
            "gene_panel": {"control_role_swap": False, "fitting_cells_per_population": 64,
                           "fitting_compound_groups": 8, "fitting_origins": 6, "genes": options.genes,
                           "minimum_treated_availability": 512},
            "evaluation": evaluation, "unfitted_references": ["no_change", "pooled_training_mean"],
            "reference_selection": _reference_settings(options.repeats)}


def resolve_settings(name: str, values: dict) -> dict:
    """Resolve editable options to a complete plan with strict public option names.

    Relative locations always start at the repository root. No expression data are
    read while planning. The supplied seed and repeat budget determine every fit.
    """
    options = ExtensionSettings.model_validate(values)
    fresh = name in {"compound_generalisation", "training_coverage"}
    streams = _streams(options.seed, options.repeats)
    data = Path(_path(options.data_root))
    resolved = (
        _fresh(name, options, streams, data)
        if fresh else _old_cohort(name, options, streams, data)
    )
    return {"runtime": {"device": options.device, "output_root": _path(options.output_root)},
            "seed": options.seed, "repeats": options.repeats, **resolved}
