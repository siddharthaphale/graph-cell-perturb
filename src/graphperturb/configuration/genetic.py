"""Resolve editable genetic-transfer settings and recorded release identities."""

import json
from copy import deepcopy

from graphperturb.utils.paths import REPOSITORY_DATA_DIR


def _count(values: dict, key: str, default: int, *, minimum: int = 1) -> int:
    """Read an integer control without accepting booleans or coercing strings."""
    value = values.pop(key, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}.")
    return value


def _remaining(values: dict) -> None:
    """Reject misspelled compact options instead of silently ignoring them."""
    if values:
        raise ValueError(f"Unknown configuration options: {', '.join(sorted(values))}.")


def _generated_seeds(values: dict, names: tuple[str, ...]) -> None:
    """Require one public seed rather than editable derived role seeds."""
    if set(values).intersection(names):
        raise ValueError("Configure seed instead of generated role-specific seeds.")


def resolve_settings(name: str, values: dict) -> dict:
    """Expand compact settings using one public seed and the declared fitting repeats."""
    values = deepcopy(values)
    if name == "adapert_evaluation_audit":
        tolerance = values.pop("inference_tolerance", 0.0001)
        if type(tolerance) not in (int, float) or tolerance != 0.0001:
            raise ValueError("The release inference tolerance must remain 0.0001.")
        _remaining(values)
        settings = json.loads((REPOSITORY_DATA_DIR / "adapert_evaluation_sources.json").read_text())
        source = json.loads((REPOSITORY_DATA_DIR / "genetic_perturbation_sources.json").read_text())
        return {
            **settings, "inference_tolerance": tolerance,
            "checkpoints": source["k562"]["checkpoint_sha256"],
        }

    seed = _count(values, "seed", 42, minimum=0)
    if name == "genetic_perturbation":
        from graphperturb.training.perturbation_transfer import K562TransferFitSettings
        from graphperturb.workflows.genetic_perturbation_scoring import K562TransferScoreSettings

        repeats = _count(values, "repeats", 1)
        runtime = {
            "device": values.pop("device", "auto"),
            "output_root": values.pop("output_root", "../results/runs"),
        }
        paths = {
            "source_manifest": values.pop("source_manifest", "../data/genetic_perturbation_sources.json"),
            "prepared": values.pop("prepared", "../data/prepared/k562"),
            "upstream": values.pop("upstream", "../external/AdaPert"),
            "upstream_python": values.pop("upstream_python", "../.venv-adapert/bin/python"),
        }
        enabled = values.pop("adapert", True)
        if type(enabled) is not bool:
            raise ValueError("adapert must be a boolean.")
        fit = K562TransferFitSettings.model_validate({
            "seeds": {"master_seed": seed},
            "mlp": {
                "seed_indices": list(range(1, repeats + 1)),
                "max_updates": values.pop("mlp_updates", 3000),
            },
        })
        score = K562TransferScoreSettings.model_validate({
            "seeds": {"master_seed": seed}, "bootstrap_draws": values.pop("bootstrap_draws", 10000),
        })
        _remaining(values)
        source = json.loads((REPOSITORY_DATA_DIR / "genetic_perturbation_sources.json").read_text())
        return {
            "runtime": runtime, "paths": paths,
            "preparation": {"effect_table_tolerance": 0.0001},
            "adapert": {
                "enabled": enabled, "revision": source["adapert"]["revision"],
                "checkpoint_names": sorted(source["k562"]["checkpoint_sha256"]),
                "tolerance": 0.0001, "training_check_cells": 4096, "check_seed": seed,
            },
            "fit": fit.model_dump(mode="json"), "score": score.model_dump(mode="json"),
        }
    if name == "norman_preparation":
        from graphperturb.data_loaders.norman import NormanPreparationSettings

        _generated_seeds(values, ("split_seed", "control_seed"))
        values.update(split_seed=seed, control_seed=seed + 1)
        graph = dict(values.pop("graph", {}))
        _generated_seeds(graph, ("coordinate_seed", "rewire_seed"))
        graph.update(coordinate_seed=seed + 2, rewire_seed=seed + 3)
        settings = NormanPreparationSettings.model_validate({
            **values, "graph": {
                "top_k": 30, "coordinate_dim": 16, "rewire_swaps_per_edge": 10,
                "rewire_max_attempts_per_swap": 100, **graph,
            },
        })
        return {
            "source": json.loads((REPOSITORY_DATA_DIR / "norman_sources.json").read_text()),
            "preparation": settings.model_dump(mode="json"),
        }
    if name == "norman_response":
        from graphperturb.training.norman_response import NormanResponseSettings

        _generated_seeds(values, ("bootstrap_seed", "shuffle_seed"))
        values.update(bootstrap_seed=seed, shuffle_seed=seed + 1)
        settings = NormanResponseSettings.model_validate(values).model_dump(mode="json")
        return settings
    if name == "k562_neighbour_diagnostics":
        from graphperturb.metrics.k562_neighbour_diagnostics import K562NeighbourSettings

        _generated_seeds(values, ("bootstrap_seed",))
        values["bootstrap_seed"] = seed
        settings = K562NeighbourSettings.model_validate(values).model_dump(mode="json")
        return settings
    raise ValueError(f"Unknown genetic configuration {name!r}.")
