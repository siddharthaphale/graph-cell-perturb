"""Resolve compact PRISM recipes against fixed dataset manifests and typed defaults."""

import json
from typing import Annotated

from pydantic import Field

from graphperturb.data_loaders.prism_preparation import PrismPreparationSettings
from graphperturb.graphs.prism_controls import SignalingControlSettings
from graphperturb.graphs.prism_signaling import SignalingGraphSettings
from graphperturb.training.prism_anchored_residual import AnchoredResidualSettings
from graphperturb.training.prism_graph_settings import (
    ContextRunSettings,
    ElasticExecutionSettings,
    ElasticPolicy,
    ElasticReferenceSettings,
    NeuralSelectionSettings,
)
from graphperturb.training.prism_residual_shrinkage import ResidualShrinkageSettings
from graphperturb.utils.paths import REPOSITORY_DATA_DIR
from graphperturb.utils.validation import StrictModel


class SeedOptions(StrictModel):
    """Use one fit, optionally two independently initialized fits."""

    seed: Annotated[int, Field(ge=0)] = 42
    repeats: Annotated[int, Field(ge=1, le=2)] = 1


def _manifest(name: str) -> dict:
    return json.loads((REPOSITORY_DATA_DIR / "prism" / name).read_text())


def _fit_seeds(values: dict) -> list[int]:
    requested = SeedOptions.model_validate({
        key: values[key] for key in ("seed", "repeats") if key in values
    })
    return list(range(requested.seed, requested.seed + requested.repeats))


def _known(values: dict, allowed: set[str]) -> None:
    unknown = values.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown PRISM options: {sorted(unknown)}")


def _common(values: dict, seed: int) -> dict:
    return ContextRunSettings.model_validate({
        **values,
        "seed": seed,
        "expected_counts": _manifest("benchmark.json")["expected_counts"],
    }).model_dump()


def _digest() -> str:
    return _manifest("provenance.json")["bundle_manifest_sha256"]


def _signaling(values: dict) -> dict:
    common_keys = {
        "context_genes", "context_components", "inner_folds", "hidden", "gene_embedding",
        "context_width", "drug_width", "gate_hidden", "gate_initial_bias", "gate_penalty",
        "layers", "weight_decay", "batch_cells", "threads",
    }
    selection_keys = {
        "arms", "inner_folds", "learning_rates", "epochs", "evaluation_epochs", "calibration_epochs",
    }
    _known(values, common_keys | selection_keys | {"seed", "repeats", "residual_scales", "bootstrap_draws"})
    seeds = _fit_seeds(values)
    common = _common({key: values[key] for key in common_keys & values.keys()}, seeds[0])
    selection = NeuralSelectionSettings.model_validate({
        **{key: values[key] for key in selection_keys & values.keys()},
        "seed": seeds[0], "dataset_manifest_sha256": _digest(),
    }).model_dump()
    shrinkage = ResidualShrinkageSettings.model_validate(
        {"scales": values["residual_scales"]} if "residual_scales" in values else {}
    ).model_dump()
    draws = values.get("bootstrap_draws", 2000)
    if type(draws) is not int or draws < 1:
        raise ValueError("Use a positive integer number of bootstrap draws.")
    arms = selection["arms"]
    comparisons = [[arm, "static"] for arm in ("local", "local_global") if arm in arms and "static" in arms]
    if "local_global" in arms and "local" in arms:
        comparisons.append(["local_global", "local"])
    if "static" in arms:
        comparisons.extend([["static", arm] for arm in ("fingerprint_mlp", "no_propagation") if arm in arms])
        comparisons.append(["static", "elastic_net"])
    else:
        comparisons.extend([[arm, "drug_mean"] for arm in arms])
    paired = [pair for pair in comparisons if pair[1] not in ("fingerprint_mlp", "no_propagation", "elastic_net")]
    if "static" in arms:
        paired.extend([["static_rewired", "static"], ["static_shrunk", "static"], ["static_shrunk", "drug_mean"]])
    paired.append(["elastic_net_2000", "drug_mean"])
    return {
        "seeds": seeds,
        "common": common,
        "selection": selection,
        "controls": {
            name: SignalingControlSettings(
                seed=seeds[0], graph="rewired" if name == "rewired" else "original",
                expression="permuted" if name == "permuted" else "aligned",
            ).model_dump()
            for name in ("original", "permuted", "rewired")
        },
        "evaluation": {"repetitions": draws, "seed": seeds[0], "contrasts": comparisons},
        "residual_shrinkage": shrinkage,
        "paired_comparisons": {"seeds": seeds, "repetitions": draws, "seed": seeds[0], "contrasts": paired},
    }


def _elastic(values: dict) -> dict:
    policy_keys = {"alphas", "l1_ratios", "iteration_caps", "tol", "include_inner_drug_mean_candidate", "calibration_drugs"}
    execution_keys = {"workers", "threads_per_worker"}
    _known(values, policy_keys | execution_keys | {"seed", "genes"})
    seed = _fit_seeds(values)[0]
    genes = values.get("genes", 2000)
    policy = ElasticPolicy.model_validate({
        **{key: values[key] for key in policy_keys & values.keys()},
        "preferred_genes": genes, "fallback_genes": genes,
    })
    reference = ElasticReferenceSettings(dataset_manifest_sha256=_digest(), elastic_net=policy)
    execution = ElasticExecutionSettings.model_validate({
        key: values[key] for key in execution_keys & values.keys()
    })
    return {"common": _common({}, seed), "reference": reference.model_dump(), "execution": execution.model_dump()}


def _residual(values: dict) -> dict:
    metadata = _manifest("benchmark.json")
    metadata.pop("expected_counts")
    model_keys = set(AnchoredResidualSettings.model_fields) - metadata.keys() - {"seeds", "bootstrap_seed"}
    _known(values, model_keys | {"seed", "repeats"})
    seeds = _fit_seeds(values)
    base = {**metadata, "seeds": seeds, "bootstrap_seed": seeds[0]}
    settings = AnchoredResidualSettings.model_validate({
        **base, **{key: values[key] for key in model_keys & values.keys()},
    })
    return settings.model_dump()


def _preparation(values: dict) -> dict:
    _known(values, set(SignalingGraphSettings.model_fields))
    graph = SignalingGraphSettings.model_validate(values)
    return PrismPreparationSettings.model_validate({
        **_manifest("source_manifest.json"), "graph": graph.model_dump(),
    }).model_dump()


def resolve_settings(name: str, values: dict) -> dict:
    """Expand one readable recipe; full generated settings are recorded by its workflow."""
    resolvers = {
        "prism_signaling": _signaling,
        "prism_elastic_net": _elastic,
        "prism_residual": _residual,
        "prism_preparation": _preparation,
    }
    try:
        resolver = resolvers[name]
    except KeyError as error:
        raise ValueError(f"Unknown PRISM configuration: {name}") from error
    return resolver(values)
