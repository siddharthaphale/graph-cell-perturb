"""Construct matched predictor-information controls without changing scored outcomes."""

from collections import defaultdict
from typing import Literal

import numpy as np
from pydantic import NonNegativeInt, PositiveInt

from graphperturb.graphs.expression_biology import (
    rewire_expression_biology_graph,
    rewire_expression_biology_targets,
)
from graphperturb.training.mean_response import MeanResponseFitInputs
from graphperturb.utils.validation import StrictModel, validate_arguments


class MeanResponseInformationSettings(StrictModel):
    """Specify measured-state and drug-target correspondence interventions."""

    state: Literal["observed", "absent", "shuffled"]
    targets: Literal["observed", "shuffled"]
    seed: NonNegativeInt
    target_attempts_per_edge: PositiveInt
    graph_seed: NonNegativeInt | None
    graph_attempts_per_edge: PositiveInt


@validate_arguments
def apply_mean_response_information(
    inputs: MeanResponseFitInputs, settings: MeanResponseInformationSettings
) -> tuple[MeanResponseFitInputs, dict]:
    """Change predictor information while retaining response and reference measurements.

    Args:
        inputs (MeanResponseFitInputs): Original prepared task with aligned context identities.
        settings (MeanResponseInformationSettings): Fixed intervention and randomization policy.

    Returns:
        tuple[MeanResponseFitInputs, dict]: Validated modified inputs and exact intervention audit.
    """
    if inputs.predictor_control_mean is not None:
        raise ValueError("Apply information controls to unmodified predictor inputs only.")
    data = inputs.data
    mean, spread = None, None
    audit = {"settings": settings.model_dump(mode="json")}
    state_seed, target_seed = [
        int(np.random.SeedSequence(settings.seed, spawn_key=(purpose,)).generate_state(1)[0])
        for purpose in (0, 1)
    ]
    if settings.state == "absent":
        mean = np.broadcast_to(data.control_mean_center, data.control_mean.shape).copy()
        spread = np.zeros_like(data.control_spread)
        audit["state"] = "fitting-centered zero means and zero spreads; outcomes unchanged"
    elif settings.state == "shuffled":
        roles = defaultdict(set)
        for index, role in data.rows.select("context_index", "split").iter_rows():
            roles[index].add(role)
        groups = defaultdict(list)
        for row in data.contexts.iter_rows(named=True):
            index = row["context_index"]
            groups[(row["plate"], tuple(sorted(roles[index])))].append(index)
        permutation = np.arange(data.contexts.height)
        generator = np.random.default_rng(state_seed)
        for key in sorted(groups):
            positions = np.asarray(sorted(groups[key]))
            permutation[positions] = generator.permutation(positions)
        mean = data.control_mean[permutation].copy()
        spread = data.control_spread[permutation].copy()
        audit["state_context_sources"] = permutation.tolist()
        audit["state_seed"] = state_seed
        audit["state_changed_contexts"] = int(np.sum(permutation != np.arange(len(permutation))))
        audit["state_scope"] = "whole line-plate controls within identical partition eligibility"
    graph = inputs.graph
    if settings.targets == "shuffled":
        graph = rewire_expression_biology_targets(
            graph, seed=target_seed, attempts_per_edge=settings.target_attempts_per_edge
        )
        audit["targets"] = graph.audit["target_degree_preserving_rewire"]
        if audit["targets"]["equivalent_to_target_column_permutation"]:
            raise ValueError(
                "Target null is only a feature-column permutation and cannot qualify a "
                "refitted unconstrained-decoder comparison."
            )
    if settings.graph_seed is not None:
        graph = rewire_expression_biology_graph(
            graph, seed=settings.graph_seed, attempts_per_edge=settings.graph_attempts_per_edge
        )
        audit["graph"] = graph.audit
    values = {
        **inputs.model_dump(),
        "graph": graph,
        "predictor_control_mean": mean,
        "predictor_control_spread": spread,
    }
    return MeanResponseFitInputs.model_validate(values), audit
