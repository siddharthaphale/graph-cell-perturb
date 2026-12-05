"""Resolve compact synthetic controls without storing generated seed schedules."""

from copy import deepcopy

import numpy as np

from graphperturb.configuration.genetic import _count, _remaining


def resolve_settings(name: str, values: dict) -> dict:
    """Derive independent random streams from the configured seed and fitting repeats."""
    values = deepcopy(values)
    seed = _count(values, "seed", 42, minimum=0)
    repeats = _count(values, "repeats", 1)
    if name == "synthetic_graphs":
        from graphperturb.training.synthetic_graph_comparison import SyntheticComparisonSettings

        runtime = {
            "device": values.pop("device", "cpu"),
            "workers": _count(values, "workers", 1),
            "output_root": values.pop("output_root", "../results/runs"),
        }
        if runtime["device"] not in ("cpu", "auto"):
            raise ValueError("The synthetic comparison supports CPU execution only.")
        runtime["device"] = "cpu"
        development = _count(values, "development_systems", 2)
        evaluation = _count(values, "evaluation_systems", 8)
        fitting = {key: values.pop(key) for key in (
            "learning_rates", "update_caps", "batch_size", "weight_decay",
        ) if key in values}
        _remaining(values)
        settings = SyntheticComparisonSettings.model_validate({
            "systems": {
                "seeds": {"master_seed": seed, "optimizer_seeds_per_system": repeats,
                          "development_systems": development, "evaluation_systems": evaluation},
                "fitting": fitting,
            },
        })
        return {"runtime": runtime, "design": settings.model_dump(mode="json")}
    if name == "synthetic_fixed_network":
        from graphperturb.training.synthetic_fixed_network import FixedNetworkSettings

        sizes = {
            "fitting": _count(values, "fitting_rows", 256),
            "validation": _count(values, "validation_rows", 256),
            "test": _count(values, "held_rows", 1024),
        }
        settings = FixedNetworkSettings.model_validate({**values, "sizes": sizes}).model_dump(mode="json")
        labels = ["topology", "response_loadings", "fitting", "validation", "test", "memorization"]
        labels.extend(f"rewire_{index}" for index in range(1, 4))
        labels.extend(f"optimization_{index}" for index in range(1, repeats + 1))
        children = np.random.SeedSequence([seed, 2718]).spawn(len(labels))
        return {
            **settings, "master_seed": seed, "namespace": 2718,
            "seeds": {
                label: int(child.generate_state(1)[0])
                for label, child in zip(labels, children, strict=True)
            },
            "graph_arms": ["correct", "nodewise", *(f"rewire_{index}" for index in range(1, 4))],
        }
    raise ValueError(f"Unknown synthetic configuration {name!r}.")
