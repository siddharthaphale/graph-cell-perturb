"""Summarize residual predictions, gradient norms, and calibration subsets."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch


def hashed_positions(ids: list[str], count: int, seed: int) -> np.ndarray:
    """Choose calibration entries deterministically from identifiers alone.

    Args:
        ids (list[str]): Treatment identifiers in frozen column order.
        count (int): Maximum number of entries to choose.
        seed (int): Salt for the identifier digest.

    Returns:
        np.ndarray: Selected treatment positions in digest order.
    """
    return np.asarray(
        sorted(
            range(len(ids)),
            key=lambda i: (hashlib.sha256(f"{seed}:{ids[i]}".encode()).hexdigest(), ids[i]),
        )[:count],
        dtype=np.int64,
    )


def residual_structure(prediction: np.ndarray) -> dict[str, Any]:
    """Decompose residual predictions into cell, drug, and interaction effects.

    Args:
        prediction (np.ndarray): Complete cell-by-treatment residual prediction grid.

    Returns:
        dict[str, Any]: Mean, standard deviation, and relative variance by effect.
            Variance fractions are undefined for a constant prediction grid.
    """
    grand = prediction.mean()
    cell = prediction.mean(1, keepdims=True) - grand
    drug = prediction.mean(0, keepdims=True) - grand
    interaction = prediction - grand - cell - drug
    energy = float(np.mean((prediction - grand) ** 2))
    return {
        "residual_mean": float(grand),
        "residual_std": float(np.sqrt(energy)),
        "cell_main_variance_fraction": float(np.mean(cell**2) / energy) if energy > 0 else None,
        "drug_main_variance_fraction": float(np.mean(drug**2) / energy) if energy > 0 else None,
        "interaction_variance_fraction": float(np.mean(interaction**2) / energy)
        if energy > 0
        else None,
        "definition": (
            "Unweighted orthogonal ANOVA of complete residual predictions; not "
            "label-variance decomposition or causal attribution."
        ),
    }


def gradient_groups(model: Any) -> dict[str, float]:
    """Summarize gradient norms for the common encoders, graph layers, and gates.

    Args:
        model (torch.nn.Module): Model after backpropagation.

    Returns:
        dict[str, float]: L2 norms over the parameters in each named component.
    """
    squares = dict(
        gene_node=0.0,
        relational_root=0.0,
        relational_messages=0.0,
        gates=0.0,
        context_encoder=0.0,
        drug_encoder=0.0,
        head=0.0,
    )
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Nonfinite gradient: {name}")
        if name.startswith(("genes.", "node_input.")):
            group = "gene_node"
        elif ".gates." in name:
            group = "gates"
        elif name.startswith("layers."):
            group = "relational_messages" if name.endswith("weights") else "relational_root"
        else:
            group = name.split(".")[0]
        squares[group] += float(parameter.grad.detach().square().sum())
    return {key: float(np.sqrt(value)) for key, value in squares.items()}
