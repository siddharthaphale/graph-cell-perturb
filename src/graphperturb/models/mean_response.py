"""Predict mean expression changes from aligned control and treatment features.

Workflows validate finite input tensors and fit their transformations before calling
these models. Outputs are expression changes in the fitting loss's physical log units;
the models neither standardize targets nor add a control reference internally.
"""

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import torch
from pydantic import PositiveFloat, PositiveInt, model_validator
from torch import nn

from graphperturb.graphs.expression_biology import ExpressionBiologyGraph
from graphperturb.models.biological_expression_graph import (
    BiologicalExpressionGraph,
    BiologicalExpressionGraphSettings,
)
from graphperturb.utils.validation import StrictModel, validate_arguments


class MeanResponseMLPSettings(StrictModel):
    """Set the shared hidden width for the two dense feature comparisons."""

    hidden_dim: PositiveInt


@validate_arguments
def mlp_input_transform_definition(feature_scale_floor: PositiveFloat) -> dict:
    """Describe the complete versioned continuous-input conditioning policy.

    Args:
        feature_scale_floor (float): Recorded minimum supported fitting standard deviation.

    Returns:
        dict: Exact policy saved with the recipe and every corrected MLP artifact.
    """
    return {
        "version": "continuous_fitting_standardization_v1",
        "continuous_columns": ["control_mean", "control_spread"],
        "fit_partition": "fitting",
        "weights": "prepared_fitting_weights_sum_one",
        "center": "weighted_mean",
        "scale": "weighted_population_standard_deviation",
        "feature_scale_floor": feature_scale_floor,
        "below_floor": "mask_to_zero_in_all_partitions",
        "masked_scale": 1.0,
        "remaining_columns": "identity_including_unseen_binary_indicators",
        "checkpoint_buffers": ["input_center", "input_scale", "input_active"],
    }


class MeanResponseMLPInputTransform(StrictModel):
    """Store fitted continuous-column conditioning and identity binary coordinates."""

    center: np.ndarray
    scale: np.ndarray
    active: np.ndarray
    continuous_dim: PositiveInt

    @model_validator(mode="after")
    def validate_columns(self) -> Self:
        """Require finite aligned transforms, masked-unit scales, and exact binary identity.

        Returns:
            Self: Validated fitted preprocessing arrays.
        """
        if (
            self.center.ndim != 1
            or self.scale.shape != self.center.shape
            or self.active.shape != self.center.shape
            or self.active.dtype != np.bool_
            or self.continuous_dim > len(self.center)
            or not np.isfinite(self.center).all()
            or not np.isfinite(self.scale).all()
            or np.any(self.scale <= 0)
        ):
            raise ValueError(
                "MLP input transforms require finite aligned vectors and positive scales."
            )
        binary = slice(self.continuous_dim, None)
        if (
            np.any(self.center[binary] != 0)
            or np.any(self.scale[binary] != 1)
            or not self.active[binary].all()
            or np.any(self.scale[~self.active] != 1)
        ):
            raise ValueError(
                "Binary columns must remain identity; masked columns require unit scale."
            )
        return self


class GraphMeanResponseSettings(StrictModel):
    """Specify the retained graph encoder and direct response-head widths."""

    response_hidden_dim: PositiveInt
    graph: BiologicalExpressionGraphSettings


class MeanResponseMLP(nn.Module):
    """Map concatenated control and drug features to a direct mean-change vector."""

    @validate_arguments
    def __init__(
        self,
        input_dim: PositiveInt,
        output_genes: PositiveInt,
        settings: MeanResponseMLPSettings,
        input_transform: MeanResponseMLPInputTransform | None = None,
    ):
        """Build the same dense response recipe for either supplied feature set.

        Args:
            input_dim (int): Width derived from the prepared feature matrix.
            output_genes (int): Number of genes on the prepared response axis.
            settings (MeanResponseMLPSettings): Validated hidden-layer settings.
            input_transform (MeanResponseMLPInputTransform | None): Saved conditioning;
                None retains the historical raw model for explicit legacy restoration.

        Returns:
            None: Initialize a Linear–SiLU–Linear response predictor.
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_genes = output_genes
        self.settings = settings
        self.has_input_transform = input_transform is not None
        if input_transform is not None:
            if len(input_transform.center) != input_dim:
                raise ValueError("MLP input transform width must match the supplied features.")
            self.register_buffer(
                "input_center", torch.tensor(input_transform.center, dtype=torch.float32)
            )
            self.register_buffer(
                "input_scale", torch.tensor(input_transform.scale, dtype=torch.float32)
            )
            self.register_buffer(
                "input_active", torch.tensor(input_transform.active, dtype=torch.bool)
            )
        self.response = nn.Sequential(
            nn.Linear(input_dim, settings.hidden_dim),
            nn.SiLU(),
            nn.Linear(settings.hidden_dim, output_genes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict expression changes without adding the matched control mean.

        Args:
            features (torch.Tensor): Validated prepared features [batch, input_dim].

        Returns:
            torch.Tensor: Predicted log-expression changes [batch, output_genes].
        """
        return self.response(self.transform_inputs(features))

    def transform_inputs(self, features: torch.Tensor) -> torch.Tensor:
        """Apply frozen conditioning while suppressing unsupported continuous columns.

        Args:
            features (torch.Tensor): Original prepared dense inputs [batch, input_dim].

        Returns:
            torch.Tensor: Conditioned inputs, preserving binary coordinates exactly.
        """
        if not self.has_input_transform:
            return features
        return torch.where(
            self.input_active,
            (features - self.input_center) / self.input_scale,
            torch.zeros_like(features),
        )

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        """Restore weights without silently changing the supplied fitted input transform.

        Args:
            state_dict (Mapping[str, Any]): Saved model tensors.
            strict (bool): Require the complete model state key set.
            assign (bool): Preserve saved tensor properties as in PyTorch.

        Returns:
            Any: PyTorch's report of missing and unexpected state keys.
        """
        if self.has_input_transform:
            for name in ("input_center", "input_scale", "input_active"):
                if name in state_dict:
                    saved, expected = state_dict[name], getattr(self, name)
                    if (
                        not isinstance(saved, torch.Tensor)
                        or saved.dtype != expected.dtype
                        or saved.shape != expected.shape
                        or not torch.equal(saved.detach().cpu(), expected.detach().cpu())
                    ):
                        raise ValueError(f"Saved MLP input transform differs: {name}")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class GraphMeanResponse(nn.Module):
    """Apply the retained dense response head to a biological or nodewise encoder."""

    @validate_arguments
    def __init__(
        self,
        input_genes: PositiveInt,
        drug_feature_dim: PositiveInt,
        output_genes: PositiveInt,
        graph: ExpressionBiologyGraph,
        settings: GraphMeanResponseSettings,
    ):
        """Build a direct predictor with separately declared input and output axes.

        Args:
            input_genes (int): Number of prepared control-expression coordinates.
            drug_feature_dim (int): Width of the prepared molecular fingerprints.
            output_genes (int): Number of genes on the prepared response axis.
            graph (ExpressionBiologyGraph): Aligned biological or rewired graph tensors.
            settings (GraphMeanResponseSettings): Validated graph and readout settings.

        Returns:
            None: Initialize the encoder and Linear–SiLU–Linear response head.
        """
        super().__init__()
        if graph.schema_version == 2 and output_genes != len(graph.response_gene_ids):
            raise ValueError("Response width must match the graph's explicit output gene axis.")
        self.input_genes = input_genes
        self.drug_feature_dim = drug_feature_dim
        self.output_genes = output_genes
        self.settings = settings
        self.context = BiologicalExpressionGraph(
            input_genes, drug_feature_dim, graph, settings.graph
        )
        self.response = nn.Sequential(
            nn.Linear(settings.graph.context_dim, settings.response_hidden_dim),
            nn.SiLU(),
            nn.Linear(settings.response_hidden_dim, output_genes),
        )

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Restore parameters without silently replacing the supplied graph's operators.

        Args:
            state_dict (Mapping[str, Any]): Saved model tensors.
            strict (bool): Require the complete model key set, as in PyTorch.
            assign (bool): Preserve saved tensor properties when loading, as in PyTorch.

        Returns:
            Any: PyTorch's report of missing and unexpected state keys.
        """
        current = self.state_dict()
        protected = [
            "context.expression_index",
            "context.observed",
            *(f"context.operator_{index}" for index in range(7)),
        ]
        for name in protected:
            if name not in state_dict:
                continue
            saved, expected = state_dict[name], current[name]
            if (
                not isinstance(saved, torch.Tensor)
                or saved.layout != expected.layout
                or saved.dtype != expected.dtype
                or saved.shape != expected.shape
            ):
                raise ValueError(f"Saved graph buffer {name} differs from the supplied graph.")
            saved, expected = saved.detach().cpu(), expected.detach().cpu()
            if expected.layout == torch.sparse_coo:
                saved, expected = saved.coalesce(), expected.coalesce()
                equal = torch.equal(saved.indices(), expected.indices()) and torch.equal(
                    saved.values(), expected.values()
                )
            else:
                equal = torch.equal(saved, expected)
            if not equal:
                raise ValueError(f"Saved graph buffer {name} differs from the supplied graph.")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(
        self,
        control_mean: torch.Tensor,
        control_spread: torch.Tensor,
        fingerprints: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Predict expression changes through the shared graph and direct routes.

        Args:
            control_mean (torch.Tensor): Standardized control means [batch, input_genes].
            control_spread (torch.Tensor): Population standard deviations on the same
                gene scale [batch, input_genes]; they are not centered.
            fingerprints (torch.Tensor): Molecular features [batch, drug_feature_dim].
            targets (torch.Tensor): Binary target annotations [batch, graph_nodes].

        Returns:
            torch.Tensor: Predicted log-expression changes [batch, output_genes].
        """
        condition = self.context.forward_summaries(
            control_mean, control_spread, fingerprints, targets
        )
        return self.response(condition)
