"""Compare static, local, and local plus global relational propagation with shared inputs."""

from __future__ import annotations

from typing import Any, Literal

import torch
from pydantic import PositiveInt
from torch import nn

from graphperturb.utils.validation import StrictModel, validate_arguments

GraphArm = Literal[
    "fingerprint_mlp",
    "no_propagation",
    "static",
    "local",
    "local_global",
    "fingerprint_mlp_sum",
    "fingerprint_mlp_product",
    "static_sum",
    "static_product",
]


class GraphModelSettings(StrictModel):
    """Declare the common architecture without selecting experimental configuration files."""

    seed: int
    hidden: PositiveInt
    gene_embedding: PositiveInt
    context_width: PositiveInt
    drug_width: PositiveInt
    gate_hidden: PositiveInt
    gate_initial_bias: float
    layers: PositiveInt


def _arm_components(arm: str) -> tuple[str, str | None]:
    """Separate a declared readout ablation from its propagation backbone.

    Args:
        arm (str): Validated architecture arm from the experiment settings.

    Returns:
        tuple[str, str | None]: Backbone name and explicit sum/product feature rule.
    """
    for mode in ("sum", "product"):
        for backbone in ("fingerprint_mlp", "static"):
            if arm == f"{backbone}_{mode}":
                return backbone, mode
    if arm in ("fingerprint_mlp", "no_propagation", "static", "local", "local_global"):
        return arm, None
    raise ValueError(f"Unknown model arm: {arm}")


class _PairInteractionFeatures(nn.Module):
    """Append equally sized sum or product features from the same encoded inputs."""

    def __init__(self, node_width: int, context_width: int, drug_width: int, mode: str) -> None:
        """Create the common context projection for a matched readout comparison.

        Args:
            node_width (int): Target-pooled protein feature width.
            context_width (int): Encoded pretreatment context width.
            drug_width (int): Encoded fingerprint and appended feature width.
            mode (str): Explicit sum or elementwise-product operation.

        Returns:
            None: Initialize equally sized trainable readout components.
        """
        super().__init__()
        self.node_width = node_width
        self.context_width = context_width
        self.mode = mode
        self.context_projection = nn.Linear(context_width, drug_width, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Append matched features without changing the original predictor inputs.

        Args:
            features (torch.Tensor): Concatenated target, context and drug features.

        Returns:
            torch.Tensor: Original features followed by the specified pair features.
        """
        context_end = self.node_width + self.context_width
        context = self.context_projection(features[..., self.node_width : context_end])
        drug = features[..., context_end:]
        extra = context * drug if self.mode == "product" else context + drug
        return torch.cat((features, extra), dim=-1)


class RelationalLayer(nn.Module):
    """Mean relation-specific messages, with optional scalar sigmoid edge gates."""

    def __init__(
        self,
        width: int,
        relations: int,
        context_width: int,
        arm: str,
        gate_hidden: int,
        gate_bias: float,
    ) -> None:
        """Initialize relation transforms, a root transform, and any edge-gating MLPs.

        Args:
            width (int): Hidden dimension of a protein state.
            relations (int): Number of forward and inverse relation types.
            context_width (int): Width of the encoded whole-cell vector.
            arm (str): Static, gated, or nodewise propagation variant.
            gate_hidden (int): Width of the per-relation edge-gating MLP.
            gate_bias (float): Initial logit before the gate learns input dependence.

        Returns:
            None: Initialize the trainable layer parameters.
        """
        super().__init__()
        self.arm, self.relations = arm, relations
        self.root = nn.Linear(width, width)
        self.weights = nn.Parameter(torch.empty(relations, width, width))
        nn.init.xavier_uniform_(self.weights)
        self.weights.requires_grad_(arm not in ("no_propagation", "fingerprint_mlp"))
        extra = context_width if arm == "local_global" else 0
        self.gates = nn.ModuleList()
        if arm in ("local", "local_global"):
            for _ in range(relations):
                gate = nn.Sequential(
                    nn.Linear(2 * width + extra, gate_hidden), nn.ReLU(), nn.Linear(gate_hidden, 1)
                )
                nn.init.zeros_(gate[-1].weight)
                nn.init.constant_(gate[-1].bias, gate_bias)
                self.gates.append(gate)

    def forward(
        self,
        states: torch.Tensor,
        context: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> Any:
        """Sum the root transform and the mean incoming messages from each relation.

        Args:
            states (torch.Tensor): Protein states shaped [cells, proteins, width].
            context (torch.Tensor): Whole-cell features shaped [cells, context width].
            edge_index (torch.Tensor): Sender and receiver indices shaped [2, edges].
            edge_type (torch.Tensor): One directed relation ID per edge.

        Returns:
            tuple: Updated protein states, mean squared gate deviation from one, and
                optional gate mean, variance, and saturation fraction.
        """
        out = self.root(states)
        penalties, gates = [], []
        if self.arm == "no_propagation":
            return torch.relu(out), states.new_zeros(()), None
        n = states.shape[1]
        for relation in range(self.relations):
            edges = edge_index[:, edge_type == relation]
            if edges.shape[1] == 0:
                continue
            # Keep the relation loop explicit so each receiver mean has its own denominator.
            source, target = edges
            sent, received = states[:, source], states[:, target]
            message = sent @ self.weights[relation]
            if self.arm in ("local", "local_global"):
                values = [sent, received]
                if self.arm == "local_global":
                    values.append(context[:, None, :].expand(-1, len(source), -1))
                alpha = torch.sigmoid(self.gates[relation](torch.cat(values, dim=-1)))
                message = message * alpha
                penalties.append((1 - alpha).square().mean())
                gates.append(alpha.detach().reshape(-1))
            out = out + self._aggregate(message, target, n)
        penalty = torch.stack(penalties).mean() if penalties else states.new_zeros(())
        summary = None
        if gates:
            alpha = torch.cat(gates)
            summary = torch.stack(
                (
                    alpha.mean(),
                    alpha.var(unbiased=False),
                    ((alpha < 0.01) | (alpha > 0.99)).float().mean(),
                )
            )
        return torch.relu(out), penalty, summary

    def _aggregate(
        self, message: torch.Tensor, target: torch.Tensor, num_nodes: int
    ) -> torch.Tensor:
        """Average one relation's incoming messages separately for each receiver.

        Args:
            message (torch.Tensor): Typed edge messages shaped [cells, edges, width].
            target (torch.Tensor): Receiver index for each edge of this relation.
            num_nodes (int): Number of proteins, including isolated receivers.

        Returns:
            torch.Tensor: Receiver means shaped [cells, proteins, width].
        """
        degree = torch.bincount(target, minlength=num_nodes).clamp_min(1).to(message.dtype)
        aggregation = message.new_zeros((message.shape[0], num_nodes, message.shape[-1]))
        aggregation.index_add_(1, target, message)
        return aggregation / degree[None, :, None]


class BiologicalRegressor(nn.Module):
    """Use the same context head and target pooling across propagation variants."""

    def __init__(
        self,
        nodes: int,
        relations: int,
        components: int,
        fingerprint_width: int,
        config: dict[str, Any],
        arm: str,
    ) -> None:
        """Build the protein, expression, and fingerprint encoders and the residual head.

        Args:
            nodes (int): Number of proteins with learned embeddings.
            relations (int): Number of forward and inverse relation types.
            components (int): Number of fitted whole-cell expression components.
            fingerprint_width (int): Number of chemical fingerprint bits per treatment.
            config (dict[str, Any] | GraphModelSettings): Encoder and layer settings.
            arm (str): Architecture variant controlling propagation and readout.

        Returns:
            None: Initialize the model with a zero-initialized residual readout.
        """
        super().__init__()
        config = config.model_dump() if isinstance(config, GraphModelSettings) else config
        arm, readout = _arm_components(arm)
        self.arm = arm
        h, e, c, d = (
            config[k] for k in ("hidden", "gene_embedding", "context_width", "drug_width")
        )
        self.hidden = h
        # Construct identical common encoders/head before constructing arm-specific gates.
        self.genes = nn.Embedding(nodes, e)
        self.node_input = nn.Linear(e + 1, h)
        self.context_encoder = nn.Sequential(nn.Linear(components, c), nn.ReLU())
        self.drug_encoder = nn.Sequential(
            nn.Linear(fingerprint_width, 32), nn.ReLU(), nn.Linear(32, d), nn.ReLU()
        )
        self.head = nn.Sequential(nn.Linear(h + c + d, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.layers = nn.ModuleList(
            [
                RelationalLayer(
                    h, relations, c, arm, config["gate_hidden"], config["gate_initial_bias"]
                )
                for _ in range(config["layers"])
            ]
        )
        # Build the original backbone first so its initialized weights stay identical.
        if readout is not None:
            self.head = nn.Sequential(
                _PairInteractionFeatures(h, c, d, readout),
                nn.Linear(h + c + 2 * d, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        if arm == "fingerprint_mlp":
            for module in (self.genes, self.node_input, self.layers):
                module.requires_grad_(False)

    def forward(
        self,
        node_expression: torch.Tensor,
        cell_context: torch.Tensor,
        fingerprints: torch.Tensor,
        target_pool: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> Any:
        """Predict treatment residuals from cell expression, target proteins, and fingerprints.

        Args:
            node_expression (torch.Tensor): Scaled expression shaped [cells, proteins].
            cell_context (torch.Tensor): Fitting-cell PCA scores shaped [cells, components].
            fingerprints (torch.Tensor): ECFP4 bits shaped [treatments, bits].
            target_pool (torch.Tensor): Target averaging weights shaped [treatments, proteins].
            edge_index (torch.Tensor): Sender and receiver indices shaped [2, edges].
            edge_type (torch.Tensor): One directed relation ID per edge.

        Returns:
            tuple: Residuals shaped [cells, treatments], the summed layer gate penalty,
                and optional layer-averaged gate statistics.
        """
        context = self.context_encoder(cell_context)
        drug = self.drug_encoder(fingerprints)
        if self.arm == "fingerprint_mlp":
            pooled = context.new_zeros((len(context), len(drug), self.hidden))
            features = torch.cat(
                (
                    pooled,
                    context[:, None].expand(-1, len(drug), -1),
                    drug[None].expand(len(context), -1, -1),
                ),
                dim=-1,
            )
            return self.head(features).squeeze(-1), context.new_zeros(()), None
        genes = self.genes.weight[None].expand(node_expression.shape[0], -1, -1)
        states = torch.relu(self.node_input(torch.cat((node_expression[..., None], genes), dim=-1)))
        penalty, summaries = states.new_zeros(()), []
        for layer in self.layers:
            states, cost, summary = layer(states, context, edge_index, edge_type)
            penalty = penalty + cost
            if summary is not None:
                summaries.append(summary)
        # One graph encoding per cell is shared by every treatment in the batch.
        pooled = torch.einsum("dn,bnh->bdh", target_pool, states)
        features = torch.cat(
            (
                pooled,
                context[:, None].expand(-1, len(drug), -1),
                drug[None].expand(len(context), -1, -1),
            ),
            dim=-1,
        )
        return (
            self.head(features).squeeze(-1),
            penalty,
            torch.stack(summaries).mean(0) if summaries else None,
        )


@validate_arguments
def make_matched_model(
    nodes: PositiveInt,
    relations: PositiveInt,
    components: PositiveInt,
    fp_width: PositiveInt,
    config: dict | GraphModelSettings,
    arm: GraphArm,
) -> BiologicalRegressor:
    """Initialize common weights identically despite different gate-module RNG consumption.

    Args:
        nodes (PositiveInt): Number of proteins with learned embeddings.
        relations (PositiveInt): Number of directed relation types, including inverses.
        components (PositiveInt): Count of fitting-derived expression components.
        fp_width (PositiveInt): Width of each compound fingerprint.
        config (dict | GraphModelSettings): Resolved common feature, model, and fitting
            settings.
        arm (GraphArm): Propagation and readout variant to initialize.

    Returns:
        BiologicalRegressor: Model with shared initial weights and arm-specific gates.
    """
    settings = (
        config
        if isinstance(config, GraphModelSettings)
        else GraphModelSettings.model_validate(
            {key: value for key, value in config.items() if key in GraphModelSettings.model_fields}
        )
    )
    torch.manual_seed(settings.seed)
    _, readout = _arm_components(arm)
    reference_arm = "static" if readout is None else f"static_{readout}"
    reference = BiologicalRegressor(nodes, relations, components, fp_width, settings, reference_arm)
    common = reference.state_dict()
    torch.manual_seed(settings.seed)
    model = BiologicalRegressor(nodes, relations, components, fp_width, settings, arm)
    result = model.load_state_dict(common, strict=False)
    if result.unexpected_keys or any("gates" not in name for name in result.missing_keys):
        raise ValueError("Variant failed to restore the common initialized backbone.")
    return model
