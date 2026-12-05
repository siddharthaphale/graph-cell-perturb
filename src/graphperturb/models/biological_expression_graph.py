"""Encode treatment and untreated expression through typed biological relations."""

from typing import Literal

import torch
from pydantic import PositiveInt
from torch import nn
from torch_geometric.nn import SimpleConv

from graphperturb.graphs.expression_biology import ExpressionBiologyGraph
from graphperturb.utils.validation import StrictModel, validate_arguments


class BiologicalExpressionGraphSettings(StrictModel):
    """Set the finite architecture shared by biological and nodewise controls."""

    hidden: PositiveInt
    layers: PositiveInt
    context_dim: PositiveInt
    propagation: Literal["biological", "nodewise"]


class _RelationLayer(nn.Module):
    """Use PyG sparse aggregation with independently learned relation transforms."""

    def __init__(self, hidden: int, relations: int):
        """Build parameter-matched message and nodewise transformations.

        Args:
            hidden (int): Node-state width.
            relations (int): Number of computational relation types.

        Returns:
            None: Initialize relation transforms and a residual update.
        """
        super().__init__()
        self.relations = nn.ModuleList(
            [nn.Linear(hidden, hidden, bias=False) for _ in range(relations)]
        )
        self.self_projection = nn.Linear(hidden, hidden)
        self.normalization = nn.LayerNorm(hidden)
        self.message_scale = nn.Parameter(torch.zeros(()))
        # Saved operators already contain incoming-degree normalization. Summing their
        # weighted messages preserves the relation mean; mean aggregation would divide twice.
        # This parameter-free layer leaves checkpoint tensors and optimizer ordering intact.
        self.aggregation = SimpleConv(aggr="sum", combine_root=None)

    def forward(self, state: torch.Tensor, operators: list[torch.Tensor]) -> torch.Tensor:
        """Aggregate typed messages or the matched nodewise control.

        Args:
            state (torch.Tensor): Node states [batch, nodes, hidden].
            operators (list[torch.Tensor]): Normalized sparse adjacency or diagonal controls.

        Returns:
            torch.Tensor: Updated node states with a learnable zero-message option.
        """
        batch, nodes, hidden = state.shape
        flat = state.permute(1, 0, 2).reshape(nodes, batch * hidden)
        message = torch.zeros_like(state)
        for projection, operator in zip(self.relations, operators, strict=True):
            aggregated = (
                self.aggregation(flat, operator).reshape(nodes, batch, hidden).permute(1, 0, 2)
            )
            message = message + projection(aggregated)
        # A bounded, signed coefficient permits ignoring connectivity and does not impose
        # agreement between neighbouring gene perturbation effects.
        update = self.self_projection(state) + torch.tanh(self.message_scale) * message
        return self.normalization(state + torch.nn.functional.silu(update))


class BiologicalExpressionGraph(nn.Module):
    """Condition a shared expression generator on explicit biological graph tensors."""

    @validate_arguments
    def __init__(
        self,
        genes: PositiveInt,
        drug_feature_dim: PositiveInt,
        graph: ExpressionBiologyGraph,
        settings: BiologicalExpressionGraphSettings,
    ):
        """Build the complete graph encoder and its direct control/fingerprint route.

        Args:
            genes (int): Number of untreated-expression conditioning coordinates.
            drug_feature_dim (int): Molecular feature width, shared across all drugs.
            graph (ExpressionBiologyGraph): Static graph with response-column mapping.
            settings (BiologicalExpressionGraphSettings): Validated architecture settings.

        Returns:
            None: Register graph operators and construct trainable layers.
        """
        super().__init__()
        if graph.schema_version == 2 and genes != len(graph.expression_gene_ids):
            raise ValueError("Graph conditioning width must match its explicit input gene axis.")
        if (graph.expression_index >= genes).any():
            raise ValueError("Graph expression indices exceed supplied conditioning width.")
        self.settings = settings
        self.context_dim = settings.context_dim
        self.register_buffer("expression_index", graph.expression_index.clone())
        self.register_buffer("observed", graph.expression_index >= 0)
        # Build the common direct route first so a shared seed gives the mean-only
        # generator exactly the same initial function while the graph scale is zero.
        self.residual = nn.Sequential(
            nn.Linear(genes + drug_feature_dim, settings.context_dim),
            nn.SiLU(),
            nn.Linear(settings.context_dim, settings.context_dim),
        )
        self.node_identity = nn.Parameter(torch.empty(len(graph.symbols), settings.hidden))
        nn.init.normal_(self.node_identity, std=0.02)
        # Each node sees untreated mean/standard deviation, expression availability,
        # and exact target annotation. Molecular identity has its own transferable route.
        self.node_input = nn.Linear(4, settings.hidden)
        self.layers = nn.ModuleList(
            [_RelationLayer(settings.hidden, 7) for _ in range(settings.layers)]
        )
        self.graph_readout = nn.Linear(2 * settings.hidden + 1, settings.context_dim)
        self.graph_scale = nn.Parameter(torch.zeros(()))
        self._register_operators(graph, settings.propagation)

    def _register_operators(self, graph: ExpressionBiologyGraph, propagation: str) -> None:
        """Add reverse computational edges after any biological-edge rewiring.

        Args:
            graph (ExpressionBiologyGraph): Biological relations without inverse edges.
            propagation (str): Real adjacency or degree-informed nodewise control.

        Returns:
            None: Register seven sparse operators as checkpoint buffers.
        """
        nodes = len(graph.symbols)
        edges = []
        for relation in range(4):
            pair = graph.edge_index[:, graph.edge_type == relation]
            if relation < 3:
                edges.extend([pair, pair.flip(0)])
            else:
                edges.append(torch.cat([pair, pair.flip(0)], dim=1))
        for i, pair in enumerate(edges):
            source, target = pair
            degree = torch.bincount(target, minlength=nodes).float()
            if propagation == "nodewise":
                active = torch.where(degree > 0)[0]
                index, weight = torch.stack([active, active]), torch.ones(len(active))
            else:
                index = torch.stack([target, source])
                weight = degree[target].reciprocal()
            operator = torch.sparse_coo_tensor(
                index, weight, (nodes, nodes), check_invariants=True
            ).coalesce()
            self.register_buffer(f"operator_{i}", operator)

    def encode_nodes(self, controls: torch.Tensor, drug_targets: torch.Tensor) -> torch.Tensor:
        """Compute gene states using shared control statistics and typed relations.

        Args:
            controls (torch.Tensor): Standardized untreated cells [batch, cells, genes].
            drug_targets (torch.Tensor): Binary annotations [batch, graph nodes].

        Returns:
            torch.Tensor: Gene states [batch, graph nodes, hidden].
        """
        mean, spread = controls.mean(1), controls.std(1, correction=0)
        return self.encode_node_summaries(mean, spread, drug_targets)

    def encode_node_summaries(
        self,
        mean: torch.Tensor,
        spread: torch.Tensor,
        drug_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Encode cached control moments without changing the cell-based information path.

        Args:
            mean (torch.Tensor): Standardized control means [batch, genes].
            spread (torch.Tensor): Control population standard deviations [batch, genes],
                divided by the same positive gene scales used for the means.
            drug_targets (torch.Tensor): Binary annotations [batch, graph nodes].

        Returns:
            torch.Tensor: Gene states [batch, graph nodes, hidden].
        """
        columns = self.expression_index.clamp_min(0)
        observed = self.observed.to(mean.dtype).expand(len(mean), -1)
        values = torch.stack(
            [mean[:, columns] * observed, spread[:, columns] * observed, observed, drug_targets],
            dim=-1,
        )
        state = self.node_input(values) + self.node_identity[None]
        # PyG's fused sparse path uses CSR. Convert once per forward and reuse across
        # layers, retaining the saved COO buffers and their graph-identity checks.
        operators = [getattr(self, f"operator_{i}").to_sparse_csr() for i in range(7)]
        for layer in self.layers:
            state = layer(state, operators)
        return state

    def forward(
        self, controls: torch.Tensor, drug_features: torch.Tensor, drug_targets: torch.Tensor
    ) -> torch.Tensor:
        """Encode a treatment without drug-identity parameters or response lookups.

        Args:
            controls (torch.Tensor): Untreated expression [batch, cells, genes].
            drug_features (torch.Tensor): Molecular features [batch, feature width].
            drug_targets (torch.Tensor): Binary target annotations [batch, graph nodes].

        Returns:
            torch.Tensor: Condition vector [batch, context_dim] for a common generator.
        """
        return self.forward_summaries(
            controls.mean(1), controls.std(1, correction=0), drug_features, drug_targets
        )

    def forward_summaries(
        self,
        mean: torch.Tensor,
        spread: torch.Tensor,
        drug_features: torch.Tensor,
        drug_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the same treatment from already validated, cached control moments.

        Args:
            mean (torch.Tensor): Standardized control means [batch, genes].
            spread (torch.Tensor): Control population standard deviations [batch, genes],
                divided by the same positive gene scales used for the means.
            drug_features (torch.Tensor): Molecular features [batch, feature width].
            drug_targets (torch.Tensor): Binary annotations [batch, graph nodes].

        Returns:
            torch.Tensor: Condition vector [batch, context_dim].
        """
        state = self.encode_node_summaries(mean, spread, drug_targets)
        observed = self.observed.to(state.dtype)
        population = (state * observed[None, :, None]).sum(1) / observed.sum().clamp_min(1)
        count = drug_targets.sum(1, keepdim=True)
        targets = (state * drug_targets[:, :, None]).sum(1) / count.clamp_min(1)
        graph = self.graph_readout(
            torch.cat([population, targets, (count == 0).to(state.dtype)], dim=1)
        )
        residual = self.residual(torch.cat([mean, drug_features], dim=1))
        return residual + torch.tanh(self.graph_scale) * graph
