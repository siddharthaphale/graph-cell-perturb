"""PyG aggregation for the PRISM walkthrough, with shared benchmark model code."""

import torch
from torch_geometric.nn.aggr import MeanAggregation

from graphperturb.models.prism_signaling import RelationalLayer

_MEAN_AGGREGATION = MeanAggregation()


class PyGRelationalLayer(RelationalLayer):
    """Use PyG to reduce the same typed, optionally gated edge messages."""

    def _aggregate(
        self, message: torch.Tensor, target: torch.Tensor, num_nodes: int
    ) -> torch.Tensor:
        """Reduce incoming messages for one relation along the edge axis.

        Args:
            message (torch.Tensor): Relation messages shaped [cells, edges, width].
            target (torch.Tensor): Receiver node index per edge.
            num_nodes (int): Number of proteins, including isolated receivers.

        Returns:
            torch.Tensor: Receiver means shaped [cells, proteins, width].
        """
        return _MEAN_AGGREGATION(message, index=target, dim_size=num_nodes, dim=1)
