"""A response-free, six-protein example for the standalone PyG walkthrough."""

import torch
from torch_geometric.data import Data

from graphperturb.models.prism_pyg import PyGRelationalLayer
from graphperturb.models.prism_signaling import GraphModelSettings, make_matched_model


def toy_inputs() -> tuple[Data, torch.Tensor, torch.Tensor]:
    """Create typed forward/inverse edges, expression and two toy compounds.

    Returns:
        tuple: PyG graph, toy fingerprints [drugs, bits], and target weights [drugs, nodes].
    """
    forward = torch.tensor([[0, 1, 2, 3], [2, 2, 3, 4]])
    graph = Data(
        x=torch.tensor([[0.2], [-0.1], [0.4], [0.8], [-0.3], [0.5]]),
        edge_index=torch.cat((forward, forward.flip(0)), dim=1),
        edge_type=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
        cell_context=torch.tensor([[0.4, -0.2, 0.1]]),
        num_nodes=6,
    )
    fingerprints = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]])
    target_pool = torch.tensor([[0.5, 0, 0.5, 0, 0, 0], [0.0, 0, 0, 0, 1.0, 0]])
    return graph, fingerprints, target_pool


def check_aggregation(
    graph: Data, fingerprints: torch.Tensor, target_pool: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Compare native and PyG forwards and gradients for each propagation variant.

    Args:
        graph (Data): Toy protein graph with one cell's expression and context.
        fingerprints (torch.Tensor): Toy chemical bits, one row per compound.
        target_pool (torch.Tensor): Target pooling weights in the toy node order.

    Returns:
        dict[str, torch.Tensor]: One illustrative residual prediction per cell and compound.
    """
    settings = GraphModelSettings(
        seed=224,
        hidden=8,
        gene_embedding=4,
        context_width=4,
        drug_width=4,
        gate_hidden=4,
        gate_initial_bias=2.0,
        layers=2,
    )
    arguments = (
        graph.x.T,
        graph.cell_context,
        fingerprints,
        target_pool,
        graph.edge_index,
        graph.edge_type,
    )
    predictions = {}
    for arm in ("static", "local", "local_global", "no_propagation"):
        native = make_matched_model(graph.num_nodes, 4, 3, 4, settings, arm)
        pyg = make_matched_model(graph.num_nodes, 4, 3, 4, settings, arm)
        for i, layer in enumerate(pyg.layers):
            replacement = PyGRelationalLayer(8, 4, 4, arm, 4, 2.0)
            replacement.load_state_dict(layer.state_dict())
            pyg.layers[i] = replacement
        # The benchmark initializes its head to zero. Give the demo a nonzero readout and
        # gates that react to features so the backward check exercises the message weights.
        with torch.no_grad():
            native.head[-1].weight.uniform_(-0.2, 0.2)
            for layer in native.layers:
                for gate in layer.gates:
                    gate[-1].weight.uniform_(-0.1, 0.1)
        pyg.load_state_dict(native.state_dict())
        reference, ref_penalty, ref_gates = native(*arguments)
        output, penalty, gates = pyg(*arguments)
        torch.testing.assert_close(output, reference)
        torch.testing.assert_close(penalty, ref_penalty)
        torch.testing.assert_close(gates, ref_gates)
        (reference.square().mean() + ref_penalty).backward()
        (output.square().mean() + penalty).backward()
        for expected, actual in zip(native.parameters(), pyg.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad)
            if actual.grad is not None and not torch.isfinite(actual.grad).all():
                raise FloatingPointError("The PyG smoke check produced nonfinite gradients.")
        predictions[arm] = output.detach()
    return predictions
