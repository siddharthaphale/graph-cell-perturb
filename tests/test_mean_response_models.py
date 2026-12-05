"""Qualify direct mean-response paths, native gate startup, and saved-model replay."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from pydantic import ValidationError

from graphperturb.graphs.expression_biology import (
    ExpressionBiologyGraph,
    rewire_expression_biology_graph,
)
from graphperturb.models.biological_expression_graph import (
    BiologicalExpressionGraph,
    BiologicalExpressionGraphSettings,
)
from graphperturb.models.mean_response import (
    GraphMeanResponse,
    GraphMeanResponseSettings,
    MeanResponseMLP,
    MeanResponseMLPSettings,
)


def _graph() -> ExpressionBiologyGraph:
    """Construct a graph with every relation and unobserved target nodes.

    Returns:
        ExpressionBiologyGraph: Small typed graph with rewiring opportunities.
    """
    edges = [
        (0, 1, 0),
        (2, 3, 0),
        (4, 5, 0),
        (6, 7, 0),
        (1, 2, 1),
        (3, 4, 1),
        (5, 6, 1),
        (7, 0, 1),
        (0, 2, 2),
        (4, 6, 2),
        (1, 3, 2),
        (5, 7, 2),
        (0, 3, 3),
        (1, 4, 3),
        (2, 5, 3),
        (6, 7, 3),
    ]
    array = torch.tensor(edges)
    return ExpressionBiologyGraph(
        symbols=list("ABCDEFGH"),
        expression_index=torch.tensor([0, 1, 2, -1, -1, -1, -1, -1]),
        edge_index=array[:, :2].T,
        edge_type=array[:, 2],
        drug_ids=["dmso", "drug"],
        drug_targets=torch.tensor([[0.0] * 8, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]),
        audit={},
    )


def _settings(propagation: str = "biological") -> GraphMeanResponseSettings:
    """Declare small graph and response widths for synthetic CPU qualification.

    Args:
        propagation (str): Biological aggregation or its nodewise control.

    Returns:
        GraphMeanResponseSettings: Explicit fixture architecture.
    """
    return GraphMeanResponseSettings(
        response_hidden_dim=12,
        graph=BiologicalExpressionGraphSettings(
            hidden=8, layers=2, context_dim=6, propagation=propagation
        ),
    )


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct diverse cached moments, fingerprints, and fixed target indicators.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Eight aligned
            synthetic control means, spreads, fingerprints, and target masks.
    """
    generator = torch.Generator().manual_seed(701)
    return (
        torch.randn(8, 3, generator=generator),
        torch.rand(8, 3, generator=generator) + 0.2,
        torch.randn(8, 5, generator=generator),
        _graph().drug_targets.repeat(4, 1),
    )


def _gradient_sum(parameters) -> float:
    """Sum absolute gradients without treating absent gradients as evidence of activity.

    Args:
        parameters (Iterable[nn.Parameter]): Parameters belonging to one information path.

    Returns:
        float: Absolute gradient sum, with absent gradients contributing zero.
    """
    return sum(
        float(parameter.grad.abs().sum()) for parameter in parameters if parameter.grad is not None
    )


class MeanResponseModelTests(unittest.TestCase):
    """Check physical response outputs and matched graph information paths."""

    def test_strict_architectures_and_separate_graph_axes(self):
        """Reject coercible widths and disagreement with explicit graph input/output axes."""
        for bad in (True, 1.5, "8", 0):
            with self.subTest(width=bad), self.assertRaises(ValidationError):
                MeanResponseMLPSettings(hidden_dim=bad)
            with self.subTest(response_width=bad), self.assertRaises(ValidationError):
                GraphMeanResponseSettings(response_hidden_dim=bad, graph=_settings().graph)
            with self.subTest(input_width=bad), self.assertRaises(ValidationError):
                MeanResponseMLP(bad, 4, MeanResponseMLPSettings(hidden_dim=12))
        graph = ExpressionBiologyGraph(
            **{
                **_graph().model_dump(),
                "schema_version": 2,
                "expression_gene_ids": ["gene_a", "gene_b", "gene_c"],
                "response_gene_ids": ["gene_a", "gene_c"],
            }
        )
        model = GraphMeanResponse(3, 5, 2, graph, _settings())
        self.assertEqual(model(*_inputs()).shape, (8, 2))
        with self.assertRaisesRegex(ValueError, "output gene axis"):
            GraphMeanResponse(3, 5, 4, graph, _settings())
        with self.assertRaisesRegex(ValueError, "input gene axis"):
            GraphMeanResponse(4, 5, 2, graph, _settings())

    def test_cached_moments_preserve_cell_encoder_outputs_and_gradients(self):
        """Match cell-based values and parameter derivatives while retaining control spread."""
        torch.manual_seed(23)
        encoder = BiologicalExpressionGraph(3, 5, _graph(), _settings().graph)
        with torch.no_grad():
            encoder.graph_scale.fill_(0.7)
            for layer in encoder.layers:
                layer.message_scale.fill_(0.4)
        cells = torch.randn(8, 6, 3)
        _, _, fingerprints, targets = _inputs()
        mean, spread = cells.mean(1), cells.std(1, correction=0)
        torch.testing.assert_close(
            encoder.encode_nodes(cells, targets),
            encoder.encode_node_summaries(mean, spread, targets),
            atol=0,
            rtol=0,
        )
        by_cells = encoder(cells, fingerprints, targets)
        by_cells.square().sum().backward()
        gradients = {name: parameter.grad.clone() for name, parameter in encoder.named_parameters()}
        encoder.zero_grad(set_to_none=True)
        by_summary = encoder.forward_summaries(mean, spread, fingerprints, targets)
        torch.testing.assert_close(by_cells, by_summary, atol=0, rtol=0)
        by_summary.square().sum().backward()
        for name, parameter in encoder.named_parameters():
            torch.testing.assert_close(gradients[name], parameter.grad, atol=0, rtol=0)
        without_spread = encoder.forward_summaries(
            mean, torch.zeros_like(spread), fingerprints, targets
        )
        self.assertGreater(float((by_summary - without_spread).detach().abs().max()), 1e-6)

    def test_dense_feature_variants_share_recipe_and_predict_changes(self):
        """Retain the common hidden/readout recipe while exposing supplied annotations."""
        settings = MeanResponseMLPSettings(hidden_dim=12)
        base = MeanResponseMLP(11, 4, settings)
        annotated = MeanResponseMLP(20, 4, settings)
        mean, spread, fingerprints, targets = _inputs()
        features = torch.cat([mean, spread, fingerprints], dim=1)
        missing = (targets.sum(1, keepdim=True) == 0).float()
        extended = torch.cat([features, targets, missing], dim=1)
        self.assertEqual(base(features).shape, (8, 4))
        self.assertEqual(annotated(extended).shape, (8, 4))
        self.assertIsInstance(base.response[1], torch.nn.SiLU)
        self.assertEqual(base.response[-1].weight.shape, annotated.response[-1].weight.shape)
        self.assertEqual(
            sum(parameter.numel() for parameter in annotated.parameters())
            - sum(parameter.numel() for parameter in base.parameters()),
            9 * settings.hidden_dim,
        )
        extended.requires_grad_(True)
        annotated(extended).square().sum().backward()
        self.assertGreater(float(extended.grad[:, 11:].abs().sum()), 0)
        with torch.no_grad():
            base.response[-1].weight.zero_()
            base.response[-1].bias.zero_()
        torch.testing.assert_close(base(features), torch.zeros(8, 4), atol=0, rtol=0)

    def test_matched_nodewise_retains_spread_targets_and_direct_routes(self):
        """Match capacity and initialization while retaining every supplied input path."""
        graph = _graph()
        torch.manual_seed(51)
        real = GraphMeanResponse(3, 5, 4, graph, _settings())
        torch.manual_seed(51)
        nodewise = GraphMeanResponse(3, 5, 4, graph, _settings("nodewise"))
        self.assertEqual(
            sum(parameter.numel() for parameter in real.parameters()),
            sum(parameter.numel() for parameter in nodewise.parameters()),
        )
        for (left_name, left), (right_name, right) in zip(
            real.named_parameters(), nodewise.named_parameters(), strict=True
        ):
            self.assertEqual(left_name, right_name)
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        inputs = _inputs()
        torch.testing.assert_close(real(*inputs), nodewise(*inputs), atol=0, rtol=0)
        for model in (real, nodewise):
            with torch.no_grad():
                model.context.graph_scale.fill_(0.7)
                for layer in model.context.layers:
                    layer.message_scale.fill_(0.4)
            active = model(*inputs)
            self.assertEqual(active.shape, (8, 4))
            for index in range(4):
                changed = list(inputs)
                changed[index] = torch.zeros_like(inputs[index])
                self.assertGreater(float((active - model(*changed)).detach().abs().max()), 1e-7)

    def test_native_zero_gates_open_relation_gradients_and_deliver_messages(self):
        """Qualify successive gradient paths from actual initialization over optimizer updates."""
        torch.manual_seed(37)
        model = GraphMeanResponse(3, 5, 4, _graph(), _settings())
        inputs = _inputs()
        generator = torch.Generator().manual_seed(91)
        target = torch.randn(8, 4, generator=generator)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.0001)
        self.assertEqual(float(model.context.graph_scale.detach()), 0)
        self.assertTrue(
            all(float(layer.message_scale.detach()) == 0 for layer in model.context.layers)
        )
        diagnostics = []
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(*inputs) - target).square().mean()
            self.assertTrue(bool(torch.isfinite(loss)))
            loss.backward()
            diagnostics.append(
                {
                    "outer": _gradient_sum([model.context.graph_scale]),
                    "inner": [
                        _gradient_sum([layer.message_scale]) for layer in model.context.layers
                    ],
                    "relations": [
                        _gradient_sum(layer.relations.parameters())
                        for layer in model.context.layers
                    ],
                    "direct": _gradient_sum(model.context.residual.parameters()),
                }
            )
            optimizer.step()
        self.assertGreater(diagnostics[0]["outer"], 0)
        self.assertGreater(diagnostics[0]["direct"], 0)
        self.assertEqual(diagnostics[0]["inner"], [0, 0])
        self.assertEqual(diagnostics[0]["relations"], [0, 0])
        self.assertTrue(all(value > 0 for value in diagnostics[1]["inner"]))
        self.assertEqual(diagnostics[1]["relations"], [0, 0])
        self.assertTrue(all(value > 0 for value in diagnostics[2]["relations"]))
        with torch.no_grad():
            active = model(*inputs)
            without_messages = deepcopy(model)
            for layer in without_messages.context.layers:
                layer.message_scale.zero_()
            self.assertGreater(float((active - without_messages(*inputs)).abs().max()), 1e-7)
            changed_edges = deepcopy(model)
            rewired = rewire_expression_biology_graph(_graph(), seed=101, attempts_per_edge=10)
            changed_edges.context._register_operators(rewired, "biological")
            self.assertGreater(float((active - changed_edges(*inputs)).abs().max()), 1e-7)

    def test_saved_settings_and_state_restore_direct_graph_and_dense_predictions(self):
        """Restore graph buffers, gates, and direct predictions with explicit saved settings."""
        torch.manual_seed(83)
        graph = rewire_expression_biology_graph(_graph(), seed=101, attempts_per_edge=10)
        model = GraphMeanResponse(3, 5, 4, graph, _settings())
        dense = MeanResponseMLP(11, 4, MeanResponseMLPSettings(hidden_dim=12))
        with torch.no_grad():
            model.context.graph_scale.fill_(-0.3)
            for layer in model.context.layers:
                layer.message_scale.fill_(0.6)
        inputs = _inputs()
        features = torch.cat(inputs[:3], dim=1)
        expected, expected_dense = model(*inputs), dense(features)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save(
                {
                    "graph_settings": model.settings.model_dump(),
                    "graph_state": model.state_dict(),
                    "dense_settings": dense.settings.model_dump(),
                    "dense_state": dense.state_dict(),
                },
                checkpoint,
            )
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            restored = GraphMeanResponse(
                3, 5, 4, graph, GraphMeanResponseSettings.model_validate(saved["graph_settings"])
            )
            restored.load_state_dict(saved["graph_state"], strict=True)
            restored_dense = MeanResponseMLP(
                11, 4, MeanResponseMLPSettings.model_validate(saved["dense_settings"])
            )
            restored_dense.load_state_dict(saved["dense_state"], strict=True)
        torch.testing.assert_close(expected, restored(*inputs), atol=0, rtol=0)
        torch.testing.assert_close(expected_dense, restored_dense(features), atol=0, rtol=0)

    def test_restoration_rejects_same_shape_different_graph_before_loading_weights(self):
        """Prevent saved sparse operators from silently replacing the requested graph."""
        real = GraphMeanResponse(3, 5, 4, _graph(), _settings())
        rewired = rewire_expression_biology_graph(_graph(), seed=101, attempts_per_edge=10)
        other = GraphMeanResponse(3, 5, 4, rewired, _settings())
        before = other.response[0].weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "Saved graph buffer"):
            other.load_state_dict(real.state_dict())
        torch.testing.assert_close(before, other.response[0].weight, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
