"""Independently qualify mean-response fitting, references, and artifact restoration."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import polars as pl
import torch
from test_mean_response_models import _settings as graph_settings
from test_mean_response_preparation import _fixture
from torch import nn

from graphperturb.data_loaders.drug_response import (
    MeanResponsePreparationSettings,
    PreparedMeanResponseData,
    mean_response_population_weights,
    prepare_mean_response_data,
)
from graphperturb.graphs.expression_biology import ExpressionBiologyGraph
from graphperturb.models.mean_response import (
    GraphMeanResponseSettings,
    MeanResponseMLP,
    MeanResponseMLPInputTransform,
    MeanResponseMLPSettings,
    mlp_input_transform_definition,
)
from graphperturb.training import mean_response as fitting
from graphperturb.utils.artifacts import compute_file_sha256


class _ConstantPredictor(nn.Module):
    """Expose one optimizer-controlled scalar independently of the architecture."""

    def __init__(self, input_transform=None):
        """Initialize a zero change prediction.

        Args:
            input_transform (MeanResponseMLPInputTransform | None): Synthetic saved buffers.

        Returns:
            None: Store one trainable coefficient.
        """
        super().__init__()
        self.value = nn.Parameter(torch.zeros(()))
        if input_transform is not None:
            for name, value in (
                ("input_center", input_transform.center),
                ("input_scale", input_transform.scale),
                ("input_active", input_transform.active),
            ):
                self.register_buffer(name, torch.tensor(value))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Expand the shared change over two output genes.

        Args:
            features (torch.Tensor): Row-aligned feature matrix.

        Returns:
            torch.Tensor: Constant changes with shape [rows, 2].
        """
        return self.value.expand(len(features), 2)


def _fit_settings(**overrides) -> fitting.MeanResponseFitSettings:
    """Declare a small finite synthetic fitting recipe without research defaults.

    Args:
        **overrides (object): Explicit replacement values for a test case.

    Returns:
        MeanResponseFitSettings: Validated synthetic fitting and selection controls.
    """
    values = {
        "seed": 37,
        "steps": 3,
        "validation_every": 1,
        "validation_patience": 8,
        "validation_minimum_improvement": 0.0,
        "learning_rate": 0.01,
        "weight_decay": 0.0001,
        "batch_size": 64,
        "gradient_clip": 5.0,
        "feature_scale_floor": 0.01,
        "ridge_penalties": [0.01, 0.1, 1.0, 10.0, 100.0],
        "mlp": MeanResponseMLPSettings(hidden_dim=8),
        "graph": GraphMeanResponseSettings.model_validate(graph_settings().model_dump()),
        "precision": "float32",
    }
    values.update(overrides)
    return fitting.MeanResponseFitSettings.model_validate(values)


def _replace_data(
    inputs: fitting.MeanResponseFitInputs, **changes
) -> fitting.MeanResponseFitInputs:
    """Revalidate changed synthetic prepared arrays while retaining unrelated input bindings.

    Args:
        inputs (MeanResponseFitInputs): Original synthetic task inputs.
        **changes (object): Prepared fields to replace, with target reconstruction automatic.

    Returns:
        MeanResponseFitInputs: Validated changed fixture.
    """
    values = inputs.data.model_dump()
    values.update(changes)
    if "target_change" in changes:
        outputs = [values["gene_ids"].index(gene) for gene in values["output_gene_ids"]]
        reference = values["control_mean"][values["rows"]["context_index"].to_numpy()][:, outputs]
        values["treated_mean"] = values["target_change"] + reference
    return fitting.MeanResponseFitInputs.model_validate(
        {**inputs.model_dump(), "data": PreparedMeanResponseData.model_validate(values)}
    )


class MeanResponseTrainingTests(unittest.TestCase):
    """Check estimands and exclusions independently of model capacity or scientific outcomes."""

    def setUp(self):
        """Prepare a disposable source fixture and small graph identities.

        Returns:
            None: Store fixture paths and source metadata.
        """
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, self.selected, self.populations, self.query = _fixture()
        self.extraction = self.root / "cells.parquet"
        self.source.write_parquet(self.extraction)

    def _inputs(self, task="unseen_compound") -> fitting.MeanResponseFitInputs:
        """Prepare independently fitted axes and align a typed six-node graph.

        Args:
            task (str): Synthetic transfer task to prepare.

        Returns:
            MeanResponseFitInputs: Validated controls, features, graph and population arrays.
        """
        data = prepare_mean_response_data(
            extraction=self.extraction,
            selected_cells=self.selected,
            populations=self.populations,
            query_controls=self.query,
            gene_ids=[f"g{i}" for i in range(5)],
            task=task,
            settings=MeanResponsePreparationSettings(
                output_genes=2,
                normalization_total=10000.0,
                minimum_scale=0.001,
                batch_size=32,
                query_cells_per_well=2,
                control_wells_per_context=2,
                excluded_treated_drugs=[],
            ),
            expected_extraction_sha256=compute_file_sha256(self.extraction),
        )
        drug_ids = ["dmso", "A", "B", "C", "D"]
        graph = ExpressionBiologyGraph(
            schema_version=2,
            expression_gene_ids=data.gene_ids,
            response_gene_ids=data.output_gene_ids,
            symbols=[*data.gene_ids, "unmeasured"],
            expression_index=torch.tensor([0, 1, 2, 3, 4, -1]),
            edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]),
            edge_type=torch.tensor([0, 1, 2, 3]),
            drug_ids=drug_ids,
            drug_targets=torch.tensor(
                [
                    [0, 0, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0, 0],
                    [0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 1],
                ],
                dtype=torch.float32,
            ),
            audit={},
        )
        return fitting.MeanResponseFitInputs(
            data=data,
            graph=graph,
            drug_ids=drug_ids,
            fingerprints=np.array(
                [[0, 0, 0], [1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 1, 1]], dtype=np.float32
            ),
            identity={"prepared": "synthetic-fixture"},
        )

    def _unequal_reference_inputs(self, task: str) -> fitting.MeanResponseFitInputs:
        """Create unequal fitting wells and compounds with hand-calculable mean changes.

        Args:
            task (str): Transfer task for the reference fixture.

        Returns:
            MeanResponseFitInputs: Validated repeat-well and unequal-compound fixture.
        """
        inputs = self._inputs(task)
        rows = inputs.data.rows
        keep = (rows["plate"] == "p1").to_numpy()
        if task == "unseen_line":
            keep &= rows["drug"].is_in(["A", "B"]).to_numpy()
        keep &= ~((rows["cell_line"] == "L2") & (rows["drug"] == "B")).to_numpy()
        chosen = np.flatnonzero(keep).tolist()
        original = next(
            i for i in chosen if rows[i, "cell_line"] == "L1" and rows[i, "drug"] == "A"
        )
        chosen.append(original)
        selected = rows[chosen].with_columns(
            pl.when(pl.int_range(pl.len()) == len(chosen) - 1)
            .then(pl.concat_str(pl.col("sample"), pl.lit("-repeat")))
            .otherwise(pl.col("sample"))
            .alias("sample")
        )
        values = np.zeros((len(chosen), 2), dtype=np.float64)
        for i, row in enumerate(selected.iter_rows(named=True)):
            value = {("L1", "A"): 2, ("L1", "B"): 20, ("L2", "A"): 100}.get(
                (row["cell_line"], row["drug"]), 10000
            )
            values[i] = [value, 2 * value]
        values[-1] = [10, 20]
        return _replace_data(
            inputs,
            rows=selected,
            target_change=values,
            fitting_weights=mean_response_population_weights(
                selected, selected["split"].to_numpy() == "fitting"
            ),
        )

    def test_features_scale_spread_without_centering_and_predictions_remain_changes(self):
        """Preserve control moments and reconstruct original-unit responses without scaling."""
        inputs = self._inputs()
        features = fitting.mean_response_features(inputs)
        data = inputs.data
        context = data.rows["context_index"].to_numpy()
        np.testing.assert_allclose(
            features["mean"],
            ((data.control_mean - data.control_mean_center) / data.control_mean_scale)[context],
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            features["spread"], (data.control_spread / data.control_mean_scale)[context], rtol=1e-6
        )
        missing = data.rows["drug"].to_numpy() == "C"
        np.testing.assert_array_equal(features["annotations"][:, -1], missing)
        indices = np.array([3, 0, data.rows.height - 1], dtype=np.int64)
        model = _ConstantPredictor()
        with torch.no_grad():
            model.value.fill_(0.75)
        delta = fitting.predict_mean_response(
            model, inputs, "mlp", indices, device="cpu", batch_size=2
        )
        np.testing.assert_array_equal(delta, np.full((3, 2), 0.75))
        output = [data.gene_ids.index(gene) for gene in data.output_gene_ids]
        reference = data.control_mean[context[indices]][:, output]
        np.testing.assert_allclose(
            (reference + delta) - data.treated_mean[indices],
            delta - data.target_change[indices],
            atol=1e-12,
        )

    def test_sampling_uses_population_weights_once_and_raw_unit_mse(self):
        """Use hierarchical sampling probabilities with unweighted conditional minibatch loss."""
        inputs = self._unequal_reference_inputs("unseen_line")
        rows = inputs.data.rows
        fitting_rows = np.flatnonzero(rows["split"].to_numpy() == "fitting")
        fixed = torch.tensor([fitting_rows[0], fitting_rows[-1]], dtype=torch.long)
        expected_weights = np.zeros(rows.height)
        for i, row in enumerate(rows.iter_rows(named=True)):
            if row["split"] == "fitting":
                expected_weights[i] = (
                    0.125
                    if row["cell_line"] == "L1" and row["drug"] == "A"
                    else (0.25 if row["cell_line"] == "L1" else 0.5)
                )
        with (
            mock.patch.object(fitting, "_build_model", return_value=_ConstantPredictor()),
            mock.patch.object(torch, "multinomial", return_value=fixed) as sampler,
            redirect_stdout(io.StringIO()),
        ):
            fitting.fit_mean_response(
                inputs,
                "mlp",
                _fit_settings(steps=1, batch_size=2),
                self.root / "weighted",
                device="cpu",
            )
        np.testing.assert_allclose(sampler.call_args.args[0].numpy(), expected_weights)
        self.assertTrue(sampler.call_args.kwargs["replacement"])
        expected = np.mean(np.square(inputs.data.target_change[fixed.numpy()]))
        trace = pl.read_parquet(self.root / "weighted" / "training.parquet")
        self.assertAlmostEqual(trace[0, "fitting_minibatch_mse"], expected, places=5)

    def test_changed_validation_and_outer_responses_cannot_update_fitted_parameters(self):
        """Hold minibatches and final optimization states fixed after changing excluded targets."""
        inputs = self._inputs()
        values = inputs.data.target_change.copy()
        values[inputs.data.rows["split"].to_numpy() != "fitting"] += 1234
        changed = _replace_data(inputs, target_change=values)
        with redirect_stdout(io.StringIO()):
            for name, item in [("original", inputs), ("changed", changed)]:
                fitting.fit_mean_response(
                    item, "mlp", _fit_settings(steps=2), self.root / name, device="cpu"
                )
        left = torch.load(self.root / "original" / "last.pt", weights_only=True)
        right = torch.load(self.root / "changed" / "last.pt", weights_only=True)
        torch.testing.assert_close(left["sampling_rng"], right["sampling_rng"], atol=0, rtol=0)
        for name in left["model"]:
            torch.testing.assert_close(left["model"][name], right["model"][name], atol=0, rtol=0)

    def test_validation_mean_rmse_selects_small_improvements_while_patience_stops(self):
        """Keep the numerical best checkpoint even when gains do not reset patience."""
        inputs = self._inputs()
        validation = inputs.data.rows["split"].to_numpy() == "validation"
        errors = np.linspace(1, 3, validation.sum(), dtype=np.float32)
        calls = []

        def controlled_forward(model, method, tensors, indices):
            """Expose deterministic validation errors while allowing real scalar updates.

            Args:
                model (nn.Module): Synthetic scalar predictor.
                method (str): Selected input family.
                tensors (dict): Prepared tensor matrices.
                indices (torch.Tensor): Selected rows.

            Returns:
                torch.Tensor: Trainable fitting values or prescribed validation predictions.
            """
            if model.training:
                return model(tensors["base"][indices])
            offset = [0.0, -0.03, -0.04][len(calls)]
            calls.append(float(model.value.detach()))
            return tensors["target"][indices] + torch.tensor(errors + offset)[:, None]

        with (
            mock.patch.object(
                fitting,
                "_build_model",
                side_effect=lambda *args, **kwargs: _ConstantPredictor(
                    kwargs["mlp_input_transform"]
                ),
            ),
            mock.patch.object(fitting, "_forward", side_effect=controlled_forward),
            redirect_stdout(io.StringIO()),
        ):
            summary = fitting.fit_mean_response(
                inputs,
                "mlp",
                _fit_settings(steps=6, validation_patience=2, validation_minimum_improvement=0.1),
                self.root / "selection",
                device="cpu",
            )
        weights = mean_response_population_weights(inputs.data.rows, validation)[validation]
        self.assertEqual(summary["completed_steps"], 3)
        self.assertEqual(summary["best_step"], 3)
        self.assertEqual(summary["stopping_reason"], "validation_patience")
        self.assertAlmostEqual(
            summary["best_validation_rmse"], float(weights @ (errors - 0.04)), places=6
        )
        self.assertNotAlmostEqual(
            summary["best_validation_rmse"],
            float(np.sqrt(weights @ (errors - 0.04) ** 2)),
            places=3,
        )
        saved = torch.load(self.root / "selection" / "best.pt", weights_only=True)
        self.assertAlmostEqual(float(saved["value"]), calls[-1], places=7)

    def test_ridge_matches_weighted_normal_equations_and_saved_feature_transforms(self):
        """Select the independent weighted-ridge optimum and restore its exact original-unit map."""
        inputs = self._unequal_reference_inputs("unseen_line")
        settings = _fit_settings()
        for annotations in (False, True):
            with self.subTest(annotations=annotations):
                output = self.root / f"ridge-{annotations}"
                summary = fitting.fit_mean_response_ridge(
                    inputs, settings, output, annotations=annotations
                )
                features = fitting.mean_response_features(inputs)[
                    "annotations" if annotations else "base"
                ].astype(float)
                train = inputs.data.rows["split"].to_numpy() == "fitting"
                validation = inputs.data.rows["split"].to_numpy() == "validation"
                weights = inputs.data.fitting_weights[train]
                center = np.sum(weights[:, None] * features[train], axis=0)
                scale = np.maximum(
                    np.sqrt(np.sum(weights[:, None] * (features[train] - center) ** 2, axis=0)),
                    settings.feature_scale_floor,
                )
                X = (features - center) / scale
                y_center = weights @ inputs.data.target_change[train]
                yc = inputs.data.target_change[train] - y_center
                validation_weights = mean_response_population_weights(inputs.data.rows, validation)[
                    validation
                ]
                candidates = []
                for penalty in settings.ridge_penalties:
                    coef = np.linalg.solve(
                        X[train].T @ (weights[:, None] * X[train]) + penalty * np.eye(X.shape[1]),
                        X[train].T @ (weights[:, None] * yc),
                    )
                    prediction = X @ coef + y_center
                    score = validation_weights @ np.sqrt(
                        np.mean(
                            (prediction[validation] - inputs.data.target_change[validation]) ** 2,
                            axis=1,
                        )
                    )
                    candidates.append((float(score), penalty, prediction, coef))
                best = min(candidates, key=lambda value: value[0])
                self.assertEqual(summary["selected_penalty"], best[1])
                self.assertAlmostEqual(summary["best_validation_rmse"], best[0], places=8)
                indices = np.arange(inputs.data.rows.height, dtype=np.int64)[::-1]
                predicted = fitting.predict_mean_response_ridge(output, inputs, indices)
                np.testing.assert_allclose(predicted, best[2][indices], rtol=1e-8, atol=1e-8)
                with np.load(output / "model.npz") as saved:
                    np.testing.assert_allclose(saved["center"], center)
                    np.testing.assert_allclose(saved["scale"], scale)
                    np.testing.assert_allclose(saved["coefficients"], best[3].T, atol=1e-8)

    def test_restore_uses_earlier_selected_weights_instead_of_terminal_weights(self):
        """Replay the best validation state when later optimizer updates worsen selection."""
        inputs = self._inputs()
        validation_parameters = []

        def controlled_forward(model, method, tensors, indices):
            """Provide a known validation optimum during genuine scalar optimizer updates.

            Args:
                model (nn.Module): Synthetic scalar predictor.
                method (str): Selected input family.
                tensors (dict): Prepared tensor matrices.
                indices (torch.Tensor): Selected rows.

            Returns:
                torch.Tensor: Fitting predictions or prescribed validation errors.
            """
            if model.training:
                return model(tensors["base"][indices])
            error = [2.0, 1.0, 3.0][len(validation_parameters)]
            validation_parameters.append(float(model.value.detach()))
            return tensors["target"][indices] + error

        output = self.root / "earlier-best"
        with (
            mock.patch.object(
                fitting,
                "_build_model",
                side_effect=lambda *args, **kwargs: _ConstantPredictor(
                    kwargs["mlp_input_transform"]
                ),
            ),
            mock.patch.object(fitting, "_forward", side_effect=controlled_forward),
            redirect_stdout(io.StringIO()),
        ):
            summary = fitting.fit_mean_response(
                inputs, "mlp", _fit_settings(), output, device="cpu"
            )
            restored, _, _ = fitting.restore_mean_response_model(output, inputs, device="cpu")
        last = torch.load(output / "last.pt", weights_only=True)
        self.assertEqual(summary["best_step"], 2)
        self.assertEqual(summary["completed_steps"], 3)
        self.assertAlmostEqual(float(restored.value.detach()), validation_parameters[1], places=7)
        self.assertAlmostEqual(float(last["model"]["value"]), validation_parameters[2], places=7)
        self.assertNotEqual(float(restored.value.detach()), float(last["model"]["value"]))

    def test_reference_hierarchy_uses_fitting_repeat_means_and_equal_lines(self):
        """Recover hand-computed references with unequal repeat and compound counts."""
        inputs = self._unequal_reference_inputs("unseen_line")
        result = fitting.simple_mean_response_predictions(inputs)
        np.testing.assert_array_equal(result["no_change"], 0)
        np.testing.assert_allclose(
            result["shared_shift"], np.tile([56.5, 113], (inputs.data.rows.height, 1))
        )
        for index, row in enumerate(inputs.data.rows.iter_rows(named=True)):
            expected = [53, 106] if row["drug"] == "A" else [20, 40]
            np.testing.assert_allclose(result["known_drug"][index], expected)
        values = inputs.data.target_change.copy()
        values[inputs.data.rows["split"].to_numpy() != "fitting"] += 1e8
        changed = fitting.simple_mean_response_predictions(
            _replace_data(inputs, target_change=values)
        )
        for name in result:
            np.testing.assert_array_equal(result[name], changed[name])
        compound = self._unequal_reference_inputs("unseen_compound")
        references = fitting.simple_mean_response_predictions(compound)
        self.assertNotIn("known_drug", references)
        for index, row in enumerate(compound.data.rows.iter_rows(named=True)):
            if row["cell_line"] == "L1":
                np.testing.assert_allclose(references["shared_shift"][index], [13, 26])
            elif row["cell_line"] == "L2":
                np.testing.assert_allclose(references["shared_shift"][index], [100, 200])

    def test_missing_reference_coverage_fails_without_borrowing_held_responses(self):
        """Reject absent training drug coverage despite available held drug responses."""
        inputs = self._unequal_reference_inputs("unseen_line")
        rows = inputs.data.rows
        keep = ~((rows["split"] == "fitting") & (rows["drug"] == "B")).to_numpy()
        selected = rows.filter(pl.Series(keep))
        invalid = _replace_data(
            inputs,
            rows=selected,
            target_change=inputs.data.target_change[keep],
            fitting_weights=mean_response_population_weights(
                selected, selected["split"].to_numpy() == "fitting"
            ),
        )
        with self.assertRaisesRegex(ValueError, "coverage"):
            fitting.simple_mean_response_predictions(invalid)

    def test_restore_rejects_changed_prepared_values_and_wrong_graph_buffers(self):
        """Bind checkpoints to real prepared values and reject replaced same-shape operators."""
        inputs = self._inputs()
        output = self.root / "graph"
        with redirect_stdout(io.StringIO()):
            fitting.fit_mean_response(inputs, "graph", _fit_settings(steps=1), output, device="cpu")
        model, method, settings = fitting.restore_mean_response_model(output, inputs, device="cpu")
        selected = np.flatnonzero(inputs.data.rows["split"].to_numpy() == "validation")
        prediction = fitting.predict_mean_response(
            model, inputs, method, selected, device="cpu", batch_size=3
        )
        self.assertEqual(prediction.shape, (len(selected), 2))
        self.assertEqual(settings.seed, 37)
        values = inputs.data.target_change.copy()
        values[0, 0] += 1
        changed = _replace_data(inputs, target_change=values)
        with self.assertRaisesRegex(ValueError, "identity"):
            fitting.restore_mean_response_model(output, changed, device="cpu")
        state = torch.load(output / "best.pt", weights_only=True)
        operator = state["context.operator_0"].coalesce()
        state["context.operator_0"] = torch.sparse_coo_tensor(
            operator.indices(), 2 * operator.values(), operator.shape, check_invariants=True
        ).coalesce()
        torch.save(state, output / "best.pt")
        summary_path = output / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["best_checkpoint_sha256"] = compute_file_sha256(output / "best.pt")
        summary_path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "graph buffer"):
            fitting.restore_mean_response_model(output, inputs, device="cpu")

    def test_continuous_conditioning_is_weighted_inner_only_and_masks_unsupported_columns(self):
        """Qualify weighted moments, nearconstant suppression and unseen binary identity."""
        values = np.array(
            [
                [1, 1000, 2.0000, 3, 0, 0],
                [2, 1000, 2.0001, 5, 1, 0],
                [4, 1000, 2.0002, 8, 0, 0],
                [90000, -70000, 9999, 90000, 1, 1],
                [-80000, 60000, -9999, 80000, 0, 1],
            ],
            dtype=np.float32,
        )
        weights = np.array([0.5, 0.3, 0.2, 0, 0])
        transform = fitting.fit_mean_response_mlp_input_transform(values, weights, 4, 0.001)
        expected_center = np.array([1.9, 1000, weights[:3] @ values[:3, 2], 4.6])
        expected_spread = np.sqrt(weights[:3] @ (values[:3, :4] - expected_center) ** 2)
        np.testing.assert_allclose(transform.center[:4], expected_center, rtol=1e-7)
        np.testing.assert_allclose(transform.scale[[0, 3]], expected_spread[[0, 3]], rtol=1e-7)
        np.testing.assert_array_equal(transform.active, [True, False, False, True, True, True])
        changed = values.copy()
        changed[3:, :4] *= -1234
        other = fitting.fit_mean_response_mlp_input_transform(changed, weights, 4, 0.001)
        for name in ("center", "scale", "active"):
            np.testing.assert_array_equal(getattr(transform, name), getattr(other, name))
        model = MeanResponseMLP(6, 2, MeanResponseMLPSettings(hidden_dim=8), transform)
        tensor = torch.tensor(values, requires_grad=True)
        conditioned = model.transform_inputs(tensor)
        torch.testing.assert_close(conditioned[:, 4:], tensor[:, 4:], rtol=0, atol=0)
        torch.testing.assert_close(conditioned[:, [1, 2]], torch.zeros(5, 2), rtol=0, atol=0)
        fitted = conditioned[:3, [0, 3]].detach().numpy()
        np.testing.assert_allclose(weights[:3] @ fitted, 0, atol=2e-7)
        np.testing.assert_allclose(weights[:3] @ fitted**2, 1, atol=2e-7)
        conditioned.sum().backward()
        torch.testing.assert_close(tensor.grad[:, [1, 2]], torch.zeros(5, 2), rtol=0, atol=0)
        torch.testing.assert_close(tensor.grad[:, 4:], torch.ones(5, 2), rtol=0, atol=0)
        binary_changed = transform.model_dump()
        binary_changed["scale"] = transform.scale.copy()
        binary_changed["scale"][-1] = 0.001
        with self.assertRaisesRegex(ValueError, "Binary"):
            MeanResponseMLPInputTransform(**binary_changed)

    def test_corrected_mlp_buffers_restore_exactly_without_refitting(self):
        """Replay both MLP variants from saved conditioning and retain raw response units."""
        inputs = self._inputs()
        features = fitting.mean_response_features(inputs)
        captured = []
        construct = fitting._build_model

        def capture(*args, **kwargs):
            """Retain the live synthetic model for a post-save replay check.

            Args:
                *args (tuple): Production model arguments.
                **kwargs (dict): Explicit fitted transform arguments.

            Returns:
                nn.Module: Production model retained for prediction comparison.
            """
            model = construct(*args, **kwargs)
            captured.append(model)
            return model

        for method in ("mlp", "mlp_annotations"):
            with self.subTest(method=method):
                output = self.root / f"conditioned-{method}"
                settings = _fit_settings(steps=1)
                with (
                    mock.patch.object(fitting, "_build_model", side_effect=capture),
                    redirect_stdout(io.StringIO()),
                ):
                    fitting.fit_mean_response(inputs, method, settings, output, device="cpu")
                live = captured[-1].eval()
                values = torch.tensor(features["base" if method == "mlp" else "annotations"])
                with torch.no_grad():
                    expected = live(values)
                with mock.patch.object(
                    fitting,
                    "fit_mean_response_mlp_input_transform",
                    side_effect=AssertionError("Restoration refitted preprocessing"),
                ):
                    restored, _, _ = fitting.restore_mean_response_model(
                        output, inputs, device="cpu"
                    )
                with torch.no_grad():
                    torch.testing.assert_close(restored(values), expected, rtol=0, atol=0)
                for name in ("input_center", "input_scale", "input_active"):
                    torch.testing.assert_close(
                        getattr(restored, name), getattr(live, name), rtol=0, atol=0
                    )
                saved = json.loads((output / "settings.json").read_text())
                self.assertEqual(
                    saved["mlp_input_transform"],
                    mlp_input_transform_definition(settings.feature_scale_floor),
                )
                binary = 2 * len(inputs.graph.expression_gene_ids)
                torch.testing.assert_close(
                    restored.transform_inputs(values)[:, binary:],
                    values[:, binary:],
                    rtol=0,
                    atol=0,
                )

    def test_mlp_restore_requires_supported_mapping_and_explicit_legacy_raw_opt_in(self):
        """Reject missing or corrupt preprocessing while preserving explicit raw replay."""
        inputs = self._inputs()
        settings = _fit_settings(steps=1)
        output = self.root / "strict-transform"
        with redirect_stdout(io.StringIO()):
            fitting.fit_mean_response(inputs, "mlp", settings, output, device="cpu")
        original_settings = json.loads((output / "settings.json").read_text())
        original_summary = json.loads((output / "summary.json").read_text())
        for mapping in (
            None,
            {**original_settings["mlp_input_transform"], "below_floor": "divide"},
        ):
            changed = dict(original_settings)
            if mapping is None:
                del changed["mlp_input_transform"]
            else:
                changed["mlp_input_transform"] = mapping
            (output / "settings.json").write_text(json.dumps(changed))
            summary = {
                **original_summary,
                "settings_sha256": compute_file_sha256(output / "settings.json"),
            }
            (output / "summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "transform mapping"):
                fitting.restore_mean_response_model(output, inputs, device="cpu")
        legacy = self.root / "legacy-raw"
        legacy.mkdir()
        saved = dict(original_settings)
        del saved["mlp_input_transform"]
        (legacy / "settings.json").write_text(json.dumps(saved))
        features = fitting.mean_response_features(inputs)["base"]
        raw = MeanResponseMLP(features.shape[1], len(inputs.data.output_gene_ids), settings.mlp)
        torch.save(raw.state_dict(), legacy / "best.pt")
        (legacy / "summary.json").write_text(
            json.dumps(
                {
                    **original_summary,
                    "settings_sha256": compute_file_sha256(legacy / "settings.json"),
                    "best_checkpoint_sha256": compute_file_sha256(legacy / "best.pt"),
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "required input transform"):
            fitting.restore_mean_response_model(legacy, inputs, device="cpu")
        restored, _, _ = fitting.restore_mean_response_model(
            legacy, inputs, device="cpu", legacy_mlp_raw_inputs=True
        )
        with torch.no_grad():
            values = torch.tensor(features)
            torch.testing.assert_close(restored(values), raw(values), rtol=0, atol=0)
        self.assertFalse(restored.has_input_transform)
        modern_state = torch.load(output / "best.pt", weights_only=True)
        modern_state["input_scale"][-1] = 0.001
        torch.save(modern_state, output / "best.pt")
        (output / "settings.json").write_text(json.dumps(original_settings))
        (output / "summary.json").write_text(
            json.dumps(
                {
                    **original_summary,
                    "settings_sha256": compute_file_sha256(output / "settings.json"),
                    "best_checkpoint_sha256": compute_file_sha256(output / "best.pt"),
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "Binary"):
            fitting.restore_mean_response_model(output, inputs, device="cpu")

    def test_predictor_state_changes_features_but_preserves_outcome_and_reference(self):
        """Ablate state without altering target centring or simple-reference predictions."""
        original = self._inputs()
        original_values = fitting.mean_response_features(original)
        changed = fitting.MeanResponseFitInputs.model_validate(
            {
                **original.model_dump(),
                "predictor_control_mean": np.broadcast_to(
                    original.data.control_mean_center, original.data.control_mean.shape
                ).copy(),
                "predictor_control_spread": np.zeros_like(original.data.control_spread),
            }
        )
        values = fitting.mean_response_features(changed)
        np.testing.assert_array_equal(values["mean"], 0)
        np.testing.assert_array_equal(values["spread"], 0)
        np.testing.assert_array_equal(values["fingerprints"], original_values["fingerprints"])
        np.testing.assert_array_equal(changed.data.target_change, original.data.target_change)
        np.testing.assert_array_equal(changed.data.control_mean, original.data.control_mean)
        output = self.root / "state-absent"
        with redirect_stdout(io.StringIO()):
            fitting.fit_mean_response(changed, "mlp", _fit_settings(), output, device="cpu")
        restored, method, settings = fitting.restore_mean_response_model(
            output, changed, device="cpu"
        )
        predicted = fitting.predict_mean_response(
            restored, changed, method, np.array([0]), device="cpu", batch_size=settings.batch_size
        )
        self.assertTrue(np.isfinite(predicted).all())
        with self.assertRaisesRegex(ValueError, "inputs or graph identity"):
            fitting.restore_mean_response_model(output, original, device="cpu")
        with self.assertRaisesRegex(ValueError, "supplied together"):
            fitting.MeanResponseFitInputs.model_validate(
                {**original.model_dump(), "predictor_control_mean": original.data.control_mean}
            )

    def test_early_diagnostics_preserve_updates_and_regular_patience(self):
        """Extra observations preserve optimizer draws and do not consume early-stop patience."""
        inputs = self._inputs()
        common = dict(steps=6, validation_every=3, validation_patience=1)
        outputs = [self.root / "regular", self.root / "diagnostic"]
        for output, extra in zip(
            outputs,
            [{}, {"diagnostic_steps": [0, 1, 2, 4, 5], "evaluate_fitting": True}],
            strict=True,
        ):
            with redirect_stdout(io.StringIO()):
                fitting.fit_mean_response(
                    inputs, "mlp", _fit_settings(**common, **extra), output, device="cpu"
                )
        regular, diagnostic = [torch.load(p / "last.pt", weights_only=True) for p in outputs]
        self.assertEqual(regular["step"], diagnostic["step"])
        self.assertEqual(regular["stale"], diagnostic["stale"])
        for name, value in regular["model"].items():
            torch.testing.assert_close(value, diagnostic["model"][name], atol=0, rtol=0)
        torch.testing.assert_close(regular["sampling_rng"], diagnostic["sampling_rng"])
        trace = pl.read_parquet(outputs[1] / "training.parquet")
        self.assertEqual(trace["step"].to_list(), list(range(7)))
        self.assertIsNone(trace["fitting_minibatch_mse"][0])
        self.assertTrue(np.isfinite(trace["fitting_rmse"].to_numpy()).all())
        with self.assertRaisesRegex(ValueError, "Diagnostic steps"):
            _fit_settings(**common, diagnostic_steps=[1, 1])


if __name__ == "__main__":
    unittest.main()
