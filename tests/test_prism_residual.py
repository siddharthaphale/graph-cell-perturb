"""Verify the nested anchor and matched residual workflow on synthetic data."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_prism_signaling import synthetic_fixture

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.training.prism_anchored_residual import (
    AnchoredResidualSettings,
    run_corrections,
    run_crossfit,
    score_corrections,
)
from graphperturb.training.prism_crossfit import crossfit_anchor
from graphperturb.training.prism_elastic_net import run_reference
from graphperturb.training.prism_graph_settings import ElasticReferenceSettings
from graphperturb.utils.array_io import load_arrays, sha256
from graphperturb.utils.configuration_io import read_experiment_configuration


class AnchoredResidualTests(unittest.TestCase):
    """Check omitted-group isolation and archive alignment through the public workflow."""

    def test_omitted_outcomes_do_not_change_their_anchor(self) -> None:
        """Changing a tissue's outcomes must leave its cross-fitted predictions fixed."""
        anchor = ElasticReferenceSettings.model_validate(
            read_experiment_configuration("prism_elastic_net.yaml", "prism_elastic_net")["reference"]
        )
        rng = np.random.default_rng(19)
        x = rng.normal(size=(12, 5)).astype(np.float32)
        y = 0.5 * x[:, :2] + rng.normal(size=(12, 2))
        mask = np.ones_like(y, dtype=bool)
        groups = tuple(np.split(np.arange(12), 3))
        expected, penalties = crossfit_anchor(x, groups, y, mask, anchor.elastic_net, workers=1)
        changed = y.copy()
        changed[groups[0]] += 10
        actual, revised = crossfit_anchor(x, groups, changed, mask, anchor.elastic_net, workers=1)
        np.testing.assert_array_equal(actual[groups[0]], expected[groups[0]])
        np.testing.assert_array_equal(revised[:, 0], penalties[:, 0])

    def test_matched_workflow_and_anchor_identity(self) -> None:
        """Fit a tiny reference, cross-fit corrections, and reject a mismatched anchor."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            synthetic_fixture(bundle, n_drugs=22, missing_fitting_pair=False)
            data = Benchmark(bundle)
            base = read_experiment_configuration("prism_signaling.yaml", "prism_signaling")["common"]
            base.update(
                context_genes=6,
                context_components=3,
                threads=1,
                expected_counts={
                    "cells": 11,
                    "fit": 6,
                    "validation": 3,
                    "holdout": 2,
                    "drugs": 22,
                    "eligible_drugs": 21,
                },
            )
            plan = read_experiment_configuration("prism_elastic_net.yaml", "prism_elastic_net")["reference"]
            plan["dataset_manifest_sha256"] = sha256(bundle / "manifest.json")
            plan["elastic_net"].update(
                preferred_genes=6,
                fallback_genes=6,
                alphas=[0.3],
                l1_ratios=[0.8],
                calibration_drugs=2,
            )
            anchor = ElasticReferenceSettings.model_validate(plan)
            ref = root / "reference"
            run_reference(bundle, ref, plan, base)
            fold_ids = json.loads((ref / "inner_fold_ids.json").read_text())
            tissue_by_id = {row["depmap_id"]: row["primary_tissue"] for row in data.cells}
            settings = AnchoredResidualSettings.model_validate(
                {
                    **read_experiment_configuration("prism_residual.yaml", "prism_residual"),
                    "fit_observations": int(data.labels("fit")[1].sum()),
                    "validation_observations": int(data.labels("validation")[1].sum()),
                    "inner_tissues": [
                        sorted({tissue_by_id[depmap] for depmap in fold["validation_depmap_ids"]})
                        for fold in fold_ids
                    ],
                    "seeds": [42, 43],
                    "epochs": 1,
                    "context_genes": 6,
                    "context_components": 3,
                    "hidden": 4,
                    "gene_embedding": 3,
                    "context_width": 4,
                    "drug_width": 4,
                    "bootstrap_draws": 3,
                }
            )
            crossfit = root / "oof.npz"
            run_crossfit(data, ref, crossfit, settings, anchor, workers=1)
            fitted = root / "fitted"
            report = run_corrections(data, ref, crossfit, fitted, settings, anchor)
            predictions = load_arrays(fitted / "validation_predictions.npz")
            scores = score_corrections(data, predictions, settings)
            self.assertEqual(report["paired_mse"], scores["paired_mse"])
            self.assertEqual(report["scores"], scores["scores"])
            self.assertEqual(
                report["fitting"]["nodewise"][0]["parameters"],
                report["fitting"]["rgcn"][0]["parameters"],
            )
            self.assertFalse(list(fitted.glob("*.pt")))
            incorrect = load_arrays(crossfit)
            incorrect["anchor_sha256"] = np.asarray("0" * 64)
            np.savez_compressed(root / "mismatched.npz", **incorrect)
            with self.assertRaisesRegex(ValueError, "different elastic-net anchor"):
                run_corrections(
                    data, ref, root / "mismatched.npz", root / "rejected", settings, anchor
                )
            self.assertFalse((root / "rejected").exists())
