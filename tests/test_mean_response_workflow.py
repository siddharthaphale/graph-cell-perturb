"""Check one task's source, graph, molecular-input and saved-artifact integration."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from test_mean_response_preparation import _fixture
from test_mean_response_training import _fit_settings

from graphperturb.data_loaders.drug_response import MeanResponsePreparationSettings
from graphperturb.data_loaders.response_preparation import (
    MeanResponseFingerprintSettings,
    MeanResponsePreparationInputs,
    MeanResponsePreparationWorkflowSettings,
    MeanResponseRewireSettings,
    load_prepared_mean_response_inputs,
    prepare_mean_response_workflow,
)
from graphperturb.graphs.expression_input_universe import (
    ExpressionInputUniverseAuditSettings,
    ExpressionInputUniverseBuildSettings,
)
from graphperturb.graphs.gene_networks import EDGE_SCHEMA, GeneNetworkSettings
from graphperturb.training.mean_response import predict_mean_response_ridge
from graphperturb.training.mean_response_information import MeanResponseInformationSettings
from graphperturb.training.mean_response_workflow import (
    load_mean_response_fitting_inputs,
    run_mean_response_fit,
)
from graphperturb.utils.artifacts import compute_file_sha256


class MeanResponseWorkflowTests(unittest.TestCase):
    """Exercise the real tiny preparation, graph builder, rewire and fingerprint path."""

    def setUp(self):
        """Create fixture files and substitute only external source-loader results.

        Returns:
            None: Initialize isolated workflow inputs and public annotation fixtures.
        """
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        source, selected, populations, query = _fixture()
        source.write_parquet(self.root / "cells.parquet")
        selected.write_parquet(self.root / "selected.parquet")
        populations = populations.with_columns(pl.lit(5.0).alias("dose_um"))
        populations.write_csv(self.root / "populations.csv")
        query.write_csv(self.root / "query.csv")
        genes = pl.DataFrame(
            {
                "ensembl_id": [f"g{i}" for i in range(5)],
                "token_id": list(range(5)),
                "gene_symbol": list("ABCDE"),
            }
        )
        genes.write_parquet(self.root / "genes.parquet")
        roles = ["fitting", "fitting", "validation", "outer"]
        compounds = pl.DataFrame(
            [
                {
                    "drug": name,
                    "targets": name,
                    "canonical_parent_smiles": "C" * (i + 1),
                    "chemical_parent_id": "parent_sha256:"
                    + hashlib.sha256(("C" * (i + 1)).encode()).hexdigest(),
                    "split": roles[i],
                }
                for i, name in enumerate("ABCD")
            ]
        )
        compounds.write_csv(self.root / "compounds.csv")
        origins = pl.DataFrame(
            {
                "cell_line": [f"L{i}" for i in range(1, 5)],
                "related_group": [f"L{i}" for i in range(1, 5)],
                "lineage": ["lung", "pancreas", "lung", "pancreas"],
                "split": roles,
            }
        )
        origins.write_csv(self.root / "origins.csv")
        (self.root / "annotation_source.txt").write_text("fixture")
        registry = {
            "datasets": [
                {"id": dataset, "files": [{"name": "fixture", "path": "annotation_source.txt"}]}
                for dataset in ("omnipath_interactions", "hgnc_gene_aliases")
            ]
        }
        (self.root / "registry.json").write_text(json.dumps(registry))
        self.inputs = MeanResponsePreparationInputs(
            extraction=self.root / "cells.parquet",
            selected_cells=self.root / "selected.parquet",
            populations=self.root / "populations.csv",
            query_controls=self.root / "query.csv",
            gene_metadata=self.root / "genes.parquet",
            compound_memberships=self.root / "compounds.csv",
            origin_memberships=self.root / "origins.csv",
            data_root=self.root,
            registry=self.root / "registry.json",
            expected_extraction_sha256=compute_file_sha256(self.root / "cells.parquet"),
        )
        self.settings = MeanResponsePreparationWorkflowSettings(
            preparation=MeanResponsePreparationSettings(
                output_genes=2,
                normalization_total=10000.0,
                minimum_scale=0.001,
                batch_size=11,
                query_cells_per_well=2,
                control_wells_per_context=2,
                excluded_treated_drugs=[],
            ),
            network_audit=ExpressionInputUniverseAuditSettings(
                network=GeneNetworkSettings(
                    datasets=("omnipath",),
                    organism=9606,
                    min_curation_effort=0,
                    conflict_rule="consensus",
                    keep_self_loops=False,
                ),
                target_delimiter=",",
            ),
            graph=ExpressionInputUniverseBuildSettings(node_budget=5, connector_hops=1),
            fingerprints=MeanResponseFingerprintSettings(bits=16, radius=2),
            rewire=MeanResponseRewireSettings(seed=101, attempts_per_edge=10),
            exposure_hours=24.0,
        )
        self.aliases = pl.DataFrame(
            {
                "query_symbol": list("ABCDE"),
                "approved_symbol": list("ABCDE"),
                "hgnc_id": [f"HGNC:{i}" for i in range(5)],
                "match_kind": ["approved"] * 5,
            }
        )
        self.interactions = pl.DataFrame(
            [
                {
                    "source_genesymbol": a,
                    "target_genesymbol": b,
                    "is_directed": True,
                    "is_stimulation": True,
                    "is_inhibition": False,
                    "consensus_stimulation": True,
                    "consensus_inhibition": False,
                    "sources": "fixture",
                    "curation_effort": 1,
                }
                for a, b in zip("ABCDE", "BCDEA", strict=True)
            ],
            schema=EDGE_SCHEMA,
        )

    def _prepare(self, destination, task="unseen_compound", qualification=False):
        """Run the actual workflow with bounded public-source fixtures.

        Args:
            destination (str): New artifact directory name within the test fixture.
            task (str): Transfer task prepared independently.
            qualification (bool): Exclude the other task's outer compounds.

        Returns:
            dict: Saved workflow locations and verification summary.
        """
        with (
            patch(
                "graphperturb.data_loaders.response_preparation.OmniPathLoader.load",
                return_value=self.interactions,
            ),
            patch(
                "graphperturb.data_loaders.response_preparation.load_hgnc_aliases",
                return_value=self.aliases,
            ),
        ):
            return prepare_mean_response_workflow(
                self.inputs,
                self.settings,
                self.root / destination,
                task,
                qualification=qualification,
            )

    def test_complete_inputs_restore_with_same_axes_and_changed_graph(self):
        """Preserve measured inputs while saving an informative degree-matched rewire.

        Returns:
            None: Assert graph, molecular, metadata and persistence consistency.
        """
        result = self._prepare("prepared")
        directory = Path(result["output"])
        data, graph, fingerprints, drug_ids, identity = load_prepared_mean_response_inputs(
            directory
        )
        _, rewired, other_fingerprints, other_ids, _ = load_prepared_mean_response_inputs(
            directory, rewired=True
        )
        self.assertEqual(drug_ids, ["dmso", "A", "B", "C", "D"])
        self.assertEqual(other_ids, drug_ids)
        np.testing.assert_array_equal(fingerprints, other_fingerprints)
        np.testing.assert_array_equal(fingerprints[0], np.zeros(16))
        self.assertEqual(graph.expression_gene_ids, rewired.expression_gene_ids)
        self.assertGreater(result["rewire_changed_fraction"], 0)
        self.assertTrue(identity)
        self.assertTrue(
            {"well_id", "lineage", "dose_um", "exposure_hours"}.issubset(data.rows.columns)
        )
        self.assertEqual(data.rows["exposure_hours"].unique().to_list(), [24.0])
        self.assertEqual(result["timing"]["model_fitting_seconds"], 0.0)
        with self.assertRaises(FileExistsError):
            self._prepare("prepared")
        with (directory / "fingerprints.npz").open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_prepared_mean_response_inputs(directory)

    def test_qualification_excludes_outer_drugs_but_retains_public_annotations(self):
        """Separate response exclusions from permitted public molecular information.

        Returns:
            None: Assert common-development target restrictions and complete source bindings.
        """
        result = self._prepare("qualification", "unseen_line", qualification=True)
        data, graph, _, drug_ids, _ = load_prepared_mean_response_inputs(Path(result["output"]))
        self.assertEqual(set(data.rows["drug"]), {"A", "B", "C"})
        self.assertEqual(data.settings.excluded_treated_drugs, ["D"])
        self.assertIn("D", drug_ids)
        self.assertEqual(graph.drug_ids, drug_ids)
        identities = json.loads((Path(result["output"]) / "input_identities.json").read_text())
        self.assertIn("origin_memberships", identities)
        self.assertEqual(identities["extraction"]["sha256"], self.inputs.expected_extraction_sha256)

    def test_information_fit_saves_policy_and_requires_exact_restored_inputs(self):
        """Restore predictor interventions without silently substituting original state."""
        prepared = Path(self._prepare("information_prepared")["output"])
        output = self.root / "information_fit"
        information = MeanResponseInformationSettings(
            state="absent",
            targets="observed",
            seed=42,
            target_attempts_per_edge=20,
            graph_seed=None,
            graph_attempts_per_edge=20,
        )
        summary = run_mean_response_fit(
            prepared,
            output,
            "ridge_annotations",
            _fit_settings(),
            device="cpu",
            information=information,
        )
        saved = json.loads((output / "information.json").read_text())
        self.assertEqual(saved["settings"], information.model_dump(mode="json"))
        changed = load_mean_response_fitting_inputs(prepared, information=information)
        indices = np.flatnonzero(changed.data.rows["split"].to_numpy() == "validation")
        prediction = predict_mean_response_ridge(output, changed, indices)
        self.assertTrue(np.isfinite(prediction).all())
        self.assertAlmostEqual(summary["best_validation_rmse"], summary["restored_validation_rmse"])
        original = load_mean_response_fitting_inputs(prepared)
        with self.assertRaisesRegex(ValueError, "inputs differ"):
            predict_mean_response_ridge(output, original, indices)


if __name__ == "__main__":
    unittest.main()
