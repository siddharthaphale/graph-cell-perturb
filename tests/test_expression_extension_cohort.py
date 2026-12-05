"""Qualify sealed outcomes and independent-control mean-response preparation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from test_data_preparation import preparation as source_preparation
from test_mean_response_preparation import _fixture

from graphperturb.data_loaders.compound_generalisation import (
    IndependentControlPreparationSettings,
    prepare_independent_control_data,
    save_extension_model_inputs,
)
from graphperturb.data_loaders.drug_response import (
    MeanResponsePreparationSettings,
    load_prepared_mean_response,
    save_prepared_mean_response,
)
from graphperturb.utils.artifacts import compute_file_sha256


class ExtensionCohortTests(unittest.TestCase):
    """Use synthetic counts to test exclusions, references and restoration."""

    def setUp(self):
        """Create an isolated count source and fixed metadata with two control wells.

        Returns:
            None: Initialize the synthetic cohort.
        """
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, selected, populations, _ = _fixture()
        self.extraction = self.root / "cells.parquet"
        self.source.write_parquet(self.extraction)
        roles = {"A": "train", "B": "train", "C": "validation", "D": "outer", "vehicle": "control"}
        self.selected = selected.with_columns(
            pl.Series(
                "nested_rank",
                [int(x.rsplit("|", 1)[1]) + 1 for x in selected["BARCODE_SUB_LIB_ID"]],
            ),
            pl.Series("split", [roles[x] for x in selected["drug"]]),
        )
        self.populations = populations.rename(
            {"unseen_compound_split": "split", "stored_treated_cells": "cells"}
        )
        controls = []
        for line in ["L1", "L2", "L3", "L4"]:
            for plate in ["p1", "p2"]:
                for swap in [False, True]:
                    controls.append(
                        {
                            "cell_line": line,
                            "plate": plate,
                            "control_role_swap": swap,
                            "state_input_sample": f"{plate}-vehicle-{int(swap)}",
                            "target_reference_sample": f"{plate}-vehicle-{int(not swap)}",
                        }
                    )
        self.controls = pl.DataFrame(controls)
        self.settings = IndependentControlPreparationSettings(
            preparation=MeanResponsePreparationSettings(
                output_genes=2,
                normalization_total=10000.0,
                minimum_scale=0.001,
                batch_size=7,
                query_cells_per_well=2,
                control_wells_per_context=1,
                excluded_treated_drugs=[],
            ),
            fitting_cells_per_population=2,
            evaluation_cells_per_population=2,
            reference_cells_per_well=2,
            minimum_treated_availability=2,
            control_role_swap=False,
            output_gene_ids=None,
        )

    def _prepare(self, **overrides):
        """Run the explicit independent-control preparation on the fixture.

        Args:
            **overrides (object): Deliberate changes to source, metadata or settings.

        Returns:
            PreparedMeanResponseData: Validated synthetic task.
        """
        arguments = dict(
            extraction=self.extraction,
            selected_cells=self.selected,
            populations=self.populations,
            control_roles=self.controls,
            gene_ids=[f"g{i}" for i in range(5)],
            task="unseen_compound",
            settings=self.settings,
            outer_response_status="included",
            expected_extraction_sha256=compute_file_sha256(self.extraction),
        )
        arguments.update(overrides)
        return prepare_independent_control_data(**arguments)

    def test_independent_means_role_swap_and_exact_cell_depth(self):
        """Recover dense independent references and ensure both role assignments agree.

        Returns:
            None: Assert state/target separation, normalization and fixed cell budgets.
        """
        data = self._prepare()
        normalized = {
            row["BARCODE_SUB_LIB_ID"]: np.log1p(
                10000 * np.asarray(row["counts"]) / row["library_size"]
            )
            for row in self.source.iter_rows(named=True)
        }
        for row in data.contexts.iter_rows(named=True):
            for field, array in [
                ("state_input_sample", data.control_mean),
                ("target_reference_sample", data.target_control_mean),
            ]:
                expected = np.stack(
                    [normalized[f"{row['cell_line']}|{row[field]}|{i}"] for i in range(2)]
                ).mean(0)
                np.testing.assert_allclose(array[row["context_index"]], expected)
        self.assertTrue((data.rows["stored_treated_cells"] == 2).all())
        after = self._prepare(settings=self.settings.model_copy(update={"control_role_swap": True}))
        np.testing.assert_allclose(after.control_mean, data.target_control_mean)
        np.testing.assert_allclose(after.target_control_mean, data.control_mean)
        np.testing.assert_allclose(after.treated_mean, data.treated_mean)
        self.assertEqual(after.output_gene_ids, data.output_gene_ids)
        self.assertGreater(np.max(np.abs(after.target_change - data.target_change)), 0)

    def test_held_treated_outcomes_do_not_fit_transforms(self):
        """Perturb validation/outer counts while retaining fitting-only gene and scale choices.

        Returns:
            None: Assert exclusion of held responses from fitted preprocessing.
        """
        before = self._prepare()
        held = set(
            self.selected.filter(pl.col("split").is_in(["validation", "outer"]))[
                "BARCODE_SUB_LIB_ID"
            ]
        )
        changed = []
        for row in self.source.iter_rows(named=True):
            if row["BARCODE_SUB_LIB_ID"] in held:
                row["counts"] = [9999, 1, 1, 1, 1]
                row["library_size"] = 10003
            changed.append(row)
        pl.DataFrame(changed).write_parquet(self.extraction)
        after = self._prepare()
        self.assertEqual(before.output_gene_ids, after.output_gene_ids)
        for name in [
            "selection_mean",
            "selection_scale",
            "target_center",
            "target_scale",
            "control_mean_center",
            "control_mean_scale",
        ]:
            np.testing.assert_allclose(getattr(before, name), getattr(after, name))

    def test_sealed_partition_rejects_outer_in_development_and_round_trips(self):
        """Partition exact identities and prevent outer rows entering development preparation.

        Returns:
            None: Assert disjoint persisted files, no dummy outer rows and schema2 restoration.
        """
        output = self.root / "partitioned"
        result = source_preparation.partition_extracted_cells(
            self.extraction, self.selected.select("BARCODE_SUB_LIB_ID", "split"), output, 7
        )
        development = output / "development/cells.parquet"
        outer = output / "sealed_outer/cells.parquet"
        development_ids = set(
            pl.read_parquet(development, columns=["BARCODE_SUB_LIB_ID"])["BARCODE_SUB_LIB_ID"]
        )
        outer_ids = set(
            pl.read_parquet(outer, columns=["BARCODE_SUB_LIB_ID"])["BARCODE_SUB_LIB_ID"]
        )
        self.assertFalse(development_ids & outer_ids)
        self.assertEqual(development_ids | outer_ids, set(self.selected["BARCODE_SUB_LIB_ID"]))
        self.assertEqual(len(outer_ids), result["counts"]["sealed_outer"])
        data = self._prepare(
            extraction=development,
            expected_extraction_sha256=compute_file_sha256(development),
            outer_response_status="sealed",
        )
        self.assertEqual(set(data.rows["split"]), {"fitting", "validation"})
        save_prepared_mean_response(data, self.root / "prepared")
        restored = load_prepared_mean_response(self.root / "prepared")
        np.testing.assert_array_equal(restored.target_control_mean, data.target_control_mean)
        self.assertEqual(restored.outer_response_status, "sealed")
        with self.assertRaisesRegex(ValueError, "sealed cell identities"):
            self._prepare(outer_response_status="sealed")

    def test_overlapping_or_insufficient_control_wells_fail(self):
        """Reject shared physical references and insufficient rank-defined cell budgets.

        Returns:
            None: Assert meaningful control-assignment failures.
        """
        shared = self.controls.with_columns(
            pl.col("state_input_sample").alias("target_reference_sample")
        )
        with self.assertRaisesRegex(ValueError, "different frozen"):
            self._prepare(control_roles=shared)
        with self.assertRaisesRegex(ValueError, "exact requested cell budgets"):
            self._prepare(settings=self.settings.model_copy(update={"reference_cells_per_well": 4}))

    def test_public_input_binding_restores_sealed_data(self):
        """Build and restore real tiny graph/fingerprint inputs without opening outer cells.

        Returns:
            None: Assert compatibility with the existing complete-input loader.
        """
        from test_mean_response_workflow import MeanResponseWorkflowTests

        from graphperturb.data_loaders.response_preparation import (
            load_prepared_mean_response_inputs,
        )

        fixture = MeanResponseWorkflowTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        held = set(self.selected.filter(pl.col("split") == "outer")["BARCODE_SUB_LIB_ID"])
        self.source.filter(~pl.col("BARCODE_SUB_LIB_ID").is_in(list(held))).write_parquet(
            self.extraction
        )
        data = self._prepare(outer_response_status="sealed")
        settings = fixture.settings.model_copy(update={"preparation": data.settings})
        with (
            patch(
                "graphperturb.data_loaders.compound_generalisation.OmniPathLoader.load",
                return_value=fixture.interactions,
            ),
            patch(
                "graphperturb.data_loaders.compound_generalisation.load_hgnc_aliases",
                return_value=fixture.aliases,
            ),
        ):
            save_extension_model_inputs(
                data,
                pl.read_csv(fixture.inputs.compound_memberships),
                pl.read_parquet(fixture.inputs.gene_metadata),
                fixture.root,
                fixture.inputs.registry,
                settings,
                self.root / "model_inputs",
            )
        restored, graph, fingerprints, drug_ids, identity = load_prepared_mean_response_inputs(
            self.root / "model_inputs"
        )
        self.assertEqual(restored.outer_response_status, "sealed")
        np.testing.assert_array_equal(restored.target_control_mean, data.target_control_mean)
        self.assertEqual(graph.response_gene_ids, data.output_gene_ids)
        self.assertEqual(fingerprints.shape[0], len(drug_ids))
        self.assertTrue(identity)

    def test_one_pass_extraction_seals_outer_and_checks_sources_before_transfer(self):
        """Mock only source transport while checking frozen IDs and separate retained files.

        Returns:
            None: Assert one transport call, source binding and no combined output left behind.
        """
        cohort = self.root / "cohort"
        cohort.mkdir()
        selection = cohort / "selected_cells.parquet"
        self.selected.write_parquet(selection)
        index, genes = self.root / "index.parquet", self.root / "genes.parquet"
        pl.DataFrame({"shard": ["synthetic"]}).write_parquet(index)
        pl.DataFrame({"token_id": [0, 1], "ensembl_id": ["g0", "g1"]}).write_parquet(genes)
        (cohort / "cohort.json").write_text(
            json.dumps(
                {
                    "status": "frozen_metadata_memberships",
                    "artifact_sha256": {selection.name: compute_file_sha256(selection)},
                    "source_revision": "fixture_revision",
                    "source_file_sha256": {
                        "shard_index.parquet": compute_file_sha256(index),
                        "gene_metadata.parquet": compute_file_sha256(genes),
                    },
                }
            )
        )
        settings = source_preparation.ExtensionExtractionSettings(
            workers=1, byte_cap=1024, partition_batch_size=7, expected_leading_token=None
        )

        def transfer(_index, _selected, _genes, destination, **_settings):
            """Provide synthetic count bytes instead of contacting the network.

            Args:
                _index (object): Validated source index, unused by the fixture.
                _selected (object): Frozen source IDs, unused by the fixture.
                _genes (object): Registered genes, unused by the fixture.
                destination (Path): Temporary combined-output location.
                **_settings (object): Explicit transfer controls, unused by the fixture.

            Returns:
                dict: Minimal synthetic extraction provenance.
            """
            destination.mkdir()
            self.source.write_parquet(destination / "cells.parquet")
            (destination / "row_groups.json").write_text("[]")
            return {"revision": "fixture_revision", "selected_cells": self.source.height}

        with patch.object(
            source_preparation,
            "extract_cell_subset",
            side_effect=transfer,
        ) as source:
            result = source_preparation.extract_frozen_extension(
                cohort, index, genes, self.root / "extracted", settings
            )
            source.assert_called_once()
            self.assertEqual(sum(result["partition"]["counts"].values()), self.source.height)
            self.assertFalse((self.root / "extracted/temporary_combined").exists())
            self.assertTrue((self.root / "extracted/sealed_outer/cells.parquet").is_file())
            genes.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "source metadata checksum"):
                source_preparation.extract_frozen_extension(
                    cohort, index, genes, self.root / "unstarted", settings
                )
            source.assert_called_once()


if __name__ == "__main__":
    unittest.main()
