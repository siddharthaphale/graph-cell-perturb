"""Verify frozen extraction prerequisites and publishing without network access."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl
import yaml

from graphperturb.data_loaders.source_files import TAHOE_REVISION
from graphperturb.utils.artifacts import compute_file_sha256

SPEC = importlib.util.spec_from_file_location(
    "prepare_drug_response",
    Path(__file__).resolve().parents[1] / "scripts/prepare_drug_response.py",
)
preparation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preparation)


class DataPreparationTests(unittest.TestCase):
    """Exercise real metadata hashes and mock only external expression transfer."""

    def setUp(self):
        """Create a complete tiny fixed-cohort source contract.

        Returns:
            None: Prepare temporary metadata and a portable configuration.
        """
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        genes = self.root / "data/raw/tahoe/gene_metadata.parquet"
        genes.parent.mkdir(parents=True)
        pl.DataFrame({"token_id": [1], "ensembl_id": ["ENSG1"]}).write_parquet(genes)
        index = self.root / "data/drug_response/expression_shards.parquet"
        index.parent.mkdir(parents=True)
        pl.DataFrame({"shard": ["example.parquet"]}).write_parquet(index)
        source_hashes = {
            "gene_metadata.parquet": compute_file_sha256(genes),
            "shard_index.parquet": compute_file_sha256(index),
        }
        for cohort, filename in (
            ("drug_response", "selected_cells.parquet"),
            ("compound_generalisation", "selected_cells.parquet"),
        ):
            directory = self.root / "data" / cohort
            directory.mkdir(exist_ok=True)
            pl.DataFrame({"BARCODE_SUB_LIB_ID": ["cell1"], "sample": ["sample1"]}).write_parquet(
                directory / filename
            )
            manifest = {
                "artifact_sha256": {filename: compute_file_sha256(directory / filename)},
                "source_file_sha256": source_hashes,
                "source_revision": TAHOE_REVISION,
            }
            (directory / "cohort.json").write_text(json.dumps(manifest))
        registry = {
            "datasets": [
                {
                    "id": "tahoe_100m",
                    "files": [
                        {
                            "name": "gene_metadata",
                            "path": "raw/tahoe/gene_metadata.parquet",
                            "sha256": compute_file_sha256(genes),
                        }
                    ],
                }
            ],
        }
        (self.root / "data/source_registry.json").write_text(json.dumps(registry))
        settings = {
            "registry": "../data/source_registry.json",
            "data_root": "../data",
            "datasets": ["tahoe_100m"],
            "shard_index": "../data/drug_response/expression_shards.parquet",
            "development_cohort": "../data/drug_response",
            "additional_cohort": "../data/compound_generalisation",
            "development_output": "../data/raw/tahoe",
            "additional_output": "../data/processed/additional_compounds",
            "development": {"workers": 1, "byte_cap": 1024, "expected_leading_token": None},
            "additional": {
                "workers": 1,
                "byte_cap": 1024,
                "expected_leading_token": None,
                "partition_batch_size": 16,
            },
        }
        self.configuration = self.root / "config/data_preparation.yaml"
        self.configuration.parent.mkdir()
        self.configuration.write_text(yaml.safe_dump(settings))

    def test_check_never_invokes_download_or_extraction(self):
        """Validate all frozen bytes without calling network-capable operations.

        Returns:
            None: Assert read-only readiness and unchanged source files.
        """
        with (
            patch.object(preparation, "load_dataset_files") as download,
            patch.object(preparation, "extract_cell_subset") as extract,
        ):
            before = {str(path) for path in self.root.rglob("*")}
            report = preparation.run(self.configuration, "check")
            self.assertTrue(report["ready_for_extraction"])
            self.assertEqual(report["missing"], {})
            self.assertEqual(before, {str(path) for path in self.root.rglob("*")})
            download.assert_not_called()
            extract.assert_not_called()

    def test_changed_membership_fails_before_source_access(self):
        """Reject a changed selected-cell table before expression can be requested.

        Returns:
            None: Verify the checksum error and absence of extraction calls.
        """
        selected = self.root / "data/drug_response/selected_cells.parquet"
        selected.write_bytes(b"changed")
        with patch.object(preparation, "extract_cell_subset") as extract:
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                preparation.run(self.configuration, "development")
            extract.assert_not_called()

    def test_existing_additional_output_stops_both_extractions(self):
        """Preflight both destinations before the combined stage starts transfer.

        Returns:
            None: Refuse an existing destination without starting the first extraction.
        """
        (self.root / "data/processed/additional_compounds").mkdir(parents=True)
        with patch.object(preparation, "extract_cell_subset") as extract:
            with self.assertRaises(FileExistsError):
                preparation.run(self.configuration, "extract")
            extract.assert_not_called()

    def test_development_publish_preserves_downloaded_metadata(self):
        """Publish only complete extracted files beside already verified gene metadata.

        Returns:
            None: Check preserved metadata and recorded cell-file identity.
        """
        genes = self.root / "data/raw/tahoe/gene_metadata.parquet"
        original_hash = compute_file_sha256(genes)

        def extract(index, selection, metadata, output, **kwargs):
            """Supply a tiny verified local response for the external transfer boundary.

            Args:
                index (DataFrame): Frozen source index.
                selection (DataFrame): Frozen cell identities.
                metadata (DataFrame): Token-to-gene table.
                output (Path): Temporary extraction directory.
                **kwargs (dict): Explicit revision and transfer limits.

            Returns:
                dict: Minimal extraction provenance.
            """
            self.assertEqual(kwargs["revision"], TAHOE_REVISION)
            output.mkdir(parents=True)
            selection.write_parquet(output / "cells.parquet")
            provenance = {"extracted_cells": selection.height}
            (output / "provenance.json").write_text(json.dumps(provenance))
            (output / "row_groups.json").write_text("[]")
            return provenance

        with patch.object(preparation, "extract_cell_subset", side_effect=extract):
            report = preparation.run(self.configuration, "development")["development"]
        self.assertEqual(compute_file_sha256(genes), original_hash)
        self.assertEqual(
            report["cells_sha256"], compute_file_sha256(genes.parent / "cells.parquet")
        )
        self.assertEqual(report["source_provenance"]["extracted_cells"], 1)
        self.assertEqual(list(genes.parent.parent.glob(".tahoe-extraction-*")), [])

    def test_failed_transfer_leaves_no_partial_published_cells(self):
        """Keep incomplete source transfers outside the public extraction destination.

        Returns:
            None: Ensure temporary payloads are removed and metadata survives.
        """
        with patch.object(
            preparation,
            "extract_cell_subset",
            side_effect=ConnectionError("interrupted transfer"),
        ):
            with self.assertRaises(ConnectionError):
                preparation.run(self.configuration, "development")
        output = self.root / "data/raw/tahoe"
        self.assertTrue((output / "gene_metadata.parquet").exists())
        self.assertFalse((output / "cells.parquet").exists())
        self.assertEqual(list(output.parent.glob(".tahoe-extraction-*")), [])


if __name__ == "__main__":
    unittest.main()
