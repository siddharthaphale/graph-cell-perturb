"""Check descriptive expression reconstruction from exact frozen cell identities."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from graphperturb.analysis.tahoe_cohort_and_response_similarity import summarize_data
from graphperturb.data_loaders.source_files import TAHOE_REVISION
from graphperturb.utils.artifacts import compute_file_sha256


class DataOverviewTests(unittest.TestCase):
    """Use unequal control-well counts and excluded cells with hand-computed means."""

    def setUp(self):
        """Write tiny frozen metadata, a full-vocabulary extraction and its receipt.

        Returns:
            None: Create independent temporary descriptive fixtures.
        """
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.descriptive = self.root / "descriptive"
        self.descriptive.mkdir()
        self.metadata = self.root / "metadata"
        self.metadata.mkdir()
        self.extraction = self.root / "cells.parquet"
        treated = pl.DataFrame(
            {
                "BARCODE_SUB_LIB_ID": ["a1", "a2", "b1"],
                "cell_line": ["L1"] * 3,
                "plate": ["plate1"] * 3,
                "drug": ["A", "A", "B"],
                "sample": ["drug_a", "drug_a", "drug_b"],
                "dose_um": [5.0] * 3,
                "exposure_hours": [24.0] * 3,
                "line_role": ["train"] * 3,
            }
        )
        controls = pl.DataFrame(
            {
                "BARCODE_SUB_LIB_ID": ["c1", "c2", "c3"],
                "cell_line": ["L1"] * 3,
                "plate": ["plate1"] * 3,
                "sample": ["control_1", "control_2", "control_2"],
                "line_role": ["train"] * 3,
            }
        )
        treated.write_parquet(self.descriptive / "treated_cells.parquet")
        controls.write_parquet(self.descriptive / "control_cells.parquet")
        self.counts = np.array(
            [[2, 3, 5], [4, 4, 12], [6, 2, 2], [1, 1, 8], [4, 5, 1], [6, 2, 2]],
            dtype=np.int64,
        )
        self.source = pl.DataFrame(
            {
                "BARCODE_SUB_LIB_ID": ["a1", "a2", "b1", "c1", "c2", "c3", "excluded"],
                "gene_columns": [[0, 1, 2]] * 7,
                "counts": [*self.counts.tolist(), [10000, 1, 1]],
                "library_size": [*self.counts.sum(axis=1).tolist(), 10002],
            }
        )
        self.source.write_parquet(self.extraction)
        pl.DataFrame({"token_id": [1, 2, 3], "ensembl_id": ["g1", "g2", "g3"]}).write_parquet(
            self.metadata / "gene_metadata.parquet"
        )
        pl.DataFrame({"drug": ["A", "B"], "moa-fine": ["shared", "shared"]}).write_parquet(
            self.metadata / "drug_metadata.parquet"
        )
        pl.DataFrame(
            {"Cell_ID_Cellosaur": ["L1"], "cell_name": ["Line one"], "Organ": ["Lung"]}
        ).write_parquet(self.metadata / "cell_line_metadata.parquet")
        manifest = {
            "schema_version": "descriptive_expression_cohort_1",
            "source_revision": TAHOE_REVISION,
            "normalization_total": 100.0,
            "output_gene_ids": ["g1", "g3"],
            "artifact_sha256": {
                name: compute_file_sha256(self.descriptive / name)
                for name in ("treated_cells.parquet", "control_cells.parquet")
            },
            "definition": "Exact synthetic training and eligible non-query control cells.",
            "source_sha256": {},
            "mask_sha256": {},
        }
        (self.descriptive / "cohort.json").write_text(json.dumps(manifest))
        self._write_receipt()

    def _write_receipt(self):
        """Bind the current tiny extraction and token vocabulary as completed acquisition.

        Returns:
            None: Save the source identity and current file digests.
        """
        receipt = {
            "schema_version": "frozen_development_extraction_1",
            "source_provenance": {"revision": TAHOE_REVISION},
            "cells_sha256": compute_file_sha256(self.extraction),
            "gene_metadata_sha256": compute_file_sha256(self.metadata / "gene_metadata.parquet"),
        }
        (self.root / "extraction_manifest.json").write_text(json.dumps(receipt))

    def test_frozen_exclusions_full_libraries_and_equal_control_wells(self):
        """Recover original-unit effects independently of control-well cell counts.

        Returns:
            None: Check hand-calculated responses, counts and batch-size invariance.
        """
        small = summarize_data(self.extraction, self.descriptive, self.metadata, batch_size=1)[
            "expression"
        ]
        large = summarize_data(self.extraction, self.descriptive, self.metadata, batch_size=4)[
            "expression"
        ]
        log_expression = np.log1p(100 * self.counts / self.counts.sum(axis=1)[:, None])[:, [0, 2]]
        reference = (log_expression[3] + log_expression[4:6].mean(axis=0)) / 2
        changes = np.stack([log_expression[:2].mean(axis=0), log_expression[2]]) - reference
        expected = np.sqrt(np.mean(changes**2, axis=1))
        np.testing.assert_allclose([row["rms_change"] for row in small["effects"]], expected)
        np.testing.assert_allclose(
            [row["rms_change"] for row in large["effects"]], expected, rtol=1e-14
        )
        unit = changes / np.linalg.norm(changes, axis=1)[:, None]
        np.testing.assert_allclose(small["similarity"]["cosine"], unit @ unit.T)
        self.assertEqual(small["treated_cell_counts"], [2, 1])
        self.assertEqual(small["control_cell_counts"], [1, 2])
        self.assertEqual(small["cohort"]["treated_cells"], 3)
        self.assertEqual(small["cohort"]["control_cells"], 3)
        self.assertEqual(small["cohort"]["physical_control_wells"], 2)
        self.assertEqual(len(small["cell_line_composition"]["cell_lines"]), 1)

    def test_missing_and_duplicate_descriptive_cells_are_rejected(self):
        """A completed receipt cannot compensate for incomplete cell-identity coverage.

        Returns:
            None: Reject omissions and repeated selected identities before summary output.
        """
        for frame, message in (
            (self.source.filter(pl.col("BARCODE_SUB_LIB_ID") != "a2"), "omits"),
            (pl.concat([self.source, self.source.head(1)]), "duplicates"),
        ):
            with self.subTest(message=message):
                frame.write_parquet(self.extraction)
                self._write_receipt()
                with self.assertRaisesRegex(ValueError, message):
                    summarize_data(self.extraction, self.descriptive, self.metadata, batch_size=2)

    def test_changed_receipt_vocabulary_and_eligibility_are_rejected(self):
        """Preserve the exact source vocabulary and selected-cell file identities.

        Returns:
            None: Reject changed acquired data and changed descriptive eligibility.
        """
        original = self.extraction.read_bytes()
        self.extraction.write_bytes(original + b"changed")
        with self.assertRaisesRegex(ValueError, "changed after"):
            summarize_data(self.extraction, self.descriptive, self.metadata)
        self.extraction.write_bytes(original)
        genes = self.metadata / "gene_metadata.parquet"
        original_genes = genes.read_bytes()
        genes.write_bytes(original_genes + b"changed")
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            summarize_data(self.extraction, self.descriptive, self.metadata)
        genes.write_bytes(original_genes)
        cells = self.descriptive / "control_cells.parquet"
        cells.write_bytes(cells.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "metadata changed"):
            summarize_data(self.extraction, self.descriptive, self.metadata)
