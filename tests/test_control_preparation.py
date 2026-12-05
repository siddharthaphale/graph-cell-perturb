"""Check physical-well identities, independent controls and source-only transformations."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
from test_mean_response_preparation import _fixture

from graphperturb.data_loaders.compound_generalisation import (
    IndependentControlPreparationSettings,
    prepare_independent_control_data,
)
from graphperturb.data_loaders.drug_response import MeanResponsePreparationSettings
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.workflows.control_preparation import combine_controls, design_metadata


class PlateControlTests(unittest.TestCase):
    """Check actual synthetic count preparation, without model fitting or scoring."""

    def setUp(self):
        """Build unique physical wells and frozen cell identities.

        Returns:
            None: Initialize a disposable small count fixture.
        """
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name).resolve() / "counts.parquet"
        (self.source, self.selected, self.populations, self.query) = _fixture()
        self.selected = self.selected.with_columns(
            pl.Series(
                "sample_rank",
                [int(x.rsplit("|", 1)[1]) + 1 for x in self.selected["BARCODE_SUB_LIB_ID"]],
            )
        )
        self.query = self.query.join(
            self.selected.select("BARCODE_SUB_LIB_ID", "sample_rank"), on="BARCODE_SUB_LIB_ID"
        )
        self.source.write_parquet(self.path)
        self.controls = pl.DataFrame(
            [
                {
                    "cell_line": line,
                    "plate": plate,
                    "control_role_swap": swap,
                    "state_input_sample": f"{plate}-vehicle-{int(swap)}",
                    "target_reference_sample": f"{plate}-vehicle-{int(not swap)}",
                }
                for line in ["L1", "L2", "L3", "L4"]
                for plate in ["p1", "p2"]
                for swap in [False, True]
            ]
        )

    def prepare(self, task="unseen_compound", source_plate=None, swap=False):
        """Prepare independently centered synthetic responses.

        Args:
            task (str): Held biological axis.
            source_plate (str | None): Sole training plate, or both.
            swap (bool): Reverse the two control roles.

        Returns:
            PreparedMeanResponseData: Real public preparation result.
        """
        (populations, selected) = design_metadata(
            self.populations, self.selected, self.query, task, 2, source_plate
        )
        settings = IndependentControlPreparationSettings(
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
            control_role_swap=swap,
            output_gene_ids=None,
        )
        return prepare_independent_control_data(
            self.path,
            selected,
            populations,
            self.controls,
            [f"g{x}" for x in range(5)],
            task,
            settings,
            compute_file_sha256(self.path),
            "included",
        )

    def test_both_directions_and_biological_exclusions(self):
        """Keep held groups excluded on both plates and source-only selection.

        Returns:
            None: Assert exact group and source/target membership.
        """
        for task in ("unseen_compound", "unseen_line"):
            for source in ("p1", "p2"):
                (rows, selected) = design_metadata(
                    self.populations, self.selected, self.query, task, 2, source
                )
                self.assertEqual(set(rows.filter(pl.col("split") != "outer")["plate"]), {source})
                self.assertEqual(
                    set(rows.filter(pl.col("split") == "outer")["plate"]), {"p1", "p2"}
                )
                group = "drug" if task == "unseen_compound" else "cell_line"
                self.assertFalse(
                    set(rows.filter(pl.col("split") == "fitting")[group])
                    & set(rows.filter(pl.col("split") == "outer")[group])
                )
                self.assertEqual(
                    selected.group_by("cell_line", "sample").len()["len"].unique().to_list(), [2]
                )

    def test_reference_fixed_with_role_reversal_and_equal_depth(self):
        """The same target is used for coupled and independent state inputs.

        Returns:
            None: Check both well orientations and training scales.
        """
        (a, b) = (self.prepare(), self.prepare(swap=True))
        for independent, reverse in ((a, b), (b, a)):
            coupled = combine_controls(independent, reverse, "coupled")
            np.testing.assert_array_equal(independent.target_change, coupled.target_change)
            np.testing.assert_array_equal(independent.target_center, coupled.target_center)
            np.testing.assert_array_equal(coupled.control_mean, independent.target_control_mean)
            self.assertFalse(np.array_equal(coupled.control_mean, independent.control_mean))
            self.assertEqual(coupled.settings.query_cells_per_well, 2)
            self.assertEqual(coupled.settings.control_wells_per_context, 1)

    def test_pooled_variance_includes_between_well_difference(self):
        """Compare the two-well pooled moments to direct cell-level arithmetic.

        Returns:
            None: Verify pooling differs from simply averaging standard deviations.
        """
        (a, b) = (self.prepare(), self.prepare(swap=True))
        pooled = combine_controls(a, b, "pooled")
        for row in pooled.contexts.iter_rows(named=True):
            ids = self.query.filter(
                (pl.col("cell_line") == row["cell_line"]) & (pl.col("plate") == row["plate"])
            )["BARCODE_SUB_LIB_ID"]
            records = self.source.filter(
                pl.col("BARCODE_SUB_LIB_ID").is_in(ids.implode())
            ).to_dicts()
            normalized = np.asarray(
                [np.log1p(10000 * np.asarray(r["counts"]) / r["library_size"]) for r in records]
            )
            np.testing.assert_allclose(
                pooled.control_mean[row["context_index"]], normalized.mean(0)
            )
            np.testing.assert_allclose(
                pooled.control_spread[row["context_index"]], normalized.std(0), atol=1e-11
            )
        self.assertEqual(pooled.settings.control_wells_per_context, 2)

    def test_target_plate_changes_cannot_affect_selected_genes_or_scales(self):
        """Perturb all target-plate counts and verify source-fitted transforms are fixed.

        Returns:
            None: Prove numerical exclusion for both biological tasks.
        """
        for task in ("unseen_compound", "unseen_line"):
            self.source.write_parquet(self.path)
            before = self.prepare(task, "p1")
            rows = self.source.to_dicts()
            for row in rows:
                if "|p2-" in row["BARCODE_SUB_LIB_ID"]:
                    row["counts"] = [100000, 1, 1, 1, 1]
                    row["library_size"] = 100004
            pl.DataFrame(rows).write_parquet(self.path)
            after = self.prepare(task, "p1")
            self.assertEqual(before.output_gene_ids, after.output_gene_ids)
            for field in (
                "selection_mean",
                "selection_scale",
                "control_mean_center",
                "control_mean_scale",
                "control_spread_center",
                "control_spread_scale",
                "target_center",
                "target_scale",
            ):
                np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
            self.assertFalse(np.array_equal(before.target_change, after.target_change))

    def test_bad_group_assignment_or_missing_controls_refused(self):
        """Reject crossed biological exclusions and unavailable exact cell budgets.

        Returns:
            None: Check rejection before count access.
        """
        with self.assertRaisesRegex(ValueError, "crosses"):
            bad = self.populations.with_columns(
                pl.when((pl.col("drug") == "D") & (pl.col("plate") == "p2"))
                .then(pl.lit("fitting"))
                .otherwise(pl.col("unseen_compound_split"))
                .alias("unseen_compound_split")
            )
            design_metadata(bad, self.selected, self.query, "unseen_compound", 2, "p1")
        with self.assertRaisesRegex(ValueError, "exact cell budget"):
            design_metadata(
                self.populations, self.selected, self.query.slice(1), "unseen_compound", 2, None
            )

    def test_mixed_rank_dtypes_preserve_exact_identities(self):
        """Match actual unsigned treated ranks to signed query-control ranks.

        Returns:
            None: Check one validated integer rank type and complete populations.
        """
        (rows, cells) = design_metadata(
            self.populations,
            self.selected.with_columns(pl.col("sample_rank").cast(pl.UInt32)),
            self.query.with_columns(pl.col("sample_rank").cast(pl.Int64)),
            "unseen_compound",
            2,
            None,
        )
        self.assertEqual(cells["nested_rank"].dtype, pl.Int64)
        self.assertEqual(cells.filter(pl.col("split") != "control").height, 2 * rows.height)
