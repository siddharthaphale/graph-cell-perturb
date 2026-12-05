"""Qualify task exclusions, full-library moments and fixed query-control references."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from graphperturb.data_loaders.drug_response import (
    MeanResponsePreparationSettings,
    load_prepared_mean_response,
    mean_response_population_weights,
    prepare_mean_response_data,
    save_prepared_mean_response,
)
from graphperturb.utils.artifacts import compute_file_sha256


def _fixture() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Construct separate grouped tasks with unequal depths and extra unqueried cells.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]: Extraction,
            frozen selection, population memberships and query-control identities.
    """
    source, selected, populations = [], [], []
    roles = ["fitting", "fitting", "validation", "outer"]
    for line_index, line in enumerate(["L1", "L2", "L3", "L4", "excluded"]):
        for plate_index, plate in enumerate(["p1", "p2"]):
            for drug_index, drug in enumerate(["A", "B", "C", "D", "vehicle"]):
                control = drug == "vehicle"
                for well in range(2 if control else 1):
                    sample = f"{plate}-{drug}-{well}"
                    count = 3 if control else 2 + ((line_index + drug_index + plate_index) % 2)
                    if not control and line != "excluded":
                        populations.append(
                            {
                                "cell_line": line,
                                "drug": drug,
                                "plate": plate,
                                "sample": sample,
                                "stored_treated_cells": count,
                                "related_group": line,
                                "chemical_parent_id": drug,
                                "unseen_compound_split": roles[drug_index],
                                "unseen_line_split": roles[line_index],
                            }
                        )
                    for cell in range(count):
                        identity = f"{line}|{sample}|{cell}"
                        values = [
                            2 + cell + line_index,
                            1 + drug_index * (cell + 1),
                            3 + 2 * line_index + plate_index,
                            7 + 5 * cell + drug_index,
                            50 + 4 * plate_index + well,
                        ]
                        if control and cell == 2:
                            values = [1, 1, 1000, 1, 1]
                        selected.append(
                            {
                                "BARCODE_SUB_LIB_ID": identity,
                                "cell_line": line,
                                "plate": plate,
                                "sample": sample,
                                "drug": drug,
                                "role": "control" if control else "treated",
                                "line_role": "held_development" if line == "excluded" else "train",
                                "query_control_cell": control and cell < 2,
                            }
                        )
                        source.append(
                            {
                                "BARCODE_SUB_LIB_ID": identity,
                                "gene_columns": list(range(5)),
                                "counts": values,
                                "library_size": sum(values),
                            }
                        )
    selection = pl.DataFrame(selected)
    query = selection.filter(
        pl.col("query_control_cell") & (pl.col("line_role") == "train")
    ).select("BARCODE_SUB_LIB_ID", "cell_line", "plate", "sample")
    return pl.DataFrame(source), selection, pl.DataFrame(populations), query


class MeanResponsePreparationTests(unittest.TestCase):
    """Exercise the scientific preparation contract independently of any model fit."""

    def setUp(self):
        """Create a disposable full-vocabulary extraction and metadata fixture.

        Returns:
            None: Initialize isolated test data.
        """
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.extraction = self.root / "cells.parquet"
        self.source, self.selection, self.populations, self.query = _fixture()
        self.source.write_parquet(self.extraction)
        self.settings = MeanResponsePreparationSettings(
            output_genes=2,
            normalization_total=10000.0,
            minimum_scale=0.001,
            batch_size=7,
            query_cells_per_well=2,
            control_wells_per_context=2,
            excluded_treated_drugs=[],
        )

    def _prepare(self, task="unseen_compound", **overrides):
        """Prepare one fixture task with explicit source and membership bindings.

        Args:
            task (str): Task used for fitting-only preparation.
            **overrides (object): Deliberately changed inputs for correctness tests.

        Returns:
            PreparedMeanResponseData: Independently prepared fixture.
        """
        arguments = {
            "extraction": self.extraction,
            "selected_cells": self.selection,
            "populations": self.populations,
            "query_controls": self.query,
            "gene_ids": [f"g{i}" for i in range(5)],
            "task": task,
            "settings": self.settings,
            "expected_extraction_sha256": compute_file_sha256(self.extraction),
        }
        arguments.update(overrides)
        return prepare_mean_response_data(**arguments)

    def _normalized(self):
        """Calculate independent dense full-library reference values.

        Returns:
            dict[str, np.ndarray]: Per-cell normalized reference vectors.
        """
        result = {}
        for row in self.source.iter_rows(named=True):
            counts = np.asarray(row["counts"], dtype=np.float64)
            result[row["BARCODE_SUB_LIB_ID"]] = np.log1p(10000 * counts / counts.sum())
        return result

    def test_original_units_control_budget_and_population_spread(self):
        """Match dense references using all treated cells and only fixed query cells.

        Returns:
            None: Assert normalization, target subtraction and population spread.
        """
        data = self._prepare()
        normalized = self._normalized()
        output = [int(gene[1:]) for gene in data.output_gene_ids]
        for row in data.contexts.iter_rows(named=True):
            cells = self.query.filter(
                (pl.col("cell_line") == row["cell_line"]) & (pl.col("plate") == row["plate"])
            )
            values = np.stack([normalized[c] for c in cells["BARCODE_SUB_LIB_ID"]])
            np.testing.assert_allclose(
                data.control_mean[row["context_index"]], values.mean(0), atol=1e-12
            )
            np.testing.assert_allclose(
                data.control_spread[row["context_index"]], values.std(0), atol=1e-11
            )
        for i, row in enumerate(data.rows.iter_rows(named=True)):
            cells = self.selection.filter(
                (pl.col("cell_line") == row["cell_line"]) & (pl.col("sample") == row["sample"])
            )
            observed = np.stack([normalized[c][output] for c in cells["BARCODE_SUB_LIB_ID"]]).mean(
                0
            )
            control = data.control_mean[row["context_index"], output]
            np.testing.assert_allclose(data.treated_mean[i], observed, atol=1e-12)
            np.testing.assert_allclose(data.target_change[i], observed - control, atol=1e-12)

    def test_gene_selection_uses_inner_fitting_cell_moments(self):
        """Recover independently weighted gene variances for both separate tasks.

        Returns:
            None: Assert task-specific panels and fitted output moments.
        """
        normalized = self._normalized()
        for task in ("unseen_compound", "unseen_line"):
            with self.subTest(task=task):
                data = self._prepare(task)
                first, second = np.zeros(5), np.zeros(5)
                for i, row in enumerate(data.rows.iter_rows(named=True)):
                    if row["split"] != "fitting":
                        self.assertEqual(data.fitting_weights[i], 0)
                        continue
                    cells = self.selection.filter(
                        (pl.col("cell_line") == row["cell_line"])
                        & (pl.col("sample") == row["sample"])
                    )
                    values = np.stack([normalized[c] for c in cells["BARCODE_SUB_LIB_ID"]])
                    first += data.fitting_weights[i] * values.mean(0)
                    second += data.fitting_weights[i] * np.square(values).mean(0)
                variance = np.maximum(second - first**2, 0)
                expected = np.argsort(-variance, kind="stable")[:2]
                self.assertEqual(data.output_gene_ids, [f"g{i}" for i in expected])
                np.testing.assert_allclose(data.selection_mean, first[expected], atol=1e-12)
                np.testing.assert_allclose(
                    data.selection_scale, np.sqrt(variance[expected]), atol=1e-11
                )

    def test_validation_and_outer_treated_values_do_not_fit_transforms(self):
        """Change excluded treated values while preserving all fitted transforms.

        Returns:
            None: Assert strict response exclusions for each task.
        """
        original = self.source
        for task in ("unseen_compound", "unseen_line"):
            with self.subTest(task=task):
                self.source = original
                original.write_parquet(self.extraction)
                baseline = self._prepare(task)
                held = {
                    (row["cell_line"], row["sample"])
                    for row in self.populations.iter_rows(named=True)
                    if row[f"{task}_split"] != "fitting"
                }
                ids = {
                    row["BARCODE_SUB_LIB_ID"]
                    for row in self.selection.iter_rows(named=True)
                    if (row["cell_line"], row["sample"]) in held or row["line_role"] != "train"
                }
                changed = []
                for row in original.iter_rows(named=True):
                    if row["BARCODE_SUB_LIB_ID"] in ids:
                        row["counts"] = [1, 9999, 1, 1, 1]
                        row["library_size"] = sum(row["counts"])
                    changed.append(row)
                self.source = pl.DataFrame(changed)
                self.source.write_parquet(self.extraction)
                after = self._prepare(task)
                self.assertEqual(after.output_gene_ids, baseline.output_gene_ids)
                for name in (
                    "selection_mean",
                    "selection_scale",
                    "target_center",
                    "target_scale",
                    "control_mean_center",
                    "control_mean_scale",
                    "control_spread_center",
                    "control_spread_scale",
                ):
                    np.testing.assert_allclose(
                        getattr(after, name), getattr(baseline, name), atol=1e-12
                    )
                fitting = baseline.rows["split"].to_numpy() == "fitting"
                np.testing.assert_allclose(
                    after.target_change[fitting], baseline.target_change[fitting], atol=1e-12
                )

    def test_held_line_controls_are_inputs_but_do_not_fit_control_transforms(self):
        """Permit changed held controls only through frozen fitting-derived scales.

        Returns:
            None: Assert control-input access does not leak into fitted transforms.
        """
        baseline = self._prepare("unseen_line")
        ids = set(self.query.filter(pl.col("cell_line").is_in(["L3", "L4"]))["BARCODE_SUB_LIB_ID"])
        changed = []
        for row in self.source.iter_rows(named=True):
            if row["BARCODE_SUB_LIB_ID"] in ids:
                row["counts"] = [9000, 3, 2, 1, 1]
                row["library_size"] = sum(row["counts"])
            changed.append(row)
        pl.DataFrame(changed).write_parquet(self.extraction)
        after = self._prepare("unseen_line")
        for name in (
            "control_mean_center",
            "control_mean_scale",
            "control_spread_center",
            "control_spread_scale",
            "selection_mean",
            "selection_scale",
            "target_center",
            "target_scale",
        ):
            np.testing.assert_allclose(getattr(after, name), getattr(baseline, name), atol=1e-12)
        self.assertFalse(np.allclose(after.control_mean, baseline.control_mean))

    def test_population_weights_preserve_line_compound_well_hierarchy(self):
        """Check unequal compound and well counts against explicit expected weights.

        Returns:
            None: Assert equal lines, then compounds, then wells.
        """
        rows = pl.DataFrame(
            {
                "cell_line": ["a", "a", "a", "b", "c"],
                "drug": ["x", "x", "y", "x", "x"],
                "sample": ["1", "2", "3", "1", "1"],
            }
        )
        weights = mean_response_population_weights(rows, np.array([True, True, True, True, False]))
        np.testing.assert_allclose(weights, [0.125, 0.125, 0.25, 0.5, 0])

    def test_chunk_size_and_saved_restoration_preserve_data(self):
        """Compare different stream batches and verified restoration without refitting.

        Returns:
            None: Assert stable prepared values and complete artifact protection.
        """
        data = self._prepare()
        settings = self.settings.model_copy(update={"batch_size": 10000})
        whole = self._prepare(settings=settings)
        for name in (
            "treated_mean",
            "target_change",
            "control_mean",
            "control_spread",
            "selection_scale",
        ):
            np.testing.assert_allclose(getattr(data, name), getattr(whole, name), atol=1e-10)
        directory = save_prepared_mean_response(data, self.root / "prepared")
        restored = load_prepared_mean_response(directory)
        np.testing.assert_array_equal(restored.target_change, data.target_change)
        self.assertTrue(restored.rows.equals(data.rows))
        self.assertEqual(restored.settings, data.settings)
        with self.assertRaises(FileExistsError):
            save_prepared_mean_response(data, directory)
        with (directory / "arrays.npz").open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_prepared_mean_response(directory)

    def test_reject_changed_query_cells_and_group_leakage(self):
        """Reject same-budget query substitutions and splits crossing a chemical group.

        Returns:
            None: Assert fixed identities and exclusion closure.
        """
        changed = self.query.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.lit("L1|p1-vehicle-0|2"))
            .otherwise(pl.col("BARCODE_SUB_LIB_ID"))
            .alias("BARCODE_SUB_LIB_ID")
        )
        with self.assertRaisesRegex(ValueError, "historical frozen"):
            self._prepare(query_controls=changed)
        populations = self.populations.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.lit("outer"))
            .otherwise(pl.col("unseen_compound_split"))
            .alias("unseen_compound_split")
        )
        with self.assertRaisesRegex(ValueError, "crosses"):
            self._prepare(populations=populations)

    def test_reject_omitted_stored_cells_and_incorrect_library_size(self):
        """Reject accidental depth masks and normalization using truncated totals.

        Returns:
            None: Assert complete populations and full-library normalization.
        """
        populations = self.populations.with_columns(pl.col("stored_treated_cells") - 1)
        with self.assertRaisesRegex(ValueError, "every stored"):
            self._prepare(populations=populations)
        changed = self.source.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.col("library_size") - 50)
            .otherwise(pl.col("library_size"))
            .alias("library_size")
        )
        changed.write_parquet(self.extraction)
        with self.assertRaisesRegex(ValueError, "full-library totals disagree"):
            self._prepare()

    def test_reject_unverified_extraction_and_nonstrict_budget(self):
        """Require source identity and strict numerical settings before reading counts.

        Returns:
            None: Assert artifact integrity and invalid integer rejection.
        """
        with self.assertRaisesRegex(ValueError, "checksum"):
            self._prepare(expected_extraction_sha256="0" * 64)
        for value in (True, "2", 2.5):
            settings = self.settings.model_dump()
            settings["query_cells_per_well"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                MeanResponsePreparationSettings.model_validate(settings)

    def test_common_development_explicitly_excludes_other_task_outer_drugs(self):
        """Prepare line-task qualification while excluding every outer compound response.

        Returns:
            None: Assert explicit whole-compound exclusion and unchanged control access.
        """
        populations = self.populations.filter(pl.col("unseen_compound_split") != "outer")
        with self.assertRaisesRegex(ValueError, "every stored"):
            self._prepare("unseen_line", populations=populations)
        settings = self.settings.model_copy(update={"excluded_treated_drugs": ["D"]})
        qualified = self._prepare("unseen_line", populations=populations, settings=settings)
        self.assertEqual(set(qualified.rows["drug"]), {"A", "B", "C"})
        self.assertEqual(qualified.contexts.height, 8)
        ids = set(self.selection.filter(pl.col("drug") == "D")["BARCODE_SUB_LIB_ID"])
        changed = []
        for row in self.source.iter_rows(named=True):
            if row["BARCODE_SUB_LIB_ID"] in ids:
                row["counts"] = [1, 9999, 1, 1, 1]
                row["library_size"] = sum(row["counts"])
            changed.append(row)
        pl.DataFrame(changed).write_parquet(self.extraction)
        after = self._prepare("unseen_line", populations=populations, settings=settings)
        self.assertEqual(after.output_gene_ids, qualified.output_gene_ids)
        for name in (
            "selection_mean",
            "selection_scale",
            "target_center",
            "target_scale",
            "target_change",
            "control_mean_center",
            "control_mean_scale",
        ):
            np.testing.assert_allclose(getattr(after, name), getattr(qualified, name), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
