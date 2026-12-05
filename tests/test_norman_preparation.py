"""Check target exclusions and prepared artifacts without real research-data access."""

import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from pydantic import ValidationError
from scipy import sparse

from graphperturb.data_loaders import norman
from graphperturb.data_loaders.norman import (
    NormanPreparationSettings,
    condition_targets,
    load_norman,
    prepare_norman,
    save_norman,
)
from graphperturb.graphs.gene_coordinates import GeneCoordinateSettings


def fixture_settings() -> NormanPreparationSettings:
    """Supply small independent preparation settings for synthetic source files.

    Returns:
        NormanPreparationSettings: A ten-gene fixture with two held targets per group.
    """
    return NormanPreparationSettings(
        panel_size=10,
        min_single_cells=4,
        holdout_fraction=0.25,
        min_heldout_targets=2,
        control_fit_fraction=0.75,
        split_seed=41001,
        control_seed=41002,
        read_chunk_size=7,
        graph=GeneCoordinateSettings(
            top_k=3,
            coordinate_dim=2,
            coordinate_seed=41003,
            rewire_seed=41004,
            rewire_swaps_per_edge=1,
            rewire_max_attempts_per_swap=100,
        ),
    )


def write_fixture(path: Path, perturb_reserved: bool = False) -> tuple[list[str], np.ndarray]:
    """Write a CSR AnnData-shaped fixture containing all target-pair memberships.

    Args:
        path (Path): New source file location.
        perturb_reserved (bool): Replace reserved test expression with nonfinite sentinels.

    Returns:
        tuple[list[str], np.ndarray]: Source conditions and their source-scale values.
    """
    targets = [f"G{i}" for i in range(8)]
    conditions = ["ctrl"] * 12
    for target in targets:
        conditions.extend([f"{target}+ctrl"] * 4)
    for first, second in combinations(targets, 2):
        conditions.extend([f"{first}+{second}"] * 3)
    genes = targets + [f"Z{i}" for i in range(4)]
    rng = np.random.default_rng(283)
    values = rng.normal(3, 0.5, (len(conditions), len(genes))).astype(np.float32)
    settings = fixture_settings()
    shuffled = np.random.default_rng(settings.split_seed).permutation(targets).tolist()
    reserved = set(shuffled[:2])
    if perturb_reserved:
        for row, condition in enumerate(conditions):
            if set(condition_targets(condition)) & reserved:
                values[row] = np.nan
    matrix = sparse.csr_matrix(values)
    strings = h5py.string_dtype("utf-8")
    with h5py.File(path, "w") as handle:
        obs = handle.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.create_dataset(
            "_index", data=[f"cell_{i:04d}" for i in range(len(values))], dtype=strings
        )
        obs.create_dataset("condition", data=conditions, dtype=strings)
        obs.create_dataset("control", data=np.array(conditions) == "ctrl")
        var = handle.create_group("var")
        var.create_dataset("gene_name", data=genes, dtype=strings)
        x = handle.create_group("X")
        x.attrs["encoding-type"] = "csr_matrix"
        x.attrs["shape"] = matrix.shape
        x.create_dataset("data", data=matrix.data)
        x.create_dataset("indices", data=matrix.indices)
        x.create_dataset("indptr", data=matrix.indptr)
    return conditions, values


class NormanPreparationTests(unittest.TestCase):
    """Exercise the frozen memberships, leakage boundaries and complete artifact restoration."""

    def test_reserved_expression_is_never_read_and_cannot_change_fit(self) -> None:
        """Use unreadable test sentinels to check fitting and all expression-read memberships.

        Returns:
            None: Confirm graph/panel invariance and actual row-restricted reads.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conditions, original = write_fixture(root / "first.h5ad")
            write_fixture(root / "reserved.h5ad", perturb_reserved=True)
            first = prepare_norman(root / "first.h5ad", fixture_settings())
            reads = []
            original_reader = norman._read_rows

            def record_read(handle: h5py.File, rows: np.ndarray) -> sparse.csr_matrix:
                """Record authorized expression rows before delegating to the reader.

                Args:
                    handle (h5py.File): Open synthetic source.
                    rows (np.ndarray): Authorized source rows.

                Returns:
                    scipy.sparse.csr_matrix: Restricted source expression.
                """
                reads.extend(rows.tolist())
                return original_reader(handle, rows)

            with patch.object(norman, "_read_rows", side_effect=record_read):
                changed = prepare_norman(root / "reserved.h5ad", fixture_settings())
            forbidden = set(
                changed.metadata.source_rows["test"] + changed.metadata.source_rows["excluded"]
            )
            self.assertFalse(forbidden & set(reads))
            self.assertEqual(first.metadata.genes, changed.metadata.genes)
            for name in (
                "adjacency_bio",
                "adjacency_rewire",
                "coordinates_bio",
                "training_mean",
                "training_std",
                "x_train",
                "x_validation",
            ):
                np.testing.assert_array_equal(getattr(first, name), getattr(changed, name))
            np.testing.assert_array_equal(
                first.x_train,
                original[np.array(first.metadata.source_rows["train"])][
                    :, first.metadata.source_gene_indices
                ],
            )
            training = set(first.metadata.target_splits["train"])
            validation = set(first.metadata.target_splits["validation"])
            for condition in first.metadata.train_conditions:
                self.assertTrue(set(condition_targets(condition)) <= training)
            for condition in first.metadata.validation_conditions:
                self.assertEqual(len(condition_targets(condition)), 1)
                self.assertTrue(set(condition_targets(condition)) <= validation)
            for row in first.metadata.source_rows["train"]:
                self.assertTrue(set(condition_targets(conditions[row])) <= training)

    def test_validation_and_query_controls_do_not_fit_panel_or_graph(self) -> None:
        """Perturb permitted evaluation data without altering learned preparation.

        Returns:
            None: Confirm validation and query-control exclusions from all fitted moments.
        """
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.h5ad"
            write_fixture(source)
            first = prepare_norman(source, fixture_settings())
            changed_rows = (
                first.metadata.source_rows["validation"]
                + first.metadata.source_rows["controls_query"]
            )
            with h5py.File(source, "r+") as handle:
                pointer = handle["X/indptr"][:]
                for row in changed_rows:
                    handle["X/data"][pointer[row] : pointer[row + 1]] += 1000
            changed = prepare_norman(source, fixture_settings())
            self.assertEqual(first.metadata.genes, changed.metadata.genes)
            for name in ("training_mean", "training_std", "adjacency_bio", "coordinates_bio"):
                np.testing.assert_array_equal(getattr(first, name), getattr(changed, name))
            self.assertFalse(np.array_equal(first.x_validation, changed.x_validation))

    def test_roundtrip_contains_no_test_response_and_checks_integrity(self) -> None:
        """Restore arrays independently of the source and reject corrupted archives.

        Returns:
            None: Verify source-free loading, target-token convention and integrity.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.h5ad"
            write_fixture(source)
            data = prepare_norman(source, fixture_settings())
            destination = root / "prepared"
            save_norman(data, destination)
            source.unlink()
            restored = load_norman(destination)
            np.testing.assert_array_equal(restored.x_train, data.x_train)
            self.assertTrue((restored.validation_target_pairs[:, 1] == 10).all())
            with np.load(destination / "development.npz", allow_pickle=False) as archive:
                self.assertFalse(any("test" in name for name in archive.files))
            with self.assertRaises(FileExistsError):
                save_norman(data, destination)
            with (destination / "development.npz").open("ab") as handle:
                handle.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_norman(destination)

    def test_insufficient_targets_and_noninteger_settings_fail(self) -> None:
        """Reject ineligible study sizes and coercible integer settings before fitting.

        Returns:
            None: Verify explicit failure rather than weakened holdout requirements.
        """
        values = fixture_settings().model_dump()
        for invalid in (True, 2.5, "2"):
            with self.assertRaises(ValidationError):
                NormanPreparationSettings.model_validate(values | {"min_heldout_targets": invalid})
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.h5ad"
            write_fixture(source)
            settings = NormanPreparationSettings.model_validate(values | {"min_heldout_targets": 3})
            with self.assertRaisesRegex(ValueError, "Too few"):
                prepare_norman(source, settings)


if __name__ == "__main__":
    unittest.main()
