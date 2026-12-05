"""Qualify independent grouped draws, exact query controls and frozen restoration."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
from pydantic import ValidationError
from test_mean_response_preparation import _fixture

from graphperturb.data_loaders.drug_response import (
    MeanResponsePreparationSettings,
    prepare_mean_response_data,
)
from graphperturb.data_loaders.splits import (
    MeanResponseGroupCounts,
    MeanResponseRepetitionSettings,
    freeze_mean_response_repetitions,
    materialize_frozen_mean_response_repetitions,
    mean_response_repetition_seeds,
    verify_mean_response_repetitions,
)
from graphperturb.utils.artifacts import compute_file_sha256


class MeanResponseRepetitionDesignTests(unittest.TestCase):
    """Check metadata-only repartitioning and production preparation compatibility."""

    def setUp(self):
        """Create a tiny audited cohort with four groups and historical exclusions.

        Returns:
            None: Initialize source metadata and independent settings.
        """
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.design = self.root / "original"
        self.design.mkdir()
        self.source, self.selection, populations, query = _fixture()
        roles = ["fitting", "fitting", "validation", "outer"]
        structures = ["C", "CC", "CCC", "CCCC"]
        self.parents = {
            drug: "parent_sha256:" + hashlib.sha256(smiles.encode()).hexdigest()
            for drug, smiles in zip("ABCD", structures, strict=True)
        }
        compounds = pl.DataFrame(
            {
                "drug": list("ABCD"),
                "chemical_parent_id": list(self.parents.values()),
                "canonical_parent_smiles": structures,
                "targets": ["", "B", "C", "D"],
                "split": roles,
            }
        )
        origins = pl.DataFrame(
            {
                "cell_line": [f"L{i}" for i in range(1, 5)],
                "related_group": [f"L{i}" for i in range(1, 5)],
                "lineage": ["lung", "lung", "kidney", "liver"],
                "historical_role": ["train"] * 4,
                "split": roles,
            }
        )
        populations = populations.with_columns(
            pl.col("drug").replace_strict(self.parents).alias("chemical_parent_id")
        )
        for name, frame in (
            ("compound_groups.csv", compounds),
            ("cell_line_groups.csv", origins),
            ("treatment_conditions.csv", populations),
            ("query_control_cells.csv", query),
        ):
            frame.write_csv(self.design / name)
        (self.design / "split_assignments.json").write_text(
            json.dumps(
                {
                    "excluded_historical_assignments": [
                        {
                            "cell_line": "excluded",
                            "related_group": "excluded",
                            "role": "held_development",
                        }
                    ]
                }
            )
        )
        self._rehash()
        self.settings = MeanResponseRepetitionSettings(
            repetitions=10,
            master_seed=20261130,
            compound_groups=MeanResponseGroupCounts(fitting=2, validation=1, outer=1),
            origin_groups=MeanResponseGroupCounts(fitting=2, validation=1, outer=1),
            query_cells_per_well=2,
            control_wells_per_context=2,
            prediction_permutations=5,
        )

    def _rehash(self):
        """Bind deliberately constructed fixture inputs to their audit.

        Returns:
            None: Write the source checksum map.
        """
        names = (
            "split_assignments.json",
            "compound_groups.csv",
            "cell_line_groups.csv",
            "treatment_conditions.csv",
            "query_control_cells.csv",
        )
        (self.design / "cohort.json").write_text(
            json.dumps(
                {
                    "artifact_sha256": {
                        name: compute_file_sha256(self.design / name) for name in names
                    }
                }
            )
        )

    def _freeze(self, name="frozen", settings=None):
        """Freeze the small source design in a fresh directory.

        Args:
            name (str): Output directory name.
            settings (MeanResponseRepetitionSettings | None): Alternate fixture allocation.

        Returns:
            dict: Frozen master metadata.
        """
        return freeze_mean_response_repetitions(
            self.design, settings or self.settings, self.root / name
        )

    def test_seed_streams_known_answers_and_strict_integer_settings(self):
        """Separate all random streams without changing global RNG state.

        Returns:
            None: Assert exact lineage and reject coercible scientific settings.
        """
        first, second, *_ = mean_response_repetition_seeds(self.settings)
        self.assertEqual(
            [first[k]["seed"] for k in ("compound_partition", "origin_partition", "optimization")],
            [1283836267, 1924262372, 1492809659],
        )
        self.assertEqual(
            [v["seed"] for v in first["prediction_permutations"].values()], [2284862935, 2161169340]
        )
        self.assertEqual(second["optimization"]["seed"], 3244865937)
        self.assertEqual(first["optimization"]["spawn_key"], [0, 2])
        self.assertEqual(first["prediction_permutations"]["unseen_line"]["spawn_key"], [0, 3, 1])
        self.addCleanup(np.random.set_state, np.random.get_state())  # noqa: NPY002
        # Deliberately qualify isolation from callers using NumPy's legacy global RNG.
        np.random.seed(13)  # noqa: NPY002
        expected = np.random.random(3)  # noqa: NPY002
        np.random.seed(13)  # noqa: NPY002
        self.assertEqual(mean_response_repetition_seeds(self.settings)[0], first)
        np.testing.assert_array_equal(np.random.random(3), expected)  # noqa: NPY002
        for field in (
            "master_seed",
            "optimization_seed",
            "repetitions",
            "query_cells_per_well",
            "control_wells_per_context",
            "prediction_permutations",
        ):
            for invalid in (True, 2.5, "10"):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValidationError):
                    MeanResponseRepetitionSettings.model_validate(
                        {**self.settings.model_dump(), field: invalid}
                    )
        with self.assertRaises(ValidationError):
            MeanResponseGroupCounts(fitting=True, validation=1, outer=1)

    def test_optimization_override_preserves_partitions_and_query_controls(self):
        """Changing optimisation alone preserves actual memberships and permutation streams.

        Returns:
            None: Compare generated artifact bytes and verify both saved designs.
        """
        before = self._freeze("original_seeds")
        settings = self.settings.model_copy(update={"optimization_seed": 101})
        after = self._freeze("changed_seeds", settings)
        self.assertEqual(before["coverage"], after["coverage"])
        for first, second in zip(before["repetitions"], after["repetitions"], strict=True):
            self.assertNotEqual(first["seeds"]["optimization"], second["seeds"]["optimization"])
            for name in ("compound_partition", "origin_partition", "prediction_permutations"):
                self.assertEqual(first["seeds"][name], second["seeds"][name])
            for filename in (
                "compound_groups.csv",
                "cell_line_groups.csv",
                "treatment_conditions.csv",
                "query_control_cells.csv",
            ):
                self.assertEqual(
                    first["artifact_sha256"][filename], second["artifact_sha256"][filename]
                )
                self.assertEqual(
                    (self.root / "original_seeds" / first["directory"] / filename).read_bytes(),
                    (self.root / "changed_seeds" / second["directory"] / filename).read_bytes(),
                )
        self.assertEqual(
            verify_mean_response_repetitions(self.root / "changed_seeds/manifest.json"), after
        )
        self.assertEqual(
            verify_mean_response_repetitions(self.root / "original_seeds/manifest.json"), before
        )
        cache = self.root / "shared_cache"
        restored = materialize_frozen_mean_response_repetitions(
            self.design, self.root / "original_seeds/manifest.json", cache
        )
        self.assertEqual(restored, before)
        self.assertNotIn("optimization_seed", restored["settings"])
        self.assertNotEqual(restored["repetitions"][0]["seeds"], after["repetitions"][0]["seeds"])

    def test_frozen_design_materializes_exact_files_and_reuses_verified_cache(self):
        """Rebuild every committed identity and reuse it without replacing cache files.

        Returns:
            None: Compare complete metadata, bytes and untouched cache modification times.
        """
        expected = self._freeze()
        manifest = self.root / "frozen/manifest.json"
        output = self.root / "cache"
        self.assertEqual(
            materialize_frozen_mean_response_repetitions(self.design, manifest, output), expected
        )
        before = {}
        for path in output.rglob("*"):
            if path.is_file():
                relative = path.relative_to(output)
                self.assertEqual(path.read_bytes(), (manifest.parent / relative).read_bytes())
                before[relative] = path.stat().st_mtime_ns
        self.assertEqual(
            materialize_frozen_mean_response_repetitions(self.design, manifest, output), expected
        )
        self.assertEqual(
            before,
            {
                path.relative_to(output): path.stat().st_mtime_ns
                for path in output.rglob("*")
                if path.is_file()
            },
        )

    def test_frozen_design_check_removes_all_temporary_files(self):
        """Verify a frozen design without leaving a cache or changing source files.

        Returns:
            None: Check automatic cleanup of the complete regenerated design.
        """
        expected = self._freeze()
        before = set(self.root.rglob("*"))
        with mock.patch(
            "graphperturb.data_loaders.splits.TemporaryDirectory",
            side_effect=lambda **kwargs: tempfile.TemporaryDirectory(dir=self.root, **kwargs),
        ):
            self.assertEqual(
                materialize_frozen_mean_response_repetitions(
                    self.design, self.root / "frozen/manifest.json"
                ),
                expected,
            )
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_frozen_design_rejects_modified_cached_cells(self):
        """Reject altered control identities in an existing cache instead of rebuilding it.

        Returns:
            None: Ensure a changed saved input cannot silently replace the frozen design.
        """
        self._freeze()
        manifest = self.root / "frozen/manifest.json"
        output = self.root / "cache"
        materialize_frozen_mean_response_repetitions(self.design, manifest, output)
        cells = output / "repetition_001/query_control_cells.csv"
        cells.write_bytes(cells.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            materialize_frozen_mean_response_repetitions(self.design, manifest, output)

    def test_frozen_design_rechecks_sources_even_with_a_valid_cache(self):
        """Reject a changed cohort before creating or reusing frozen holdout metadata.

        Returns:
            None: Enforce original-source identities independently of cache availability.
        """
        self._freeze()
        manifest = self.root / "frozen/manifest.json"
        cache = self.root / "cache"
        materialize_frozen_mean_response_repetitions(self.design, manifest, cache)
        cells = self.design / "query_control_cells.csv"
        cells.write_bytes(cells.read_bytes() + b"\n")
        for output in (cache, self.root / "new_cache"):
            with self.subTest(existing=output.exists()):
                with self.assertRaisesRegex(ValueError, "Original cohort differs"):
                    materialize_frozen_mean_response_repetitions(self.design, manifest, output)
        self.assertFalse((self.root / "new_cache").exists())

    def test_frozen_design_rejects_changed_expected_partition_hashes(self):
        """Require generated identities to match the separately committed frozen design.

        Returns:
            None: Reject edited expected checksums despite valid generated cache files.
        """
        expected = self._freeze()
        manifest = self.root / "frozen/manifest.json"
        cache = self.root / "cache"
        materialize_frozen_mean_response_repetitions(self.design, manifest, cache)
        expected["repetitions"][0]["artifact_sha256"]["treatment_conditions.csv"] = "0" * 64
        manifest.write_text(json.dumps(expected))
        with self.assertRaisesRegex(ValueError, "committed frozen design"):
            materialize_frozen_mean_response_repetitions(self.design, manifest, cache)

    def test_metadata_and_controls_are_preserved_and_artifacts_relocate(self):
        """Preserve original bytes and verify all draws after historical paths disappear.

        Returns:
            None: Assert immutability, complete coverage records and relocation.
        """
        hashes = {p.name: compute_file_sha256(p) for p in self.design.iterdir()}
        with self.assertRaisesRegex(ValueError, "outside the original design"):
            freeze_mean_response_repetitions(self.design, self.settings, self.design / "new")
        result = self._freeze()
        self.assertEqual(result, self._freeze("other"))
        self.assertEqual(hashes, {p.name: compute_file_sha256(p) for p in self.design.iterdir()})
        before = pl.read_csv(self.design / "treatment_conditions.csv").drop(
            "unseen_compound_split", "unseen_line_split"
        )
        for record in result["repetitions"]:
            directory = self.root / "frozen" / record["directory"]
            self.assertEqual(
                (directory / "query_control_cells.csv").read_bytes(),
                (self.design / "query_control_cells.csv").read_bytes(),
            )
            populations = pl.read_csv(directory / "treatment_conditions.csv")
            self.assertTrue(
                populations.drop("unseen_compound_split", "unseen_line_split").equals(before)
            )
            for group, split in (
                ("chemical_parent_id", "unseen_compound_split"),
                ("related_group", "unseen_line_split"),
            ):
                self.assertEqual(
                    set(populations.group_by(group).agg(pl.col(split).n_unique())[split]), {1}
                )
        for row in result["coverage"]:
            self.assertEqual(sum(row[k] for k in ("fitting", "validation", "outer")), 10)
        self.assertEqual(sum(row["outer"] for row in result["coverage"]), 20)
        self.design.rename(self.root / "historical_source_unavailable")
        shutil.copytree(self.root / "frozen", self.root / "relocated")
        self.assertEqual(
            verify_mean_response_repetitions(self.root / "relocated/manifest.json"), result
        )
        with self.assertRaises(FileExistsError):
            self._freeze()

    def test_aliases_and_related_origins_stay_whole_without_replacing_repeated_draws(self):
        """Preserve repeated allocations and keep multi-member groups indivisible.

        Returns:
            None: Assert chemical-parent and related-origin rather than row splitting.
        """
        compounds = pl.read_csv(self.design / "compound_groups.csv").with_columns(
            pl.when(pl.col("drug") == "B")
            .then(pl.lit(self.parents["A"]))
            .otherwise(pl.col("chemical_parent_id"))
            .alias("chemical_parent_id"),
            pl.when(pl.col("drug") == "B")
            .then(pl.lit("C"))
            .otherwise(pl.col("canonical_parent_smiles"))
            .alias("canonical_parent_smiles"),
        )
        origins = pl.read_csv(self.design / "cell_line_groups.csv").with_columns(
            pl.col("related_group").replace({"L2": "L1"})
        )
        populations = pl.read_csv(self.design / "treatment_conditions.csv").with_columns(
            pl.col("related_group").replace({"L2": "L1"}),
            pl.col("chemical_parent_id").replace({self.parents["B"]: self.parents["A"]}),
        )
        for name, frame in (
            ("compound_groups.csv", compounds),
            ("cell_line_groups.csv", origins),
            ("treatment_conditions.csv", populations),
        ):
            frame.write_csv(self.design / name)
        self._rehash()
        values = self.settings.model_dump()
        values["compound_groups"] = values["origin_groups"] = {
            "fitting": 1,
            "validation": 1,
            "outer": 1,
        }
        result = self._freeze(settings=MeanResponseRepetitionSettings.model_validate(values))
        allocations = []
        for record in result["repetitions"]:
            path = self.root / "frozen" / record["directory"]
            compounds = pl.read_csv(path / "compound_groups.csv")
            origins = pl.read_csv(path / "cell_line_groups.csv")
            self.assertEqual(
                compounds.filter(pl.col("drug").is_in(["A", "B"]))["split"].n_unique(), 1
            )
            self.assertEqual(
                origins.filter(pl.col("cell_line").is_in(["L1", "L2"]))["split"].n_unique(), 1
            )
            allocations.append(tuple(compounds["split"]))
        self.assertLess(len(set(allocations)), 10)
        self.assertEqual(
            verify_mean_response_repetitions(self.root / "frozen/manifest.json"), result
        )

    def test_new_memberships_feed_actual_preparation_with_the_same_control_cells(self):
        """Use the production preparation boundary on both new task partitions.

        Returns:
            None: Assert fitting exclusions and exact unchanged control moments.
        """
        self._freeze()
        extraction = self.root / "cells.parquet"
        self.source.write_parquet(extraction)
        settings = MeanResponsePreparationSettings(
            output_genes=2,
            normalization_total=10000.0,
            minimum_scale=0.001,
            batch_size=17,
            query_cells_per_well=2,
            control_wells_per_context=2,
            excluded_treated_drugs=[],
        )
        before = None
        for repetition in (1, 2):
            path = self.root / "frozen" / f"repetition_{repetition:03d}"
            for task in ("unseen_compound", "unseen_line"):
                data = prepare_mean_response_data(
                    extraction=extraction,
                    selected_cells=self.selection,
                    populations=pl.read_csv(path / "treatment_conditions.csv"),
                    query_controls=pl.read_csv(path / "query_control_cells.csv"),
                    gene_ids=[f"g{i}" for i in range(5)],
                    task=task,
                    settings=settings,
                    expected_extraction_sha256=compute_file_sha256(extraction),
                )
                self.assertTrue(
                    np.all(data.fitting_weights[data.rows["split"].to_numpy() != "fitting"] == 0)
                )
                self.assertEqual(len(data.output_gene_ids), 2)
                np.testing.assert_allclose(data.fitting_weights.sum(), 1)
                if before is not None:
                    np.testing.assert_array_equal(data.control_mean, before.control_mean)
                    np.testing.assert_array_equal(data.control_spread, before.control_spread)
                before = data

    def test_bad_sources_fail_before_creating_output(self):
        """Reject changed source hashes, control budgets and historical eligibility.

        Returns:
            None: Assert invalid sources cannot produce a frozen design.
        """
        path = self.design / "query_control_cells.csv"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self._freeze()
        path.write_bytes(original)
        query = pl.read_csv(path)
        query.head(query.height - 1).write_csv(path)
        self._rehash()
        with self.assertRaisesRegex(ValueError, "budget"):
            self._freeze()
        path.write_bytes(original)
        origins = pl.read_csv(self.design / "cell_line_groups.csv").with_columns(
            pl.lit("outer_excluded").alias("historical_role")
        )
        origins.write_csv(self.design / "cell_line_groups.csv")
        self._rehash()
        with self.assertRaisesRegex(ValueError, "historically eligible"):
            self._freeze()
        self.assertFalse((self.root / "frozen").exists())

    def test_verifier_rejects_seed_coverage_and_payload_changes_and_retains_zero_counts(self):
        """Verify every draw and group, including groups never selected for outer scoring.

        Returns:
            None: Assert changed seeds, coverage and query identities fail restoration.
        """
        settings = MeanResponseRepetitionSettings.model_validate(
            {**self.settings.model_dump(), "repetitions": 1}
        )
        result = self._freeze(settings=settings)
        self.assertEqual(sum(row["outer"] == 0 for row in result["coverage"]), 6)
        path = self.root / "frozen/manifest.json"
        original = path.read_text()
        changed = json.loads(original)
        changed["repetitions"][0]["seeds"]["optimization"]["seed"] += 1
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "seeds"):
            verify_mean_response_repetitions(path)
        changed = json.loads(original)
        changed["coverage"][0]["outer"] += 1
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "coverage"):
            verify_mean_response_repetitions(path)
        path.write_text(original)
        query = self.root / "frozen/repetition_001/query_control_cells.csv"
        query.write_bytes(query.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_mean_response_repetitions(path)


if __name__ == "__main__":
    unittest.main()
