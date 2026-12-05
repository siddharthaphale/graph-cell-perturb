"""Validate pinned sources, frozen membership, and the licensed graph builder."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.data_loaders.prism_preparation import PrismPreparationSettings, build_prism
from graphperturb.utils.array_io import load_arrays, sha256, write_csv, write_json

HAS_PREPARATION_DEPS = all(importlib.util.find_spec(name) for name in ("pandas", "rdkit"))


def _fixture(root: Path) -> tuple[Path, PrismPreparationSettings, np.ndarray]:
    """Write tiny synthetic PRISM-shaped sources and frozen cohort metadata.

    Args:
        root (Path): Temporary directory outside the repository.

    Returns:
        tuple: Cohort path, preparation settings, and the expected response grid.
    """
    raw = root / "screen"
    annotations = root / "annotations"
    cohort = root / "cohort"
    for directory in (raw, annotations, cohort):
        directory.mkdir()
    ids = ["FIT", "VAL", "RES"]
    cells = [
        dict(cell_index=i, depmap_id=cell, primary_tissue=tissue)
        for i, (cell, tissue) in enumerate(zip(ids, ["t1", "t2", "glioma"], strict=True))
    ]
    drugs = [
        dict(drug_index=0, broad_id="A", collapsed_response_column="L1", graph_eligible=True),
        dict(drug_index=1, broad_id="B", collapsed_response_column="L2", graph_eligible=False),
    ]
    write_csv(cohort / "cells.csv", cells)
    write_csv(cohort / "drugs.csv", drugs)
    write_json(
        cohort / "split_references.json",
        {"cell_order": ids, "fit_indices": [0], "validation_indices": [1], "holdout_indices": [2]},
    )
    # Scramble both source row order and response column order.
    (raw / "expression.csv").write_text(",G (1),H (2),J (3)\nVAL,4,5,6\nRES,7,8,9\nFIT,1,2,3\n")
    (raw / "responses.csv").write_text(",L2,L1\nRES,3,0.2\nVAL,2,-0.1\nFIT,,0.25\n")
    write_csv(
        raw / "treatments.csv",
        [
            dict(
                column_name="L2", broad_id="B", screen_id="HTS", dose=2.5, target="G", smiles="CCC"
            ),
            dict(
                column_name="L1", broad_id="A", screen_id="HTS", dose=2.5, target="G", smiles="CCO"
            ),
        ],
    )
    (annotations / "hgnc.tsv").write_text(
        "hgnc_id\tsymbol\tstatus\tprev_symbol\talias_symbol\tentrez_id\tuniprot_ids\n"
        "HGNC:1\tG\tApproved\t\t\t1\tP1\n"
        "HGNC:2\tH\tApproved\t\t\t2\tP2\n"
        "HGNC:3\tJ\tApproved\t\t\t3\tP3\n"
    )
    (annotations / "interactions.tsv").write_text(
        "source\ttarget\tsource_genesymbol\ttarget_genesymbol\tsources\t"
        "is_directed\tconsensus_direction\treferences\tis_stimulation\tis_inhibition\n"
        "P1\tP2\tG\tH\tSIGNOR\tTrue\tTrue\tSIGNOR:1\tTrue\tFalse\n"
        "P1\tP2\tG\tH\tSIGNOR\tTrue\tTrue\tSIGNOR:2\tFalse\tTrue\n"
        "P1\tP3\tG\tJ\tSIGNOR;Other\tTrue\tTrue\tSIGNOR:3\tTrue\tFalse\n"
    )
    write_json(
        annotations / "resources.json",
        {"SIGNOR": {"license": {"name": "CC BY 4.0"}}, "Other": {"license": {"name": "Other"}}},
    )
    files = {
        "expression": raw / "expression.csv",
        "responses": raw / "responses.csv",
        "treatments": raw / "treatments.csv",
        "hgnc": annotations / "hgnc.tsv",
        "resources": annotations / "resources.json",
        "interactions": annotations / "interactions.tsv",
    }
    y = np.array([[0.25, np.nan], [-0.1, 2], [0.2, 3]])
    expected = {
        "edge_index": np.array([[0, 1], [1, 0]], dtype=np.int64),
        "edge_type": np.array([2, 6], dtype=np.int64),
        "common_graph_evaluation_mask": np.array([[True, False]] * 3),
    }
    settings = PrismPreparationSettings.model_validate(
        {
            "sources": {
                key: {"filename": file.name, "sha256": sha256(file), "url": file.name}
                for key, file in files.items()
            },
            "graph": {
                "max_nodes": 3,
                "allowed_source_licenses": ["CC BY 4.0"],
                "required_curated_source_any": ["SIGNOR"],
            },
            "unresolved_structure_ids": ["B"],
            "expected_array_sha256": {
                key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in expected.items()
            },
        }
    )
    return cohort, settings, y


def _assert_built(result: dict[str, int], output: Path, y: np.ndarray) -> None:
    """Verify the final masks, graph, and immutable row partitions.

    Args:
        result (dict[str, int]): Dimensions returned by the builder.
        output (Path): Newly prepared dataset directory.
        y (np.ndarray): Expected responses in frozen order.

    Returns:
        None: Assert submission-format and scientific invariants.
    """
    assert result == {
        "cells": 3,
        "fit": 1,
        "validation": 1,
        "holdout": 1,
        "drugs": 2,
        "eligible_drugs": 1,
        "proteins": 2,
        "biological_edges": 1,
    }
    data = Benchmark(output)
    np.testing.assert_array_equal(data.fit, [0])
    np.testing.assert_array_equal(data.validation, [1])
    np.testing.assert_array_equal(data.holdout, [2])
    np.testing.assert_array_equal(data.fingerprints[1], 0)
    np.testing.assert_array_equal(data.edge_type, [2, 6])
    np.testing.assert_array_equal(data.drug_indices, [0])
    raw = load_arrays(output / "data/responses.npz")
    np.testing.assert_array_equal(raw["y"], y)
    np.testing.assert_array_equal(raw["common_graph_evaluation_mask"], [[True, False]] * 3)
    assert np.isnan(data.y[data.holdout]).all()


class PrismPreparationTests(unittest.TestCase):
    """Exercise the builder on local fixtures without original screen data."""

    def test_pinned_input_failure_leaves_no_output(self) -> None:
        """Reject altered sources before constructing output files."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cohort, settings, _ = _fixture(root)
            (root / "screen" / "responses.csv").write_text("altered\n")
            output = root / "built"
            with self.assertRaisesRegex(ValueError, "Checksum mismatch for source responses"):
                build_prism(root / "screen", root / "annotations", cohort, output, settings)
            self.assertFalse(output.exists())

    def test_graph_and_output_contract_with_stubbed_optional_readers(self) -> None:
        """Check axes and graph construction independently of optional native libraries."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cohort, settings, y = _fixture(root)
            output = root / "built"
            fps = np.zeros((2, 2048), np.uint8)
            fps[0, 0] = 1
            compounds = "graphperturb.features.prism_compounds.compounds"
            responses = "graphperturb.data_loaders.prism_preparation._responses"
            with (
                patch(compounds, return_value=(fps, np.array([True, False]), [{"HGNC:1"}] * 2)),
                patch(responses, return_value=y),
            ):
                result = build_prism(
                    root / "screen", root / "annotations", cohort, output, settings
                )
            _assert_built(result, output, y)

    @unittest.skipUnless(HAS_PREPARATION_DEPS, "Requires pandas and RDKit from the prepare extra")
    def test_build_with_pandas_and_rdkit(self) -> None:
        """Build a final graph dataset with real response and chemistry processing."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cohort, settings, y = _fixture(root)
            output = root / "built"
            result = build_prism(root / "screen", root / "annotations", cohort, output, settings)
            _assert_built(result, output, y)
            self.assertGreater(Benchmark(output).fingerprints[0].sum(), 0)
