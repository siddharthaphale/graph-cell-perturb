"""Check release identities before any expression or checkpoint deserialization."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "prepare_genetic_perturbation",
    Path(__file__).resolve().parents[1] / "scripts/prepare_genetic_perturbation.py",
)
preparation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preparation)


class SourceIdentityTests(unittest.TestCase):
    """Reject a substituted file before creating prepared outputs."""

    def test_source_mismatch_precedes_loading_and_output(self):
        """A mismatched checksum fails before any release objects are deserialized.

        Returns:
            None: Verify the load boundary and absence of partial preparation output.
        """
        locations = {
            "expression": "cache/K562_single_cell_line/de_adata_test.h5ad",
            "split": "cache/K562_single_cell_line/splits/predefined/train_test_split.pkl",
            "genept": "cache/GenePT_emebdding_v2/GenePT_gene_protein_embedding_model_3_text.pickle",
            "master_genes": "data/master_gene_set_sorted.csv",
            "gears_genes": "data/gears_gene_set.csv",
            "string": "data/graphs/string/v11.5.parquet",
            "checkpoint": "checkpoint.ckpt",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in locations.values():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            expected = {name: hashlib.sha256(b"fixture").hexdigest() for name in locations}
            expected["split"] = "0" * 64
            sources = preparation.ReplogleK562Sources(
                research_root=root,
                checkpoint=root / locations["checkpoint"],
                effect_table_tolerance=0.0001,
                expected_sha256=expected,
            )
            with (
                mock.patch("anndata.read_h5ad") as load,
                self.assertRaisesRegex(ValueError, "Source split differs"),
            ):
                preparation.prepare_replogle_k562(sources, root / "prepared")
            load.assert_not_called()
            self.assertFalse((root / "prepared").exists())

    def test_configuration_resolves_sources_beside_its_file(self):
        """Resolve relative source and output paths without depending on the current directory.

        Returns:
            None: Verify the source contract passed to conversion without loading research data.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = root / "config/genetic_perturbation.yaml"
            config.parent.mkdir()
            manifest = root / "source_manifest.json"
            manifest.write_text(json.dumps({"k562": {"source_sha256": {"fixture": "0" * 64}}}))
            settings = {
                "upstream": "../upstream",
                "prepared": "../prepared",
                "source_manifest": "../source_manifest.json",
            }
            config.write_text(json.dumps(settings))
            with mock.patch.object(
                preparation, "prepare_replogle_k562", return_value={}
            ) as convert:
                self.assertEqual(preparation.prepare_from_configuration(config), {})
            sources, output = convert.call_args.args
            self.assertEqual(sources.research_root, root / "upstream/research")
            self.assertEqual(sources.checkpoint, root / "upstream/checkpoints/adapert-k562-seed1.ckpt")
            self.assertEqual(sources.expected_sha256, {"fixture": "0" * 64})
            self.assertEqual(output, root / "prepared")
