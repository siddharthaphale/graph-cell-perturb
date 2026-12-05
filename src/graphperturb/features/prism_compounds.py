"""Build Morgan fingerprints and resolve targets for the frozen PRISM treatments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from graphperturb.data_loaders.prism_identifiers import GeneMapper

if TYPE_CHECKING:
    from rdkit import Chem


def _parents(smiles: str) -> dict[str, Chem.Mol]:
    """Resolve every supplied form to a canonical, uncharged parent.

    Args:
        smiles (str): Comma-separated structures from the PRISM treatment table.

    Returns:
        dict[str, Chem.Mol]: Distinct parents by isomeric SMILES, or an empty mapping
            if any supplied form could not be standardized.
    """
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    parents = {}
    for form in sorted({part.strip() for part in smiles.split(",") if part.strip()}):
        mol = Chem.MolFromSmiles(form)
        if mol is None:
            return {}
        try:
            cleaned = rdMolStandardize.Cleanup(mol)
            parent = rdMolStandardize.FragmentParent(cleaned)
            parent = rdMolStandardize.Uncharger().uncharge(parent)
            Chem.SanitizeMol(parent)
            Chem.GetSymmSSSR(parent)
            parents[Chem.MolToSmiles(parent, isomericSmiles=True)] = parent
        except (ValueError, RuntimeError):
            return {}
    return parents


def compounds(
    treatments: list[dict[str, str]],
    mapper: GeneMapper,
    unresolved_ids: set[str],
) -> tuple[np.ndarray, np.ndarray, list[set[str]]]:
    """Standardize chemistry and resolve independent targets in frozen treatment order.

    Args:
        treatments (list[dict[str, str]]): PRISM treatment metadata in panel order.
        mapper (GeneMapper): Frozen HGNC identifier mappings.
        unresolved_ids (set[str]): Panel IDs with unresolved full structures.

    Returns:
        tuple: Binary ECFP4 fingerprints, fingerprint validity, and annotated HGNC target sets.
    """
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False
    )
    fingerprints = np.zeros((len(treatments), 2048), dtype=np.uint8)
    valid = np.zeros(len(treatments), dtype=bool)
    target_sets = []
    for i, treatment in enumerate(treatments):
        # Targets seed the graph independently of chemical eligibility.
        target_sets.append(
            {
                hgnc_id
                for token in treatment["target"].split(",")
                if (hgnc_id := mapper.resolve(token.strip())[0]) is not None
            }
        )
        if treatment["broad_id"] in unresolved_ids:
            continue
        parents = _parents(treatment["smiles"])
        if len(parents) == 1:
            try:
                fingerprint = generator.GetFingerprint(next(iter(parents.values())))
                DataStructs.ConvertToNumpyArray(fingerprint, fingerprints[i])
            except (ValueError, RuntimeError):
                fingerprints[i] = 0
                continue
            valid[i] = True
    return fingerprints, valid, target_sets
