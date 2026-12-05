"""Construct chiral Morgan fingerprints in a supplied compound order."""

import numpy as np
from pydantic import NonNegativeInt, PositiveInt

from graphperturb.utils.validation import validate_arguments


@validate_arguments
def morgan_fingerprints(
    smiles: list[str], *, bits: PositiveInt, radius: NonNegativeInt
) -> np.ndarray:
    """Encode structures as chiral Morgan bit vectors in the supplied order.

    Args:
        smiles (list[str]): Molecular structures, one per output row.
        bits (int): Number of bits in each chiral Morgan fingerprint.
        radius (int): Neighborhood radius used by the Morgan fingerprint generator.

    Returns:
        np.ndarray: Float32 fingerprints with one row per structure.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=bits, includeChirality=True
    )
    rows = []
    for value in smiles:
        mol = Chem.MolFromSmiles(value)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid molecular SMILES: {value!r}")
        rows.append(generator.GetFingerprintAsNumPy(mol).astype(np.float32))
    return np.stack(rows) if rows else np.zeros((0, bits), dtype=np.float32)
