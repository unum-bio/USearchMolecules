"""Molecular fingerprint generation using RDKit and Chemistry Development Kit.

Converts SMILES strings into binary fingerprint representations for similarity search:
- MACCS: 166-bit structural keys
- ECFP4: Extended-Connectivity Fingerprints (radius 2, 2048 bits)
- FCFP4: Functional-Class Fingerprints (radius 2, 2048 bits)
- PubChem: 881-bit fingerprints via CDK

These vectors fall into three families that answer different queries and are not interchangeable:
- Similarity vectors, ECFP4 and FCFP4, hash local atomic environments into bits with no chemical meaning.
  Tanimoto or Hamming distance compares whole molecules, but a bit subset does not imply a substructure.
- Substructure flags, MACCS and PubChem, set one bit per named pattern, so they are sound for screening:
  a candidate holding every query bit contains every query pattern. Sparse bits make them poor similarity vectors.
- Shape descriptors, USR and USRCAT, are rotation-invariant floats per conformer, and cosine compares 3D shape.
A search pipeline chains them: a similarity prefilter, then a substructure gate, then a shape ranking.

Learn more:
- SMILES notation: https://en.wikipedia.org/wiki/Simplified_molecular-input_line-entry_system
- RDKit fingerprints: https://www.rdkit.org/docs/GettingStartedInPython.html#fingerprinting-and-molecular-similarity
- Chemistry Development Kit for PubChem fingerprints: https://cdk.github.io/

Project: USearchMolecules
File: usearchmolecules/to_fingerprint.py
Author: Ash Vardanian
Date: November 18, 2023
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast
from zipfile import is_zipfile

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

MACCS_BYTES = 21
MORGAN_BITS = 2048
MORGAN_BYTES = MORGAN_BITS // 8
PUBCHEM_BITS = 881
PUBCHEM_BYTES = (PUBCHEM_BITS + 7) // 8

_ECFP4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN_BITS)
_FCFP4 = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=MORGAN_BITS, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
)

# JPype is optional, only needed for PubChem fingerprints via CDK
try:
    from jpype import JPackage, getDefaultJVMPath, isJVMStarted, startJVM  # type: ignore[import-untyped]

    JPYPE_AVAILABLE = True
except ImportError:
    JPYPE_AVAILABLE = False
    # Don't print warning - JPype is optional for most use cases


def molecule_to_maccs(molecule: Chem.Mol) -> DataStructs.ExplicitBitVect:
    """Generate MACCS keys (166-bit structural fingerprint) from RDKit molecule."""
    return cast("DataStructs.ExplicitBitVect", rdMolDescriptors.GetMACCSKeysFingerprint(molecule))


def molecule_to_ecfp4(molecule: Chem.Mol) -> DataStructs.ExplicitBitVect:
    """Generate ECFP4 fingerprint (Morgan, radius=2, 2048 bits) from RDKit molecule."""
    return cast("DataStructs.ExplicitBitVect", _ECFP4.GetFingerprint(molecule))


def molecule_to_fcfp4(molecule: Chem.Mol) -> DataStructs.ExplicitBitVect:
    """Generate FCFP4 fingerprint (Morgan with features, radius=2, 2048 bits) from RDKit molecule."""
    return cast("DataStructs.ExplicitBitVect", _FCFP4.GetFingerprint(molecule))


def packed_ecfp4(molecule: Chem.Mol) -> NDArray[np.uint8]:
    """Encode a molecule in the bit order of the published ECFP4 column."""
    return np.packbits(_ECFP4.GetFingerprintAsNumPy(molecule), bitorder="big")


def smiles_to_maccs_ecfp4_fcfp4(
    smiles: str,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Convert SMILES to packed binary fingerprints (MACCS, ECFP4, FCFP4).

    Args:
        smiles: SMILES string representation of molecule

    Returns:
        Tuple of three packed numpy arrays (MACCS: 21 bytes, ECFP4: 256 bytes, FCFP4: 256 bytes)
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return (
        np.packbits(molecule_to_maccs(molecule)),
        packed_ecfp4(molecule),
        np.packbits(molecule_to_fcfp4(molecule)),
    )


_cdk = None
_cdk_smiles_parser = None
_cdk_fingerprinter = None


def smiles_to_pubchem(smiles: str) -> tuple[NDArray[np.uint8]]:
    """Convert SMILES to PubChem fingerprint using Chemistry Development Kit (CDK).

    Initializes JVM on first call and caches CDK components for subsequent calls.

    Args:
        smiles: SMILES string representation of molecule

    Returns:
        Tuple containing single packed numpy array (PubChem: 111 bytes from 881 bits)
    """
    if not JPYPE_AVAILABLE:
        raise ImportError(
            "JPype is required for PubChem fingerprints via CDK. "
            "Install with: pip install jpype1 or include 'dev' extras"
        )

    # Lazily initialized CDK/JVM singletons, reused across calls.
    global _cdk, _cdk_smiles_parser, _cdk_fingerprinter  # noqa: PLW0603

    if not isJVMStarted():
        # Beside this module, not beside the caller: resolving against the working directory starts
        # the JVM with an empty classpath from anywhere but the repository root, and every molecule
        # then fails in a way the caller's per-molecule `except` turns into an all-zero column.
        cdk_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cdk-2.2.jar")
        if not os.path.exists(cdk_path):
            raise FileNotFoundError(f"CDK jar not found at {cdk_path}; PubChem fingerprints need it")
        if not is_zipfile(cdk_path):
            raise RuntimeError(f"CDK jar at {cdk_path} is not hydrated; fetch it with Git LFS before building")
        startJVM(getDefaultJVMPath(), f"-Djava.class.path={cdk_path}")
    if _cdk is None:
        _cdk = JPackage("org").openscience.cdk
        if not hasattr(_cdk, "smiles"):
            raise RuntimeError(f"CDK classes not reachable from {cdk_path}; the JVM started without it")

    if _cdk_smiles_parser is None:
        _cdk_smiles_parser = _cdk.smiles.SmilesParser(_cdk.DefaultChemObjectBuilder.getInstance())

    if _cdk_fingerprinter is None:
        _cdk_fingerprinter = _cdk.fingerprint.PubchemFingerprinter(_cdk.silent.SilentChemObjectBuilder.getInstance())

    molecule = _cdk_smiles_parser.parseSmiles(smiles)
    cdk_fingerprint = _cdk_fingerprinter.getBitFingerprint(molecule)
    cdk_set_bits = list(cdk_fingerprint.getSetbits())
    bitset = np.zeros(PUBCHEM_BITS, dtype=np.uint8)
    bitset[cdk_set_bits] = 1
    bitset = np.packbits(bitset)
    return (bitset,)


@dataclass
class FingerprintShape:
    """Represents the shape of a hybrid fingerprint, potentially containing multiple concatenated bit-vectors."""

    include_maccs: bool = False
    include_ecfp4: bool = False
    include_fcfp4: bool = False
    nbytes_padding: int = 0

    def columns(self) -> Iterator[tuple[str, int, int]]:
        """Yield each stored fingerprint column with its byte offset and width."""
        offset = 0
        if self.include_maccs:
            yield "maccs", offset, MACCS_BYTES
            offset += MACCS_BYTES
        offset += self.nbytes_padding
        if self.include_ecfp4:
            yield "ecfp4", offset, MORGAN_BYTES
            offset += MORGAN_BYTES
        if self.include_fcfp4:
            yield "fcfp4", offset, MORGAN_BYTES

    @property
    def nbytes(self) -> int:
        return self.nbytes_padding + sum(width for _, _, width in self.columns())

    @property
    def nbits(self) -> int:
        return self.nbytes * 8

    @property
    def index_name(self) -> str:
        parts = ["index"]
        if self.include_maccs:
            parts.append("maccs")
        if self.include_ecfp4:
            parts.append("ecfp4")
        if self.include_fcfp4:
            parts.append("fcfp4")
        return "-".join(parts) + ".usearch"


shape_maccs = FingerprintShape(
    include_maccs=True,
    nbytes_padding=3,
)

shape_mixed = FingerprintShape(
    include_maccs=True,
    include_ecfp4=True,
    nbytes_padding=3,
)
