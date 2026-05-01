"""
Molecular featurization utilities.

Computes Morgan (circular) fingerprints via RDKit when available;
falls back to a deterministic hash-based fingerprint so the rest of
the pipeline runs even without RDKit installed.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

FINGERPRINT_SIZE = 1024   # bits per fingerprint
MORGAN_RADIUS   = 2       # standard ECFP4 radius

# ─── RDKit availability ───────────────────────────────────────────────────────
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    RDKIT_AVAILABLE = True
    logger.info("RDKit found – using Morgan fingerprints.")
except ImportError:
    RDKIT_AVAILABLE = False
    logger.warning(
        "RDKit not installed. Falling back to hash fingerprints. "
        "Install via: conda install -c conda-forge rdkit"
    )


# ─── Core fingerprint functions ───────────────────────────────────────────────

def smiles_to_fingerprint(
    smiles: str,
    radius: int = MORGAN_RADIUS,
    n_bits: int = FINGERPRINT_SIZE,
) -> Optional[np.ndarray]:
    """
    Convert a SMILES string to a Morgan fingerprint array.

    Returns
    -------
    np.ndarray of shape (n_bits,) with dtype float32, or None if SMILES
    is unparseable and RDKit is available (hash fallback always returns).
    """
    if RDKIT_AVAILABLE:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning("Could not parse SMILES: %s", smiles)
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros(n_bits, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    else:
        return _hash_fingerprint(smiles, n_bits)


def _hash_fingerprint(smiles: str, n_bits: int) -> np.ndarray:
    """
    Deterministic pseudo-fingerprint when RDKit is unavailable.

    Uses SHA-256 of the SMILES to seed a NumPy RNG so the same SMILES
    always gives the same bits, and different SMILES give different vectors.
    """
    seed = int(hashlib.sha256(smiles.encode()).hexdigest(), 16) % (2**31)
    rng  = np.random.RandomState(seed)
    # ~15 % bit density mirrors typical Morgan fingerprints
    return (rng.rand(n_bits) < 0.15).astype(np.float32)


# ─── Pair features for Random Forest ─────────────────────────────────────────

def make_pair_features(fp1: np.ndarray, fp2: np.ndarray) -> np.ndarray:
    """
    Combine two fingerprints into a single feature vector for RF/MLP.

    Concatenates three views:
      • Hadamard product  – shared active bits (interaction fingerprint)
      • Absolute difference – dissimilarity signal
      • Element-wise OR    – union of active bits
    Result shape: (3 * n_bits,)
    """
    hadamard = fp1 * fp2
    diff     = np.abs(fp1 - fp2)
    union    = np.maximum(fp1, fp2)
    return np.concatenate([hadamard, diff, union], dtype=np.float32)


def tanimoto_similarity(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Tanimoto (Jaccard) coefficient between two bit fingerprints."""
    both = float(np.sum(fp1 * fp2))
    either = float(np.sum(np.maximum(fp1, fp2)))
    return both / either if either > 0 else 0.0
