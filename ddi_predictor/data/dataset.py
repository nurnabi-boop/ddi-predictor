"""
DDI dataset loader.

Reads drug CSV + interaction CSV, computes molecular fingerprints,
and builds a PyG Data object for GNN training as well as sklearn-ready
arrays for Random Forest training.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
_DATA_DIR = Path(__file__).parent
DEFAULT_DRUGS_CSV        = _DATA_DIR / "sample_drugs.csv"
DEFAULT_INTERACTIONS_CSV = _DATA_DIR / "sample_interactions.csv"

# Severity threshold: >= this value → "dangerous" (label = 1)
DANGER_THRESHOLD = 2   # 0=none, 1=mild, 2=moderate, 3=severe


# ─── Drug catalogue ──────────────────────────────────────────────────────────

class DrugCatalogue:
    """
    In-memory catalogue mapping DrugBank IDs ↔ names ↔ SMILES.
    Also stores pre-computed fingerprints and PyG node features.
    """

    def __init__(self, drugs_csv: Path = DEFAULT_DRUGS_CSV, fp_size: int = 1024):
        from utils.features import smiles_to_fingerprint

        self.fp_size = fp_size
        df = pd.read_csv(drugs_csv)

        self.id_to_name:   Dict[str, str] = {}
        self.name_to_id:   Dict[str, str] = {}
        self.id_to_smiles: Dict[str, str] = {}
        self.id_to_fp:     Dict[str, np.ndarray] = {}
        self.id_to_cat:    Dict[str, str] = {}

        skipped = []
        for _, row in df.iterrows():
            did   = str(row["drugbank_id"]).strip()
            name  = str(row["name"]).strip()
            smi   = str(row["smiles"]).strip()
            cat   = str(row.get("category", "Unknown")).strip()

            fp = smiles_to_fingerprint(smi, n_bits=fp_size)
            if fp is None:
                skipped.append(did)
                continue

            self.id_to_name[did]   = name
            self.name_to_id[name.lower()] = did
            self.id_to_smiles[did] = smi
            self.id_to_fp[did]     = fp
            self.id_to_cat[did]    = cat

        if skipped:
            logger.warning("Skipped %d drugs with invalid SMILES: %s", len(skipped), skipped)

        # Stable ordered list of IDs (index = node index in graph)
        self.drug_ids: List[str] = sorted(self.id_to_fp.keys())
        self.id_to_idx: Dict[str, int] = {d: i for i, d in enumerate(self.drug_ids)}

        logger.info("Loaded %d drugs.", len(self.drug_ids))

    # ── Lookup helpers ────────────────────────────────────────────────────────

    def resolve(self, identifier: str) -> Tuple[str, np.ndarray]:
        """
        Resolve a name, ID, or SMILES string to (drugbank_id, fingerprint).

        Priority: exact ID → lower-case name → SMILES computation.
        Raises KeyError if not found and SMILES is invalid.
        """
        from utils.features import smiles_to_fingerprint

        identifier = identifier.strip()

        # 1. DrugBank ID
        if identifier in self.id_to_fp:
            return identifier, self.id_to_fp[identifier]

        # 2. Drug name (case-insensitive)
        lower = identifier.lower()
        if lower in self.name_to_id:
            did = self.name_to_id[lower]
            return did, self.id_to_fp[did]

        # 3. Treat as SMILES – compute fingerprint on the fly
        fp = smiles_to_fingerprint(identifier, n_bits=self.fp_size)
        if fp is None:
            raise KeyError(
                f"'{identifier}' is not a known drug ID/name and "
                "could not be parsed as a SMILES string."
            )
        return f"custom:{identifier[:40]}", fp

    def node_features(self) -> np.ndarray:
        """Return (N, fp_size) float32 array of all drug fingerprints."""
        return np.stack([self.id_to_fp[d] for d in self.drug_ids], axis=0)

    def __len__(self) -> int:
        return len(self.drug_ids)


# ─── Interaction loader ───────────────────────────────────────────────────────

def load_interactions(
    interactions_csv: Path = DEFAULT_INTERACTIONS_CSV,
    danger_threshold: int = DANGER_THRESHOLD,
) -> pd.DataFrame:
    """
    Load interactions CSV and add binary 'label' column.

    severity >= danger_threshold  →  label = 1 (dangerous)
    severity <  danger_threshold  →  label = 0 (safe / mild)
    """
    df = pd.read_csv(interactions_csv)
    df["label"] = (df["severity"] >= danger_threshold).astype(int)
    logger.info(
        "Loaded %d interactions (%d dangerous, %d safe).",
        len(df), df["label"].sum(), (df["label"] == 0).sum(),
    )
    return df


# ─── PyG graph builder ───────────────────────────────────────────────────────

def build_pyg_graph(
    catalogue: DrugCatalogue,
    interactions: pd.DataFrame,
    danger_only: bool = True,
):
    """
    Build a torch_geometric.data.Data object.

    Nodes  = drugs (node features = Morgan fingerprints)
    Edges  = dangerous DDI pairs (undirected, both directions added)

    Parameters
    ----------
    danger_only : if True, only dangerous interactions form edges
                  (label == 1).  Set False to include all known
                  interactions as edges (multi-relational use-case).
    """
    import torch
    from torch_geometric.data import Data

    x = torch.tensor(catalogue.node_features(), dtype=torch.float)

    # Filter to edges we want in the graph
    edge_df = interactions if not danger_only else interactions[interactions["label"] == 1]

    src_idx, dst_idx, labels = [], [], []
    for _, row in edge_df.iterrows():
        d1, d2 = str(row["drug1_id"]), str(row["drug2_id"])
        if d1 not in catalogue.id_to_idx or d2 not in catalogue.id_to_idx:
            continue
        i, j = catalogue.id_to_idx[d1], catalogue.id_to_idx[d2]
        src_idx.extend([i, j])   # undirected: both directions
        dst_idx.extend([j, i])
        labels.extend([row["label"], row["label"]])

    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
    edge_attr  = torch.tensor(labels, dtype=torch.float).unsqueeze(1)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.num_nodes = len(catalogue)
    logger.info(
        "PyG graph: %d nodes, %d edges (directed).", data.num_nodes, edge_index.shape[1]
    )
    return data


# ─── RF dataset builder ───────────────────────────────────────────────────────

def build_rf_dataset(
    catalogue: DrugCatalogue,
    interactions: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (X, y) arrays for Random Forest training.

    Each row = pair features (Hadamard + diff + union of fingerprints).
    y = binary danger label.
    """
    from utils.features import make_pair_features

    X_rows, y_rows = [], []
    for _, row in interactions.iterrows():
        d1, d2 = str(row["drug1_id"]), str(row["drug2_id"])
        if d1 not in catalogue.id_to_fp or d2 not in catalogue.id_to_fp:
            continue
        fp1 = catalogue.id_to_fp[d1]
        fp2 = catalogue.id_to_fp[d2]
        X_rows.append(make_pair_features(fp1, fp2))
        y_rows.append(int(row["label"]))

    X = np.stack(X_rows, axis=0).astype(np.float32)
    y = np.array(y_rows, dtype=np.int32)
    logger.info("RF dataset: %d samples, %d features.", X.shape[0], X.shape[1])
    return X, y
