"""
Train the GNN (GraphSAGE) DDI model.

The training loop uses:
  • RandomLinkSplit  – splits edges into train / val / test
  • negative_sampling – samples non-interacting pairs each epoch
  • BCE loss with positive-class weighting for class imbalance
  • Early stopping on validation ROC-AUC

Run
---
    python -m training.train_gnn

Outputs
-------
    saved_models/gnn_model.pt        – best model weights
    saved_models/gnn_embeddings.npy  – final drug embeddings (N × out_dim)
    saved_models/gnn_metadata.json   – hyper-params + metrics
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

# ── Allow running from project root ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataset import DrugCatalogue, load_interactions, build_pyg_graph
from models.gnn_model import DDIGraphNet, ddi_loss

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

SAVE_DIR = Path(__file__).resolve().parent.parent / "saved_models"

# ─── Hyper-parameters ─────────────────────────────────────────────────────────
HP = dict(
    in_channels     = 1024,
    hidden_channels = 256,
    out_channels    = 128,
    mlp_hidden      = 128,
    dropout         = 0.3,
    lr              = 1e-3,
    weight_decay    = 1e-4,
    epochs          = 200,
    patience        = 25,          # early stopping patience
    neg_ratio       = 3,           # negative samples per positive edge
    pos_weight      = 3.0,         # BCE positive-class weight
    val_ratio       = 0.15,
    test_ratio      = 0.15,
)


# ─── Evaluation helper ────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model:      DDIGraphNet,
    z:          torch.Tensor,
    pos_edges:  torch.Tensor,
    neg_edges:  torch.Tensor,
) -> Tuple[float, float]:
    """Return (loss, ROC-AUC) for a set of positive and negative edges."""
    from sklearn.metrics import roc_auc_score

    model.eval()
    pos_s = model.decode(z, pos_edges)
    neg_s = model.decode(z, neg_edges)

    loss = ddi_loss(pos_s, neg_s).item()

    scores = torch.cat([pos_s, neg_s]).cpu().numpy()
    labels = np.concatenate([
        np.ones(pos_s.shape[0]),
        np.zeros(neg_s.shape[0]),
    ])
    auc = roc_auc_score(labels, scores) if len(np.unique(labels)) > 1 else 0.5
    return loss, auc


# ─── Main training loop ───────────────────────────────────────────────────────

def train_gnn() -> DDIGraphNet:
    try:
        from torch_geometric.transforms import RandomLinkSplit
        from torch_geometric.utils import negative_sampling
    except ImportError:
        logger.error(
            "torch_geometric not installed.\n"
            "Install via: pip install torch-geometric\n"
            "Or: conda install pyg -c pyg"
        )
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ── Data ──────────────────────────────────────────────────────────────────
    catalogue    = DrugCatalogue()
    interactions = load_interactions()
    data         = build_pyg_graph(catalogue, interactions, danger_only=True)
    data         = data.to(device)

    n_nodes = data.num_nodes
    logger.info("Graph: %d drug nodes, %d positive DDI edges", n_nodes,
                data.edge_index.shape[1] // 2)

    # ── Edge split ────────────────────────────────────────────────────────────
    splitter = RandomLinkSplit(
        num_val          = HP["val_ratio"],
        num_test         = HP["test_ratio"],
        is_undirected    = True,
        add_negative_train_samples = False,   # we do manual negative sampling
    )
    train_data, val_data, test_data = splitter(data)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = DDIGraphNet(
        in_channels     = HP["in_channels"],
        hidden_channels = HP["hidden_channels"],
        out_channels    = HP["out_channels"],
        mlp_hidden      = HP["mlp_hidden"],
        dropout         = HP["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = HP["lr"],
        weight_decay = HP["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=10
    )

    # ── Precompute val / test negative edges (fixed across epochs) ────────────
    val_pos  = val_data.edge_label_index[:, val_data.edge_label  == 1]
    val_neg  = val_data.edge_label_index[:, val_data.edge_label  == 0]
    test_pos = test_data.edge_label_index[:, test_data.edge_label == 1]
    test_neg = test_data.edge_label_index[:, test_data.edge_label == 0]

    # ── Training ──────────────────────────────────────────────────────────────
    best_val_auc   = 0.0
    best_state     = None
    patience_count = 0
    history        = []

    for epoch in range(1, HP["epochs"] + 1):
        model.train()

        # Fresh negative sampling each epoch
        num_pos = train_data.edge_index.shape[1]
        neg_edges = negative_sampling(
            edge_index  = train_data.edge_index,
            num_nodes   = n_nodes,
            num_neg_samples = num_pos * HP["neg_ratio"],
            method      = "sparse",
        ).to(device)

        z          = model.encode(train_data.x, train_data.edge_index)
        pos_scores = model.decode(z, train_data.edge_index)
        neg_scores = model.decode(z, neg_edges)

        loss = ddi_loss(pos_scores, neg_scores, pos_weight=HP["pos_weight"])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Validation
        z_full    = model.encode(data.x, train_data.edge_index)  # encode on full x
        val_loss, val_auc = evaluate(model, z_full, val_pos, val_neg)
        scheduler.step(val_auc)

        history.append({"epoch": epoch, "train_loss": loss.item(),
                         "val_loss": val_loss, "val_auc": val_auc})

        if epoch % 20 == 0 or epoch == 1:
            logger.info(
                "Epoch %03d | train_loss=%.4f | val_loss=%.4f | val_auc=%.4f",
                epoch, loss.item(), val_loss, val_auc,
            )

        # Early stopping
        if val_auc > best_val_auc + 1e-4:
            best_val_auc   = val_auc
            best_state     = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= HP["patience"]:
                logger.info("Early stopping at epoch %d (best val AUC=%.4f)",
                            epoch, best_val_auc)
                break

    # ── Restore best weights ──────────────────────────────────────────────────
    if best_state:
        model.load_state_dict(best_state)

    # ── Test evaluation ───────────────────────────────────────────────────────
    z_final           = model.encode(data.x, train_data.edge_index)
    test_loss, test_auc = evaluate(model, z_final, test_pos, test_neg)
    logger.info("─── Test-set metrics ───")
    logger.info("  Test Loss    : %.4f", test_loss)
    logger.info("  Test ROC-AUC : %.4f", test_auc)

    # ── Save ──────────────────────────────────────────────────────────────────
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state": model.state_dict(),
        "hyperparams": HP,
        "drug_ids":    catalogue.drug_ids,
        "id_to_idx":   catalogue.id_to_idx,
    }, SAVE_DIR / "gnn_model.pt")

    # Save drug embeddings for fast inference
    model.eval()
    with torch.no_grad():
        z_cpu = model.encode(data.x, data.edge_index).cpu().numpy()
    np.save(SAVE_DIR / "gnn_embeddings.npy", z_cpu)

    metadata = {
        "model_type":     "GNN-GraphSAGE",
        "hyperparams":    HP,
        "n_drugs":        len(catalogue),
        "best_val_auc":   round(best_val_auc, 4),
        "test_roc_auc":   round(test_auc, 4),
        "device":         str(device),
    }
    with open(SAVE_DIR / "gnn_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("GNN saved → %s/gnn_model.pt", SAVE_DIR)

    return model


if __name__ == "__main__":
    train_gnn()
