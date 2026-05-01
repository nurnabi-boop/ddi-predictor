"""
Graph Neural Network for Drug-Drug Interaction prediction.

Architecture
------------
  Encoder  : 2-layer GraphSAGE (mean aggregation)
             in_channels → hidden_channels → out_channels

  Decoder  : MLP on concatenated drug-pair embeddings
             [z_i || z_j] → hidden → 1 → sigmoid

Link prediction treats DDI as binary edge classification:
  1 = dangerous interaction, 0 = safe / no significant interaction.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ─── GraphSAGE encoder ────────────────────────────────────────────────────────

class SAGEEncoder(nn.Module):
    """
    Two-layer GraphSAGE encoder producing drug embeddings.

    Supports inductive inference: a drug not seen during training can
    still be encoded via its molecular fingerprint (x) alone using
    the identity / linear layers; neighbourhood aggregation requires
    it to appear in an edge_index.
    """

    def __init__(
        self,
        in_channels:     int,
        hidden_channels: int,
        out_channels:    int,
        dropout:         float = 0.3,
    ):
        super().__init__()
        from torch_geometric.nn import SAGEConv

        self.conv1   = SAGEConv(in_channels,     hidden_channels)
        self.conv2   = SAGEConv(hidden_channels, out_channels)
        self.dropout = dropout

        # Batch-norm for training stability
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        return x   # shape: (N, out_channels)


# ─── Link prediction head ─────────────────────────────────────────────────────

class LinkPredictor(nn.Module):
    """
    MLP that scores a drug pair given their embeddings.

    Input  : concatenation [z_i || z_j] → (2 * emb_dim,)
    Output : scalar ∈ [0, 1]  (probability of dangerous interaction)
    """

    def __init__(self, emb_dim: int, hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        z:          torch.Tensor,   # (N, emb_dim) – all node embeddings
        edge_index: torch.Tensor,   # (2, E) – pairs to score
    ) -> torch.Tensor:              # (E,) probabilities
        z_src = z[edge_index[0]]    # (E, emb_dim)
        z_dst = z[edge_index[1]]    # (E, emb_dim)
        pair  = torch.cat([z_src, z_dst], dim=-1)   # (E, 2*emb_dim)
        return torch.sigmoid(self.net(pair)).squeeze(-1)


# ─── Full DDI GNN model ───────────────────────────────────────────────────────

class DDIGraphNet(nn.Module):
    """
    End-to-end GNN for drug-drug interaction prediction.

    Usage
    -----
    model = DDIGraphNet(in_channels=1024, hidden_channels=256, out_channels=128)

    # Encode all drugs in the graph
    z = model.encode(data.x, data.edge_index)

    # Score a set of candidate pairs
    scores = model.decode(z, candidate_edge_index)  # shape (E,)
    """

    def __init__(
        self,
        in_channels:     int   = 1024,
        hidden_channels: int   = 256,
        out_channels:    int   = 128,
        mlp_hidden:      int   = 128,
        dropout:         float = 0.3,
    ):
        super().__init__()
        self.encoder   = SAGEEncoder(in_channels, hidden_channels, out_channels, dropout)
        self.predictor = LinkPredictor(out_channels, mlp_hidden, dropout)

        # Linear projection for inductive (no-graph) encoding
        self.inductive_proj = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.ReLU(),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Graph-aware encoding (requires edge_index)."""
        return self.encoder(x, edge_index)

    def encode_inductive(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fingerprint-only encoding for drugs not present in the training graph.
        Less accurate than graph encoding but works for any new drug.
        """
        return self.inductive_proj(x)

    def decode(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Score drug pairs; returns probabilities in [0, 1]."""
        return self.predictor(z, edge_index)

    def forward(
        self,
        x:          torch.Tensor,
        edge_index: torch.Tensor,
        pos_edge:   torch.Tensor,
        neg_edge:   torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass used during training.

        Returns
        -------
        pos_scores : (|pos_edge|,) – scores for positive (dangerous) pairs
        neg_scores : (|neg_edge|,) – scores for negative (safe) pairs
        """
        z          = self.encode(x, edge_index)
        pos_scores = self.decode(z, pos_edge)
        neg_scores = self.decode(z, neg_edge)
        return pos_scores, neg_scores


# ─── Loss ─────────────────────────────────────────────────────────────────────

def ddi_loss(
    pos_scores: torch.Tensor,
    neg_scores: torch.Tensor,
    pos_weight: Optional[float] = None,
) -> torch.Tensor:
    """
    Binary cross-entropy with optional positive-class weighting
    to handle class imbalance (fewer dangerous pairs than safe pairs).
    """
    pw = torch.tensor([pos_weight], device=pos_scores.device) if pos_weight else None

    pos_loss = F.binary_cross_entropy(
        pos_scores,
        torch.ones_like(pos_scores),
        weight=pw,
    )
    neg_loss = F.binary_cross_entropy(
        neg_scores,
        torch.zeros_like(neg_scores),
    )
    return pos_loss + neg_loss
