"""
Pydantic request / response schemas for the DDI prediction API.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


# ─── Enums ────────────────────────────────────────────────────────────────────

class ModelChoice(str, Enum):
    rf  = "rf"
    gnn = "gnn"
    ensemble = "ensemble"   # average of RF and GNN probabilities


class RiskLevel(str, Enum):
    none     = "none"
    low      = "low"
    moderate = "moderate"
    high     = "high"
    critical = "critical"


# ─── Requests ─────────────────────────────────────────────────────────────────

class DrugPairRequest(BaseModel):
    """Single drug-pair prediction request."""

    drug1: str = Field(
        ...,
        description="DrugBank ID (e.g. DB00682), drug name (e.g. Warfarin), or SMILES string.",
        examples=["Warfarin"],
    )
    drug2: str = Field(
        ...,
        description="DrugBank ID, drug name, or SMILES string.",
        examples=["Aspirin"],
    )
    model: ModelChoice = Field(
        default=ModelChoice.ensemble,
        description="Which model to use for prediction.",
    )
    threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Probability threshold above which the pair is flagged as dangerous.",
    )


class BatchPredictRequest(BaseModel):
    """Batch of drug pairs."""

    pairs: List[DrugPairRequest] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of drug pairs to evaluate (max 100 per request).",
    )


class AddDrugRequest(BaseModel):
    """Register a new drug in the runtime catalogue."""

    name:        str = Field(..., description="Human-readable drug name.")
    smiles:      str = Field(..., description="SMILES string of the drug molecule.")
    drugbank_id: str = Field(
        default="",
        description="Optional DrugBank ID.  Auto-generated if omitted.",
    )
    category:    str = Field(default="Unknown", description="Drug class / category.")


# ─── Responses ────────────────────────────────────────────────────────────────

class DDIPrediction(BaseModel):
    """Prediction result for a single drug pair."""

    drug1:              str
    drug2:              str
    danger_probability: float  = Field(description="P(dangerous interaction) ∈ [0, 1]")
    is_dangerous:       bool   = Field(description="True if prob ≥ threshold")
    risk_level:         RiskLevel
    model_used:         str
    rf_probability:     Optional[float]  = None
    gnn_probability:    Optional[float]  = None
    known_description:  Optional[str]    = None   # from training data if pair is known


class BatchPredictResponse(BaseModel):
    predictions: List[DDIPrediction]
    n_dangerous: int
    n_safe:      int


class DrugInfo(BaseModel):
    drugbank_id: str
    name:        str
    smiles:      str
    category:    str
    in_gnn_graph: bool = Field(
        description="Whether this drug has a pre-computed GNN embedding."
    )


class HealthResponse(BaseModel):
    status:      str
    rf_loaded:   bool
    gnn_loaded:  bool
    n_drugs:     int
    version:     str = "1.0.0"


class ModelInfoResponse(BaseModel):
    rf_metadata:  Optional[dict] = None
    gnn_metadata: Optional[dict] = None


# ─── Utilities ────────────────────────────────────────────────────────────────

def prob_to_risk(p: float) -> RiskLevel:
    """Map a danger probability to a categorical risk level."""
    if p < 0.20:
        return RiskLevel.none
    if p < 0.40:
        return RiskLevel.low
    if p < 0.60:
        return RiskLevel.moderate
    if p < 0.80:
        return RiskLevel.high
    return RiskLevel.critical
