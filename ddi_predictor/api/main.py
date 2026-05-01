"""
FastAPI application for Drug-Drug Interaction prediction.

Endpoints
---------
  GET  /health                    – liveness / model status
  GET  /drugs                     – list all known drugs
  POST /drugs                     – register a new drug (runtime only)
  GET  /drugs/{identifier}        – lookup a single drug
  POST /predict                   – predict a single pair
  POST /predict/batch             – predict up to 100 pairs
  GET  /model/info                – loaded model metadata

Start the server
----------------
    uvicorn api.main:app --reload --port 8000

Then open  http://localhost:8000/docs  for the interactive Swagger UI.
"""

from __future__ import annotations

import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

# ── Allow running from project root ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.schemas import (
    AddDrugRequest,
    BatchPredictRequest,
    BatchPredictResponse,
    DDIPrediction,
    DrugInfo,
    DrugPairRequest,
    HealthResponse,
    ModelChoice,
    ModelInfoResponse,
    prob_to_risk,
)
from data.dataset import DrugCatalogue, load_interactions
from models.rf_model import DDIRandomForest

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

SAVE_DIR = Path(__file__).resolve().parent.parent / "saved_models"


# ─── Application state ────────────────────────────────────────────────────────

class AppState:
    catalogue:    Optional[DrugCatalogue]   = None
    rf_model:     Optional[DDIRandomForest] = None
    gnn_model     = None       # DDIGraphNet – loaded lazily
    gnn_embeddings: Optional[np.ndarray] = None   # (N, emb_dim)
    known_pairs:  Dict[tuple, dict]        = {}    # (id1,id2) → interaction info
    rf_metadata:  Optional[dict]           = None
    gnn_metadata: Optional[dict]           = None

state = AppState()


# ─── Startup / shutdown ───────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and data catalogue on startup."""
    logger.info("── DDI API startup ──")

    # Drug catalogue
    state.catalogue = DrugCatalogue()

    # Known interaction descriptions (from training CSV)
    _load_known_pairs()

    # RF model
    rf_path = SAVE_DIR / "rf_model.joblib"
    if rf_path.exists():
        state.rf_model = DDIRandomForest.load(rf_path)
        logger.info("RF model loaded.")
    else:
        logger.warning(
            "RF model not found at %s. Run:  python -m training.train_rf", rf_path
        )

    # RF metadata
    rf_meta_path = SAVE_DIR / "rf_metadata.json"
    if rf_meta_path.exists():
        with open(rf_meta_path) as f:
            state.rf_metadata = json.load(f)

    # GNN model + embeddings (optional – heavier dependency)
    _try_load_gnn()

    logger.info(
        "Ready: %d drugs | RF=%s | GNN=%s",
        len(state.catalogue),
        state.rf_model is not None,
        state.gnn_model is not None,
    )
    yield
    logger.info("── DDI API shutdown ──")


def _load_known_pairs() -> None:
    """Cache interaction descriptions from the training CSV for quick lookup."""
    try:
        interactions = load_interactions()
        for _, row in interactions.iterrows():
            d1, d2 = str(row["drug1_id"]), str(row["drug2_id"])
            key    = tuple(sorted([d1, d2]))
            state.known_pairs[key] = {
                "severity":    int(row["severity"]),
                "label":       int(row["label"]),
                "description": str(row.get("description", "")),
            }
    except Exception as exc:
        logger.warning("Could not pre-load known pairs: %s", exc)


def _try_load_gnn() -> None:
    """Attempt to load the GNN model; silently skip if PyG is unavailable."""
    gnn_path   = SAVE_DIR / "gnn_model.pt"
    emb_path   = SAVE_DIR / "gnn_embeddings.npy"
    meta_path  = SAVE_DIR / "gnn_metadata.json"

    if not gnn_path.exists():
        logger.warning("GNN model not found. Run:  python -m training.train_gnn")
        return

    try:
        import torch
        from models.gnn_model import DDIGraphNet

        checkpoint = torch.load(gnn_path, map_location="cpu", weights_only=False)
        hp         = checkpoint["hyperparams"]

        model = DDIGraphNet(
            in_channels     = hp["in_channels"],
            hidden_channels = hp["hidden_channels"],
            out_channels    = hp["out_channels"],
            mlp_hidden      = hp["mlp_hidden"],
            dropout         = hp["dropout"],
        )
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        state.gnn_model    = model
        state._gnn_drug_ids = checkpoint.get("drug_ids", [])
        state._gnn_id_to_idx = checkpoint.get("id_to_idx", {})

        if emb_path.exists():
            state.gnn_embeddings = np.load(emb_path)
            logger.info("GNN embeddings loaded: shape %s", state.gnn_embeddings.shape)

        if meta_path.exists():
            with open(meta_path) as f:
                state.gnn_metadata = json.load(f)

        logger.info("GNN model loaded.")

    except ImportError:
        logger.warning("torch_geometric not installed – GNN unavailable.")
    except Exception as exc:
        logger.warning("Could not load GNN: %s", exc)


# ─── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "Drug-Drug Interaction (DDI) Predictor",
    description = (
        "Predict dangerous drug-drug interactions using a GraphSAGE GNN "
        "and/or Random Forest trained on molecular fingerprints.\n\n"
        "**Disclaimer**: This tool is for research purposes only and must "
        "not replace professional clinical judgement."
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _resolve_pair(drug1: str, drug2: str):
    """Resolve both drugs; raise 404 if either is unresolvable."""
    try:
        id1, fp1 = state.catalogue.resolve(drug1)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    try:
        id2, fp2 = state.catalogue.resolve(drug2)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return id1, fp1, id2, fp2


def _rf_predict(fp1: np.ndarray, fp2: np.ndarray) -> Optional[float]:
    """Return RF danger probability, or None if model unavailable."""
    if state.rf_model is None:
        return None
    result = state.rf_model.predict_pair(fp1, fp2)
    return result["danger_probability"]


def _gnn_predict(id1: str, id2: str, fp1: np.ndarray, fp2: np.ndarray) -> Optional[float]:
    """
    Return GNN danger probability using saved embeddings (fast path)
    or inductive encoding for new drugs.
    """
    if state.gnn_model is None:
        return None

    import torch

    gnn     = state.gnn_model
    id_map  = getattr(state, "_gnn_id_to_idx", {})
    embs    = state.gnn_embeddings  # may be None

    def _get_emb(did: str, fp: np.ndarray) -> torch.Tensor:
        if embs is not None and did in id_map:
            return torch.tensor(embs[id_map[did]], dtype=torch.float).unsqueeze(0)
        # Inductive fallback
        x = torch.tensor(fp, dtype=torch.float).unsqueeze(0)
        with torch.no_grad():
            return gnn.encode_inductive(x)

    with torch.no_grad():
        z1 = _get_emb(id1, fp1)
        z2 = _get_emb(id2, fp2)
        z  = torch.cat([z1, z2], dim=0)
        edge_index = torch.tensor([[0], [1]], dtype=torch.long)
        prob = gnn.decode(z, edge_index).item()

    return float(prob)


def _ensemble(rf_p: Optional[float], gnn_p: Optional[float]) -> float:
    """Average available model probabilities."""
    probs = [p for p in [rf_p, gnn_p] if p is not None]
    if not probs:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No models are loaded. Train at least one model first.",
        )
    return float(np.mean(probs))


def _build_prediction(
    drug1: str,
    drug2: str,
    id1: str,
    id2: str,
    fp1: np.ndarray,
    fp2: np.ndarray,
    model_choice: ModelChoice,
    threshold: float,
) -> DDIPrediction:
    """Core prediction logic shared by single and batch endpoints."""

    rf_p  = _rf_predict(fp1, fp2)
    gnn_p = _gnn_predict(id1, id2, fp1, fp2)

    if model_choice == ModelChoice.rf:
        if rf_p is None:
            raise HTTPException(503, "RF model not loaded.")
        prob = rf_p
        used = "rf"
    elif model_choice == ModelChoice.gnn:
        if gnn_p is None:
            raise HTTPException(503, "GNN model not loaded.")
        prob = gnn_p
        used = "gnn"
    else:
        prob = _ensemble(rf_p, gnn_p)
        used = "ensemble"

    # Known interaction description
    key  = tuple(sorted([id1, id2]))
    info = state.known_pairs.get(key)
    desc = info["description"] if info else None

    # Human-readable drug names
    name1 = state.catalogue.id_to_name.get(id1, drug1)
    name2 = state.catalogue.id_to_name.get(id2, drug2)

    return DDIPrediction(
        drug1              = name1,
        drug2              = name2,
        danger_probability = round(prob, 4),
        is_dangerous       = prob >= threshold,
        risk_level         = prob_to_risk(prob),
        model_used         = used,
        rf_probability     = round(rf_p,  4) if rf_p  is not None else None,
        gnn_probability    = round(gnn_p, 4) if gnn_p is not None else None,
        known_description  = desc,
    )


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Liveness probe – returns model load status."""
    return HealthResponse(
        status    = "ok",
        rf_loaded = state.rf_model  is not None,
        gnn_loaded= state.gnn_model is not None,
        n_drugs   = len(state.catalogue) if state.catalogue else 0,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
def model_info():
    """Return training metadata for loaded models."""
    return ModelInfoResponse(
        rf_metadata  = state.rf_metadata,
        gnn_metadata = state.gnn_metadata,
    )


@app.get("/drugs", response_model=List[DrugInfo], tags=["Drugs"])
def list_drugs(category: Optional[str] = None):
    """List all drugs in the catalogue, optionally filtered by category."""
    cat   = state.catalogue
    gnn_ids = set(getattr(state, "_gnn_id_to_idx", {}).keys())

    drugs = []
    for did in cat.drug_ids:
        drug_cat = cat.id_to_cat.get(did, "Unknown")
        if category and drug_cat.lower() != category.lower():
            continue
        drugs.append(DrugInfo(
            drugbank_id  = did,
            name         = cat.id_to_name[did],
            smiles       = cat.id_to_smiles[did],
            category     = drug_cat,
            in_gnn_graph = did in gnn_ids,
        ))
    return drugs


@app.get("/drugs/{identifier}", response_model=DrugInfo, tags=["Drugs"])
def get_drug(identifier: str):
    """Look up a specific drug by ID, name, or SMILES."""
    try:
        did, _ = state.catalogue.resolve(identifier)
    except KeyError as exc:
        raise HTTPException(404, str(exc))

    gnn_ids = set(getattr(state, "_gnn_id_to_idx", {}).keys())
    return DrugInfo(
        drugbank_id  = did,
        name         = state.catalogue.id_to_name.get(did, identifier),
        smiles       = state.catalogue.id_to_smiles.get(did, identifier),
        category     = state.catalogue.id_to_cat.get(did, "Unknown"),
        in_gnn_graph = did in gnn_ids,
    )


@app.post("/drugs", response_model=DrugInfo, status_code=status.HTTP_201_CREATED, tags=["Drugs"])
def add_drug(req: AddDrugRequest):
    """
    Register a new drug in the runtime catalogue (not persisted across restarts).

    The drug can immediately be used in /predict calls.
    """
    from utils.features import smiles_to_fingerprint

    fp = smiles_to_fingerprint(req.smiles)
    if fp is None:
        raise HTTPException(422, f"Could not parse SMILES: {req.smiles}")

    did = req.drugbank_id.strip() or f"custom:{req.name.lower().replace(' ', '_')}"
    cat = state.catalogue

    if did in cat.id_to_fp:
        raise HTTPException(409, f"Drug '{did}' already exists.")

    cat.id_to_fp[did]     = fp
    cat.id_to_name[did]   = req.name
    cat.id_to_smiles[did] = req.smiles
    cat.id_to_cat[did]    = req.category
    cat.name_to_id[req.name.lower()] = did
    cat.drug_ids.append(did)
    cat.id_to_idx[did] = len(cat.drug_ids) - 1

    logger.info("New drug registered: %s (%s)", req.name, did)
    return DrugInfo(
        drugbank_id  = did,
        name         = req.name,
        smiles       = req.smiles,
        category     = req.category,
        in_gnn_graph = False,
    )


@app.post("/predict", response_model=DDIPrediction, tags=["Prediction"])
def predict_pair(req: DrugPairRequest):
    """
    Predict the danger level for a single drug pair.

    Accepts DrugBank IDs, drug names, or raw SMILES strings for each drug.
    """
    id1, fp1, id2, fp2 = _resolve_pair(req.drug1, req.drug2)
    return _build_prediction(
        req.drug1, req.drug2, id1, id2, fp1, fp2, req.model, req.threshold
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Prediction"])
def predict_batch(req: BatchPredictRequest):
    """
    Predict danger levels for up to 100 drug pairs in one request.
    """
    predictions: List[DDIPrediction] = []

    for pair in req.pairs:
        try:
            id1, fp1, id2, fp2 = _resolve_pair(pair.drug1, pair.drug2)
            pred = _build_prediction(
                pair.drug1, pair.drug2, id1, id2, fp1, fp2,
                pair.model, pair.threshold
            )
        except HTTPException as exc:
            # Return a placeholder for unresolvable pairs
            pred = DDIPrediction(
                drug1              = pair.drug1,
                drug2              = pair.drug2,
                danger_probability = -1.0,
                is_dangerous       = False,
                risk_level         = "none",
                model_used         = "error",
                known_description  = exc.detail,
            )
        predictions.append(pred)

    n_dangerous = sum(p.is_dangerous for p in predictions if p.danger_probability >= 0)
    n_safe      = sum(not p.is_dangerous for p in predictions if p.danger_probability >= 0)

    return BatchPredictResponse(
        predictions = predictions,
        n_dangerous = n_dangerous,
        n_safe      = n_safe,
    )
