import hashlib
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import ModelInfo, PredictRequest, PredictResponse
from src.logging_config import setup_logging
from src.models.predict import MODEL_PATH, load_bundle, predict_cycles

logger = logging.getLogger(__name__)


def file_version(path: Path) -> str:
    """Empreinte courte du fichier modèle : change dès que le modèle change."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Exécuté une seule fois : au démarrage (avant yield) et à l'arrêt (après yield)."""
    setup_logging()
    path = Path(os.getenv("MODEL_PATH", str(MODEL_PATH)))
    app.state.bundle = load_bundle(path)
    app.state.model_version = file_version(path)
    logger.info(
        "Modèle chargé : %s (version %s)",
        app.state.bundle["model_name"],
        app.state.model_version,
    )
    yield


app = FastAPI(
    title="Predictive Maintenance API",
    description="Prédit le risque de panne d'un moteur dans les prochains cycles.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Indique que le service tourne."""
    return {"status": "ok"}


@app.get("/model", response_model=ModelInfo)
def model_info() -> ModelInfo:
    """Informations sur le modèle chargé."""
    bundle = app.state.bundle
    return ModelInfo(
        model_name=bundle["model_name"],
        model_version=app.state.model_version,
        threshold=bundle["threshold"],
        horizon=bundle["horizon"],
        windows=list(bundle["windows"]),
        n_features=len(bundle["feature_columns"]),
        min_cycles=max(bundle["windows"]),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Risque de panne dans l'horizon, pour le dernier cycle de l'historique envoyé."""
    bundle = app.state.bundle
    min_cycles = max(bundle["windows"])
    if len(request.cycles) < min_cycles:
        raise HTTPException(
            status_code=400,
            detail=f"Au moins {min_cycles} cycles sont nécessaires, reçu : {len(request.cycles)}",
        )

    df = pd.DataFrame([c.model_dump() for c in request.cycles])
    df.insert(0, "unit_id", request.unit_id)

    last = predict_cycles(bundle, df).iloc[-1]
    response = PredictResponse(
        unit_id=request.unit_id,
        last_cycle=int(last["cycle"]),
        probability=float(last["probability"]),
        alert=bool(last["alert"]),
        threshold=bundle["threshold"],
        horizon=bundle["horizon"],
        model_version=app.state.model_version,
    )
    logger.info(
        "Moteur %d, cycle %d : probabilité %.3f, alerte %s",
        response.unit_id,
        response.last_cycle,
        response.probability,
        response.alert,
    )
    return response
