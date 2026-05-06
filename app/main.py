 
"""
Yield Prediction Service — API REST FastAPI
Prédit le rendement agricole en tonnes/hectare
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import json
import pandas as pd
import numpy as np
from datetime import datetime

from app.schemas import PredictionRequest, PredictionResponse, HealthResponse

# ─────────────────────────────────────────────
# Chargement du modèle au démarrage
# ─────────────────────────────────────────────
MODEL_PATH   = Path(__file__).parent.parent / "model" / "model.pkl"
METRICS_PATH = Path(__file__).parent.parent / "model" / "metrics.json"

ml_model = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Chargement des ressources ML au démarrage"""
    print("🚀 Chargement du modèle ML...")
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Modèle introuvable : {MODEL_PATH}")
    ml_model["pipeline"] = joblib.load(MODEL_PATH)
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            ml_model["metrics"] = json.load(f)
    print("✅ Modèle chargé avec succès")
    yield
    ml_model.clear()

# ─────────────────────────────────────────────
# Application FastAPI
# ─────────────────────────────────────────────
app = FastAPI(
    title="🌾 Yield Prediction Service",
    description=(
        "Microservice de **prédiction du rendement agricole** basé sur "
        "un modèle RandomForest.\n\n"
        "Prédit la production en **tonnes par hectare** à partir de données "
        "climatiques et agronomiques.\n\n"
        "Fait partie de la **Smart Agriculture Platform** — architecture microservices."
    ),
    version="1.0.0",
    contact={"name": "Smart Agriculture Platform", "email": "contact@smart-agri.io"},
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/", tags=["Info"])
async def root():
    return {
        "service": "Yield Prediction Service",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Vérifie l'état du service et du modèle ML"""
    model_loaded = "pipeline" in ml_model
    metrics = ml_model.get("metrics", {})
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_r2=metrics.get("r2_score"),
        model_mae=metrics.get("mae"),
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_yield(request: PredictionRequest):
    """
    ## 🌾 Prédiction du rendement agricole

    Prédit le rendement (tonnes/hectare) à partir des caractéristiques de la parcelle.

    ### Paramètres
    - **Region** : Zone géographique (North, South, East, West, Central)
    - **Soil_Type** : Type de sol (Clay, Sandy, Loamy, Peaty, Silty)
    - **Crop** : Culture (Wheat, Rice, Corn, Soybean, Tomato, Potato)
    - **Rainfall_mm** : Précipitations en mm (50–300)
    - **Temperature_Celsius** : Température en °C (10–40)
    - **Fertilizer_Used** : Utilisation d'engrais (true/false)
    - **Irrigation_Used** : Utilisation de l'irrigation (true/false)
    - **Weather_Condition** : Condition météo (Sunny, Rainy, Cloudy, Windy, Stormy)
    - **Days_to_Harvest** : Jours jusqu'à la récolte (60–180)
    """
    if "pipeline" not in ml_model:
        raise HTTPException(status_code=503, detail="Modèle ML non chargé")

    # Conversion en DataFrame
    input_data = pd.DataFrame([{
        "Region":               request.Region,
        "Soil_Type":            request.Soil_Type,
        "Crop":                 request.Crop,
        "Rainfall_mm":          request.Rainfall_mm,
        "Temperature_Celsius":  request.Temperature_Celsius,
        "Fertilizer_Used":      int(request.Fertilizer_Used),
        "Irrigation_Used":      int(request.Irrigation_Used),
        "Weather_Condition":    request.Weather_Condition,
        "Days_to_Harvest":      request.Days_to_Harvest,
    }])

    try:
        prediction = ml_model["pipeline"].predict(input_data)[0]
        predicted_yield = round(float(prediction), 2)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {str(e)}")

    # Niveau de confiance simplifié basé sur les métriques
    metrics = ml_model.get("metrics", {})
    r2 = metrics.get("r2_score", 0)
    confidence = "high" if r2 >= 0.85 else "medium" if r2 >= 0.70 else "low"

    return PredictionResponse(
        predicted_yield=predicted_yield,
        unit="tonnes_per_hectare",
        crop=request.Crop,
        confidence=confidence,
        model_r2=metrics.get("r2_score"),
        timestamp=datetime.utcnow().isoformat()
    )


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Informations sur le modèle ML actif"""
    if "pipeline" not in ml_model:
        raise HTTPException(status_code=503, detail="Modèle ML non chargé")
    return {
        "model_type": "RandomForestRegressor",
        "framework": "scikit-learn",
        "preprocessing": "OneHotEncoder + passthrough",
        "metrics": ml_model.get("metrics", {}),
        "supported_crops": ["Wheat", "Rice", "Corn", "Soybean", "Tomato", "Potato"],
        "supported_regions": ["North", "South", "East", "West", "Central"],
        "supported_soil_types": ["Clay", "Sandy", "Loamy", "Peaty", "Silty"],
        "supported_weather": ["Sunny", "Rainy", "Cloudy", "Windy", "Stormy"]
    }


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(requests: list[PredictionRequest]):
    """Prédiction en lot pour plusieurs parcelles (max 50)"""
    if len(requests) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 prédictions par lot")
    if "pipeline" not in ml_model:
        raise HTTPException(status_code=503, detail="Modèle ML non chargé")

    rows = []
    for r in requests:
        rows.append({
            "Region": r.Region,
            "Soil_Type": r.Soil_Type,
            "Crop": r.Crop,
            "Rainfall_mm": r.Rainfall_mm,
            "Temperature_Celsius": r.Temperature_Celsius,
            "Fertilizer_Used": int(r.Fertilizer_Used),
            "Irrigation_Used": int(r.Irrigation_Used),
            "Weather_Condition": r.Weather_Condition,
            "Days_to_Harvest": r.Days_to_Harvest,
        })

    df = pd.DataFrame(rows)
    preds = ml_model["pipeline"].predict(df)

    return {
        "count": len(requests),
        "predictions": [
            {"index": i, "crop": requests[i].Crop, "predicted_yield": round(float(p), 2)}
            for i, p in enumerate(preds)
        ],
        "timestamp": datetime.utcnow().isoformat()
    }
