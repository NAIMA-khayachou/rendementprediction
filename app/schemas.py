"""
Schémas Pydantic pour la validation des données d'entrée/sortie de l'API
"""
from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional


class PredictionRequest(BaseModel):
    """Données d'entrée pour la prédiction du rendement agricole"""

    Region: Literal["North", "South", "East", "West", "Central"] = Field(
        ..., description="Zone géographique de la parcelle", example="North"
    )
    Soil_Type: Literal["Clay", "Sandy", "Loamy", "Peaty", "Silty"] = Field(
        ..., description="Type de sol de la parcelle", example="Loamy"
    )
    Crop: Literal["Wheat", "Rice", "Corn", "Soybean", "Tomato", "Potato"] = Field(
        ..., description="Type de culture", example="Wheat"
    )
    Rainfall_mm: float = Field(
        ..., ge=0, le=500, description="Précipitations en millimètres", example=150.0
    )
    Temperature_Celsius: float = Field(
        ..., ge=-10, le=60, description="Température moyenne en degrés Celsius", example=22.5
    )
    Fertilizer_Used: bool = Field(
        ..., description="Utilisation d'engrais chimiques ou organiques", example=True
    )
    Irrigation_Used: bool = Field(
        ..., description="Utilisation d'un système d'irrigation", example=False
    )
    Weather_Condition: Literal["Sunny", "Rainy", "Cloudy", "Windy", "Stormy"] = Field(
        ..., description="Condition météorologique dominante", example="Sunny"
    )
    Days_to_Harvest: int = Field(
        ..., ge=1, le=365, description="Nombre de jours avant la récolte", example=90
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "Region": "North",
                "Soil_Type": "Loamy",
                "Crop": "Wheat",
                "Rainfall_mm": 150.0,
                "Temperature_Celsius": 22.5,
                "Fertilizer_Used": True,
                "Irrigation_Used": False,
                "Weather_Condition": "Sunny",
                "Days_to_Harvest": 90
            }
        }
    }


class PredictionResponse(BaseModel):
    """Résultat de la prédiction du rendement"""

    predicted_yield: float = Field(..., description="Rendement prédit en tonnes/hectare")
    unit: str = Field(default="tonnes_per_hectare", description="Unité de mesure")
    crop: str = Field(..., description="Culture concernée")
    confidence: Literal["high", "medium", "low"] = Field(
        ..., description="Niveau de confiance de la prédiction"
    )
    model_r2: Optional[float] = Field(None, description="Score R² du modèle")
    timestamp: str = Field(..., description="Horodatage de la prédiction (UTC)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "predicted_yield": 4.27,
                "unit": "tonnes_per_hectare",
                "crop": "Wheat",
                "confidence": "high",
                "model_r2": 0.9138,
                "timestamp": "2025-01-15T14:30:00.000000"
            }
        }
    }


class HealthResponse(BaseModel):
    """Réponse du healthcheck"""

    status: Literal["healthy", "degraded", "unhealthy"]
    model_loaded: bool
    model_r2: Optional[float] = None
    model_mae: Optional[float] = None
    timestamp: str
