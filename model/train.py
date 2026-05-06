"""
Script d'entraînement du modèle de prédiction du rendement agricole
Pipeline : Préprocessing + RandomForestRegressor
"""
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# ─────────────────────────────────────────────
# 1. Chargement des données
# ─────────────────────────────────────────────
DATA_PATH = Path(__file__).parent.parent / "data" / "agricultural_data.csv"
MODEL_DIR = Path(__file__).parent.parent / "model"
MODEL_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("  YIELD PREDICTION MODEL — TRAINING PIPELINE")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n📂 Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")

# ─────────────────────────────────────────────
# 2. Nettoyage & prétraitement initial
# ─────────────────────────────────────────────
print("\n🔍 Vérification des valeurs manquantes :")
print(df.isnull().sum())

df.dropna(inplace=True)

# Conversion booléens → int
df["Fertilizer_Used"] = df["Fertilizer_Used"].astype(int)
df["Irrigation_Used"]  = df["Irrigation_Used"].astype(int)

print(f"\n✅ Données après nettoyage : {df.shape[0]} lignes")

# ─────────────────────────────────────────────
# 3. Séparation Features / Target
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "Region", "Soil_Type", "Crop",
    "Rainfall_mm", "Temperature_Celsius",
    "Fertilizer_Used", "Irrigation_Used",
    "Weather_Condition", "Days_to_Harvest"
]
TARGET_COL = "Yield_tons_per_hectare"

X = df[FEATURE_COLS]
y = df[TARGET_COL]

# ─────────────────────────────────────────────
# 4. Split Train / Test
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n📊 Split : Train={len(X_train)}, Test={len(X_test)}")

# ─────────────────────────────────────────────
# 5. Pipeline Preprocessing + Modèle
# ─────────────────────────────────────────────
categorical_features = ["Region", "Soil_Type", "Crop", "Weather_Condition"]
numerical_features   = [
    "Rainfall_mm", "Temperature_Celsius",
    "Fertilizer_Used", "Irrigation_Used", "Days_to_Harvest"
]

preprocessor = ColumnTransformer(transformers=[
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
    ("num", "passthrough", numerical_features)
])

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# ─────────────────────────────────────────────
# 6. Entraînement
# ─────────────────────────────────────────────
print("\n⚙️  Entraînement du modèle RandomForest...")
pipeline.fit(X_train, y_train)
print("✅  Entraînement terminé")

# ─────────────────────────────────────────────
# 7. Évaluation
# ─────────────────────────────────────────────
y_pred = pipeline.predict(X_test)

mae   = mean_absolute_error(y_test, y_pred)
r2    = r2_score(y_test, y_pred)
rmse  = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n" + "─" * 40)
print("📈  RÉSULTATS D'ÉVALUATION")
print("─" * 40)
print(f"  MAE  (Mean Absolute Error) : {mae:.3f} t/ha")
print(f"  RMSE (Root Mean Sq Error)  : {rmse:.3f} t/ha")
print(f"  R²   (Score)               : {r2:.4f}")

# Cross-validation
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="r2")
print(f"\n🔁  Cross-validation R² (5-fold) : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ─────────────────────────────────────────────
# 8. Sauvegarde
# ─────────────────────────────────────────────
MODEL_PATH = MODEL_DIR / "model.pkl"
joblib.dump(pipeline, MODEL_PATH)

# Sauvegarde des métriques
metrics = {
    "mae": round(mae, 4),
    "rmse": round(rmse, 4),
    "r2_score": round(r2, 4),
    "cv_r2_mean": round(float(cv_scores.mean()), 4),
    "cv_r2_std": round(float(cv_scores.std()), 4),
    "train_size": len(X_train),
    "test_size": len(X_test),
    "features": FEATURE_COLS,
    "model": "RandomForestRegressor(n_estimators=200)"
}
with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n💾  Modèle sauvegardé : {MODEL_PATH}")
print(f"💾  Métriques sauvegardées : {MODEL_DIR / 'metrics.json'}")
print("\n✅  Pipeline d'entraînement terminé avec succès !")
