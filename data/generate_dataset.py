"""
Script de génération d'un dataset agricole réaliste
pour l'entraînement du modèle de prédiction du rendement
"""
import pandas as pd
import numpy as np

np.random.seed(42)
N = 1000

regions = ["North", "South", "East", "West", "Central"]
soil_types = ["Clay", "Sandy", "Loamy", "Peaty", "Silty"]
crops = ["Wheat", "Rice", "Corn", "Soybean", "Tomato", "Potato"]
weather_conditions = ["Sunny", "Rainy", "Cloudy", "Windy", "Stormy"]

data = {
    "Region": np.random.choice(regions, N),
    "Soil_Type": np.random.choice(soil_types, N),
    "Crop": np.random.choice(crops, N),
    "Rainfall_mm": np.random.uniform(50, 300, N).round(1),
    "Temperature_Celsius": np.random.uniform(10, 40, N).round(1),
    "Fertilizer_Used": np.random.choice([True, False], N, p=[0.7, 0.3]),
    "Irrigation_Used": np.random.choice([True, False], N, p=[0.6, 0.4]),
    "Weather_Condition": np.random.choice(weather_conditions, N),
    "Days_to_Harvest": np.random.randint(60, 180, N),
}

df = pd.DataFrame(data)

# Calcul du rendement basé sur des règles agronomiques réalistes
yield_base = {
    "Wheat": 3.5, "Rice": 4.5, "Corn": 6.0,
    "Soybean": 2.8, "Tomato": 18.0, "Potato": 20.0
}
soil_factor = {"Loamy": 1.2, "Clay": 0.9, "Sandy": 0.8, "Peaty": 1.1, "Silty": 1.0}
weather_factor = {"Sunny": 1.1, "Rainy": 1.0, "Cloudy": 0.95, "Windy": 0.9, "Stormy": 0.7}

def compute_yield(row):
    base = yield_base[row["Crop"]]
    y = base * soil_factor[row["Soil_Type"]] * weather_factor[row["Weather_Condition"]]
    if row["Rainfall_mm"] > 150:
        y *= 1.05
    elif row["Rainfall_mm"] < 80:
        y *= 0.85
    temp = row["Temperature_Celsius"]
    if 18 <= temp <= 28:
        y *= 1.08
    elif temp > 35 or temp < 12:
        y *= 0.80
    if row["Fertilizer_Used"]:
        y *= 1.15
    if row["Irrigation_Used"]:
        y *= 1.10
    # Bruit réaliste
    noise = np.random.normal(0, 0.15 * y)
    return max(0.5, round(y + noise, 2))

df["Yield_tons_per_hectare"] = df.apply(compute_yield, axis=1)
df.to_csv("/home/claude/yield-prediction-service/data/agricultural_data.csv", index=False)
print(f"Dataset généré : {len(df)} lignes")
print(df.describe())
print("\nDistribution du rendement par culture:")
print(df.groupby("Crop")["Yield_tons_per_hectare"].agg(["mean","min","max"]).round(2))
