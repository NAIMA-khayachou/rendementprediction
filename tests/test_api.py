"""
Tests unitaires — Yield Prediction Service
Couvre : validation des données, prédictions, edge cases, erreurs
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest, json, joblib
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app, ml_model

MODEL_DIR = Path(__file__).parent.parent / "model"

@pytest.fixture(scope="session", autouse=True)
def load_model():
    ml_model["pipeline"] = joblib.load(MODEL_DIR / "model.pkl")
    with open(MODEL_DIR / "metrics.json") as f:
        ml_model["metrics"] = json.load(f)
    yield
    ml_model.clear()

@pytest.fixture(scope="session")
def client(load_model):
    return TestClient(app)

@pytest.fixture
def valid_payload():
    return {"Region":"North","Soil_Type":"Loamy","Crop":"Wheat","Rainfall_mm":150.0,
            "Temperature_Celsius":22.5,"Fertilizer_Used":True,"Irrigation_Used":False,
            "Weather_Condition":"Sunny","Days_to_Harvest":90}

@pytest.fixture
def tomato_payload():
    return {"Region":"South","Soil_Type":"Clay","Crop":"Tomato","Rainfall_mm":200.0,
            "Temperature_Celsius":28.0,"Fertilizer_Used":True,"Irrigation_Used":True,
            "Weather_Condition":"Rainy","Days_to_Harvest":75}

class TestRootEndpoint:
    def test_root_returns_200(self, client):
        assert client.get("/").status_code == 200
    def test_root_contains_service_info(self, client):
        data = client.get("/").json()
        assert data["version"] == "1.0.0" and "timestamp" in data

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        assert client.get("/health").status_code == 200
    def test_health_model_loaded(self, client):
        data = client.get("/health").json()
        assert data["model_loaded"] is True and data["status"] == "healthy"
    def test_health_r2_above_threshold(self, client):
        assert client.get("/health").json()["model_r2"] > 0.80

class TestModelInfoEndpoint:
    def test_model_info_200(self, client):
        assert client.get("/model/info").status_code == 200
    def test_model_info_content(self, client):
        data = client.get("/model/info").json()
        assert "RandomForest" in data["model_type"]
        assert len(data["supported_crops"]) == 6

class TestPredictEndpoint:
    def test_predict_returns_200(self, client, valid_payload):
        assert client.post("/predict", json=valid_payload).status_code == 200
    def test_predict_response_structure(self, client, valid_payload):
        data = client.post("/predict", json=valid_payload).json()
        for key in ["predicted_yield","unit","confidence","timestamp","crop"]:
            assert key in data
    def test_predict_yield_positive(self, client, valid_payload):
        assert client.post("/predict", json=valid_payload).json()["predicted_yield"] > 0
    def test_predict_wheat_range(self, client, valid_payload):
        y = client.post("/predict", json=valid_payload).json()["predicted_yield"]
        assert 1.0 <= y <= 10.0
    def test_predict_tomato_higher_than_wheat(self, client, valid_payload, tomato_payload):
        y_t = client.post("/predict", json=tomato_payload).json()["predicted_yield"]
        y_w = client.post("/predict", json={**tomato_payload,"Crop":"Wheat"}).json()["predicted_yield"]
        assert y_t > y_w
    def test_predict_confidence_valid(self, client, valid_payload):
        assert client.post("/predict", json=valid_payload).json()["confidence"] in ["high","medium","low"]
    def test_predict_all_crops(self, client, valid_payload):
        for crop in ["Wheat","Rice","Corn","Soybean","Tomato","Potato"]:
            r = client.post("/predict", json={**valid_payload,"Crop":crop})
            assert r.status_code == 200 and r.json()["predicted_yield"] > 0
    def test_predict_all_regions(self, client, valid_payload):
        for region in ["North","South","East","West","Central"]:
            assert client.post("/predict", json={**valid_payload,"Region":region}).status_code == 200
    def test_predict_all_soil_types(self, client, valid_payload):
        for soil in ["Clay","Sandy","Loamy","Peaty","Silty"]:
            assert client.post("/predict", json={**valid_payload,"Soil_Type":soil}).status_code == 200

class TestValidationErrors:
    def test_invalid_crop(self, client, valid_payload):
        assert client.post("/predict", json={**valid_payload,"Crop":"Banana"}).status_code == 422
    def test_invalid_region(self, client, valid_payload):
        assert client.post("/predict", json={**valid_payload,"Region":"Mars"}).status_code == 422
    def test_invalid_soil(self, client, valid_payload):
        assert client.post("/predict", json={**valid_payload,"Soil_Type":"Gravel"}).status_code == 422
    def test_negative_rainfall(self, client, valid_payload):
        assert client.post("/predict", json={**valid_payload,"Rainfall_mm":-50.0}).status_code == 422
    def test_rainfall_too_high(self, client, valid_payload):
        assert client.post("/predict", json={**valid_payload,"Rainfall_mm":9999.0}).status_code == 422
    def test_missing_field(self, client, valid_payload):
        payload = {k:v for k,v in valid_payload.items() if k != "Crop"}
        assert client.post("/predict", json=payload).status_code == 422
    def test_empty_body(self, client):
        assert client.post("/predict", json={}).status_code == 422
    def test_invalid_weather(self, client, valid_payload):
        assert client.post("/predict", json={**valid_payload,"Weather_Condition":"Hurricane"}).status_code == 422
    def test_zero_days(self, client, valid_payload):
        assert client.post("/predict", json={**valid_payload,"Days_to_Harvest":0}).status_code == 422

class TestBatchPrediction:
    def test_batch_two_items(self, client, valid_payload, tomato_payload):
        r = client.post("/predict/batch", json=[valid_payload, tomato_payload])
        assert r.status_code == 200 and r.json()["count"] == 2
    def test_batch_over_limit(self, client, valid_payload):
        assert client.post("/predict/batch", json=[valid_payload]*51).status_code == 400
    def test_batch_single(self, client, valid_payload):
        r = client.post("/predict/batch", json=[valid_payload])
        assert r.status_code == 200 and r.json()["count"] == 1

class TestAgronomicCoherence:
    def test_potato_high_yield(self, client, valid_payload):
        y = client.post("/predict", json={**valid_payload,"Crop":"Potato","Irrigation_Used":True}).json()["predicted_yield"]
        assert y > 5.0
    def test_tomato_high_yield(self, client, valid_payload):
        assert client.post("/predict", json={**valid_payload,"Crop":"Tomato"}).json()["predicted_yield"] > 5.0
    def test_wheat_moderate_yield(self, client, valid_payload):
        y = client.post("/predict", json=valid_payload).json()["predicted_yield"]
        assert 1.0 < y < 15.0

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
