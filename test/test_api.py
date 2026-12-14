from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


# Test 1: Check API health
def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "ML Classifier API is running"


# Test 2: Check prediction endpoint
def test_predict():
    response = client.post(
        "/predict",
        json={"question": "What is Python?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert "category" in data
    assert "confidence" in data

    assert data["category"] in [
        "Python",
        "Machine Learning",
        "GenAI",
        "DSA",
        "Unknown"
    ]

    assert 0 <= data["confidence"] <= 1


# Test 3: Check invalid request
def test_invalid_request():
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422