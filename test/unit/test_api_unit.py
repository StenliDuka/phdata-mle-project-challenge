import csv
import time
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[2] / "src" / "data"


@pytest.mark.unit
def test_health_endpoint(test_client):
    """Test the /health endpoint returns correct status."""
    response = test_client.get("/health")
    assert response.status_code == 200
    response_data = response.json()
    assert "status" in response_data
    assert response_data["status"] == "healthy"


@pytest.mark.unit
def test_predict_endpoint_valid_input(test_client, sample_home_features):
    """Test the /predict endpoint with valid input."""
    response = test_client.post("/predict", json=sample_home_features)
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert isinstance(response_data["predicted_price"], float)


@pytest.mark.unit
def test_predict_endpoint_with_nulls(test_client, sample_home_features_with_nulls):
    """Test that missing fields are imputed and a valid prediction is returned."""
    response = test_client.post("/predict", json=sample_home_features_with_nulls)
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert response_data["predicted_price"] > 0


@pytest.mark.unit
def test_predict_endpoint_only_zipcode(test_client):
    """Test that a request with only zipcode (all features null) returns a valid prediction."""
    response = test_client.post("/predict", json={"zipcode": "98042"})
    assert response.status_code == 200
    assert response.json()["predicted_price"] > 0


@pytest.mark.unit
def test_predict_endpoint_missing_zipcode(test_client):
    """Test that omitting zipcode returns a 422 validation error."""
    response = test_client.post("/predict", json={"bedrooms": 3, "sqft_living": 1500.0})
    assert response.status_code == 422


@pytest.mark.unit
def test_predict_endpoint_invalid_zipcode(test_client):
    """Test that an unknown zipcode returns a 404."""
    response = test_client.post("/predict", json={"zipcode": "00000"})
    assert response.status_code == 404


@pytest.mark.unit
def test_predict_endpoint_malformed_zipcode(test_client):
    """Test that a non-numeric or wrong-length zipcode returns a 422."""
    for bad_zip in ["9812", "981251", "9812X"]:
        response = test_client.post("/predict", json={"zipcode": bad_zip})
        assert response.status_code == 422, f"Expected 422 for zipcode '{bad_zip}'"


@pytest.mark.unit
def test_predict_endpoint_negative_value(test_client):
    """Test that a negative field value returns a 422."""
    response = test_client.post("/predict", json={"bedrooms": -1, "zipcode": "98042"})
    assert response.status_code == 422


@pytest.mark.unit
def test_predict_response_time(test_client, sample_home_features):
    """Test that consecutive predictions are fast, confirming resources are preloaded."""
    # Warm-up request
    test_client.post("/predict", json=sample_home_features)

    n = 20
    start = time.perf_counter()
    for _ in range(n):
        response = test_client.post("/predict", json=sample_home_features)
        assert response.status_code == 200
    elapsed = time.perf_counter() - start

    avg_ms = (elapsed / n) * 1000
    assert avg_ms < 100, f"Average response time {avg_ms:.1f}ms exceeds 100ms threshold"


@pytest.mark.unit
def test_predict_future_unseen_examples(test_client):
    """Test predictions against the provided future_unseen_examples.csv dataset."""
    api_fields = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
                  "sqft_above", "sqft_basement", "zipcode"]
    csv_path = DATA_DIR / "future_unseen_examples.csv"
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) > 0, "future_unseen_examples.csv should not be empty"

    for i, row in enumerate(rows):
        payload = {k: float(row[k]) if k != "zipcode" else row[k] for k in api_fields}
        response = test_client.post("/predict", json=payload)
        assert response.status_code == 200, f"Row {i} failed: {response.json()}"
        price = response.json()["predicted_price"]
        assert 10_000 < price < 10_000_000, f"Row {i}: price {price} out of plausible range"
