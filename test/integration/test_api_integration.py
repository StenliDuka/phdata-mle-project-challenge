import csv
import time
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[2] / "src" / "data"


@pytest.mark.integration
def test_predict_endpoint_integration(http_client, sample_home_features):
    """Test the /predict endpoint via HTTP using httpx client."""
    response = http_client.post("/predict", json=sample_home_features)
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert isinstance(response_data["predicted_price"], float)
    assert response_data["predicted_price"] > 0


@pytest.mark.integration
def test_health_endpoint_integration(http_client):
    """Test the /health endpoint via HTTP using httpx client."""
    response = http_client.get("/health")
    assert response.status_code == 200
    response_data = response.json()
    assert "status" in response_data
    assert response_data["status"] == "healthy"


@pytest.mark.integration
def test_predict_response_time(http_client, sample_home_features):
    """Test that consecutive predictions are fast, confirming resources are preloaded."""
    # Warm-up request
    http_client.post("/predict", json=sample_home_features)

    n = 20
    start = time.perf_counter()
    for _ in range(n):
        response = http_client.post("/predict", json=sample_home_features)
        assert response.status_code == 200
    elapsed = time.perf_counter() - start

    avg_ms = (elapsed / n) * 1000
    assert avg_ms < 100, f"Average response time {avg_ms:.1f}ms exceeds 100ms threshold"


@pytest.mark.integration
def test_predict_future_unseen_examples(http_client):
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
        response = http_client.post("/predict", json=payload)
        assert response.status_code == 200, f"Row {i} failed: {response.json()}"
        price = response.json()["predicted_price"]
        assert 10_000 < price < 10_000_000, f"Row {i}: price {price} out of plausible range"
