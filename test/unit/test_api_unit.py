import pytest


def test_health_endpoint(test_client):
    """Test the /health endpoint returns correct status."""
    response = test_client.get("/health")
    assert response.status_code == 200
    response_data = response.json()
    assert "status" in response_data
    assert response_data["status"] == "healthy"


def test_predict_endpoint_valid_input(test_client, sample_home_features):
    """Test the /predict endpoint with valid input."""
    response = test_client.post("/predict", json=sample_home_features)
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert isinstance(response_data["predicted_price"], float)


def test_predict_endpoint_with_nulls(test_client, sample_home_features_with_nulls):
    """Test that missing fields are imputed and a valid prediction is returned."""
    response = test_client.post("/predict", json=sample_home_features_with_nulls)
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert response_data["predicted_price"] > 0


def test_predict_endpoint_only_zipcode(test_client):
    """Test that a request with only zipcode (all features null) returns a valid prediction."""
    response = test_client.post("/predict", json={"zipcode": "98042"})
    assert response.status_code == 200
    assert response.json()["predicted_price"] > 0


def test_predict_endpoint_missing_zipcode(test_client):
    """Test that omitting zipcode returns a 422 validation error."""
    response = test_client.post("/predict", json={"bedrooms": 3, "sqft_living": 1500.0})
    assert response.status_code == 422
