import pytest
from hypothesis import given, settings, HealthCheck, strategies as st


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


def optional(max_value):
    return st.one_of(st.none(), st.floats(min_value=0, max_value=max_value, allow_nan=False, allow_infinity=False))


@pytest.mark.unit
@given(
    bedrooms=optional(20),
    bathrooms=optional(10),
    sqft_living=optional(15000),
    sqft_lot=optional(500000),
    floors=optional(5),
    sqft_above=optional(15000),
    sqft_basement=optional(5000),
)
@settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_predict_never_crashes(test_client, bedrooms, bathrooms, sqft_living,
                               sqft_lot, floors, sqft_above, sqft_basement):
    """Property-based test: valid or null inputs should never cause a 500."""
    payload = {
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "sqft_above": sqft_above,
        "sqft_basement": sqft_basement,
        "zipcode": "98042",
    }
    response = test_client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_price"] > 0
