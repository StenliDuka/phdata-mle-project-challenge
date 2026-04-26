from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
import pandas as pd

router = APIRouter()


class HomeFeatures(BaseModel):
    bedrooms: int
    bathrooms: float
    sqft_living: float
    sqft_lot: float
    floors: float
    sqft_above: float
    sqft_basement: float
    zipcode: str


@router.get("/health")
async def health_check():
    """
    Health check endpoint for container orchestration.
    Returns 200 if API is ready to accept requests.
    """
    return {"status": "healthy"}


@router.post("/predict")
async def predict(request: Request, home_features: HomeFeatures):
    model = request.app.state.model
    model_features = request.app.state.model_features
    demographics = request.app.state.demographics

    input_data = pd.DataFrame([home_features.model_dump()])

    demographic_info = demographics[
        demographics["zipcode"] == home_features.zipcode
    ].drop(columns="zipcode").reset_index(drop=True)

    # Combine input data with demographic data
    input_data = pd.concat([input_data, demographic_info], axis=1)

    # Ensure the input data has the correct features
    input_data = input_data[model_features]

    # Make prediction
    prediction = model.predict(input_data)

    return {"predicted_price": prediction[0]}
