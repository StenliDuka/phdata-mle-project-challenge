from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, field_validator
from typing import Optional
import logging
import pandas as pd

logger = logging.getLogger(__name__)
router = APIRouter()

IMPUTER_FEATURES = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "sqft_above", "sqft_basement"]


class PredictionResponse(BaseModel):
    predicted_price: float


class HomeFeatures(BaseModel):
    bedrooms: Optional[float] = None
    bathrooms: Optional[float] = None
    sqft_living: Optional[float] = None
    sqft_lot: Optional[float] = None
    floors: Optional[float] = None
    sqft_above: Optional[float] = None
    sqft_basement: Optional[float] = None
    zipcode: str

    @field_validator("zipcode")
    @classmethod
    def zipcode_must_be_five_digits(cls, v: str) -> str:
        if not v.isdigit() or len(v) != 5:
            raise ValueError("zipcode must be a 5-digit string")
        return v

    @field_validator("bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "sqft_above", "sqft_basement")
    @classmethod
    def must_be_non_negative(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and v < 0:
            raise ValueError("value must be non-negative")
        return v


@router.get("/health")
async def health_check():
    """
    Health check endpoint for container orchestration.
    Returns 200 if API is ready to accept requests.
    """
    return {"status": "healthy"}


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, home_features: HomeFeatures):
    model = request.app.state.model
    model_features = request.app.state.model_features
    demographics = request.app.state.demographics

    data = home_features.model_dump()
    input_data = pd.DataFrame([data])

    missing_fields = [f for f, v in data.items() if v is None and f != "zipcode"]
    if missing_fields:
        logger.info("Imputing missing fields for zipcode %s: %s", home_features.zipcode, missing_fields)

    # Impute missing house feature values using KNN
    input_data[IMPUTER_FEATURES] = request.app.state.imputer.transform(
        input_data[IMPUTER_FEATURES]
    )

    demographic_info = demographics[
        demographics["zipcode"] == home_features.zipcode
    ].drop(columns="zipcode").reset_index(drop=True)

    if demographic_info.empty:
        logger.warning("Zipcode not found: %s", home_features.zipcode)
        raise HTTPException(status_code=404, detail=f"Zipcode {home_features.zipcode} not found")

    # Combine input data with demographic data
    input_data = pd.concat([input_data, demographic_info], axis=1)

    # Ensure the input data has the correct features
    input_data = input_data[model_features]

    # Make prediction
    prediction = model.predict(input_data)
    logger.info("Predicted price for zipcode %s: %.2f", home_features.zipcode, prediction[0])

    return {"predicted_price": prediction[0]}
