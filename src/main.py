from contextlib import asynccontextmanager
from pathlib import Path
import json
import pickle
import pandas as pd
from sklearn.impute import KNNImputer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.endpoints import router as api_router

BASE_DIR = Path(__file__).parent
IMPUTER_FEATURES = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "sqft_above", "sqft_basement"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(BASE_DIR / "model/model.pkl", "rb") as f:
        app.state.model = pickle.load(f)
    with open(BASE_DIR / "model/model_features.json") as f:
        app.state.model_features = json.load(f)
    app.state.demographics = pd.read_csv(BASE_DIR / "data/zipcode_demographics.csv", dtype={"zipcode": str})

    training_data = pd.read_csv(BASE_DIR / "data/kc_house_data.csv")
    imputer = KNNImputer(n_neighbors=5, weights="distance")
    imputer.fit(training_data[IMPUTER_FEATURES])
    app.state.imputer = imputer
    app.state.imputer_features = IMPUTER_FEATURES

    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)