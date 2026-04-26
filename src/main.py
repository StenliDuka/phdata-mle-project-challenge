from contextlib import asynccontextmanager
import json
import pickle
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.endpoints import router as api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open("model/model.pkl", "rb") as f:
        app.state.model = pickle.load(f)
    with open("model/model_features.json") as f:
        app.state.model_features = json.load(f)
    app.state.demographics = pd.read_csv("data/zipcode_demographics.csv", dtype={"zipcode": str})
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