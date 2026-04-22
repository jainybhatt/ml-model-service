from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from fastapi.responses import JSONResponse
import numpy as np
import logging
import time

from app.config import settings
from app.model_registry import ModelRegistry
from app.schemas.iris import IrisInput, IrisOutput, SPECIES_MAP
from app.schemas.housing import HousingInput, HousingOutput

# ──────────────────────────────────────
# Logging (level from config)
# ──────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("ml-service")

# ──────────────────────────────────────
# API Key auth (key from config, not hardcoded)
# ──────────────────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key is None:
        raise HTTPException(status_code=401, detail="Missing API key.")
    if api_key != settings.api_key:
        raise HTTPException(status_code=403, detail="Invalid API key.")
    return api_key

# ──────────────────────────────────────
# Registry (model dir from config)
# ──────────────────────────────────────
registry = ModelRegistry(models_dir=settings.model_dir)
registry.load("iris-classifier", "iris_classifier.pkl", "classifier", settings.app_version)
registry.load("housing-regressor", "housing_regressor.pkl", "regressor", settings.app_version)

# ──────────────────────────────────────
# App
# ──────────────────────────────────────
app = FastAPI(
    title="ML Model Service",
    description="Production-style multi-model serving API",
    version=settings.app_version
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start_time) * 1000
    logger.info(f"{request.method} {request.url.path} → {response.status_code} ({duration_ms:.1f}ms)")
    response.headers["X-Process-Time-Ms"] = f"{duration_ms:.1f}"
    return response

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url.path}: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "detail": "An unexpected error occurred."}
    )

# ──────────────────────────────────────
# General (no auth required)
# ──────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "healthy", "models_loaded": len(registry.list_models()), "version": settings.app_version}

@app.get("/models")
def list_models():
    return {"models": registry.list_models()}

@app.get("/models/{model_name}")
def get_model_info(model_name: str):
    try:
        return registry.info(model_name)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

# ──────────────────────────────────────
# Iris (auth required)
# ──────────────────────────────────────
@app.post("/predict/iris", response_model=IrisOutput)
def predict_iris(input_data: IrisInput, api_key: str = Security(verify_api_key)):
    model = registry.get("iris-classifier")
    meta = registry.info("iris-classifier")
    features = np.array([[
        input_data.sepal_length, input_data.sepal_width,
        input_data.petal_length, input_data.petal_width
    ]])
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    return IrisOutput(
        prediction=prediction,
        species=SPECIES_MAP[prediction],
        probabilities={SPECIES_MAP[i]: round(float(p), 4) for i, p in enumerate(probabilities)},
        version=meta["version"]
    )

# ──────────────────────────────────────
# Housing (auth required)
# ──────────────────────────────────────
@app.post("/predict/housing", response_model=HousingOutput)
def predict_housing(input_data: HousingInput, api_key: str = Security(verify_api_key)):
    model = registry.get("housing-regressor")
    meta = registry.info("housing-regressor")
    features = np.array([[
        input_data.MedInc, input_data.HouseAge, input_data.AveRooms,
        input_data.AveBedrms, input_data.Population, input_data.AveOccup,
        input_data.Latitude, input_data.Longitude
    ]])
    prediction = max(float(model.predict(features)[0]), 0.0)
    return HousingOutput(
        predicted_price=round(prediction, 4),
        predicted_price_formatted=f"${prediction * 100000:,.0f}",
        version=meta["version"]
    )