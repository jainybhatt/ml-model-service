# ML Model Service

A production-style multi-model serving API built with FastAPI and Docker.

## Models

| Model | Type | Endpoint | Batch Endpoint | Description |
|-------|------|----------|----------------|-------------|
| Iris Classifier | Classification | `POST /predict/iris` | `POST /predict/iris/batch` | Predicts iris species from flower measurements |
| Housing Regressor | Regression | `POST /predict/housing` | `POST /predict/housing/batch` | Predicts California house prices from census features |

## Quick Start

### 1. Set up environment variables

```bash
cp .env.example .env
# Edit .env and set your API_KEY
```

### 2. Run with Docker Compose (recommended)

```bash
docker-compose up --build -d
```

API is available at `http://localhost:8000`

### 3. Without Docker

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Authentication

Prediction endpoints require an API key via the `X-API-Key` header. Health and model info endpoints are public.

```bash
curl -X POST http://localhost:8000/predict/iris \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key-here" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

## API Endpoints

### General (no auth)
- `GET /health` — Health check + loaded model count
- `GET /models` — List all available models
- `GET /models/{name}` — Get model metadata
- `GET /docs` — Interactive Swagger documentation

### Single Predictions (auth required)

**Iris Classifier:**
```bash
curl -X POST http://localhost:8000/predict/iris \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

**Housing Regressor:**
```bash
curl -X POST http://localhost:8000/predict/housing \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{"MedInc": 8.32, "HouseAge": 41.0, "AveRooms": 6.98, "AveBedrms": 1.02, "Population": 322.0, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23}'
```

### Batch Predictions (auth required)

Send up to 100 samples per request:
```bash
curl -X POST http://localhost:8000/predict/iris/batch \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{"samples": [{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}, {"sepal_length": 6.2, "sepal_width": 2.9, "petal_length": 4.3, "petal_width": 1.3}]}'
```

## Testing

Start the server, then run:
```bash
python -m pytest tests/ -v
```

## Project Structure

```
ml-model-service/
├── app/
│   ├── main.py              # FastAPI app + endpoints
│   ├── config.py            # Settings from .env
│   ├── model_registry.py    # Model loading + management
│   └── schemas/             # Pydantic input/output models
├── models/                  # Trained model artifacts (.pkl)
├── tests/                   # API tests
├── .env.example             # Environment variable template
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Tech Stack
- **Framework:** FastAPI + Uvicorn
- **ML:** scikit-learn (pipelines with StandardScaler)
- **Validation:** Pydantic v2 + pydantic-settings
- **Auth:** API key via X-API-Key header
- **Containerization:** Docker + Docker Compose
- **Testing:** pytest

## What This Demonstrates
- Model serving via REST API with typed schemas
- Multi-model architecture with a model registry
- Single and batch prediction endpoints
- API key authentication
- CORS middleware for frontend integration
- Input validation with range checks and cross-field rules
- Environment-based configuration (no hardcoded secrets)
- Request logging with response time tracking
- Docker containerization with health checks
- Proper project structure for maintainability