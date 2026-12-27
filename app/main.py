import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app.logic import ChurnPredictor
from app.schemas import ChurnPredictionRequest, ChurnPredictionResponse, HealthResponse

load_dotenv()


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv(
        "ALLOWED_ORIGINS",
        "http://127.0.0.1:5500,http://localhost:5500,https://NourFares-source.github.io",
    )
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


def _parse_default_threshold() -> float:
    raw = os.getenv("DEFAULT_THRESHOLD", "0.5")
    try:
        value = float(raw)
    except ValueError:
        return 0.5
    if 0.0 < value < 1.0:
        return value
    return 0.5


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv("MODEL_PATH", "artifacts/churn_pipeline.joblib")
    schema_path = os.getenv("SCHEMA_PATH", "artifacts/feature_schema.json")
    model_name = os.getenv("MODEL_NAME", "telco-churn-classifier")
    default_threshold = _parse_default_threshold()

    app.state.predictor = ChurnPredictor(
        model_path=model_path,
        schema_path=schema_path,
        model_name=model_name,
        default_threshold=default_threshold,
    )
    yield


app = FastAPI(
    title="Telco Customer Churn API",
    version="1.0.0",
    description="FastAPI inference service for predicting Telco customer churn probabilities.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _get_predictor(request: Request) -> ChurnPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        predictor = ChurnPredictor(
            model_path=os.getenv("MODEL_PATH", "artifacts/churn_pipeline.joblib"),
            schema_path=os.getenv("SCHEMA_PATH", "artifacts/feature_schema.json"),
            model_name=os.getenv("MODEL_NAME", "telco-churn-classifier"),
            default_threshold=_parse_default_threshold(),
        )
        request.app.state.predictor = predictor
    return predictor


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor = _get_predictor(request)
    loaded = predictor.is_loaded
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_name=predictor.model_name,
        default_threshold=round(predictor.default_threshold, 3),
        sklearn_version=predictor.sklearn_version,
        schema_features_count=predictor.schema_features_count,
    )


@app.post("/predict", response_model=ChurnPredictionResponse)
def predict(payload: ChurnPredictionRequest, request: Request) -> ChurnPredictionResponse:
    predictor = _get_predictor(request)

    if not predictor.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact unavailable at '{predictor.model_path}'.",
        )

    try:
        return predictor.predict(payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc