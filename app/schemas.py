from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _normalize_yes_no(value: str, field_name: str) -> str:
    cleaned = value.strip()
    lowered = cleaned.lower()
    if lowered in {"yes", "no"}:
        return "Yes" if lowered == "yes" else "No"
    raise ValueError(f"{field_name} must be 'Yes' or 'No'")


class ChurnPredictionRequest(BaseModel):
    """Input payload for POST /predict (customerID excluded)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    gender: str = Field(..., min_length=1, examples=["Female"])
    SeniorCitizen: int = Field(0, ge=0, le=1, examples=[0])
    Partner: str = Field(..., min_length=1, examples=["Yes"])
    Dependents: str = Field(..., min_length=1, examples=["No"])
    tenure: int = Field(..., ge=0, le=120, examples=[12])
    PhoneService: str = Field(..., min_length=1, examples=["Yes"])
    MultipleLines: str = Field(..., min_length=1, examples=["No"])
    InternetService: str = Field(..., min_length=1, examples=["Fiber optic"])
    OnlineSecurity: str = Field(..., min_length=1, examples=["No"])
    OnlineBackup: str = Field(..., min_length=1, examples=["Yes"])
    DeviceProtection: str = Field(..., min_length=1, examples=["No"])
    TechSupport: str = Field(..., min_length=1, examples=["No"])
    StreamingTV: str = Field(..., min_length=1, examples=["Yes"])
    StreamingMovies: str = Field(..., min_length=1, examples=["No"])
    Contract: str = Field(..., min_length=1, examples=["Month-to-month"])
    PaperlessBilling: str = Field(..., min_length=1, examples=["Yes"])
    PaymentMethod: str = Field(..., min_length=1, examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0.0, le=10000.0, examples=[79.85])
    TotalCharges: float | None = Field(
        default=None,
        ge=0.0,
        le=1000000.0,
        examples=[958.2],
        description="Optional; blank or null values are median-imputed in the pipeline.",
    )
    threshold: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        examples=[0.5],
        description="Optional per-request decision threshold override in (0, 1).",
    )

    @field_validator("Partner", "Dependents", "PhoneService", "PaperlessBilling")
    @classmethod
    def validate_binary_flags(cls, value: str, info) -> str:
        return _normalize_yes_no(value, info.field_name)

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def parse_total_charges(cls, value):
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "" or stripped.lower() in {"na", "n/a", "null", "none"}:
                return None
            return float(stripped)
        return value


class ChurnPredictionResponse(BaseModel):
    """Response payload for POST /predict."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_churn: bool
    risk_tier: Literal["low", "medium", "high"]
    threshold_used: float = Field(..., gt=0.0, lt=1.0)
    model_name: str
    sklearn_version: str | None = None
    unseen_categories: dict[str, str] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str
    default_threshold: float = Field(..., gt=0.0, lt=1.0)
    sklearn_version: str | None = None
    schema_features_count: int = 0