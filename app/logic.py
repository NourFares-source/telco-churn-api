import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.schemas import ChurnPredictionRequest, ChurnPredictionResponse


def _classify_risk_tier(probability: float) -> str:
    if probability >= 0.70:
        return "high"
    if probability >= 0.40:
        return "medium"
    return "low"


class ChurnPredictor:
    """Loads the exported scikit-learn pipeline and schema for inference."""

    def __init__(
        self,
        model_path: str | Path = "artifacts/churn_pipeline.joblib",
        schema_path: str | Path = "artifacts/feature_schema.json",
        model_name: str = "telco-churn-classifier",
        default_threshold: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path)
        self.schema_path = Path(schema_path)
        self.model_name = model_name
        self.default_threshold = float(default_threshold)

        self.pipeline: Any | None = None
        self.schema: dict[str, Any] = {}
        self.numeric_features: list[str] = []
        self.categorical_features: list[str] = []
        self.allowed_categories: dict[str, list[str]] = {}
        self.sklearn_version: str | None = None

        self.load()

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def schema_features_count(self) -> int:
        return len(self.numeric_features) + len(self.categorical_features)

    def load(self) -> None:
        """Load schema metadata (if present) and the serialized joblib pipeline."""
        if self.schema_path.exists():
            self.schema = json.loads(self.schema_path.read_text(encoding="utf-8"))
            self.numeric_features = list(self.schema.get("numeric_features", []))
            self.categorical_features = list(self.schema.get("categorical_features", []))
            self.allowed_categories = dict(self.schema.get("allowed_categories", {}))
            self.sklearn_version = self.schema.get("sklearn_version")
            self.model_name = self.schema.get("model_name", self.model_name)

            recommended = self.schema.get("recommended_threshold")
            if isinstance(recommended, (int, float)) and 0.0 < float(recommended) < 1.0:
                self.default_threshold = float(recommended)

        if self.model_path.exists():
            self.pipeline = joblib.load(self.model_path)
        else:
            self.pipeline = None

    def _find_unseen_categories(self, payload: dict[str, Any]) -> dict[str, str]:
        unseen: dict[str, str] = {}
        for col in self.categorical_features:
            allowed = self.allowed_categories.get(col)
            if not allowed:
                continue
            raw_val = payload.get(col)
            if raw_val is None:
                continue
            val_str = str(raw_val)
            if val_str not in allowed:
                unseen[col] = val_str
        return unseen

    def _to_dataframe(self, payload: dict[str, Any]) -> pd.DataFrame:
        feature_cols = self.numeric_features + self.categorical_features
        if not feature_cols:
            # Fallback if schema JSON wasn't present
            row = {k: v for k, v in payload.items() if k != "threshold"}
            return pd.DataFrame([row])

        row = {col: payload.get(col) for col in feature_cols}
        return pd.DataFrame([row])

    def predict(self, request: ChurnPredictionRequest) -> ChurnPredictionResponse:
        if not self.is_loaded or self.pipeline is None:
            raise RuntimeError(f"Model artifact not loaded from {self.model_path}")

        payload = request.model_dump()
        threshold = (
            float(request.threshold)
            if request.threshold is not None
            else self.default_threshold
        )
        unseen = self._find_unseen_categories(payload)
        frame = self._to_dataframe(payload)

        # Ensure predict_proba returns a finite probability in [0, 1]
        raw_prob = float(self.pipeline.predict_proba(frame)[0, 1])
        if not math.isfinite(raw_prob):
            raise ValueError("Model returned a non-finite churn probability.")
        prob = max(0.0, min(1.0, raw_prob))

        return ChurnPredictionResponse(
            churn_probability=round(prob, 4),
            predicted_churn=prob >= threshold,
            risk_tier=_classify_risk_tier(prob),
            threshold_used=round(threshold, 3),
            model_name=self.model_name,
            sklearn_version=self.sklearn_version,
            unseen_categories=unseen,
        )