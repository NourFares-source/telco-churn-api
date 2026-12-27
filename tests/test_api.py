from fastapi.testclient import TestClient

from app.main import app


def test_health_ok(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["schema_features_count"] == 19


def test_predict_coerces_blank_total_charges_and_normalizes_flags(
    client: TestClient, sample_payload: dict
):
    res = client.post("/predict", json=sample_payload)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["predicted_churn"], bool)
    assert body["risk_tier"] in {"low", "medium", "high"}
    assert body["threshold_used"] == 0.5


def test_predict_threshold_override_and_unseen_category(
    client: TestClient, sample_payload: dict
):
    payload = dict(sample_payload)
    payload["Contract"] = "Brand-new-promo"
    payload["threshold"] = 0.99

    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["threshold_used"] == 0.99
    assert body["unseen_categories"].get("Contract") == "Brand-new-promo"


def test_predict_rejects_invalid_threshold(client: TestClient, sample_payload: dict):
    payload = dict(sample_payload, threshold=1.5)
    res = client.post("/predict", json=payload)
    assert res.status_code == 422


def test_predict_missing_artifact_returns_503(monkeypatch, tmp_path, sample_payload: dict):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    monkeypatch.setenv("SCHEMA_PATH", str(tmp_path / "missing_schema.json"))
    if hasattr(app.state, "predictor"):
        delattr(app.state, "predictor")

    with TestClient(app) as degraded_client:
        health = degraded_client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False

        res = degraded_client.post("/predict", json=sample_payload)
        assert res.status_code == 503