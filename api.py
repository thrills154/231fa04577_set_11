"""Task 4 - FastAPI serving.  Run:  uvicorn api:app --port 8000"""
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from slapipe import config as C
from slapipe.model_io import load_model

app = FastAPI(title="Payment Gateway SLA-Breach Predictor", version="1.0.0")
_state = {}


def _get():
    if "model" not in _state:
        _state["model"], _state["source"] = load_model()
    return _state["model"], _state["source"]


class GatewayRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requests_per_second: float = Field(..., ge=0, description="must not be negative")
    cpu_utilization: float = Field(..., ge=10, le=100, description="10-100 %")
    pending_requests: float = Field(..., ge=0)
    upstream_latency: float = Field(..., ge=0, description="ms")
    retry_rate: float = Field(..., ge=0, le=100, description="%")
    active_instances: float = Field(..., ge=1)
    cache_hit_rate: float = Field(..., ge=0, le=100, description="%")
    promotion_active: int = Field(..., ge=0, le=1)


@app.get("/health")
def health():
    try:
        _, src = _get()
        return {"status": "ok", "model_loaded": True, "model_source": src}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"model not available: {exc}")


@app.post("/predict")
def predict(rec: GatewayRecord):
    model, _ = _get()
    X = pd.DataFrame([rec.model_dump()])[C.RAW_FEATURES]
    pred = int(model.predict(X)[0])
    out = {"prediction": pred, "result": C.LABELS[pred]}
    if hasattr(model, "predict_proba"):
        out["breach_probability"] = round(float(model.predict_proba(X)[0, 1]), 4)
    return out
