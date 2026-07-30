"""
api/main.py
===========
FastAPI Backend Serving Layer:
1. Startup lifespan connects to MLflow registry, loads 'Production' model ONCE.
2. /predict endpoint never loads models at request time — 503 if not ready.
3. Safely extracts fraud PROBABILITY across pyfunc / LightGBM / CatBoost / sklearn models.
4. FIX: is_fraud label + risk_level are now derived from the SAME single threshold
   (settings.DECISION_THRESHOLD / RISK_THRESHOLD_*), so there is no more contradiction
   between the returned label and the returned risk tier (old bug: label used an
   implicit 0.5 cutoff while risk_level used 0.70/0.35).
5. FIX: /health now returns HTTP 503 (not 200) when the model failed to load, so
   orchestrators (k8s readiness probes, load balancers) correctly stop routing traffic.
"""

import os
import sys
from contextlib import asynccontextmanager
from typing import Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, Response
from pydantic import BaseModel, Field, field_validator

import mlflow
import mlflow.pyfunc

from config import settings, get_logger

logger = get_logger("api")


class ModelService:
    """Model state ek jagah encapsulated — no global dict, testable, DI-friendly."""

    def __init__(self):
        self.pyfunc_model = None
        self.native_model = None  # underlying sklearn-API model agar mil jaye (predict_proba ke liye)
        self.model_uri_used: Optional[str] = None
        self.status: str = "uninitialized"

    def load(self):
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

        candidate_uris = [
            f"models:/{settings.MODEL_NAME}/Production",
            f"models:/{settings.MODEL_NAME}@Production",
            f"models:/{settings.MODEL_NAME}/1",
        ]

        for uri in candidate_uris:
            try:
                logger.info(f"Attempting to load model from URI: {uri}")
                loaded = mlflow.pyfunc.load_model(uri)
                self.pyfunc_model = loaded
                self.model_uri_used = uri
                logger.info(f"Successfully loaded model from {uri}")
                break
            except Exception as err:
                logger.warning(f"Failed loading {uri}: {err}")

        if self.pyfunc_model is None:
            self.status = "failed"
            raise RuntimeError(
                f"Could not load any 'Production' model for '{settings.MODEL_NAME}'. "
                "Run 'python src/train.py' first."
            )

        # Underlying native model unwrap karne ki koshish — predict_proba ke liye zyada reliable.
        try:
            impl = getattr(self.pyfunc_model, "_model_impl", None)
            if impl is not None:
                for attr in ("lgb_model", "cb_model", "sklearn_model", "python_model"):
                    candidate = getattr(impl, attr, None)
                    if candidate is not None and hasattr(candidate, "predict_proba"):
                        self.native_model = candidate
                        break
        except Exception as e:
            logger.warning(f"Could not unwrap native model for predict_proba: {e}")

        self.status = "loaded"

    def is_ready(self) -> bool:
        return self.pyfunc_model is not None and self.status == "loaded"

    def predict_proba(self, input_df: pd.DataFrame) -> float:
        """
        Returns ONLY the fraud probability (float in [0,1]).
        Thresholding into a label is deliberately NOT done here — it happens once,
        centrally, in the /predict route using settings.DECISION_THRESHOLD. Doing the
        thresholding in two places (here + route) was the root cause of the old bug.
        Extraction order: native predict_proba -> pyfunc predict_proba -> pyfunc predict.
        """
        if not self.is_ready():
            raise RuntimeError("Model not loaded")

        # 1. Native sklearn-API model (LightGBM/CatBoost/RandomForest) — most reliable
        if self.native_model is not None:
            try:
                proba_arr = self.native_model.predict_proba(input_df)
                return float(np.clip(proba_arr[0][1], 0.0, 1.0))
            except Exception as e:
                logger.warning(f"Native predict_proba failed: {e}")

        # 2. pyfunc model exposing predict_proba directly (rare but possible)
        if hasattr(self.pyfunc_model, "predict_proba"):
            try:
                proba_arr = self.pyfunc_model.predict_proba(input_df)
                return float(np.clip(np.asarray(proba_arr)[0][1], 0.0, 1.0))
            except Exception as e:
                logger.warning(f"pyfunc predict_proba failed: {e}")

        # 3. Fallback — pyfunc predict() ka raw output (label ya score ho sakta hai).
        raw_pred = self.pyfunc_model.predict(input_df)
        raw_val = float(np.asarray(raw_pred).ravel()[0])

        if 0.0 <= raw_val <= 1.0:
            # already looks like a probability/score
            return raw_val

        # hard label fallback — no real probability available, be explicit about it
        logger.warning(
            "Model only exposed a hard label with no probability estimate; "
            "returning 1.0/0.0 as a degenerate probability. Risk tiers will be less meaningful."
        )
        return 1.0 if int(round(raw_val)) == 1 else 0.0


model_service = ModelService()


def get_model_service() -> ModelService:
    return model_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Zero-Touch Fraud API Server")
    try:
        model_service.load()
    except Exception as e:
        logger.critical(f"Startup model load failed: {e}")
        # Server phir bhi start hoga taake /health failure state (503) dikha sake,
        # lekin /predict 503 dega jab tak model load na ho.
    yield
    logger.info("Shutting down Fraud API Server")


app = FastAPI(
    title="Zero-Touch Automated Fraud Detection API",
    description="Real-time fraud scoring powered by MLflow & FastAPI",
    version="1.2.0",
    lifespan=lifespan,
)


class TransactionInput(BaseModel):
    amount: float = Field(..., gt=0, lt=1_000_000, description="Transaction amount in USD, must be positive")
    location_distance: float = Field(..., ge=0, le=20_000, description="Distance from home address (km)")
    time_of_day: float = Field(..., ge=0.0, lt=24.0, description="Hour of transaction (0.00-23.99)")
    user_age: int = Field(..., ge=13, le=120, description="Customer age in years")
    device_trust_score: float = Field(..., ge=0.0, le=1.0, description="0=untrusted, 1=trusted")
    transaction_velocity: int = Field(..., ge=1, le=500, description="Transactions in past 24h")

    @field_validator("amount", "location_distance", "time_of_day", "device_trust_score")
    @classmethod
    def must_be_finite(cls, v: float) -> float:
        if not np.isfinite(v):
            raise ValueError("Value cannot be NaN or Infinity")
        return v


class PredictionOutput(BaseModel):
    is_fraud: int
    fraud_probability: float
    status: str
    risk_level: str
    model_source: str
    decision_threshold: float


@app.get("/health")
def health_check(response: Response, service: ModelService = Depends(get_model_service)):
    ready = service.is_ready()
    if not ready:
        # FIX: was always 200, even on load failure -> orchestrators kept routing
        # traffic to a backend that would 503 on every /predict call.
        response.status_code = 503
    return {
        "status": "online" if ready else "unavailable",
        "model_status": service.status,
        "loaded_model_uri": service.model_uri_used,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict_fraud(
    transaction: TransactionInput,
    service: ModelService = Depends(get_model_service),
):
    if not service.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Production model is not loaded. Run 'python src/train.py' then restart the API.",
        )

    input_df = pd.DataFrame([transaction.model_dump()])

    try:
        fraud_proba = round(service.predict_proba(input_df), 4)
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    # SINGLE place where thresholding happens now.
    if fraud_proba >= settings.RISK_THRESHOLD_HIGH:
        risk_level, status_text, is_fraud_label = "HIGH", "FRAUD DETECTED", 1
    elif fraud_proba >= settings.RISK_THRESHOLD_MEDIUM:
        risk_level, status_text, is_fraud_label = "MEDIUM", "SUSPICIOUS", 0
    else:
        risk_level, status_text, is_fraud_label = "LOW", "SAFE TRANSACTION", 0

    return PredictionOutput(
        is_fraud=is_fraud_label,
        fraud_probability=fraud_proba,
        status=status_text,
        risk_level=risk_level,
        model_source=service.model_uri_used or "Local Registry",
        decision_threshold=settings.RISK_THRESHOLD_HIGH,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=settings.API_HOST, port=settings.API_PORT, reload=True)
