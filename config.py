"""
config.py
=========
Single source of truth for the Zero-Touch Fraud Detection Pipeline.
Har jagah duplicate constants (MODEL_NAME, DB_PATH, URLs, THRESHOLDS) yahan se aate hain.
Sab env vars se override ho sakte hain — koi hardcoding nahi.

FIX (was a bug): pehle main.py mein is_fraud label 0.5 default cutoff se aata tha,
jabke risk_level 0.70/0.35 use karta tha, aur frontend HIGH-RISK banner is_fraud==1 OR
proba>0.70 pe chalata tha. Teeno jagah alag thresholds the -> ek hi transaction ke liye
contradictory verdicts possible the. Ab EK hi jagah (yahan) se sab thresholds aate hain.
"""
import os
import logging


class Settings:
    # MLflow
    MODEL_NAME: str = os.getenv("MODEL_NAME", "Fraud_Detector")
    EXPERIMENT_NAME: str = os.getenv("EXPERIMENT_NAME", "Zero_Touch_Fraud_Detection")
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

    # API
    API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    API_BASE_URL: str = os.getenv("API_BASE_URL", f"http://{API_HOST}:{API_PORT}")

    # Frontend
    FRONTEND_HOST: str = os.getenv("FRONTEND_HOST", "127.0.0.1")
    FRONTEND_PORT: int = int(os.getenv("FRONTEND_PORT", "7860"))

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "pipeline.log")

    # Data
    DATA_PATH: str = os.getenv("DATA_PATH", os.path.join("data", "raw", "fraud_data.csv"))

    # --- Decision thresholds: ONE place, used by train.py (calibration/reporting),
    # api/main.py (label + risk_level), and frontend/app.py (display only, reads API output).
    # These should be tuned on a held-out, non-SMOTE validation set via a
    # precision-recall curve for the actual business cost of FN vs FP — not guessed.
    RISK_THRESHOLD_HIGH: float = float(os.getenv("RISK_THRESHOLD_HIGH", "0.70"))
    RISK_THRESHOLD_MEDIUM: float = float(os.getenv("RISK_THRESHOLD_MEDIUM", "0.35"))
    # is_fraud label is now tied to the HIGH threshold, NOT a silent 0.5 model default.
    DECISION_THRESHOLD: float = float(os.getenv("DECISION_THRESHOLD", str(RISK_THRESHOLD_HIGH)))

    # --- Calibration ---
    # SMOTE-balanced training data means raw predict_proba output is calibrated to an
    # artificial ~50/50 class prior, not the real ~5% fraud base rate. Isotonic
    # regression fit on the untouched validation fold corrects this. See
    # src/model_wrapper.py for why isotonic (non-parametric) was chosen over Platt
    # scaling (sigmoid) for tree-ensemble outputs.
    CALIBRATION_METHOD: str = os.getenv("CALIBRATION_METHOD", "isotonic")

    # --- Champion/Challenger promotion gate ---
    # A new "champion" candidate is only promoted to Production if it beats the
    # CURRENT Production model by at least this much on BOTH metrics below, on the
    # same untouched test fold. Prevents "Zero-Touch" from blindly overwriting a
    # perfectly good production model with a marginally different (or worse, just
    # noisier) one — random_state noise on ~80 test-fold fraud samples is otherwise
    # easily mistaken for real improvement.
    PROMOTION_MIN_F1_IMPROVEMENT: float = float(os.getenv("PROMOTION_MIN_F1_IMPROVEMENT", "0.01"))
    PROMOTION_MIN_AUC_IMPROVEMENT: float = float(os.getenv("PROMOTION_MIN_AUC_IMPROVEMENT", "0.005"))
    # If True, a challenger that regresses on one metric can still be promoted as long
    # as the OTHER metric improves enough to cover it net. If False (default), the
    # challenger must not regress on either metric at all.
    ALLOW_PARTIAL_METRIC_REGRESSION: bool = os.getenv("ALLOW_PARTIAL_METRIC_REGRESSION", "false").lower() == "true"


settings = Settings()


def get_logger(name: str) -> logging.Logger:
    """Structured logger factory. print() ki jagah har module ye use karega."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(settings.LOG_LEVEL)
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)

        try:
            fh = logging.FileHandler(settings.LOG_FILE, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except OSError:
            # disk write-protected ho ya permission issue -> file logging skip, stream chalta rahega
            pass

        logger.propagate = False
    return logger
