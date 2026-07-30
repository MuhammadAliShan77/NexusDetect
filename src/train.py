"""
src/train.py
============
Core MLOps training pipeline.

Pipeline stages:
1. Load raw dataset.
2. Three-way split: train / validation / test.
3. SMOTE for class imbalance — applied ONLY to the training fold.
4. MLflow experiment tracking.
5. Train LightGBM & CatBoost (RandomForest fallback).
6. Select challenger model by F1 on the VALIDATION fold (never test).
7. NEW — Calibrate the challenger's probabilities with isotonic regression fit
   on the VALIDATION fold (real class distribution, untouched by SMOTE), then
   wrap base_model + calibrator into one servable object (src/model_wrapper.py).
8. Report FINAL metrics — pre- and post-calibration — on the untouched TEST
   fold, exactly once.
9. NEW — Champion/Challenger gate: compare the challenger's test metrics
   against the CURRENT Production model's test metrics (evaluated on the same
   test fold, this run). Promote only if the challenger clears the configured
   improvement margins in config.settings. Otherwise the run is logged and
   registered as a new (non-Production) model version, and the pipeline exits
   cleanly WITHOUT touching the live alias/stage — "Zero-Touch" no longer means
   "zero oversight."
10. NEW — Reliability (calibration) curve + Brier score logged as MLflow
    artifacts, with an explicit signature + input_example on every logged
    model so downstream loads don't emit MLflow schema-inference warnings.

NOTE on class imbalance / calibration: SMOTE-balanced training data shifts
predicted probabilities away from the true ~5% base rate. This script does not
silently pretend that's fine — every metric reported for the TEST fold now
comes from CALIBRATED probabilities, and the calibration step itself is fit
only on VALIDATION (never train, never test), so there is no leakage in either
direction.

NOTE on model serialization (2026-07-27 fix): mlflow.sklearn.log_model()
defaults to "skops" serialization, which refuses to (de)serialize custom /
third-party classes it doesn't explicitly trust — this pipeline logs a custom
CalibratedFraudModel wrapper around a CatBoostClassifier, neither of which are
in skops' trusted-type allowlist, so the default save crashed with
UntrustedTypesFoundException. Switched to cloudpickle serialization instead,
which pickles the object directly (no allowlist) and matches how the model is
loaded back elsewhere in this file via mlflow.pyfunc.load_model — no extra
trust-list needs to be kept in sync between training and serving.
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tempfile

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless — no display backend needed in CI / containers
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve, brier_score_loss,
)
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTE

import lightgbm as lgb
try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    from sklearn.ensemble import RandomForestClassifier
    CATBOOST_AVAILABLE = False

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature
from mlflow.exceptions import MlflowException

from config import settings, get_logger
from src.model_wrapper import CalibratedFraudModel, fit_isotonic_calibrator

logger = get_logger("train")


def load_data(file_path: str) -> tuple[pd.DataFrame, pd.Series]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset missing at '{file_path}'. Pehle 'python generate_dummy_data.py' chalao!"
        )
    logger.info(f"Loading dataset from {file_path}")
    df = pd.read_csv(file_path)
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]
    return X, y


def evaluate_model(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "brier_score": float(brier_score_loss(y_true, y_proba)),
    }


def best_f1_threshold(y_true, y_proba) -> tuple[float, float]:
    """Sweep the PR curve on REAL (non-SMOTE) data to find the F1-optimal
    threshold, instead of blindly trusting a 0.5 default that was only ever
    meaningful on SMOTE-balanced training data."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1s = np.divide(
        2 * precisions * recalls,
        precisions + recalls,
        out=np.zeros_like(precisions),
        where=(precisions + recalls) != 0,
    )
    if len(thresholds) == 0:
        return 0.5, 0.0
    best_idx = int(np.argmax(f1s[:-1]))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def log_reliability_diagram(y_true, y_proba_raw, y_proba_calibrated, run_tmp_dir: str) -> str:
    """Reliability diagram: predicted probability bucket vs. observed fraud
    frequency, raw model output vs. after isotonic calibration, both plotted
    against a perfect-calibration diagonal. Saved as an MLflow artifact image
    rather than just a metric, because miscalibration is fundamentally a
    SHAPE problem — a single scalar (Brier score) can hide it."""
    fig, ax = plt.subplots(figsize=(6, 6))

    frac_pos_raw, mean_pred_raw = calibration_curve(y_true, y_proba_raw, n_bins=10, strategy="quantile")
    frac_pos_cal, mean_pred_cal = calibration_curve(y_true, y_proba_calibrated, n_bins=10, strategy="quantile")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.plot(mean_pred_raw, frac_pos_raw, marker="o", label="Raw (pre-calibration)")
    ax.plot(mean_pred_cal, frac_pos_cal, marker="o", label="Calibrated (isotonic)")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraud frequency")
    ax.set_title("Reliability Diagram — Test Fold")
    ax.legend(loc="upper left")
    fig.tight_layout()

    path = os.path.join(run_tmp_dir, "reliability_diagram.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def get_current_production_metrics(client: MlflowClient, model_name: str, X_test, y_test):
    """Load whatever is CURRENTLY aliased/staged as Production (if anything)
    and score it on this run's test fold, so the promotion gate compares
    apples to apples — same data, same run.

    Returns None if no Production model exists yet (first-ever training run),
    in which case promotion proceeds unconditionally further down.
    """
    for uri in (f"models:/{model_name}/Production", f"models:/{model_name}@Production"):
        try:
            current = mlflow.pyfunc.load_model(uri)
        except (MlflowException, OSError, Exception) as e:
            logger.info(f"No existing Production model at '{uri}' ({type(e).__name__}) — treating as first deploy")
            continue

        try:
            preds = current.predict(X_test)
            preds_arr = np.asarray(preds)
            # pyfunc predict() for a classifier may return hard labels or a
            # probability column depending on how it was originally logged;
            # normalize defensively rather than assume.
            if preds_arr.ndim == 2 and preds_arr.shape[1] >= 2:
                proba = preds_arr[:, 1]
            else:
                proba = preds_arr.ravel().astype(float)
            pred_labels = (proba >= settings.RISK_THRESHOLD_HIGH).astype(int) if proba.max() <= 1.0 and proba.min() >= 0.0 else preds_arr.ravel().astype(int)
            metrics = evaluate_model(y_test, pred_labels, np.clip(proba, 0.0, 1.0))
            logger.info(f"Current Production model scored on THIS run's test fold: {metrics}")
            return metrics
        except Exception as e:
            logger.warning(f"Loaded Production model but could not score it ({e}) — treating as no valid baseline")
            return None

    return None


def promotion_decision(challenger_metrics: dict, champion_metrics: dict | None) -> tuple[bool, str]:
    """Returns (should_promote, reason). Pure function — no MLflow/IO — so the
    gate logic itself is easy to unit test independently of the pipeline.
    """
    if champion_metrics is None:
        return True, "No existing Production model — first deployment, promoting unconditionally."

    f1_delta = challenger_metrics["f1_score"] - champion_metrics["f1_score"]
    auc_delta = challenger_metrics["roc_auc"] - champion_metrics["roc_auc"]

    f1_ok = f1_delta >= settings.PROMOTION_MIN_F1_IMPROVEMENT
    auc_ok = auc_delta >= settings.PROMOTION_MIN_AUC_IMPROVEMENT

    if f1_ok and auc_ok:
        return True, (
            f"Challenger beats Production on both metrics "
            f"(ΔF1={f1_delta:+.4f} ≥ {settings.PROMOTION_MIN_F1_IMPROVEMENT}, "
            f"ΔAUC={auc_delta:+.4f} ≥ {settings.PROMOTION_MIN_AUC_IMPROVEMENT})."
        )

    if settings.ALLOW_PARTIAL_METRIC_REGRESSION and (f1_ok or auc_ok):
        return True, (
            f"Challenger regresses on one metric but improves the other enough "
            f"under ALLOW_PARTIAL_METRIC_REGRESSION (ΔF1={f1_delta:+.4f}, ΔAUC={auc_delta:+.4f})."
        )

    return False, (
        f"Challenger did NOT clear promotion thresholds "
        f"(ΔF1={f1_delta:+.4f}, need ≥{settings.PROMOTION_MIN_F1_IMPROVEMENT}; "
        f"ΔAUC={auc_delta:+.4f}, need ≥{settings.PROMOTION_MIN_AUC_IMPROVEMENT}). "
        f"Keeping current Production model."
    )


def register_only(client: MlflowClient, model_name: str, model_uri: str) -> str:
    """Register a model version WITHOUT touching Production alias/stage —
    used when the challenger loses the promotion gate. The version still
    exists in the registry (visible, auditable, deployable manually) but the
    live traffic keeps going to the previous champion."""
    try:
        model_version_info = mlflow.register_model(model_uri, model_name)
        logger.info(f"Registered '{model_name}' version {model_version_info.version} (NOT promoted)")
        return model_version_info.version
    except Exception as e:
        logger.critical(f"Model registration FAILED: {e}")
        raise SystemExit(1) from e


def register_and_promote(client: MlflowClient, model_name: str, model_uri: str) -> str:
    """Register + promote to Production (alias AND legacy stage, for
    compatibility with both MLflow's newer alias API and older stage-based
    deployments). Fails loud (SystemExit) rather than silently continuing."""
    try:
        model_version_info = mlflow.register_model(model_uri, model_name)
        version = model_version_info.version
        logger.info(f"Registered '{model_name}' version {version} in MLflow Registry")
    except Exception as e:
        logger.critical(f"Model registration FAILED: {e}")
        raise SystemExit(1) from e

    try:
        client.set_registered_model_alias(name=model_name, alias="Production", version=version)
        logger.info(f"Alias 'Production' assigned to version {version}")
    except Exception as e:
        logger.critical(f"Setting 'Production' alias FAILED for version {version}: {e}")
        raise SystemExit(1) from e

    try:
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Production",
            archive_existing_versions=True,
        )
        logger.info(f"Stage 'Production' assigned to version {version}")
    except Exception as e:
        logger.critical(f"Setting 'Production' stage FAILED for version {version}: {e}")
        raise SystemExit(1) from e

    return version


def train_pipeline():
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.EXPERIMENT_NAME)
    client = MlflowClient()

    logger.info(f"MLflow tracking initialized at: {settings.MLFLOW_TRACKING_URI}")

    X, y = load_data(settings.DATA_PATH)

    # --- Three-way split. Test is touched exactly twice, both at the very end:
    # once to score the challenger, once to score the current Production model —
    # both under the same run, neither used for any decision about model shape,
    # hyperparameters, or which base model "wins" pre-calibration.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.20, random_state=42, stratify=y_trainval
    )
    logger.info(
        f"Split sizes -> train={len(X_train)}, val={len(X_val)}, test={len(X_test)} "
        f"(test fraud={int(y_test.sum())}, val fraud={int(y_val.sum())})"
    )
    logger.info(f"Original training class breakdown: {dict(pd.Series(y_train).value_counts())}")

    logger.info("Applying SMOTE to TRAIN fold only (val/test remain untouched, real-world distribution)")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    logger.info(f"Balanced training class breakdown: {dict(pd.Series(y_train_res).value_counts())}")

    models_to_train = {}

    lgb_params = {
        "n_estimators": 150, "learning_rate": 0.05, "num_leaves": 31,
        "random_state": 42, "verbose": -1,
    }
    models_to_train["LightGBM"] = (lgb.LGBMClassifier(**lgb_params), lgb_params)

    if CATBOOST_AVAILABLE:
        cb_params = {"iterations": 150, "learning_rate": 0.05, "depth": 6, "random_seed": 42, "verbose": 0}
        models_to_train["CatBoost"] = (CatBoostClassifier(**cb_params), cb_params)
    else:
        logger.warning("CatBoost not available, falling back to RandomForest")
        rf_params = {"n_estimators": 100, "max_depth": 10, "random_state": 42}
        models_to_train["RandomForest"] = (RandomForestClassifier(**rf_params), rf_params)

    results = []
    input_example = X_val.head(3)

    for model_name, (model_obj, params) in models_to_train.items():
        with mlflow.start_run(run_name=f"Train_{model_name}") as run:
            logger.info(f"Training candidate model: {model_name}")
            model_obj.fit(X_train_res, y_train_res)

            # --- Model SELECTION happens on VALIDATION, never on test. ---
            # (Monotonic calibration, applied later, cannot change rank ordering,
            # so selecting pre-calibration here is equivalent to selecting
            # post-calibration — but calibration itself is only fit once, on the
            # single already-chosen challenger, not on every candidate.)
            y_val_raw_proba = model_obj.predict_proba(X_val)[:, 1]
            y_val_pred = (y_val_raw_proba >= 0.5).astype(int)
            val_metrics = evaluate_model(y_val, y_val_pred, y_val_raw_proba)
            opt_threshold, opt_val_f1 = best_f1_threshold(y_val, y_val_raw_proba)

            logger.info(
                f"{model_name} [VAL, pre-calibration] -> acc={val_metrics['accuracy']:.4f} "
                f"prec={val_metrics['precision']:.4f} rec={val_metrics['recall']:.4f} "
                f"f1={val_metrics['f1_score']:.4f} auc={val_metrics['roc_auc']:.4f} "
                f"brier={val_metrics['brier_score']:.4f} "
                f"(F1-optimal threshold={opt_threshold:.3f} -> f1={opt_val_f1:.4f})"
            )

            mlflow.log_params(params)
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
            mlflow.log_metric("val_f1_optimal_threshold", opt_threshold)

            results.append({
                "model_name": model_name,
                "val_f1_score": val_metrics["f1_score"],
                "run_id": run.info.run_id,
                "val_raw_proba": y_val_raw_proba,
                "model_obj": model_obj,
            })

    challenger = max(results, key=lambda r: r["val_f1_score"])
    logger.info(
        f"Challenger selected (on VALIDATION, pre-calibration): {challenger['model_name']} "
        f"(val F1={challenger['val_f1_score']:.4f})"
    )

    # --- Calibration: fit on VALIDATION only (real distribution, untouched by SMOTE,
    # and — critically — untouched by TEST). ---
    calibrator = fit_isotonic_calibrator(challenger["val_raw_proba"], y_val)
    calibrated_model = CalibratedFraudModel.from_fitted(challenger["model_obj"], calibrator)

    # --- FINAL, one-time report on the untouched TEST fold — CALIBRATED probabilities. ---
    y_test_proba_raw = challenger["model_obj"].predict_proba(X_test)[:, 1]
    y_test_proba_cal = calibrated_model.predict_proba(X_test)[:, 1]
    y_test_pred_cal = (y_test_proba_cal >= settings.RISK_THRESHOLD_HIGH).astype(int)

    test_metrics_raw = evaluate_model(y_test, (y_test_proba_raw >= 0.5).astype(int), y_test_proba_raw)
    test_metrics_cal = evaluate_model(y_test, y_test_pred_cal, y_test_proba_cal)

    logger.info(
        f"{challenger['model_name']} [TEST, RAW pre-calibration] -> "
        f"f1={test_metrics_raw['f1_score']:.4f} auc={test_metrics_raw['roc_auc']:.4f} "
        f"brier={test_metrics_raw['brier_score']:.4f}"
    )
    logger.info(
        f"{challenger['model_name']} [TEST, CALIBRATED @ threshold={settings.RISK_THRESHOLD_HIGH}] -> "
        f"acc={test_metrics_cal['accuracy']:.4f} prec={test_metrics_cal['precision']:.4f} "
        f"rec={test_metrics_cal['recall']:.4f} f1={test_metrics_cal['f1_score']:.4f} "
        f"auc={test_metrics_cal['roc_auc']:.4f} brier={test_metrics_cal['brier_score']:.4f}"
    )
    if test_metrics_cal["brier_score"] < test_metrics_raw["brier_score"]:
        logger.info(
            f"Calibration IMPROVED Brier score ({test_metrics_raw['brier_score']:.4f} -> "
            f"{test_metrics_cal['brier_score']:.4f}) — probabilities are more trustworthy in absolute terms."
        )
    else:
        logger.warning(
            f"Calibration did NOT improve Brier score on test "
            f"({test_metrics_raw['brier_score']:.4f} -> {test_metrics_cal['brier_score']:.4f}). "
            f"Val fold may be too small/unrepresentative for isotonic fitting — inspect the "
            f"logged reliability diagram before trusting calibrated probabilities in production."
        )

    with mlflow.start_run(run_id=challenger["run_id"]):
        mlflow.log_metrics({f"test_raw_{k}": v for k, v in test_metrics_raw.items()})
        mlflow.log_metrics({f"test_calibrated_{k}": v for k, v in test_metrics_cal.items()})
        mlflow.log_param("calibration_method", settings.CALIBRATION_METHOD)

        with tempfile.TemporaryDirectory() as tmp_dir:
            diagram_path = log_reliability_diagram(y_test, y_test_proba_raw, y_test_proba_cal, tmp_dir)
            mlflow.log_artifact(diagram_path, artifact_path="calibration")

        # Explicit signature + input_example on every logged model — avoids the
        # MLflow "model logged without a signature" warning and lets serving
        # environments validate input schema instead of failing opaquely later.
        signature = infer_signature(input_example, calibrated_model.predict_proba(input_example))

        # FIX (2026-07-27): default "skops" serialization refuses to save custom /
        # third-party classes (CalibratedFraudModel, CatBoostClassifier) unless
        # each one is explicitly whitelisted via skops_trusted_types — and that
        # whitelist would then also have to be repeated at every future load call
        # (mlflow.pyfunc.load_model doesn't accept it). Using cloudpickle instead
        # avoids the allowlist entirely and just pickles the object directly,
        # which is what this pipeline's own load path (mlflow.pyfunc.load_model in
        # get_current_production_metrics) already expects.
        mlflow.sklearn.log_model(
            calibrated_model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        model_uri = f"runs:/{challenger['run_id']}/model"

    # --- Champion/Challenger promotion gate ---
    logger.info("Evaluating current Production model (if any) on this run's test fold for the promotion gate...")
    champion_metrics = get_current_production_metrics(client, settings.MODEL_NAME, X_test, y_test)
    should_promote, reason = promotion_decision(test_metrics_cal, champion_metrics)
    logger.info(f"Promotion gate decision: {'PROMOTE' if should_promote else 'HOLD'} — {reason}")

    with mlflow.start_run(run_id=challenger["run_id"]):
        mlflow.log_param("promotion_decision", "promoted" if should_promote else "held")
        mlflow.log_param("promotion_reason", reason)

    if should_promote:
        register_and_promote(client, settings.MODEL_NAME, model_uri)
    else:
        register_only(client, settings.MODEL_NAME, model_uri)
        logger.info(
            "Challenger registered but NOT promoted — current Production model continues serving "
            "live traffic unchanged. Re-run training with a stronger candidate, or override manually "
            "via MlflowClient if you are certain the gate should be bypassed."
        )

    logger.info("Zero-Touch training & registration pipeline complete")
    logger.info(
        f"REMINDER: config.settings.RISK_THRESHOLD_HIGH/MEDIUM are currently "
        f"{settings.RISK_THRESHOLD_HIGH}/{settings.RISK_THRESHOLD_MEDIUM}. These were chosen "
        f"independently of this run's F1-optimal threshold — compare the logged "
        f"val_f1_optimal_threshold against them before assuming they're well-calibrated for prod."
    )


if __name__ == "__main__":
    train_pipeline()
