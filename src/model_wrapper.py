"""
src/model_wrapper.py
=====================
Why this exists as its own module (not a class defined inline in train.py):
MLflow's sklearn flavor serializes arbitrary Python objects with cloudpickle.
Cloudpickle stores a REFERENCE to the class's module path, not the full class
body. If the class lived inside train.py (a script, not a stable importable
module) or inside a function, unpickling later in api/main.py would either
fail outright or silently depend on train.py never changing shape. Keeping it
here, in a module that both train.py and the served model depend on, is what
makes the artifact reproducibly loadable.

CalibratedFraudModel wraps:
  - a base classifier (LightGBM / CatBoost / RandomForest) trained on
    SMOTE-resampled data, and
  - a monotonic calibrator (isotonic regression) fit AFTERWARDS on the
    untouched, real-distribution validation fold.

Why calibration is necessary at all: SMOTE rebalances the training set to
~50/50, so the base model's raw predict_proba output reflects "probability
under an artificial 50/50 fraud rate," not "probability under the real ~5%
base rate." Feeding that raw number into a fixed business threshold (e.g.
0.70) produces systematically distorted precision/recall in production.
Isotonic regression fit on real-distribution held-out data corrects this by
learning the true empirical mapping from raw score -> real-world fraud
frequency, without assuming a parametric shape (unlike Platt/sigmoid scaling,
which assumes a logistic relationship that may not hold for tree ensembles).

This class exposes predict_proba / predict so it slots into the SAME
extraction path api/main.py already uses (native_model.predict_proba), no
serving-side changes required.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression


class CalibratedFraudModel(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible wrapper: base classifier + isotonic calibrator.

    NOT fit via the usual .fit(X, y) contract, because the two components are
    fit on two different, deliberately separate folds (train-SMOTE for the
    base model, real-distribution validation for the calibrator). Use
    `from_fitted(...)` to construct it; `.fit()` is a no-op that only exists
    to satisfy sklearn's estimator API / cloning checks.
    """

    def __init__(self, base_model=None, calibrator=None, classes_=None):
        self.base_model = base_model
        self.calibrator = calibrator
        self.classes_ = classes_ if classes_ is not None else np.array([0, 1])

    @classmethod
    def from_fitted(cls, base_model, calibrator) -> "CalibratedFraudModel":
        return cls(base_model=base_model, calibrator=calibrator, classes_=np.array([0, 1]))

    def fit(self, X, y=None):
        # Intentional no-op — see class docstring. Both sub-components arrive pre-fit.
        return self

    def _raw_fraud_proba(self, X) -> np.ndarray:
        raw = self.base_model.predict_proba(X)
        return np.asarray(raw)[:, 1]

    def predict_proba(self, X) -> np.ndarray:
        raw_p1 = self._raw_fraud_proba(X)
        calibrated_p1 = np.clip(self.calibrator.predict(raw_p1), 0.0, 1.0)
        calibrated_p0 = 1.0 - calibrated_p1
        return np.column_stack([calibrated_p0, calibrated_p1])

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def fit_isotonic_calibrator(raw_val_proba: np.ndarray, y_val) -> IsotonicRegression:
    """Fit isotonic regression: raw model score -> true empirical fraud frequency.

    out_of_bounds='clip' so scores outside the val fold's observed range at
    inference time don't raise / silently extrapolate garbage.
    """
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(raw_val_proba, y_val)
    return calibrator
