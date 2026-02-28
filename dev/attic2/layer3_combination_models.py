"""
Layer 3: Combination Models
============================
Takes surprisal scores (Layer 1) and velocity features (Layer 2)
as inputs. Three model variants for comparison:

  1. LogisticRegression  — fast, interpretable, linear baseline
  2. LightGBM            — gradient boosted trees, captures interactions
  3. MLP                 — shallow neural network, continuously trainable

All models output calibrated probabilities and support threshold
calibration against the 5% friction constraint.

Usage:
    model = CombinationModel(model_type="lightgbm", use_separate_thresholds=True)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    decisions = model.decide(probs)
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging
import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
)

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    warnings.warn("LightGBM not installed. Run: pip install lightgbm")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DECISION_ALLOW     = "allow"
DECISION_CHALLENGE = "challenge_mfa"
DECISION_BLOCK     = "block"
DEFAULT_FRICTION_BUDGET = 0.05


class CombinationModel:
    """
    Pluggable combination layer for RBA risk scoring.

    Parameters
    ----------
    model_type : str
        One of: "logistic", "lightgbm", "mlp"
    use_separate_thresholds : bool
        If True, calibrate challenge and block thresholds separately.
    friction_budget : float
        Max fraction of legitimate users to challenge (default 0.05).
    """

    def __init__(
        self,
        model_type: str = "lightgbm",
        use_separate_thresholds: bool = True,
        friction_budget: float = DEFAULT_FRICTION_BUDGET,
        class_weight: str = "balanced",
        random_state: int = 42,
    ):
        assert model_type in ("logistic", "lightgbm", "mlp"), \
            "model_type must be one of: logistic, lightgbm, mlp"

        self.model_type = model_type
        self.use_separate_thresholds = use_separate_thresholds
        self.friction_budget = friction_budget
        self.class_weight = class_weight
        self.random_state = random_state

        self.model = None
        self.challenge_threshold: float = 0.5
        self.block_threshold: float = 0.8
        self._is_fitted = False

    def _build_model(self):
        if self.model_type == "logistic":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    class_weight=self.class_weight,
                    max_iter=1000,
                    random_state=self.random_state,
                    solver="lbfgs",
                )),
            ])

        elif self.model_type == "lightgbm":
            if not LIGHTGBM_AVAILABLE:
                raise ImportError("LightGBM not installed. Run: pip install lightgbm")
            return lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                class_weight=self.class_weight,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1,
            )

        elif self.model_type == "mlp":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    max_iter=200,
                    early_stopping=True,
                    validation_fraction=0.1,
                    random_state=self.random_state,
                    learning_rate_init=0.001,
                )),
            ])

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "CombinationModel":
        logger.info(f"Training {self.model_type} | "
                    f"{len(X_train):,} rows | attack rate: {y_train.mean():.4%}")

        self.model = self._build_model()

        if self.model_type == "lightgbm" and X_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(50, verbose=False),
                           lgb.log_evaluation(period=-1)],
            )
        else:
            self.model.fit(X_train, y_train)

        self._is_fitted = True
        cal_X = X_val if X_val is not None else X_train
        cal_y = y_val if y_val is not None else y_train
        self._calibrate_thresholds(cal_X, cal_y)
        logger.info(f"  Challenge threshold: {self.challenge_threshold:.4f} | "
                    f"Block threshold: {self.block_threshold:.4f}")
        return self

    def _calibrate_thresholds(self, X_cal: pd.DataFrame, y_cal: pd.Series):
        probs = self.predict_proba(X_cal)

        legit_probs  = probs[y_cal == 0]
        attack_probs = probs[y_cal == 1]

        # Challenge threshold: at most friction_budget of legit users score above it
        self.challenge_threshold = float(
            np.quantile(legit_probs, 1.0 - self.friction_budget)
        )

        if self.use_separate_thresholds:
            precision_vals, _, thresh_vals = precision_recall_curve(y_cal, probs)
            thresh_vals = np.append(thresh_vals, 1.0)
            high_prec = precision_vals >= 0.95
            if high_prec.any():
                self.block_threshold = float(thresh_vals[high_prec][0])
            else:
                self.block_threshold = float(
                    np.quantile(attack_probs, 0.5) if len(attack_probs) > 0 else 0.9
                )
            self.block_threshold = max(
                self.block_threshold, self.challenge_threshold + 0.05
            )
        else:
            self.block_threshold = min(self.challenge_threshold + 0.2, 0.95)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self._is_fitted, "Model must be fitted before predict_proba."
        return self.model.predict_proba(X)[:, 1]

    def decide(self, probs: np.ndarray) -> np.ndarray:
        decisions = np.full(len(probs), DECISION_ALLOW, dtype=object)
        decisions[probs >= self.challenge_threshold] = DECISION_CHALLENGE
        decisions[probs >= self.block_threshold]     = DECISION_BLOCK
        return decisions

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        verbose: bool = True,
    ) -> dict:
        probs     = self.predict_proba(X_test)
        decisions = self.decide(probs)

        legit_mask  = y_test == 0
        attack_mask = y_test == 1
        challenged  = decisions != DECISION_ALLOW
        blocked     = decisions == DECISION_BLOCK

        friction_rate           = float(challenged[legit_mask].mean())
        attack_caught_challenge = float(challenged[attack_mask].mean()) if attack_mask.any() else 0.0
        attack_caught_block     = float(blocked[attack_mask].mean())    if attack_mask.any() else 0.0

        pr_auc  = average_precision_score(y_test, probs)
        roc_auc = roc_auc_score(y_test, probs) if attack_mask.any() else float("nan")

        y_pred_challenge = (probs >= self.challenge_threshold).astype(int)
        y_pred_block     = (probs >= self.block_threshold).astype(int)

        metrics = {
            "model_type":               self.model_type,
            "pr_auc":                   pr_auc,
            "roc_auc":                  roc_auc,
            "challenge_precision":      precision_score(y_test, y_pred_challenge, zero_division=0),
            "challenge_recall":         recall_score(y_test, y_pred_challenge, zero_division=0),
            "challenge_f1":             f1_score(y_test, y_pred_challenge, zero_division=0),
            "block_precision":          precision_score(y_test, y_pred_block, zero_division=0),
            "block_recall":             recall_score(y_test, y_pred_block, zero_division=0),
            "friction_rate":            friction_rate,
            "attack_caught_challenge":  attack_caught_challenge,
            "attack_caught_block":      attack_caught_block,
            "challenge_threshold":      self.challenge_threshold,
            "block_threshold":          self.block_threshold,
            "separate_thresholds":      self.use_separate_thresholds,
            "n_test":                   int(len(y_test)),
            "n_attacks":                int(attack_mask.sum()),
            "n_legit":                  int(legit_mask.sum()),
        }

        if verbose:
            ok = "✓ OK" if friction_rate <= 0.05 else "✗ EXCEEDS 5% LIMIT"
            print(f"\n{'='*57}")
            print(f"  {self.model_type.upper()} | sep_thresh={self.use_separate_thresholds}")
            print(f"{'='*57}")
            print(f"  PR-AUC:              {pr_auc:.4f}")
            print(f"  ROC-AUC:             {roc_auc:.4f}")
            print(f"  --- Challenge Band (threshold={self.challenge_threshold:.3f}) ---")
            print(f"  Precision:           {metrics['challenge_precision']:.4f}")
            print(f"  Recall:              {metrics['challenge_recall']:.4f}")
            print(f"  F1:                  {metrics['challenge_f1']:.4f}")
            print(f"  Friction rate:       {friction_rate:.2%}  ({ok})")
            print(f"  Attacks caught:      {attack_caught_challenge:.2%}")
            print(f"  --- Block Band (threshold={self.block_threshold:.3f}) ---")
            print(f"  Precision:           {metrics['block_precision']:.4f}")
            print(f"  Recall:              {metrics['block_recall']:.4f}")
            print(f"  Attacks caught:      {attack_caught_block:.2%}")
            print(f"{'='*57}\n")

        return metrics
