"""
Bayesian Logistic Regression with Informative Priors for RBA
=============================================================
Full posterior distributions over feature coefficients, with domain-informed
priors. Uses ADVI (full-rank where possible, mean-field fallback) rather than
NUTS — at attack rates of ~0.05% the posterior curvature near p~0 makes HMC
diverge regardless of tuning.

Feature inputs are expected to be Bayesian surprise scores (KL divergence from
prior to posterior under conjugate models) as produced by engineer_features() in
bayesian_comparison.py. Positive prior means are assigned to surprise features
because high KL divergence signals unexpected behaviour and should push risk up.
"""

import logging
import warnings

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from typing import Dict, Optional, Tuple

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _reshape_posterior(raw_trace, n_draws_per_chain: int) -> az.InferenceData:
    posterior_dict = {}
    for var in raw_trace.posterior.data_vars:
        arr = raw_trace.posterior[var].values
        extra = arr.shape[2:]
        posterior_dict[var] = arr[0].reshape(4, n_draws_per_chain, *extra)
    return az.from_dict(posterior=posterior_dict)


def _subsample_legit(X: pd.DataFrame, y: pd.Series, max_samples: int, seed: int):
    attack_mask = y == 1
    n_attacks = int(attack_mask.sum())
    n_legit_target = min(max_samples - n_attacks, int((~attack_mask).sum()))
    legit_idx = y[~attack_mask].sample(n=n_legit_target, random_state=seed).index
    keep_idx = legit_idx.append(y[attack_mask].index)
    return X.loc[keep_idx], y.loc[keep_idx]


class BayesianLogisticRBA:
    """
    Bayesian logistic regression for Risk-Based Authentication.

    Priors are domain-informed: novelty and reputation features get positive
    prior means (they should push risk up); unknown features get a weakly
    positive default. Threshold calibration works in logit space because
    sigmoid compresses all legit probabilities into a tiny range at low
    base rates, making quantile thresholds unstable.
    """

    def __init__(
        self,
        n_samples: int = 1000,
        n_tune: int = 500,
        target_accept: float = 0.9,
        random_state: int = 42,
    ):
        self.n_samples = n_samples
        self.n_tune = n_tune
        self.target_accept = target_accept
        self.random_state = random_state

        self.model = None
        self.trace = None
        self.feature_names = None
        self._is_fitted = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        feature_priors: Optional[Dict[str, Tuple[float, float]]] = None,
        max_fit_samples: int = 50_000_000_000,
        n_vi_iterations: int = 30_000,
    ) -> "BayesianLogisticRBA":
        logger.info(f"Fitting Bayesian Logistic on {len(X_train):,} samples "
                    f"(attack rate: {y_train.mean():.4%})")

        if len(X_train) > max_fit_samples:
            X_train, y_train = _subsample_legit(X_train, y_train, max_fit_samples, self.random_state)
            logger.info(f"  Subsampled to {len(X_train):,} rows | attack rate: {y_train.mean():.4%}")

        self.feature_names = list(X_train.columns)
        X = X_train.values
        y = y_train.values

        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0) + 1e-8
        X_scaled = (X - self.X_mean) / self.X_std

        if feature_priors is None:
            feature_priors = self._get_default_priors()

        base_rate = float(y.mean())
        log_odds_base = float(np.log(base_rate / (1 - base_rate)))
        logger.info(f"  Base log-odds: {log_odds_base:.2f}")

        with pm.Model() as self.model:
            # Non-centered intercept keeps the sampled variable near zero
            # regardless of base rate, which matters a lot at 0.05% attack rate.
            intercept_offset = pm.Normal('intercept_offset', mu=0.0, sigma=1.0)
            intercept = pm.Deterministic('intercept', log_odds_base + intercept_offset * 2.0)

            coeffs = []
            for feat_name in self.feature_names:
                mu_prior, sigma_prior = feature_priors.get(feat_name, (0.5, 1.5))
                coeffs.append(pm.Normal(f'beta_{feat_name}', mu=mu_prior, sigma=sigma_prior))

            logit_p = intercept + pm.math.dot(X_scaled, pm.math.stack(coeffs))
            p = pm.Deterministic('p', pm.math.sigmoid(logit_p))
            pm.Bernoulli('y_obs', p=p, observed=y)

            logger.info(f"  Running ADVI ({n_vi_iterations:,} iterations)...")
            try:
                approx = pm.fit(
                    n=n_vi_iterations, method='fullrank_advi',
                    random_seed=self.random_state, progressbar=False,
                )
                logger.info(f"  Full-rank ADVI done | ELBO: {approx.hist[-1]:.1f}")
            except Exception as e:
                logger.warning(f"  Full-rank ADVI failed ({e}), falling back to mean-field")
                approx = pm.fit(
                    n=n_vi_iterations, method='advi',
                    random_seed=self.random_state, progressbar=False,
                )
                logger.info(f"  Mean-field ADVI done | ELBO: {approx.hist[-1]:.1f}")

            n_draws_per_chain = max(self.n_samples // 4, 50)
            raw = approx.sample(n_draws_per_chain * 4, random_seed=self.random_state)
            self.trace = _reshape_posterior(raw, n_draws_per_chain)

        self._is_fitted = True
        self._log_top_features()
        return self

    def _get_default_priors(self) -> Dict[str, Tuple[float, float]]:
        """
        Prior means for each feature coefficient.

        Bayesian surprise features replace the old novelty/rarity features.
        Both per-user (Beta-Binomial) and global (Gamma-Poisson) surprise scores
        are in nats — they are zero when a value is fully expected and grow as
        observations become rarer. We assign positive prior means so the model
        starts knowing that high surprise → higher risk, rather than having to
        learn this from scratch on a 0.05% attack-rate dataset.

        IP surprise gets the strongest positive prior: a new IP is the single
        most predictive novelty signal in RBA literature. Country follows.
        Global surprise features get weaker priors since they encode population
        rarity rather than individual deviation.
        """
        priors = {}
        for feat in self.feature_names:
            f = feat.lower()
            # --- Per-user Bayesian surprise (Beta-Binomial KL) ---
            if 'ip_surprise_user' in f:
                priors[feat] = (1.5, 0.8)
            elif 'country_surprise_user' in f:
                priors[feat] = (1.2, 0.8)
            elif 'browser_surprise_user' in f or 'os_surprise_user' in f:
                priors[feat] = (0.8, 0.8)
            # --- Global Bayesian surprise (Gamma-Poisson KL) ---
            elif 'asn_surprise_global' in f:
                priors[feat] = (1.0, 1.0)
            elif 'browser_surprise_global' in f or 'os_surprise_global' in f or 'region_surprise_global' in f:
                priors[feat] = (0.5, 1.0)
            # --- Legacy / catch-all for any remaining surprise-named features ---
            elif 'surprise' in f:
                priors[feat] = (1.0, 1.0)
            # --- Temporal ---
            elif 'hour_of_day' in f or 'is_weekend' in f:
                priors[feat] = (0.2, 1.0)
            # --- Velocity / failure signals ---
            elif 'failure' in f or 'velocity' in f:
                priors[feat] = (1.0, 1.0)
            # --- Geo anomaly ---
            elif 'impossible' in f or 'travel' in f:
                priors[feat] = (2.0, 0.5)
            # --- Reputation ---
            elif 'attack_ip' in f:
                priors[feat] = (1.5, 0.7)
            else:
                priors[feat] = (0.3, 1.5)
        return priors

    def predict_proba(
        self,
        X_test: pd.DataFrame,
        return_uncertainty: bool = False,
    ) -> np.ndarray:
        assert self._is_fitted
        X_scaled = (X_test[self.feature_names].values - self.X_mean) / self.X_std
        intercept_samples = self.trace.posterior['intercept'].values.flatten()
        coeff_samples = np.array([
            self.trace.posterior[f'beta_{f}'].values.flatten()
            for f in self.feature_names
        ]).T  # (S, n_features)

        # Average logits before sigmoid to avoid probability compression at low base rates
        logits_all = intercept_samples[:, None] + (X_scaled @ coeff_samples.T).T
        mean_probs = (1.0 / (1.0 + np.exp(-logits_all))).mean(axis=0)

        if return_uncertainty:
            std_probs = (1.0 / (1.0 + np.exp(-logits_all))).std(axis=0)
            return mean_probs, std_probs
        return mean_probs

    def predict_logit(self, X_test: pd.DataFrame) -> np.ndarray:
        """Mean posterior logit score. Use this for thresholding, not predict_proba."""
        assert self._is_fitted
        X_scaled = (X_test[self.feature_names].values - self.X_mean) / self.X_std
        intercept_samples = self.trace.posterior['intercept'].values.flatten()
        coeff_samples = np.array([
            self.trace.posterior[f'beta_{f}'].values.flatten()
            for f in self.feature_names
        ]).T
        return (intercept_samples[:, None] + (X_scaled @ coeff_samples.T).T).mean(axis=0)

    def get_feature_importance(self) -> pd.DataFrame:
        assert self._is_fitted
        rows = []
        for feat in self.feature_names:
            samples = self.trace.posterior[f'beta_{feat}'].values.flatten()
            rows.append({
                'feature': feat,
                'posterior_mean': samples.mean(),
                'posterior_std': samples.std(),
                'ci_2.5%': np.percentile(samples, 2.5),
                'ci_97.5%': np.percentile(samples, 97.5),
                'prob_positive': (samples > 0).mean(),
            })
        return pd.DataFrame(rows).sort_values('posterior_mean', ascending=False)

    def _log_top_features(self):
        coeff_means = sorted(
            [(f, self.trace.posterior[f'beta_{f}'].values.mean()) for f in self.feature_names],
            key=lambda x: abs(x[1]), reverse=True,
        )
        logger.info("  Top 5 features by |coefficient|:")
        for feat, coeff in coeff_means[:5]:
            logger.info(f"    {feat:30s}: {coeff:+.3f}")

    def calibrate_threshold(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        friction_budget: float = 0.05,
    ) -> float:
        """
        Scan unique logit values to find the highest threshold where legit
        friction stays at or below budget. np.quantile can land inside a
        dense cluster and jump friction by several percent with a tiny move.
        """
        logits = self.predict_logit(X_val)
        legit_logits = logits[(y_val == 0).values]

        threshold = float(np.unique(legit_logits)[-1])
        actual = 0.0
        for v in sorted(np.unique(legit_logits), reverse=True):
            f = float((legit_logits >= v).mean())
            if f <= friction_budget:
                threshold, actual = float(v), f
            else:
                break

        logger.info(f"  Threshold (logit): {threshold:.4f} | target: {friction_budget:.1%}, actual: {actual:.2%}")
        return threshold


def evaluate_bayesian_logistic(
    model: BayesianLogisticRBA,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    verbose: bool = True,
) -> Dict:
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        precision_score, recall_score, f1_score,
    )

    logit_scores = model.predict_logit(X_test)
    y_pred = (logit_scores >= threshold).astype(int)
    legit_mask = (y_test == 0).values
    attack_mask = (y_test == 1).values

    # Compute uncertainty in logit space — probability-space std is ~0.0004 at p~0.001
    # regardless of actual posterior spread, so it's not meaningful here.
    posterior = model.trace.posterior
    intercept_samples = posterior['intercept'].values.flatten()
    coeff_samples = np.array([
        posterior[f'beta_{f}'].values.flatten() for f in model.feature_names
    ]).T
    X_scaled = (X_test[model.feature_names].values - model.X_mean) / model.X_std
    logits_all = intercept_samples[:, None] + (X_scaled @ coeff_samples.T).T
    std_logits = logits_all.std(axis=0)
    high_uncertainty = std_logits > std_logits.mean() + std_logits.std()

    metrics = {
        'model_type':    'bayesian_logistic',
        'pr_auc':        average_precision_score(y_test, logit_scores),
        'roc_auc':       roc_auc_score(y_test, logit_scores),
        'precision':     precision_score(y_test, y_pred, zero_division=0),
        'recall':        recall_score(y_test, y_pred, zero_division=0),
        'f1':            f1_score(y_test, y_pred, zero_division=0),
        'friction_rate': float((logit_scores >= threshold)[legit_mask].mean()),
        'attack_recall': float((logit_scores >= threshold)[attack_mask].mean()),
        'threshold':     threshold,
        'n_test':        len(y_test),
        'n_attacks':     int(attack_mask.sum()),
        'mean_uncertainty':            float(std_logits.mean()),
        'uncertainty_attack_vs_legit': float(std_logits[attack_mask].mean() - std_logits[legit_mask].mean()),
        'frac_high_uncertainty':       float(high_uncertainty.mean()),
        'attack_rate_high_uncertainty': float(y_test.values[high_uncertainty].mean() if high_uncertainty.any() else 0),
    }

    if verbose:
        print(f"\n{'='*70}")
        print(f"  BAYESIAN LOGISTIC REGRESSION")
        print(f"{'='*70}")
        for k, v in metrics.items():
            if k in ('model_type', 'n_test', 'n_attacks', 'threshold'):
                continue
            print(f"  {k:<35s}: {v:.4f}")
        print(f"{'='*70}\n")

    return metrics
