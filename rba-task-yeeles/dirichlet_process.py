"""
Dirichlet Process Mixture Model for RBA
========================================
Discovers user behavior clusters without pre-specifying K. New users are
assigned to existing clusters or create new ones; risk is high if a login
fits no known cluster well.

Cluster assignments are marginalized out via log-sum-exp so NUTS samples
only continuous variables (means, log-sigmas, stick weights). In practice
the posterior geometry is still too complex for HMC at K*F scale, so we
use mean-field ADVI instead.
"""

import logging
import warnings

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from typing import Dict, Optional

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _reshape_posterior(raw_trace, n_draws_per_chain: int) -> az.InferenceData:
    """Reshape flat ADVI samples into (4, n_draws_per_chain, ...) for ArViz."""
    posterior_dict = {}
    for var in raw_trace.posterior.data_vars:
        arr = raw_trace.posterior[var].values  # (1, S, ...)
        extra = arr.shape[2:]
        posterior_dict[var] = arr[0].reshape(4, n_draws_per_chain, *extra)
    return az.from_dict(posterior=posterior_dict)


def _subsample_legit(X: pd.DataFrame, y: pd.Series, max_samples: int, seed: int):
    """Keep all attacks, subsample legitimate logins to max_samples total."""
    attack_mask = y == 1
    n_attacks = int(attack_mask.sum())
    n_legit_target = min(max_samples - n_attacks, int((~attack_mask).sum()))
    legit_idx = y[~attack_mask].sample(n=n_legit_target, random_state=seed).index
    keep_idx = legit_idx.append(y[attack_mask].index)
    return X.loc[keep_idx], y.loc[keep_idx]


class DirichletProcessRBA:
    """
    Dirichlet Process Mixture Model for clustering user behaviors.

    Uses stick-breaking construction with marginalized cluster assignments.
    Per-feature diagonal covariance (rather than isotropic) lets each
    feature have its own scale — important when RTT has std~500ms and
    binary flags have std~0.2.
    """

    def __init__(
        self,
        max_clusters: int = 6,
        n_samples: int = 1000,
        n_vi_iterations: int = 30_000,
        random_state: int = 42,
    ):
        self.max_clusters = max_clusters
        self.n_samples = n_samples
        self.n_vi_iterations = n_vi_iterations
        self.random_state = random_state

        self.model = None
        self.trace = None
        self.feature_names = None
        self._is_fitted = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        concentration: float = 2.0,
        max_fit_samples: int = 5_000,
    ) -> "DirichletProcessRBA":
        """
        Fit on legitimate logins only — attacks define what's anomalous by
        their absence from the learned clusters.
        """
        X_legit = X_train[y_train == 0]
        logger.info(f"Fitting DPMM on {len(X_legit):,} legitimate samples "
                    f"(max_clusters={self.max_clusters}, concentration={concentration})")

        if len(X_legit) > max_fit_samples:
            X_legit = X_legit.sample(n=max_fit_samples, random_state=self.random_state)
            logger.info(f"  Subsampled to {max_fit_samples:,} rows")

        self.feature_names = list(X_train.columns)
        X = X_legit.values
        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0) + 1e-8
        X_scaled = (X - self.X_mean) / self.X_std

        n_obs, n_features = X_scaled.shape
        K = self.max_clusters

        with pm.Model() as self.model:
            alpha_dp = pm.Gamma('alpha_dp', alpha=2.0, beta=1.0 / concentration)
            V = pm.Beta('V', alpha=1.0, beta=alpha_dp, shape=K - 1)
            w = pm.Deterministic('w', self._stick_breaking(V))

            cluster_means = pm.Normal('cluster_means', mu=0.0, sigma=2.0, shape=(K, n_features))
            cluster_log_sigma = pm.Normal('cluster_log_sigma', mu=0.0, sigma=1.0, shape=(K, n_features))
            cluster_sigma = pm.Deterministic('cluster_sigma', pt.exp(cluster_log_sigma))

            Xpt = pt.as_tensor_variable(X_scaled)
            diff = Xpt[:, None, :] - cluster_means[None, :, :]
            sig = cluster_sigma[None, :, :]

            log_gauss = (
                -0.5 * pt.sum((diff / sig) ** 2, axis=2)
                - pt.sum(pt.log(sig), axis=2)
                - 0.5 * n_features * np.log(2 * np.pi)
            )

            log_mix = pt.log(w + 1e-10)[None, :] + log_gauss
            pm.Potential('obs', pm.math.logsumexp(log_mix, axis=1).sum())

            logger.info("  Fitting mean-field ADVI...")
            approx = pm.fit(
                n=self.n_vi_iterations,
                method='advi',
                random_seed=self.random_state,
                progressbar=False,
            )
            logger.info(f"  ADVI done | Final ELBO: {approx.hist[-1]:.1f}")

            n_draws_per_chain = max(self.n_samples // 4, 50)
            raw = approx.sample(n_draws_per_chain * 4, random_seed=self.random_state)
            self.trace = _reshape_posterior(raw, n_draws_per_chain)

        self._is_fitted = True
        self._log_cluster_summary()
        return self

    @staticmethod
    def _stick_breaking(V):
        remaining = pt.concatenate([[1.0], pt.cumprod(1.0 - V)])
        return pt.concatenate([V * remaining[:-1], [remaining[-1]]])

    def predict_proba(
        self,
        X_test: pd.DataFrame,
        return_cluster_probs: bool = False,
        batch_size: int = 1000,
    ) -> np.ndarray:
        """
        Risk score = 1 - max_k p(cluster=k | x).

        Batched to avoid allocating (S, n_test, K, F) all at once.
        """
        assert self._is_fitted, "Model must be fitted first"

        X_scaled = (X_test[self.feature_names].values - self.X_mean) / self.X_std
        n_test = len(X_scaled)
        K, F = self.max_clusters, len(self.feature_names)

        w_samples = self.trace.posterior['w'].values.reshape(-1, K)
        mu_samples = self.trace.posterior['cluster_means'].values.reshape(-1, K, F)
        sig_samples = self.trace.posterior['cluster_sigma'].values.reshape(-1, K, F)

        S = w_samples.shape[0]
        if S > 200:
            idx = np.linspace(0, S - 1, 200, dtype=int)
            w_samples = w_samples[idx]
            mu_samples = mu_samples[idx]
            sig_samples = sig_samples[idx]
            S = 200

        log_w = np.log(w_samples + 1e-10)
        cluster_probs_all = np.zeros((n_test, K), dtype=np.float32)

        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            x_bat = X_scaled[start:end]

            diff = x_bat[None, :, None, :] - mu_samples[:, None, :, :]
            sig = sig_samples[:, None, :, :]

            log_gauss = (
                -0.5 * np.sum((diff / sig) ** 2, axis=3)
                - np.sum(np.log(sig), axis=3)
            )
            log_mix = log_w[:, None, :] + log_gauss
            log_mix -= log_mix.max(axis=2, keepdims=True)
            mix = np.exp(log_mix)
            cluster_probs_all[start:end] = (mix / mix.sum(axis=2, keepdims=True)).mean(axis=0)

        risk_scores = (1.0 - cluster_probs_all.max(axis=1)).astype(np.float64)
        return (risk_scores, cluster_probs_all) if return_cluster_probs else risk_scores

    def _log_cluster_summary(self):
        w_mean = self.trace.posterior['w'].values.reshape(-1, self.max_clusters).mean(axis=0)
        active = [(k, w_mean[k]) for k in range(self.max_clusters) if w_mean[k] > 0.01]
        logger.info(f"  Discovered {len(active)} effective clusters (weight > 1%)")
        for k, w in active:
            logger.info(f"    Cluster {k}: weight={w:.3f}")

    def calibrate_threshold(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        friction_budget: float = 0.05,
    ) -> float:
        risk_scores = self.predict_proba(X_val)
        legit_scores = risk_scores[(y_val == 0).values]
        # Jitter breaks ties in near-discrete score distributions
        rng = np.random.default_rng(self.random_state)
        legit_j = legit_scores + rng.normal(0, 1e-4 * legit_scores.std(), len(legit_scores))
        threshold = float(np.quantile(legit_j, 1.0 - friction_budget))
        actual = float((legit_scores >= threshold).mean())
        logger.info(f"  Threshold: {threshold:.4f} | target friction: {friction_budget:.1%}, actual: {actual:.2%}")
        return threshold


def evaluate_dpmm(
    model: DirichletProcessRBA,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    verbose: bool = True,
) -> Dict:
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        precision_score, recall_score, f1_score,
    )

    risk_scores, cluster_probs = model.predict_proba(X_test, return_cluster_probs=True)
    y_pred = (risk_scores >= threshold).astype(int)
    legit_mask = (y_test == 0).values
    attack_mask = (y_test == 1).values
    max_fit = cluster_probs.max(axis=1)

    metrics = {
        'model_type':    'dirichlet_process',
        'pr_auc':        average_precision_score(y_test, risk_scores),
        'roc_auc':       roc_auc_score(y_test, risk_scores),
        'precision':     precision_score(y_test, y_pred, zero_division=0),
        'recall':        recall_score(y_test, y_pred, zero_division=0),
        'f1':            f1_score(y_test, y_pred, zero_division=0),
        'friction_rate': float((risk_scores >= threshold)[legit_mask].mean()),
        'attack_recall': float((risk_scores >= threshold)[attack_mask].mean()),
        'threshold':     threshold,
        'n_test':        len(y_test),
        'n_attacks':     int(attack_mask.sum()),
        'mean_cluster_fit':            float(max_fit.mean()),
        'cluster_fit_attack_vs_legit': float(max_fit[legit_mask].mean() - max_fit[attack_mask].mean()),
        'attack_poor_fit_rate':        float((max_fit[attack_mask] < 0.5).mean()),
    }

    if verbose:
        print(f"\n{'='*70}")
        print(f"  DIRICHLET PROCESS MIXTURE MODEL")
        print(f"{'='*70}")
        for k, v in metrics.items():
            if k in ('model_type', 'n_test', 'n_attacks', 'threshold'):
                continue
            print(f"  {k:<35s}: {v:.4f}")
        print(f"{'='*70}\n")

    return metrics
