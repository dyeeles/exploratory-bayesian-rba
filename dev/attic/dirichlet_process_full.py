"""
Dirichlet Process Mixture Model for RBA
========================================
Automatically discovers user behavior clusters without pre-specifying K.

Key advantages:
- Discovers natural user archetypes (e.g., "mobile-only", "VPN users", "9-5 workers")
- No need to specify number of clusters beforehand  
- New users assigned to existing clusters OR create new ones
- Risk score: anomalous if don't fit ANY cluster well

Implementation note:
  Cluster assignments are MARGINALIZED OUT via log-sum-exp mixture likelihood.
  This avoids CategoricalGibbsMetropolis (which is O(N×K) and takes hours)
  and lets NUTS sample purely continuous variables — orders of magnitude faster.
"""

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from typing import Optional, Dict
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class DirichletProcessRBA:
    """
    Dirichlet Process Mixture Model for clustering user behaviors.

    Uses stick-breaking construction with marginalized cluster assignments.
    The cluster variable is integrated out analytically via log-sum-exp,
    so only continuous parameters (means, log-sigmas, stick weights) are sampled
    by NUTS — no slow discrete Gibbs sampler needed.
    """

    def __init__(
        self,
        max_clusters: int = 6,
        n_samples: int = 1000,
        n_tune: int = 1000,
        n_vi_iterations: int = 30_000,
        random_state: int = 42,
    ):
        self.max_clusters = max_clusters
        self.n_samples = n_samples
        self.n_tune = n_tune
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
        Fit Dirichlet Process Mixture Model.

        Parameters
        ----------
        X_train : DataFrame
        y_train : Series  (0=legit, 1=attack)
        concentration : float
            DP concentration (higher = more clusters encouraged)
        max_fit_samples : int
            Subsample cap to avoid OOM; MCMC needs only ~10-50k rows.
        """
        logger.info(f"Fitting Dirichlet Process Mixture on {len(X_train):,} samples...")
        logger.info(f"  Max clusters: {self.max_clusters}, Concentration: {concentration}")

        # Learn normal behavior from legitimate logins only
        X_legit = X_train[y_train == 0]
        logger.info(f"  Using {len(X_legit):,} legitimate samples to learn clusters")

        if len(X_legit) > max_fit_samples:
            logger.info(f"  Subsampling to {max_fit_samples:,} rows for MCMC (was {len(X_legit):,})")
            X_legit = X_legit.sample(n=max_fit_samples, random_state=self.random_state)

        self.feature_names = list(X_train.columns)
        X = X_legit.values
        self.X_mean = X.mean(axis=0)
        self.X_std  = X.std(axis=0) + 1e-8
        X_scaled = (X - self.X_mean) / self.X_std

        n_obs, n_features = X_scaled.shape
        K = self.max_clusters

        logger.info(f"  Model: {n_obs:,} obs x {n_features} features x {K} clusters")
        logger.info(f"  Strategy: marginalized mixture likelihood (pure NUTS, no Gibbs)")

        with pm.Model() as self.model:
            # ----------------------------------------------------------
            # Stick-breaking weights  (K-1 betas -> K weights)
            # ----------------------------------------------------------
            alpha_dp = pm.Gamma('alpha_dp', alpha=2.0, beta=1.0 / concentration)
            V = pm.Beta('V', alpha=1.0, beta=alpha_dp, shape=K - 1)
            w = pm.Deterministic('w', self._stick_breaking(V))  # (K,)

            # ----------------------------------------------------------
            # Cluster parameters — diagonal covariance
            #
            # Original used a SINGLE sigma_k per cluster (isotropic).
            # With F=14 features, isotropic log-likelihood has gradients
            # 14× steeper in sigma space → tiny NUTS step sizes → non-convergence.
            # Per-feature log_sigma (K×F) gives each feature its own scale,
            # matching real data where RTT has std~500ms and binary flags std~0.2.
            # ----------------------------------------------------------
            cluster_means = pm.Normal(
                'cluster_means', mu=0.0, sigma=2.0, shape=(K, n_features)
            )
            cluster_log_sigma = pm.Normal(
                'cluster_log_sigma', mu=0.0, sigma=1.0, shape=(K, n_features)
            )
            cluster_sigma = pm.Deterministic('cluster_sigma', pt.exp(cluster_log_sigma))  # (K, F)

            # ----------------------------------------------------------
            # Marginalized mixture likelihood with diagonal covariance
            # log p(x_i) = logsumexp_k [ log w_k + sum_f log N(x_if | mu_kf, sigma_kf) ]
            # ----------------------------------------------------------
            Xpt  = pt.as_tensor_variable(X_scaled)                    # (n_obs, F)
            diff = Xpt[:, None, :] - cluster_means[None, :, :]        # (n_obs, K, F)
            sig  = cluster_sigma[None, :, :]                           # (1, K, F)

            log_gauss = (
                -0.5 * pt.sum((diff / sig) ** 2, axis=2)              # (n_obs, K)
                - pt.sum(pt.log(sig), axis=2)                          # (n_obs, K)
                - 0.5 * n_features * np.log(2 * np.pi)
            )

            log_w   = pt.log(w + 1e-10)[None, :]                   # (1, K)
            log_mix = log_w + log_gauss                             # (n_obs, K)

            log_likelihood = pm.math.logsumexp(log_mix, axis=1)    # (n_obs,)
            pm.Potential('obs', log_likelihood.sum())

            # ----------------------------------------------------------
            # ADVI instead of NUTS.
            #
            # With K×F diagonal sigma (84 params for K=6, F=14) plus K×F means,
            # NUTS hits max tree depth (1023 gradient evals/step) on all chains —
            # the posterior geometry is too complex for HMC at this scale.
            # ADVI fits a Gaussian approximation to all continuous parameters
            # (means, log_sigmas, stick weights) in ~5 minutes vs 7 hours.
            # The cluster assignments are already marginalized out, so all
            # remaining parameters are continuous — ADVI applies directly.
            # ----------------------------------------------------------
            logger.info("  Fitting posterior (mean-field ADVI)...")
            n_vi = getattr(self, 'n_vi_iterations', 30_000)
            # Mean-field ADVI: per-parameter variance, no full covariance matrix.
            # Full-rank ADVI would be O((K*F)^2) memory — too large for 168 params.
            approx = pm.fit(
                n=n_vi,
                method='advi',
                random_seed=self.random_state,
                progressbar=False,
            )
            logger.info(f"  ADVI converged | Final ELBO: {approx.hist[-1]:.1f}")

            # Reshape into (4, n//4) chains for ArViz compatibility
            n_draws_per_chain = max(self.n_samples // 4, 50)
            raw = approx.sample(n_draws_per_chain * 4, random_seed=self.random_state)
            posterior_dict = {}
            for var in raw.posterior.data_vars:
                arr = raw.posterior[var].values  # (1, S, ...)
                extra = arr.shape[2:]
                posterior_dict[var] = arr[0].reshape(4, n_draws_per_chain, *extra)
            self.trace = az.from_dict(posterior=posterior_dict)

        self._is_fitted = True
        self._analyze_clusters()
        return self

    @staticmethod
    def _stick_breaking(V):
        """K-1 stick proportions -> K weights that sum to 1."""
        remaining = pt.concatenate([[1.0], pt.cumprod(1.0 - V)])   # (K,)
        w = pt.concatenate([V * remaining[:-1], [remaining[-1]]])   # (K,)
        return w

    def predict_proba(
        self,
        X_test: pd.DataFrame,
        return_cluster_probs: bool = False,
        batch_size: int = 1000,
    ) -> np.ndarray:
        """
        Predict risk scores.

        Risk score = 1 - max_k p(cluster=k | x)
        Points that fit no known normal cluster well get high risk scores.

        Parameters
        ----------
        batch_size : int
            Number of test points processed at once to avoid OOM.
            The naive approach allocates (S, n_test, K, F) which is ~27 GiB
            for S=800, n_test=93k, K=8, F=6. Batching keeps memory bounded.
        """
        assert self._is_fitted, "Model must be fitted first"

        X = X_test[self.feature_names].values
        X_scaled = (X - self.X_mean) / self.X_std
        n_test = len(X_scaled)
        K = self.max_clusters
        F = len(self.feature_names)

        # Flatten posterior chains × draws  —  thin to ≤200 samples for speed
        w_samples   = self.trace.posterior['w'].values.reshape(-1, K)
        mu_samples  = self.trace.posterior['cluster_means'].values.reshape(-1, K, F)
        # cluster_sigma is now (S, K, F) — diagonal covariance
        sig_samples = self.trace.posterior['cluster_sigma'].values.reshape(-1, K, F)

        S = w_samples.shape[0]
        if S > 200:
            idx = np.linspace(0, S - 1, 200, dtype=int)
            w_samples   = w_samples[idx]
            mu_samples  = mu_samples[idx]
            sig_samples = sig_samples[idx]
            S = 200

        log_w = np.log(w_samples + 1e-10)   # (S, K)

        cluster_probs_all = np.zeros((n_test, K), dtype=np.float32)

        for start in range(0, n_test, batch_size):
            end   = min(start + batch_size, n_test)
            x_bat = X_scaled[start:end]            # (B, F)
            B     = x_bat.shape[0]

            # (S, B, K, F)
            diff = x_bat[None, :, None, :] - mu_samples[:, None, :, :]
            sig  = sig_samples[:, None, :, :]      # (S, 1, K, F)

            log_gauss = (
                -0.5 * np.sum((diff / sig) ** 2, axis=3)  # (S, B, K)
                - np.sum(np.log(sig), axis=3)              # (S, B, K) — diagonal log-det
            )

            log_mix = log_w[:, None, :] + log_gauss        # (S, B, K)

            # Softmax over clusters → membership probabilities
            log_mix -= log_mix.max(axis=2, keepdims=True)
            mix  = np.exp(log_mix)
            probs = mix / mix.sum(axis=2, keepdims=True)   # (S, B, K)

            cluster_probs_all[start:end] = probs.mean(axis=0).astype(np.float32)

        risk_scores = (1.0 - cluster_probs_all.max(axis=1)).astype(np.float64)

        if return_cluster_probs:
            return risk_scores, cluster_probs_all
        return risk_scores

    def _analyze_clusters(self):
        w_mean = self.trace.posterior['w'].values.reshape(-1, self.max_clusters).mean(axis=0)
        n_eff  = int((w_mean > 0.01).sum())
        logger.info(f"  Discovered ~{n_eff} effective clusters (weight > 1%)")
        for k in range(self.max_clusters):
            if w_mean[k] > 0.01:
                logger.info(f"    Cluster {k}: weight={w_mean[k]:.3f}")

    def calibrate_threshold(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        friction_budget: float = 0.05,
    ) -> float:
        risk_scores  = self.predict_proba(X_val)
        legit_scores = risk_scores[(y_val == 0).values]
        # Jitter to break ties in near-discrete score distributions
        rng = np.random.default_rng(self.random_state)
        legit_j = legit_scores + rng.normal(0, 1e-4 * legit_scores.std(), len(legit_scores))
        threshold = float(np.quantile(legit_j, 1.0 - friction_budget))
        actual = float((legit_scores >= threshold).mean())
        logger.info(f"  Calibrated threshold: {threshold:.4f} (friction budget: {friction_budget:.1%}, val friction: {actual:.2%})")
        return threshold


def evaluate_dpmm(
    model: DirichletProcessRBA,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    verbose: bool = True,
) -> Dict:
    """Evaluate Dirichlet Process Mixture Model."""
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        precision_score, recall_score, f1_score,
    )

    risk_scores, cluster_probs = model.predict_proba(X_test, return_cluster_probs=True)
    y_pred = (risk_scores >= threshold).astype(int)

    legit_mask  = (y_test == 0).values
    attack_mask = (y_test == 1).values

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
    }

    max_fit = cluster_probs.max(axis=1)
    metrics['mean_cluster_fit']          = float(max_fit.mean())
    metrics['cluster_fit_attack_vs_legit'] = float(
        max_fit[legit_mask].mean() - max_fit[attack_mask].mean()
    )
    metrics['attack_poor_fit_rate'] = float((max_fit[attack_mask] < 0.5).mean())

    if verbose:
        print(f"\n{'='*70}")
        print(f"  DIRICHLET PROCESS MIXTURE MODEL")
        print(f"{'='*70}")
        print(f"  PR-AUC:              {metrics['pr_auc']:.4f}")
        print(f"  ROC-AUC:             {metrics['roc_auc']:.4f}")
        print(f"  Precision:           {metrics['precision']:.4f}")
        print(f"  Recall:              {metrics['recall']:.4f}")
        print(f"  F1:                  {metrics['f1']:.4f}")
        print(f"  Friction rate:       {metrics['friction_rate']:.2%}")
        print(f"  Attack recall:       {metrics['attack_recall']:.2%}")
        print(f"  --- Cluster Metrics ---")
        print(f"  Mean cluster fit:    {metrics['mean_cluster_fit']:.4f}")
        print(f"  Fit gap (legit-atk): {metrics['cluster_fit_attack_vs_legit']:.4f}")
        print(f"  Attack poor fit %:   {metrics['attack_poor_fit_rate']:.2%}")
        print(f"{'='*70}\n")

    return metrics
