"""
Bayesian Network for RBA
=========================
Additive group-structured model: features are assigned to semantic groups
(novelty, geo, reputation, etc.) each with its own effect vector. This gives
an interpretable causal structure without the funnel geometry that makes
multiplicative/exponential interactions unusable with HMC.

Mean-field ADVI is used rather than full-rank because the novelty group
(~4 per-user surprise features) can cause NaN gradients in the full-rank
covariance matrix during early iterations with scaled priors.

Feature inputs are expected to be Bayesian surprise scores as produced by
engineer_features() in bayesian_comparison.py:
  - novelty group:    per-user Beta-Binomial KL scores (ip, country, browser, OS)
  - reputation group: global Gamma-Poisson KL scores (ASN, browser, OS, region)
"""

import logging
import warnings

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from typing import Dict, List, Optional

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


class BayesianNetworkRBA:
    """Bayesian Network for Risk-Based Authentication with group-structured effects."""

    def __init__(
        self,
        n_samples: int = 1000,
        n_tune: int = 500,
        n_vi_iterations: int = 20_000,
        random_state: int = 42,
    ):
        self.n_samples = n_samples
        self.n_tune = n_tune
        self.n_vi_iterations = n_vi_iterations
        self.random_state = random_state

        self.model = None
        self.trace = None
        self.feature_groups = None
        self._is_fitted = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        feature_structure: Optional[Dict[str, List[str]]] = None,
    ) -> "BayesianNetworkRBA":
        logger.info(f"Fitting Bayesian Network on {len(X_train):,} samples...")

        if feature_structure is None:
            feature_structure = self._detect_feature_groups(X_train.columns)
        self.feature_groups = feature_structure

        all_features = [f for group in feature_structure.values() for f in group]

        if len(X_train) > 50_000_000_000:
            X_train, y_train = _subsample_legit(X_train, y_train, 50_000_000_000, self.random_state)
            logger.info(f"  Subsampled to {len(X_train):,} rows | attack rate: {y_train.mean():.4%}")

        X = X_train[all_features].values
        y = y_train.values

        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0) + 1e-8
        # Clip prevents sigmoid saturation at ±∞ when rare features (e.g. is_attack_ip,
        # std≈0.045) scale to ±20 after standardization.
        X_scaled = np.clip((X - self.X_mean) / self.X_std, -5.0, 5.0)
        self.feature_to_idx = {f: i for i, f in enumerate(all_features)}

        GROUP_PRIORS = {
            'history':    0.0,
            'novelty':    0.3,
            'velocity':   0.3,
            'geo':        0.5,
            'reputation': 0.4,
        }

        with pm.Model() as self.model:
            base_rate = max(y.mean(), 1e-6)
            log_odds_base = np.log(base_rate / (1 - base_rate))

            scores = []
            for group, feats in feature_structure.items():
                if not feats:
                    continue
                idx = [self.feature_to_idx[f] for f in feats]
                mu_prior = GROUP_PRIORS.get(group, 0.0)
                # sigma=0.5: tight enough to regularize, large enough that ADVI
                # gradients don't collapse to zero on the first step.
                effect = pm.Normal(f'{group}_effect', mu=mu_prior, sigma=0.5, shape=len(feats))
                scores.append(pm.math.sum(X_scaled[:, idx] * effect[None, :], axis=1))

            logit_p = log_odds_base + (sum(scores) if scores else 0)
            p = pm.Deterministic('p', pm.math.sigmoid(logit_p))
            pm.Bernoulli('y_obs', p=p, observed=y)

            logger.info(f"  Mean-field ADVI | groups: {list(feature_structure.keys())}")
            approx = pm.fit(
                n=self.n_vi_iterations, method='advi',
                random_seed=self.random_state, progressbar=False,
            )
            logger.info(f"  ADVI done | ELBO: {approx.hist[-1]:.1f}")

            n_draws_per_chain = max(self.n_samples // 4, 50)
            raw = approx.sample(n_draws_per_chain * 4, random_seed=self.random_state)
            self.trace = _reshape_posterior(raw, n_draws_per_chain)

        self._is_fitted = True
        for group, feats in self.feature_groups.items():
            logger.info(f"    {group:15s}: {len(feats)} features")
        return self

    def _detect_feature_groups(self, columns: List[str]) -> Dict[str, List[str]]:
        """
        Assign features to semantic groups based on the Bayesian surprise naming
        convention. Per-user surprise features (Beta-Binomial KL) go into the
        'novelty' group; global surprise features (Gamma-Poisson KL) go into
        'reputation'. This preserves the interpretable group-structured model
        while reflecting the information-theoretic semantics of each score type.
        """
        groups: Dict[str, List[str]] = {
            'history': [], 'novelty': [], 'velocity': [], 'geo': [], 'reputation': [],
        }
        for col in columns:
            c = col.lower()
            if 'history' in c or 'user_failures_24hr' in c:
                groups['history'].append(col)
            # Per-user surprise (Beta-Binomial KL) — individual deviation from history
            elif any(x in c for x in ('ip_surprise_user', 'country_surprise_user',
                                       'browser_surprise_user', 'os_surprise_user')):
                groups['novelty'].append(col)
            elif 'failure' in c or 'velocity' in c:
                groups['velocity'].append(col)
            elif any(x in c for x in ('travel', 'impossible', 'country', 'region', 'asn', 'geo')):
                groups['geo'].append(col)
            # Global surprise (Gamma-Poisson KL) — population-level rarity
            elif any(x in c for x in ('asn_surprise_global', 'browser_surprise_global',
                                       'os_surprise_global', 'region_surprise_global',
                                       'attack_ip', 'reputation')):
                groups['reputation'].append(col)
            # Catch-all for any other *_surprise_* columns not matched above
            elif 'surprise' in c:
                groups['novelty'].append(col)
            else:
                groups['novelty'].append(col)
        return {k: v for k, v in groups.items() if v}

    def predict_proba(
        self,
        X_test: pd.DataFrame,
        return_components: bool = False,
    ) -> np.ndarray:
        assert self._is_fitted

        all_features = [f for group in self.feature_groups.values() for f in group]
        X_scaled = np.clip(
            (X_test[all_features].values - self.X_mean) / self.X_std, -5.0, 5.0
        )
        posterior = self.trace.posterior

        def _get_param(name):
            if name not in posterior:
                return None
            vals = posterior[name].values
            return vals.reshape(-1, *vals.shape[2:])

        # Figure out n_posterior from whichever group effect we find first
        n_posterior = next(
            (p.shape[0] for g in self.feature_groups
             if (p := _get_param(f'{g}_effect')) is not None),
            None,
        )
        if n_posterior is None:
            raise RuntimeError("No effect parameters found in posterior")

        logit_p = np.zeros((n_posterior, len(X_test)))
        components = {}

        for group, feats in self.feature_groups.items():
            param = _get_param(f'{group}_effect')
            if param is None:
                continue
            idx = [self.feature_to_idx[f] for f in feats]
            X_group = X_scaled[:, idx]
            if param.ndim == 1:
                param = param[:, None]
            contrib = (X_group @ param.T).T
            logit_p += contrib
            if return_components:
                components[group] = contrib.mean(axis=0)

        mean_probs = (1.0 / (1.0 + np.exp(-logit_p))).mean(axis=0)
        return (mean_probs, components) if return_components else mean_probs

    def calibrate_threshold(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        friction_budget: float = 0.05,
    ) -> float:
        probs = self.predict_proba(X_val)
        legit_probs = probs[y_val == 0]
        threshold = float(np.quantile(legit_probs, 1.0 - friction_budget))
        logger.info(f"  Threshold: {threshold:.4f} | friction budget: {friction_budget:.1%}")
        return threshold


def evaluate_bayesian_network(
    model: BayesianNetworkRBA,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    verbose: bool = True,
) -> Dict:
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        precision_score, recall_score, f1_score,
    )

    probs = model.predict_proba(X_test)
    y_pred = (probs >= threshold).astype(int)
    legit_mask = y_test == 0
    attack_mask = y_test == 1

    metrics = {
        'model_type':    'bayesian_network',
        'pr_auc':        average_precision_score(y_test, probs),
        'roc_auc':       roc_auc_score(y_test, probs),
        'precision':     precision_score(y_test, y_pred, zero_division=0),
        'recall':        recall_score(y_test, y_pred, zero_division=0),
        'f1':            f1_score(y_test, y_pred, zero_division=0),
        'friction_rate': float((probs >= threshold)[legit_mask].mean()),
        'attack_recall': float((probs >= threshold)[attack_mask].mean()),
        'threshold':     threshold,
        'n_test':        len(y_test),
        'n_attacks':     int(attack_mask.sum()),
    }

    if verbose:
        print(f"\n{'='*70}")
        print(f"  BAYESIAN NETWORK")
        print(f"{'='*70}")
        for k, v in metrics.items():
            if k in ('model_type', 'n_test', 'n_attacks', 'threshold'):
                continue
            print(f"  {k:<35s}: {v:.4f}")
        print(f"{'='*70}\n")

    return metrics
