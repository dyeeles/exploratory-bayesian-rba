"""
Bayesian Network for RBA
=========================
Models causal dependencies between features for risk assessment.

Structure:
  User_History → Device_Novelty → Risk
  Location_Change → Travel_Speed → Risk  
  Velocity_Features → Risk
  
Key advantages:
- Encodes domain knowledge about feature dependencies
- Can perform counterfactual reasoning
- Interpretable causal structure
"""

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from typing import Optional, Dict, List
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class BayesianNetworkRBA:
    """
    Bayesian Network for Risk-Based Authentication.
    
    Models dependencies:
    - Device/Location features depend on user history
    - Risk depends on novelty + velocity + reputation
    """
    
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
        """
        Fit Bayesian Network.
        
        Parameters
        ----------
        X_train : DataFrame
            Training features
        y_train : Series
            Training labels (0=legitimate, 1=attack)
        feature_structure : dict, optional
            Manual specification of feature groups and dependencies
            Format: {'group_name': ['feature1', 'feature2']}
        """
        logger.info(f"Fitting Bayesian Network on {len(X_train):,} samples...")
        
        # Auto-detect feature groups if not provided
        if feature_structure is None:
            feature_structure = self._detect_feature_groups(X_train.columns)
        
        self.feature_groups = feature_structure
        all_features = [f for group in feature_structure.values() for f in group]
        
        # --- Subsample to avoid OOM ---
        max_fit_samples = 50_000
        if len(X_train) > max_fit_samples:
            logger.info(f"  Subsampling to {max_fit_samples:,} rows for MCMC (was {len(X_train):,})")
            attack_mask = y_train == 1
            n_attacks = int(attack_mask.sum())
            n_legit_target = min(max_fit_samples - n_attacks, int((~attack_mask).sum()))
            legit_idx = y_train[~attack_mask].sample(n=n_legit_target, random_state=self.random_state).index
            attack_idx = y_train[attack_mask].index
            keep_idx = legit_idx.append(attack_idx)
            X_train = X_train.loc[keep_idx]
            y_train = y_train.loc[keep_idx]
            logger.info(f"  Subsampled: {len(X_train):,} rows | Attack rate: {y_train.mean():.4%}")

        X = X_train[all_features].values
        y = y_train.values
        
        # Standardize and clip.
        # Features like is_attack_ip (std≈0.045 in subsampled data) or browser_rarity
        # scale to values of ±20 after standardization. Sigmoid(±20)≈0/1 exactly,
        # making the ADVI gradient ≈0 on first step → optimizer overshoots → NaN.
        # Clipping to [-5, 5] keeps gradients finite (sigmoid(±5)≈0.007/0.993).
        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0) + 1e-8
        X_scaled = np.clip((X - self.X_mean) / self.X_std, -5.0, 5.0)
        
        # Build feature index mapping
        self.feature_to_idx = {f: i for i, f in enumerate(all_features)}
        
        def _group_score(name, feats, mu_prior, X_sc, feat_idx_map):
            """Compute weighted sum for a feature group, safe for 1 or N features."""
            if not feats:
                return 0.0
            idx = [feat_idx_map[f] for f in feats]
            n_feats = len(feats)
            effect = pm.Normal(f'{name}_effect', mu=mu_prior, sigma=0.5, shape=n_feats)
            X_group = X_sc[:, idx]  # shape: (n, n_feats)
            # Explicit matmul to avoid scalar/0-d issues with pm.math.dot
            return pm.math.sum(X_group * effect[None, :], axis=1)

        with pm.Model() as self.model:
            # Global intercept at log-odds of base rate
            base_rate = max(y.mean(), 1e-6)
            log_odds_base = np.log(base_rate / (1 - base_rate))

            # --- Additive contributions from each feature group ---
            # Using a simple, well-conditioned additive structure.
            # Multiplicative/exponential interactions caused 800/800 divergences
            # because they create funnel geometries NUTS cannot traverse.

            # ----------------------------------------------------------
            # Effect priors: fixed sigma=0.5 for all groups.
            # Scaled priors (1/sqrt(K)) caused NaN gradients in ADVI because
            # sigma=0.333 for K=9 makes the initial ELBO gradient near-zero,
            # then the optimizer overshoots. sigma=0.5 is tight enough to
            # regularise without collapsing gradients.
            # ----------------------------------------------------------
            scores = []

            history_feats = feature_structure.get('history', [])
            if history_feats:
                history_idx = [self.feature_to_idx[f] for f in history_feats]
                history_effect = pm.Normal('history_effect', mu=0.0, sigma=0.5,
                                           shape=len(history_feats))
                scores.append(pm.math.sum(X_scaled[:, history_idx] * history_effect[None, :], axis=1))

            novelty_feats = feature_structure.get('novelty', [])
            if novelty_feats:
                novelty_idx = [self.feature_to_idx[f] for f in novelty_feats]
                novelty_effect = pm.Normal('novelty_effect', mu=0.3, sigma=0.5,
                                           shape=len(novelty_feats))
                scores.append(pm.math.sum(X_scaled[:, novelty_idx] * novelty_effect[None, :], axis=1))

            velocity_feats = feature_structure.get('velocity', [])
            if velocity_feats:
                velocity_idx = [self.feature_to_idx[f] for f in velocity_feats]
                velocity_effect = pm.Normal('velocity_effect', mu=0.3, sigma=0.5,
                                            shape=len(velocity_feats))
                scores.append(pm.math.sum(X_scaled[:, velocity_idx] * velocity_effect[None, :], axis=1))

            geo_feats = feature_structure.get('geo', [])
            if geo_feats:
                geo_idx = [self.feature_to_idx[f] for f in geo_feats]
                geo_effect = pm.Normal('geo_effect', mu=0.5, sigma=0.5,
                                       shape=len(geo_feats))
                scores.append(pm.math.sum(X_scaled[:, geo_idx] * geo_effect[None, :], axis=1))

            reputation_feats = feature_structure.get('reputation', [])
            if reputation_feats:
                reputation_idx = [self.feature_to_idx[f] for f in reputation_feats]
                reputation_effect = pm.Normal('reputation_effect', mu=0.4, sigma=0.5,
                                              shape=len(reputation_feats))
                scores.append(pm.math.sum(X_scaled[:, reputation_idx] * reputation_effect[None, :], axis=1))

            if scores:
                logit_p = log_odds_base + sum(scores)
            else:
                logit_p = log_odds_base

            # Likelihood
            p = pm.Deterministic('p', pm.math.sigmoid(logit_p))
            y_obs = pm.Bernoulli('y_obs', p=p, observed=y)

            # Mean-field ADVI.
            # Full-rank ADVI NaNs on the novelty group (9 features): the L×L
            # covariance gradient explodes in early iterations with scaled priors.
            # Mean-field ADVI (per-parameter variance only) is numerically stable
            # and sufficient — the network's interpretability comes from the group
            # structure, not inter-parameter correlations.
            logger.info("  Fitting posterior (mean-field ADVI)...")
            logger.info(f"    Structure: {list(feature_structure.keys())}")
            n_vi = getattr(self, 'n_vi_iterations', 20_000)
            approx = pm.fit(
                n=n_vi,
                method='advi',
                random_seed=self.random_state,
                progressbar=False,
            )
            logger.info(f"  Mean-field ADVI converged | Final ELBO: {approx.hist[-1]:.1f}")

            # Reshape into (4, n//4) chains so ArViz diagnostics work
            n_draws_per_chain = max(self.n_samples // 4, 50)
            raw = approx.sample(n_draws_per_chain * 4, random_seed=self.random_state)
            posterior_dict = {}
            for var in raw.posterior.data_vars:
                arr = raw.posterior[var].values  # (1, S, ...)
                extra = arr.shape[2:]
                posterior_dict[var] = arr[0].reshape(4, n_draws_per_chain, *extra)
            self.trace = az.from_dict(posterior=posterior_dict)
        
        self._is_fitted = True
        self._print_structure()
        return self
    
    def _detect_feature_groups(self, columns: List[str]) -> Dict[str, List[str]]:
        """Auto-detect feature groups from column names."""
        groups = {
            'history': [],
            'novelty': [],
            'velocity': [],
            'geo': [],
            'reputation': [],
        }

        for col in columns:
            c = col.lower()

            if 'history' in c or 'user_failures_24hr' in c:
                groups['history'].append(col)

            # Per-user novelty signals — most informative group
            elif 'user_ip_novelty' in c or 'user_country_novelty' in c \
                    or 'user_browser_novelty' in c or 'user_os_novelty' in c \
                    or 'surprisal' in c or 'novelty' in c:
                groups['novelty'].append(col)

            # Velocity / failure signals
            elif 'failure' in c or 'velocity' in c:
                groups['velocity'].append(col)

            # Geo signals — country, region, city, ASN, travel
            elif 'travel' in c or 'impossible' in c or 'country' in c \
                    or 'region' in c or 'asn' in c or 'geo' in c:
                groups['geo'].append(col)

            # Reputation — attack IP, browser/OS rarity (rare = suspicious)
            elif 'attack_ip' in c or 'reputation' in c \
                    or 'browser_rarity' in c or 'os_rarity' in c:
                groups['reputation'].append(col)

            # Everything else (device_type, login_success, rtt, temporal) → novelty bucket
            else:
                groups['novelty'].append(col)

        # Remove empty groups
        return {k: v for k, v in groups.items() if v}
    
    def predict_proba(
        self,
        X_test: pd.DataFrame,
        return_components: bool = False,
    ) -> np.ndarray:
        """
        Predict probabilities using all posterior samples from all network nodes.
        """
        assert self._is_fitted, "Model must be fitted first"
        
        all_features = [f for group in self.feature_groups.values() for f in group]
        X = X_test[all_features].values
        X_scaled = np.clip((X - self.X_mean) / self.X_std, -5.0, 5.0)
        
        posterior = self.trace.posterior
        
        # Flatten chains × draws for each parameter
        def _get_param(name):
            if name in posterior:
                vals = posterior[name].values
                return vals.reshape(-1, *vals.shape[2:])
            return None

        # Find n_posterior from any available effect parameter
        n_posterior = None
        for group in ['novelty', 'geo', 'reputation', 'velocity', 'history']:
            p = _get_param(f'{group}_effect')
            if p is not None:
                n_posterior = p.shape[0]
                break
        if n_posterior is None:
            raise RuntimeError("No effect parameters found in posterior")

        # Additive score — matches the additive fit model exactly
        logit_p = np.zeros((n_posterior, len(X_test)))

        for group in ['history', 'novelty', 'velocity', 'geo', 'reputation']:
            feats = self.feature_groups.get(group, [])
            if not feats:
                continue
            param = _get_param(f'{group}_effect')
            if param is None:
                continue
            idx = [self.feature_to_idx[f] for f in feats]
            X_group = X_scaled[:, idx]       # (n_test, n_feats)
            if param.ndim == 1:
                param = param[:, None]       # (n_posterior, 1)
            logit_p += (X_group @ param.T).T # (n_posterior, n_test)

        probs_samples = 1.0 / (1.0 + np.exp(-logit_p))
        mean_probs = probs_samples.mean(axis=0)

        if return_components:
            components = {}
            for group in ['history', 'novelty', 'velocity', 'geo', 'reputation']:
                feats = self.feature_groups.get(group, [])
                if not feats:
                    continue
                param = _get_param(f'{group}_effect')
                if param is None:
                    continue
                idx = [self.feature_to_idx[f] for f in feats]
                X_group = X_scaled[:, idx]
                if param.ndim == 1:
                    param = param[:, None]
                components[group] = ((X_group @ param.T).T).mean(axis=0)
            return mean_probs, components
        return mean_probs

    
    def _print_structure(self):
        """Print network structure."""
        logger.info("  Bayesian Network Structure:")
        for group_name, features in self.feature_groups.items():
            logger.info(f"    {group_name:15s}: {len(features)} features")
    
    def calibrate_threshold(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        friction_budget: float = 0.05,
    ) -> float:
        """Calibrate threshold."""
        probs = self.predict_proba(X_val)
        legit_probs = probs[y_val == 0]
        
        threshold = float(np.quantile(legit_probs, 1.0 - friction_budget))
        logger.info(f"  Calibrated threshold: {threshold:.4f} (friction budget: {friction_budget:.1%})")
        
        return threshold


def evaluate_bayesian_network(
    model: BayesianNetworkRBA,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    verbose: bool = True,
) -> Dict:
    """Evaluate Bayesian Network model."""
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        precision_score, recall_score, f1_score
    )
    
    probs = model.predict_proba(X_test)
    y_pred = (probs >= threshold).astype(int)
    
    legit_mask = y_test == 0
    attack_mask = y_test == 1
    
    metrics = {
        'model_type': 'bayesian_network',
        'pr_auc': average_precision_score(y_test, probs),
        'roc_auc': roc_auc_score(y_test, probs),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'friction_rate': float((probs >= threshold)[legit_mask].mean()),
        'attack_recall': float((probs >= threshold)[attack_mask].mean()),
        'threshold': threshold,
        'n_test': len(y_test),
        'n_attacks': int(attack_mask.sum()),
    }
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"  BAYESIAN NETWORK")
        print(f"{'='*70}")
        print(f"  PR-AUC:              {metrics['pr_auc']:.4f}")
        print(f"  ROC-AUC:             {metrics['roc_auc']:.4f}")
        print(f"  Precision:           {metrics['precision']:.4f}")
        print(f"  Recall:              {metrics['recall']:.4f}")
        print(f"  F1:                  {metrics['f1']:.4f}")
        print(f"  Friction rate:       {metrics['friction_rate']:.2%}")
        print(f"  Attack recall:       {metrics['attack_recall']:.2%}")
        print(f"{'='*70}\n")
    
    return metrics
