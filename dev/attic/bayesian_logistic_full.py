"""
Bayesian Logistic Regression with Informative Priors
=====================================================
Uses hierarchical priors informed by domain knowledge about RBA features.

Key advantages:
- Full posterior distributions (not just point estimates)
- Uncertainty quantification on every prediction
- Natural regularization through priors
- Interpretable: can examine posterior of each coefficient
"""

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from typing import Optional, Dict, Tuple
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class BayesianLogisticRBA:
    """
    Bayesian Logistic Regression for Risk-Based Authentication.
    
    Uses informative priors based on domain knowledge:
    - Device/location novelty features → positive effect on risk (μ > 0)
    - Velocity features → positive effect on risk (μ > 0)  
    - User history features → regularizing effect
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
        max_fit_samples: int = 50_000,
        n_vi_iterations: int = 30_000,
    ) -> "BayesianLogisticRBA":
        """
        Fit Bayesian logistic regression using ADVI (variational inference).

        Why ADVI instead of NUTS?
        -------------------------
        At attack rates of ~0.05%, the Bernoulli log-likelihood creates an
        extremely skewed posterior — the intercept must sit near log(0.001) ~ -6.9
        and the curvature near p~0 is severe. NUTS diverges on every draw regardless
        of tuning steps or reparameterization. ADVI fits a Gaussian approximation
        to the posterior via gradient descent, handles this geometry fine, and runs
        in seconds. Posterior samples drawn from the ADVI fit are stored in
        self.trace in the same InferenceData format as NUTS, so all downstream
        code (predict_proba, get_feature_importance, calibrate_threshold) is unchanged.

        Parameters
        ----------
        X_train : DataFrame
        y_train : Series  (0=legit, 1=attack)
        feature_priors : dict, optional  {feature_name: (mu, sigma)}
        max_fit_samples : int
            Subsample cap — 50k is plenty for stable ADVI convergence.
        n_vi_iterations : int
            Number of ADVI gradient steps.
        """
        logger.info(f"Fitting Bayesian Logistic Regression on {len(X_train):,} samples...")
        logger.info(f"  Features: {X_train.shape[1]}, Attack rate: {y_train.mean():.4%}")

        # Subsample — keep all attacks, sample legit proportionally
        if len(X_train) > max_fit_samples:
            logger.info(f"  Subsampling to {max_fit_samples:,} rows for ADVI (was {len(X_train):,})")
            attack_mask = y_train == 1
            n_attacks = int(attack_mask.sum())
            n_legit_target = min(max_fit_samples - n_attacks, int((~attack_mask).sum()))
            legit_idx = y_train[~attack_mask].sample(n=n_legit_target, random_state=self.random_state).index
            keep_idx = legit_idx.append(y_train[attack_mask].index)
            X_train = X_train.loc[keep_idx]
            y_train = y_train.loc[keep_idx]
            logger.info(f"  Subsampled: {len(X_train):,} rows | Attack rate: {y_train.mean():.4%}")

        self.feature_names = list(X_train.columns)
        X = X_train.values
        y = y_train.values

        self.X_mean = X.mean(axis=0)
        self.X_std  = X.std(axis=0) + 1e-8
        X_scaled = (X - self.X_mean) / self.X_std

        if feature_priors is None:
            feature_priors = self._get_default_priors()

        base_rate = float(y.mean())
        log_odds_base = float(np.log(base_rate / (1 - base_rate)))
        logger.info(f"  Base log-odds: {log_odds_base:.2f}  (attack rate {base_rate:.4%})")

        with pm.Model() as self.model:
            # Non-centered intercept: unit-normal offset scaled to actual log-odds.
            # Keeps the sampled variable near zero regardless of base rate,
            # which is critical when base rate is extreme (0.05%).
            intercept_offset = pm.Normal('intercept_offset', mu=0.0, sigma=1.0)
            intercept = pm.Deterministic('intercept', log_odds_base + intercept_offset * 2.0)

            # Feature coefficients with domain-informed priors
            coeffs = []
            for feat_name in self.feature_names:
                mu_prior, sigma_prior = feature_priors.get(feat_name, (0.5, 1.5))
                coeff = pm.Normal(f'beta_{feat_name}', mu=mu_prior, sigma=sigma_prior)
                coeffs.append(coeff)

            logit_p = intercept + pm.math.dot(X_scaled, pm.math.stack(coeffs))
            p = pm.Deterministic('p', pm.math.sigmoid(logit_p))
            y_obs = pm.Bernoulli('y_obs', p=p, observed=y)

            # Full-rank ADVI: captures parameter correlations (unlike mean-field ADVI
            # which underestimates posterior variance and miscalibrates thresholds).
            # Falls back to mean-field if full-rank fails.
            logger.info(f"  Running full-rank ADVI ({n_vi_iterations:,} iterations)...")
            try:
                approx = pm.fit(
                    n=n_vi_iterations,
                    method='fullrank_advi',
                    random_seed=self.random_state,
                    progressbar=False,
                )
                logger.info(f"  Full-rank ADVI converged | Final ELBO: {approx.hist[-1]:.1f}")
            except Exception as e:
                logger.warning(f"  Full-rank ADVI failed ({e}), falling back to mean-field ADVI")
                approx = pm.fit(
                    n=n_vi_iterations,
                    method='advi',
                    random_seed=self.random_state,
                    progressbar=False,
                )
                logger.info(f"  Mean-field ADVI converged | Final ELBO: {approx.hist[-1]:.1f}")

            # Draw posterior samples and reshape (1, S) → (4, S//4) using arviz.from_dict
            # so diagnostics see 4 proper chains instead of a single flat chain.
            import arviz as az_local
            n_draws_per_chain = max(self.n_samples // 4, 50)
            raw_trace = approx.sample(n_draws_per_chain * 4, random_seed=self.random_state)

            posterior_dict = {}
            for var in raw_trace.posterior.data_vars:
                arr = raw_trace.posterior[var].values  # (1, S, ...)
                extra = arr.shape[2:]
                # Reshape flat samples into (4, S//4, ...)
                posterior_dict[var] = arr[0].reshape(4, n_draws_per_chain, *extra)

            self.trace = az_local.from_dict(posterior=posterior_dict)

        self._is_fitted = True
        self._print_summary()
        return self
    
    def _get_default_priors(self) -> Dict[str, Tuple[float, float]]:
        """
        Domain-informed priors for RBA features.
        Returns dict of {feature_name: (prior_mean, prior_std)}
        """
        priors = {}
        for feat in self.feature_names:
            f = feat.lower()

            # Per-user novelty: seeing a new IP/country/browser/OS for this user → risk up
            if 'user_ip_novelty' in f:
                priors[feat] = (1.5, 0.8)
            elif 'user_country_novelty' in f:
                priors[feat] = (1.2, 0.8)
            elif 'user_browser_novelty' in f or 'user_os_novelty' in f:
                priors[feat] = (0.8, 0.8)

            # Global rarity: rare ASN/browser/OS/region globally → moderate risk signal
            elif 'asn_rarity' in f:
                priors[feat] = (1.0, 1.0)
            elif 'browser_rarity' in f or 'os_rarity' in f:
                priors[feat] = (0.5, 1.0)
            elif 'region_rarity' in f:
                priors[feat] = (0.5, 1.0)

            # Temporal: logins at unusual hours or weekends → weakly positive
            elif 'hour_of_day' in f or 'is_weekend' in f:
                priors[feat] = (0.2, 1.0)

            # Original features
            elif 'surprisal' in f or 'novelty' in f:
                priors[feat] = (1.5, 0.8)
            elif 'failure' in f or 'velocity' in f:
                priors[feat] = (1.0, 1.0)
            elif 'impossible' in f or 'travel' in f:
                priors[feat] = (2.0, 0.5)
            elif 'attack_ip' in f:
                priors[feat] = (1.5, 0.7)

            # Default: weakly informative
            else:
                priors[feat] = (0.3, 1.5)

        return priors
    
    def predict_proba(
        self,
        X_test: pd.DataFrame,
        return_uncertainty: bool = False,
    ) -> np.ndarray:
        """
        Predict probabilities with optional uncertainty quantification.
        
        Parameters
        ----------
        X_test : DataFrame
            Test features
        return_uncertainty : bool
            If True, returns (mean, std) tuple; else just mean
            
        Returns
        -------
        probs : array
            If return_uncertainty=False: mean predicted probabilities
            If return_uncertainty=True: (mean, std) tuple
        """
        assert self._is_fitted, "Model must be fitted first"

        X = X_test[self.feature_names].values
        X_scaled = (X - self.X_mean) / self.X_std

        # Get posterior mean logit score — averaging logits before sigmoid
        # avoids the probability compression issue at very low base rates.
        intercept_samples = self.trace.posterior['intercept'].values.flatten()
        coeff_samples = np.array([
            self.trace.posterior[f'beta_{f}'].values.flatten()
            for f in self.feature_names
        ]).T  # (S, n_features)

        logits_all = intercept_samples[:, None] + (X_scaled @ coeff_samples.T).T
        mean_probs = (1.0 / (1.0 + np.exp(-logits_all))).mean(axis=0)

        if return_uncertainty:
            probs_all = 1.0 / (1.0 + np.exp(-logits_all))
            std_probs = probs_all.std(axis=0)
            return mean_probs, std_probs
        else:
            return mean_probs

    def predict_logit(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return mean posterior logit score (pre-sigmoid).
        More spread than probabilities at low base rates; use for thresholding."""
        assert self._is_fitted, "Model must be fitted first"
        X = X_test[self.feature_names].values
        X_scaled = (X - self.X_mean) / self.X_std
        intercept_samples = self.trace.posterior['intercept'].values.flatten()
        coeff_samples = np.array([
            self.trace.posterior[f'beta_{f}'].values.flatten()
            for f in self.feature_names
        ]).T
        return (intercept_samples[:, None] + (X_scaled @ coeff_samples.T).T).mean(axis=0)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get posterior summaries of feature coefficients.
        
        Returns DataFrame with mean, std, and credible intervals.
        """
        assert self._is_fitted, "Model must be fitted first"
        
        results = []
        for feat_name in self.feature_names:
            samples = self.trace.posterior[f'beta_{feat_name}'].values.flatten()
            
            results.append({
                'feature': feat_name,
                'posterior_mean': samples.mean(),
                'posterior_std': samples.std(),
                'ci_2.5%': np.percentile(samples, 2.5),
                'ci_97.5%': np.percentile(samples, 97.5),
                'prob_positive': (samples > 0).mean(),
            })
        
        df = pd.DataFrame(results).sort_values('posterior_mean', ascending=False)
        return df
    
    def _print_summary(self):
        """Print posterior summary."""
        logger.info("  Posterior summary:")
        summary = az.summary(self.trace, var_names=['intercept'] + [f'beta_{f}' for f in self.feature_names])
        
        # Show top 5 most important features
        coeff_means = []
        for feat in self.feature_names:
            mean_val = self.trace.posterior[f'beta_{feat}'].values.mean()
            coeff_means.append((feat, mean_val))
        
        coeff_means.sort(key=lambda x: abs(x[1]), reverse=True)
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
        Calibrate threshold in logit space to meet friction budget.

        Logit scores are used instead of probabilities because with very low
        attack rates (~0.05%), sigmoid compresses all legit scores into a tiny
        probability range (e.g. 0.001-0.006). A tiny absolute difference like
        0.005 vs 0.006 can shift friction from 5% to 10%. Logit space is
        naturally spread out and makes the threshold robust to scale.
        """
        logits = self.predict_logit(X_val)
        legit_logits = logits[(y_val == 0).values]

        # ADVI scores have genuine discrete clusters (discrete features like
        # login_success and device_type dominate, creating a small number of
        # distinct logit values). np.quantile(x, 0.95) returns a value that
        # sits inside a large cluster, causing (x >= threshold).mean() to jump
        # from ~9% to ~0.7% with no point at exactly 5%.
        #
        # Fix: scan unique logit values and find the highest threshold where
        # (legit_logits >= threshold).mean() stays <= friction_budget.
        # This enforces the hard <=5% constraint while being as permissive as possible.
        unique_vals = np.unique(legit_logits)  # ascending
        threshold = float(unique_vals[-1])     # start maximally conservative
        actual = 0.0
        for v in sorted(unique_vals, reverse=True):
            f = float((legit_logits >= v).mean())
            if f <= friction_budget:
                threshold = float(v)
                actual = f
            else:
                break  # going lower only increases friction

        logger.info(f"  Calibrated threshold (logit): {threshold:.4f} "
                    f"(target: {friction_budget:.1%}, val friction: {actual:.2%})")
        return threshold


def evaluate_bayesian_logistic(
    model: BayesianLogisticRBA,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    verbose: bool = True,
) -> Dict:
    """
    Evaluate Bayesian Logistic Regression model.
    
    Returns metrics dict including uncertainty-based metrics.
    """
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        precision_score, recall_score, f1_score
    )
    
    # Logit scores for threshold comparison (threshold is in logit space)
    logit_scores = model.predict_logit(X_test)
    mean_probs, std_probs = model.predict_proba(X_test, return_uncertainty=True)

    # Use strict > to match calibrate_threshold semantics (avoids tied-score overshoot)
    y_pred = (logit_scores >= threshold).astype(int)

    # Standard metrics
    legit_mask = (y_test == 0).values
    attack_mask = (y_test == 1).values

    metrics = {
        'model_type': 'bayesian_logistic',
        'pr_auc': average_precision_score(y_test, logit_scores),
        'roc_auc': roc_auc_score(y_test, logit_scores),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'friction_rate': float((logit_scores >= threshold)[legit_mask].mean()),
        'attack_recall': float((logit_scores >= threshold)[attack_mask].mean()),
        'threshold': threshold,
        'n_test': len(y_test),
        'n_attacks': int(attack_mask.sum()),
    }

    # Uncertainty in LOGIT space — probability-space std is always ~0.0004 at p~0.001
    # regardless of actual posterior spread. Logit std is the meaningful quantity.
    posterior = model.trace.posterior
    intercept_samples = posterior['intercept'].values.flatten()
    coeff_samples = np.array([
        posterior[f'beta_{f}'].values.flatten()
        for f in model.feature_names
    ]).T  # (S, F)
    X = X_test[model.feature_names].values
    X_scaled = (X - model.X_mean) / model.X_std
    logits_all = intercept_samples[:, None] + (X_scaled @ coeff_samples.T).T  # (S, N)
    std_logits = logits_all.std(axis=0)  # (N,) — posterior std in logit space

    metrics['mean_uncertainty'] = float(std_logits.mean())
    metrics['uncertainty_attack_vs_legit'] = float(
        std_logits[attack_mask].mean() - std_logits[legit_mask].mean()
    )
    
    # High-uncertainty cases — use logit std (std_probs is always ~0.0004 at p~0.001)
    high_uncertainty = std_logits > std_logits.mean() + std_logits.std()
    metrics['frac_high_uncertainty'] = float(high_uncertainty.mean())
    metrics['attack_rate_high_uncertainty'] = float(
        y_test.values[high_uncertainty].mean() if high_uncertainty.any() else 0
    )
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"  BAYESIAN LOGISTIC REGRESSION")
        print(f"{'='*70}")
        print(f"  PR-AUC:              {metrics['pr_auc']:.4f}")
        print(f"  ROC-AUC:             {metrics['roc_auc']:.4f}")
        print(f"  Precision:           {metrics['precision']:.4f}")
        print(f"  Recall:              {metrics['recall']:.4f}")
        print(f"  F1:                  {metrics['f1']:.4f}")
        print(f"  Friction rate:       {metrics['friction_rate']:.2%}")
        print(f"  Attack recall:       {metrics['attack_recall']:.2%}")
        print(f"  --- Uncertainty Metrics ---")
        print(f"  Mean uncertainty:    {metrics['mean_uncertainty']:.4f}")
        print(f"  High uncertainty %:  {metrics['frac_high_uncertainty']:.2%}")
        print(f"  Attack rate (high unc): {metrics['attack_rate_high_uncertainty']:.2%}")
        print(f"{'='*70}\n")
    
    return metrics
