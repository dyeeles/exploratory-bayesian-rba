"""
Bayesian RBA Comparison Framework
==================================
Runs and compares three Bayesian approaches:
  1. Bayesian Logistic Regression with Informative Priors
  2. Dirichlet Process Mixture Models
  3. Bayesian Networks with Structure Learning

Usage:
    python bayesian_comparison.py --data <path> --sample 0.01
"""

import argparse
import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from bayesian_logistic import BayesianLogisticRBA, evaluate_bayesian_logistic
from bayesian_network import BayesianNetworkRBA, evaluate_bayesian_network
from dirichlet_process import DirichletProcessRBA, evaluate_dpmm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_and_prepare_data(
    data_path: str,
    sample_frac: float = 0.01,
    keep_all_attacks: bool = True,
) -> pd.DataFrame:
    """
    Load RBA dataset, keeping all attacks and downsampling legitimate logins.
    Attacks are rare (~0.1%), so keeping them all preserves maximum signal.
    """
    logger.info(f"Loading {data_path} (legit_sample={sample_frac:.1%}, keep_all_attacks={keep_all_attacks})...")

    chunks = []
    total_attacks = total_legit_seen = 0

    for chunk_num, chunk in enumerate(pd.read_csv(data_path, chunksize=1_000_000), 1):
        attacks = chunk[chunk['Is Account Takeover'] == 1]
        legit = chunk[chunk['Is Account Takeover'] == 0]

        total_attacks += len(attacks)
        total_legit_seen += len(legit)

        legit_sampled = legit.sample(frac=sample_frac, random_state=42)
        attacks_sampled = attacks if keep_all_attacks else attacks.sample(frac=sample_frac, random_state=42)

        if len(attacks_sampled) > 0 or len(legit_sampled) > 0:
            chunks.append(pd.concat([legit_sampled, attacks_sampled], ignore_index=True))

        if chunk_num % 5 == 0:
            logger.info(f"  ... {chunk_num}M rows processed | {total_attacks:,} attacks so far")

    df = pd.concat(chunks, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    attack_count = df['Is Account Takeover'].sum()
    attack_rate = df['Is Account Takeover'].mean()

    logger.info(f"  Loaded {len(df):,} rows | Attacks: {attack_count:,} ({attack_rate:.2%})")
    logger.info(f"  Original: {total_legit_seen:,} legit, {total_attacks:,} attacks")

    if attack_count < 100:
        logger.warning(f"Only {attack_count} attacks found — signal may be very limited. "
                       "Consider 'Is Attack IP' if 'Is Account Takeover' has insufficient coverage.")
    if attack_rate < 0.001:
        logger.warning(f"Attack rate very low ({attack_rate:.4%}) — models may struggle with class imbalance.")

    return df


def _beta_binomial_surprise(
    df: pd.DataFrame,
    group_cols: list,
    value_col: str,
    alpha0: float = 1.0,
    beta0: float = 1.0,
) -> pd.Series:
    """
    Bayesian surprise for a binary or categorical feature using a Beta-Binomial
    model. Surprise is the KL divergence KL(posterior || prior) after observing
    the current event.

    For each (group, value) pair we maintain a running Beta(alpha, beta) posterior
    over p(seeing this value | group). When a new observation arrives:
      - prior:     Beta(alpha_t,   beta_t)
      - posterior: Beta(alpha_t+1, beta_t) [if event seen] or Beta(alpha_t, beta_t+1)
      - KL = ln(B(alpha0,beta0)/B(alpha_t,beta_t)) - closed form via digamma

    Using digamma form of KL(Beta(a,b) || Beta(c,d)):
      KL = ln B(c,d) - ln B(a,b) + (a-c)*psi(a) + (b-d)*psi(b) - (a+b-c-d)*psi(a+b)

    Here prior = Beta(alpha0, beta0), posterior = Beta(alpha0+k, beta0+n-k) where
    n = cumulative observations so far and k = cumulative hits. We compute this
    *before* updating counts for the current row (leave-one-out style), so first
    occurrences get the full prior surprise.

    alpha0=1, beta0=1 (uniform prior) is correct for IP/browser — we have no
    pre-existing belief about which IPs a user has seen. For geo features a
    slightly heavier beta0=5 could be used to reflect that most users stay in
    one region, but uniform is safer without user history.
    """
    from scipy.special import betaln, digamma

    def kl_beta(a_post, b_post, a_prior, b_prior):
        """KL(Beta(a_post, b_post) || Beta(a_prior, b_prior))"""
        return (
            betaln(a_prior, b_prior) - betaln(a_post, b_post)
            + (a_post - a_prior) * digamma(a_post)
            + (b_post - b_prior) * digamma(b_post)
            - (a_post + b_post - a_prior - b_prior) * digamma(a_post + b_post)
        )

    surprise = np.zeros(len(df), dtype=np.float64)
    # Cumulative counts per group key: {key: [n_obs, n_hits]}
    counts: dict = {}

    group_vals = df[group_cols].values if group_cols else None
    feature_vals = df[value_col].values

    for i in range(len(df)):
        gkey = tuple(group_vals[i]) if group_cols else ()
        val = feature_vals[i]

        # Use (group_key, value) as the hit-count key
        hit_key = (gkey, val)
        state = counts.get(hit_key, [0, 0])  # [n_obs_for_this_value, total_from_group]
        n_hit, n_total = state

        # Total observations from this group (for denominator)
        group_state = counts.get(('__total__', gkey), [0])
        n_group = group_state[0]

        # Prior: Beta(alpha0, beta0) — uninformative
        a_prior, b_prior = alpha0, beta0

        # Posterior *before* this observation (leave-one-out)
        a_post = a_prior + n_hit
        b_post = b_prior + max(n_group - n_hit, 0)

        surprise[i] = kl_beta(a_post, b_post, a_prior, b_prior)

        # Update counts
        counts[hit_key] = [n_hit + 1, n_total + 1]
        counts[('__total__', gkey)] = [n_group + 1]

    return pd.Series(surprise, index=df.index)


def _global_bayesian_surprise(
    df: pd.DataFrame,
    col: str,
    alpha0: float = 1.0,
) -> pd.Series:
    """
    Global surprise (no user grouping) using a Dirichlet-Multinomial model.
    Surprise = KL(posterior || prior) where prior is symmetric Dirichlet(alpha0)
    and posterior is updated after each observation.

    Simplification: treat each value independently as Poisson with Gamma prior,
    which gives a closed-form surprise of log(1 + n_val / alpha0) — equivalent
    to the Bayesian information gain for a Gamma-Poisson model and avoids
    enumerating the full vocabulary size V at each step.

    For rare values (n_val=0 first occurrence): surprise = log(1 + 0/alpha0) = 0,
    which is wrong (first occurrence *is* surprising). So we add log(2)/alpha0 as
    a floor so an unseen value gets finite positive surprise.
    """
    counts: dict = {}
    surprise = np.zeros(len(df), dtype=np.float64)

    for i, val in enumerate(df[col].values):
        n = counts.get(val, 0)
        # KL from Gamma(alpha0 + n, 1) posterior to Gamma(alpha0, 1) prior
        # = (n / alpha0) - log(1 + n / alpha0)  [monotone in n, 0 when n=0]
        # Add log(2)/alpha0 floor so the very first observation is surprising
        surprise[i] = float(n / alpha0 - np.log1p(n / alpha0) + np.log(2) / alpha0)
        counts[val] = n + 1

    return pd.Series(surprise, index=df.index)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features using Bayesian surprise rather than count-based novelty.

    Each novelty feature is replaced by a KL-divergence surprise score under a
    conjugate model:
      - Per-user features (IP, country, browser, OS):
          Beta-Binomial surprise = KL(posterior || uniform prior) measuring how
          much this observation updates our belief about p(value | user).
          Larger = more unexpected given what we've seen from this user before.
      - Global features (ASN, browser, OS, region):
          Gamma-Poisson surprise = information gained about the global rate of
          this value. Captures globally rare vs common values in a principled way.

    Unlike log(1/count), these scores are calibrated in nats (information units),
    are strictly non-negative, and converge to 0 as values become expected — the
    correct Bayesian semantics for "how surprised should we be?"
    """
    logger.info(f"Engineering Bayesian surprise features from columns: {list(df.columns)}")
    features = pd.DataFrame(index=df.index)
    has_user = 'User ID' in df.columns

    features['login_success'] = df['Login Successful'].astype(float) if 'Login Successful' in df.columns else 1.0
    features['is_attack_ip'] = df['Is Attack IP'].astype(float) if 'Is Attack IP' in df.columns else 0.0

    if 'Device Type' in df.columns:
        device_map = {'desktop': 0, 'mobile': 1, 'tablet': 2, 'bot': 3, 'unknown': 4}
        features['device_type'] = df['Device Type'].fillna('unknown').map(lambda x: device_map.get(x, 4))
    else:
        features['device_type'] = 0

    rtt_col = next(
        (c for c in ['Round-Trip Time (RTT) [ms]', 'Round-Trip Time [ms]', 'RTT [ms]', 'RTT'] if c in df.columns),
        None,
    )
    features['rtt_normalized'] = df[rtt_col].fillna(0) / 1000.0 if rtt_col else 0.1

    # --- Per-user Bayesian surprise (Beta-Binomial) ---
    # Measures how surprising each login attribute is given *this user's* history.
    # alpha0=beta0=1 (uniform): no prior knowledge about which IPs/browsers a user uses.
    per_user_cols = [
        ('IP Address',               'ip_surprise_user'),
        ('Country',                  'country_surprise_user'),
        ('Browser Name and Version', 'browser_surprise_user'),
        ('OS Name and Version',      'os_surprise_user'),
    ]
    for raw_col, feat_name in per_user_cols:
        if raw_col not in df.columns:
            continue
        tmp = df[[raw_col]].copy()
        tmp[raw_col] = tmp[raw_col].fillna('__missing__')
        if has_user:
            tmp['User ID'] = df['User ID']
            features[feat_name] = _beta_binomial_surprise(
                tmp, group_cols=['User ID'], value_col=raw_col,
                alpha0=1.0, beta0=1.0,
            )
        else:
            # No user ID: fall back to global Gamma-Poisson surprise
            features[feat_name] = _global_bayesian_surprise(tmp, raw_col, alpha0=1.0)

    # --- Global Bayesian surprise (Gamma-Poisson) ---
    # Measures how surprising a value is relative to the global population.
    # Captures globally rare ASNs, browsers etc. independently of any user.
    # alpha0=1.0: equivalent to one pseudo-observation per value (Laplace smoothing).
    global_cols = [
        ('ASN',                      'asn_surprise_global'),
        ('Browser Name and Version', 'browser_surprise_global'),
        ('OS Name and Version',      'os_surprise_global'),
        ('Region',                   'region_surprise_global'),
    ]
    for raw_col, feat_name in global_cols:
        if raw_col not in df.columns:
            continue
        tmp = df[[raw_col]].copy()
        tmp[raw_col] = tmp[raw_col].fillna('__missing__')
        features[feat_name] = _global_bayesian_surprise(tmp, raw_col, alpha0=1.0)

    ts_col = next((c for c in ['Login Timestamp', 'Timestamp', 'timestamp'] if c in df.columns), None)
    if ts_col:
        ts = pd.to_datetime(df[ts_col], unit='ms', errors='coerce')
        if ts.isna().all():
            ts = pd.to_datetime(df[ts_col], errors='coerce')
        features['hour_of_day'] = ts.dt.hour.fillna(12).astype(float) / 23.0
        features['is_weekend'] = ts.dt.dayofweek.fillna(0).isin([5, 6]).astype(float)

    features = features.fillna(0)
    logger.info(f"  Created {features.shape[1]} features: {list(features.columns)}")
    return features


def save_plot_artefacts(output_dir, models, X_test, y_test, thresholds):
    model1, model2, model3 = models
    t1, t2, t3 = thresholds
    out = Path(output_dir)
    out.mkdir(exist_ok=True)

    logit_scores_logistic = model1.predict_logit(X_test)
    proba_scores_dpmm, _ = model2.predict_proba(X_test, return_cluster_probs=True)
    proba_scores_network = model3.predict_proba(X_test)

    npz_path = out / "plot_artefacts.npz"
    np.savez_compressed(
        npz_path,
        y_test=y_test.values.astype("int8"),
        logit_scores_logistic=logit_scores_logistic.astype("float32"),
        proba_scores_dpmm=proba_scores_dpmm.astype("float32"),
        proba_scores_network=proba_scores_network.astype("float32"),
        threshold_logistic=np.array([t1], dtype="float32"),
        threshold_dpmm=np.array([t2], dtype="float32"),
        threshold_network=np.array([t3], dtype="float32"),
        feature_matrix=X_test.values.astype("float32"),
        feature_names=np.array(list(X_test.columns)),
    )
    logger.info(f"  Saved scores + features -> {npz_path}")
    model1.get_feature_importance().to_csv(out / "feature_importance.csv", index=False)
    logger.info(f"  Saved feature importance -> {out / 'feature_importance.csv'}")


def run_bayesian_comparison(
    df: pd.DataFrame,
    test_size: float = 0.3,
    val_size: float = 0.15,
    friction_budget: float = 0.05,
    random_state: int = 42,
    quick_mode: bool = False,
    target_col: str = 'Is Account Takeover',
) -> pd.DataFrame:
    logger.info(f"Starting comparison | target: '{target_col}'")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_frac = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_frac, stratify=y_trainval, random_state=random_state
    )

    logger.info(f"Split: train={len(X_train):,} | val={len(X_val):,} | test={len(X_test):,}")
    logger.info(f"Attack rates: train={y_train.mean():.2%} | val={y_val.mean():.2%} | test={y_test.mean():.2%}")

    n_samples = 200 if quick_mode else 1000
    n_tune = 100 if quick_mode else 500

    model_configs = [
        ("Bayesian Logistic Regression", "bayesian_logistic",
         BayesianLogisticRBA(n_samples=n_samples, n_tune=n_tune, random_state=random_state),
         evaluate_bayesian_logistic),
        ("Dirichlet Process Mixture", "dirichlet_process",
         DirichletProcessRBA(max_clusters=4 if quick_mode else 6, n_samples=n_samples, random_state=random_state),
         evaluate_dpmm),
        ("Bayesian Network", "bayesian_network",
         BayesianNetworkRBA(n_samples=n_samples, n_tune=n_tune, random_state=random_state),
         evaluate_bayesian_network),
    ]

    results = []
    fitted_models = []

    for model_name, model_type, model, evaluate_fn in model_configs:
        logger.info(f"\n--- {model_name} ---")
        try:
            t0 = time.time()
            model.fit(X_train, y_train)
            threshold = model.calibrate_threshold(X_val, y_val, friction_budget)
            metrics = evaluate_fn(model, X_test, y_test, threshold, verbose=True)
            metrics['model_name'] = model_name
            metrics['training_time_sec'] = time.time() - t0
            metrics['threshold'] = threshold
            results.append(metrics)
            fitted_models.append(model)
        except Exception as e:
            logger.error(f"{model_name} failed: {e}")
            results.append({'model_name': model_name, 'model_type': model_type, 'pr_auc': np.nan, 'error': str(e)})
            fitted_models.append(None)

    results_df = pd.DataFrame(results).sort_values('pr_auc', ascending=False)
    cols = ['model_name', 'pr_auc', 'roc_auc', 'precision', 'recall',
            'friction_rate', 'attack_recall', 'training_time_sec']
    print("\n" + results_df[cols].to_string(index=False) + "\n")

    return results_df, tuple(fitted_models), (X_test, y_test)


def create_comparison_plots(results_df: pd.DataFrame, output_dir: str = "bayesian_results"):
    Path(output_dir).mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Bayesian RBA Model Comparison', fontsize=16, fontweight='bold')
    colours = ['#3498db', '#e74c3c', '#2ecc71']
    clean = results_df[results_df['pr_auc'].notna()].copy()

    ax = axes[0, 0]
    ax.barh(clean['model_name'], clean['pr_auc'], color=colours)
    ax.set_xlabel('PR-AUC')
    ax.set_title('Model Performance (PR-AUC)')
    ax.set_xlim(0, 1)
    for i, v in enumerate(clean['pr_auc']):
        ax.text(v + 0.01, i, f'{v:.3f}', va='center')

    ax = axes[0, 1]
    for (_, row), c in zip(clean.iterrows(), colours):
        ax.scatter(row['recall'], row['precision'], s=200, alpha=0.7, color=c, label=row['model_name'])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision vs Recall')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    for (_, row), c in zip(clean.iterrows(), colours):
        ax.scatter(row['friction_rate'], row['attack_recall'], s=200, alpha=0.7, color=c, label=row['model_name'])
    ax.axvline(0.05, color='red', linestyle='--', alpha=0.5, label='5% Budget')
    ax.set_xlabel('Friction Rate')
    ax.set_ylabel('Attack Recall')
    ax.set_title('Security vs Friction Tradeoff')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    clean_time = clean[clean['training_time_sec'].notna()]
    ax.barh(clean_time['model_name'], clean_time['training_time_sec'], color=colours)
    ax.set_xlabel('Training Time (seconds)')
    ax.set_title('Computational Cost')
    for i, v in enumerate(clean_time['training_time_sec']):
        ax.text(v + 5, i, f'{v:.0f}s', va='center')

    plt.tight_layout()
    path = Path(output_dir) / 'bayesian_comparison.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved: {path}")


def create_posterior_plots(models, output_dir: str = "bayesian_results"):
    import arviz as az
    Path(output_dir).mkdir(exist_ok=True)
    model1, model2, model3 = models

    if model1 is not None and model1._is_fitted:
        try:
            feat_names = model1.feature_names
            ncols = 4
            nrows = int(np.ceil(len(feat_names) / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
            fig.suptitle('Bayesian Logistic — Coefficient Posteriors', fontsize=13, fontweight='bold', y=1.01)
            axes = axes.flatten()

            for i, feat in enumerate(feat_names):
                ax = axes[i]
                samples = model1.trace.posterior[f'beta_{feat}'].values.flatten()
                ax.hist(samples, bins=60, density=True, alpha=0.7, color='#3498db', edgecolor='none')
                ax.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
                ax.axvline(samples.mean(), color='#e74c3c', linewidth=1.5)
                ax.set_title(f'{feat}\nP(>0)={(samples > 0).mean():.0%}', fontsize=8)
                ax.set_xlabel('Coefficient', fontsize=7)
                ax.tick_params(labelsize=7)
                if samples.std() > 0.5 * abs(samples.mean()) and abs(samples.mean()) > 0.1:
                    ax.set_facecolor('#fff8e1')

            for j in range(i + 1, len(axes)):
                axes[j].set_visible(False)

            fig.tight_layout()
            out = Path(output_dir) / 'bayesian_logistic_posteriors.png'
            fig.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"Saved: {out}")
        except Exception as e:
            logger.warning(f"Logistic posterior plot failed: {e}")

    if model2 is not None and model2._is_fitted:
        try:
            K = model2.max_clusters
            w_samples = model2.trace.posterior['w'].values
            n_chains = w_samples.shape[0]

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            fig.suptitle('DPMM — Cluster Weight Posteriors', fontsize=12, fontweight='bold')

            ax = axes[0]
            colors = plt.cm.tab10(np.linspace(0, 1, n_chains))
            for chain_idx in range(n_chains):
                for k in range(K):
                    ax.plot(w_samples[chain_idx, :, k], alpha=0.3, linewidth=0.5,
                            color=colors[chain_idx], label=f'Chain {chain_idx}' if k == 0 else '')
            ax.set_xlabel('Draw')
            ax.set_ylabel('Cluster weight')
            ax.set_title('Weights over draws — crossing lines = label switching')
            ax.legend(handles=[plt.Line2D([0], [0], color=colors[c], label=f'Chain {c}') for c in range(n_chains)],
                      fontsize=8)
            ax.grid(True, alpha=0.2)

            ax = axes[1]
            w_all = w_samples.reshape(-1, K)
            parts = ax.violinplot([w_all[:, k] for k in range(K)], positions=range(K), showmedians=True)
            for pc in parts['bodies']:
                pc.set_facecolor('#3498db')
                pc.set_alpha(0.6)
            ax.set_xlabel('Cluster index')
            ax.set_ylabel('Weight')
            ax.set_title('Weight distribution per cluster')
            ax.set_xticks(range(K))
            ax.grid(True, alpha=0.2)

            fig.tight_layout()
            out = Path(output_dir) / 'dpmm_posteriors.png'
            fig.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"Saved: {out}")

            try:
                summary = az.summary(model2.trace, var_names=['w', 'cluster_means'])
                rhats = summary['r_hat'].values
                fig3, ax3 = plt.subplots(figsize=(8, 3))
                ax3.hist(rhats[~np.isnan(rhats)], bins=40, color='#e74c3c', alpha=0.7)
                ax3.axvline(1.01, color='black', linestyle='--', label='Rhat=1.01')
                ax3.axvline(1.1, color='red', linestyle='--', label='Rhat=1.1 (bad)')
                ax3.set_xlabel('R-hat')
                ax3.set_title('DPMM R-hat (>1.01 = non-convergence)')
                ax3.legend()
                fig3.tight_layout()
                fig3.savefig(Path(output_dir) / 'dpmm_rhat.png', dpi=150, bbox_inches='tight')
                plt.close(fig3)
            except Exception as e:
                logger.warning(f"Rhat plot failed: {e}")
        except Exception as e:
            logger.warning(f"DPMM posterior plot failed: {e}")

    if model3 is not None and model3._is_fitted:
        try:
            groups = list(model3.feature_groups.keys())
            fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4))
            if len(groups) == 1:
                axes = [axes]
            fig.suptitle('Bayesian Network — Group Effect Posteriors', fontsize=12, fontweight='bold')

            for ax, group in zip(axes, groups):
                param_name = f'{group}_effect'
                if param_name not in model3.trace.posterior:
                    continue
                samples = model3.trace.posterior[param_name].values
                for i, feat in enumerate(model3.feature_groups[group]):
                    ax.hist(samples[:, :, i].flatten(), bins=50, density=True, alpha=0.5,
                            label=feat.replace('_', ' '), histtype='stepfilled')
                ax.axvline(0, color='black', linestyle='--', linewidth=1)
                ax.set_title(f'{group.capitalize()} ({len(model3.feature_groups[group])} features)', fontsize=9)
                ax.set_xlabel('Effect size')
                ax.legend(fontsize=6, loc='upper left')
                ax.grid(True, alpha=0.2)

            fig.tight_layout()
            out = Path(output_dir) / 'bayesian_network_posteriors.png'
            fig.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"Saved: {out}")
        except Exception as e:
            logger.warning(f"Network posterior plot failed: {e}")


def main():
    parser = argparse.ArgumentParser(description='Bayesian RBA Comparison')
    parser.add_argument('--data', required=True, help='Path to RBA dataset CSV')
    parser.add_argument('--sample', type=float, default=0.01, help='Legitimate login sampling fraction')
    parser.add_argument('--sample-attacks', action='store_true', help='Also downsample attacks')
    parser.add_argument('--target', default='Is Account Takeover', help='Target column name')
    parser.add_argument('--quick', action='store_true', help='Fewer MCMC samples')
    parser.add_argument('--output', default='bayesian_results', help='Output directory')
    args = parser.parse_args()

    if args.target == 'Is Attack IP':
        logger.warning("'Is Attack IP' is a feature, not an ideal target — "
                       "use only if 'Is Account Takeover' has insufficient coverage.")

    df_raw = load_and_prepare_data(args.data, sample_frac=args.sample, keep_all_attacks=not args.sample_attacks)

    if args.target not in df_raw.columns:
        logger.error(f"Target '{args.target}' not found. Available: {list(df_raw.columns)}")
        return

    X = engineer_features(df_raw)
    X[args.target] = df_raw[args.target].values

    results_df, models, test_data = run_bayesian_comparison(X, quick_mode=args.quick, target_col=args.target)

    Path(args.output).mkdir(exist_ok=True)
    results_df.to_csv(f"{args.output}/bayesian_comparison_results.csv", index=False)
    logger.info(f"Results saved to {args.output}/")

    def _thresh(name):
        row = results_df[results_df['model_name'] == name]
        return float(row['threshold'].iloc[0]) if not row.empty and 'threshold' in row.columns else 0.0

    if all(m is not None for m in models):
        save_plot_artefacts(
            output_dir=args.output,
            models=models,
            X_test=test_data[0],
            y_test=test_data[1],
            thresholds=(
                _thresh('Bayesian Logistic Regression'),
                _thresh('Dirichlet Process Mixture'),
                _thresh('Bayesian Network'),
            ),
        )

    create_comparison_plots(results_df, args.output)
    create_posterior_plots(models, args.output)
    logger.info(f"Done. Results in: {args.output}/")


if __name__ == '__main__':
    main()
