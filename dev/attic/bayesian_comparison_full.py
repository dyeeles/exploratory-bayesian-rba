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

import sys
import argparse
import time
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Import our Bayesian models
from bayesian_logistic import BayesianLogisticRBA, evaluate_bayesian_logistic
from dirichlet_process import DirichletProcessRBA, evaluate_dpmm
from bayesian_network import BayesianNetworkRBA, evaluate_bayesian_network
# Inline artefact-saving — no external module needed
def save_plot_artefacts(output_dir, models, X_test, y_test, thresholds):
    import numpy as np
    model1, model2, model3 = models
    t1, t2, t3 = thresholds
    out = Path(output_dir)
    out.mkdir(exist_ok=True)
    logger.info("[save_plot_artefacts] Computing scores for plot artefacts...")
    logit_scores_logistic = model1.predict_logit(X_test)
    proba_scores_dpmm, _  = model2.predict_proba(X_test, return_cluster_probs=True)
    proba_scores_network  = model3.predict_proba(X_test)
    feature_names  = list(X_test.columns)
    feature_matrix = X_test.values.astype("float32")
    npz_path = out / "plot_artefacts.npz"
    np.savez_compressed(
        npz_path,
        y_test                = y_test.values.astype("int8"),
        logit_scores_logistic = logit_scores_logistic.astype("float32"),
        proba_scores_dpmm     = proba_scores_dpmm.astype("float32"),
        proba_scores_network  = proba_scores_network.astype("float32"),
        threshold_logistic    = np.array([t1], dtype="float32"),
        threshold_dpmm        = np.array([t2], dtype="float32"),
        threshold_network     = np.array([t3], dtype="float32"),
        feature_matrix        = feature_matrix,
        feature_names         = np.array(feature_names),
    )
    logger.info(f"  Saved scores + features  -> {npz_path}")
    feat_df  = model1.get_feature_importance()
    feat_csv = out / "feature_importance.csv"
    feat_df.to_csv(feat_csv, index=False)
    logger.info(f"  Saved feature importance -> {feat_csv}")
    logger.info("[save_plot_artefacts] Done.")

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_and_prepare_data(
    data_path: str,
    sample_frac: float = 0.01,
    keep_all_attacks: bool = True,
) -> pd.DataFrame:
    """
    Load RBA dataset with sampling.
    
    Strategy: Keep ALL attacks (they're rare ~0.1%), downsample legitimate logins.
    This preserves maximum signal while keeping dataset manageable.
    
    Parameters
    ----------
    data_path : str
        Path to rba-dataset.csv
    sample_frac : float
        Fraction of LEGITIMATE logins to keep (default 0.01 = 1%)
    keep_all_attacks : bool
        If True, keep all attacks. If False, also sample attacks.
    """
    logger.info(f"Loading {data_path} (legit_sample={sample_frac:.1%}, keep_all_attacks={keep_all_attacks})...")
    
    chunks = []
    total_attacks = 0
    total_legit_seen = 0
    
    for chunk_num, chunk in enumerate(pd.read_csv(data_path, chunksize=1_000_000), 1):
        # Separate attacks from legitimate
        attacks = chunk[chunk['Is Account Takeover'] == 1]
        legit = chunk[chunk['Is Account Takeover'] == 0]
        
        total_attacks += len(attacks)
        total_legit_seen += len(legit)
        
        # Sample legitimate logins
        legit_sampled = legit.sample(frac=sample_frac, random_state=42)
        
        # Keep ALL attacks (they're already rare)
        if keep_all_attacks:
            attacks_sampled = attacks
        else:
            attacks_sampled = attacks.sample(frac=sample_frac, random_state=42)
        
        # Combine
        if len(attacks_sampled) > 0 or len(legit_sampled) > 0:
            chunks.append(pd.concat([legit_sampled, attacks_sampled], ignore_index=True))
        
        if chunk_num % 5 == 0:
            logger.info(f"  ... {chunk_num}M rows processed | {total_attacks:,} attacks found so far")
    
    df = pd.concat(chunks, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    
    attack_count = df['Is Account Takeover'].sum()
    attack_rate = df['Is Account Takeover'].mean()
    
    logger.info(f"  ✓ Loaded {len(df):,} rows | Attacks: {attack_count:,} ({attack_rate:.2%})")
    logger.info(f"  ✓ Original dataset: {total_legit_seen:,} legit, {total_attacks:,} attacks")
    logger.info(f"  ✓ Kept: {len(df) - attack_count:,} legit ({sample_frac:.1%}), {attack_count:,} attacks ({'100%' if keep_all_attacks else f'{sample_frac:.1%}'})")
    
    # Validate we have enough data
    if attack_count < 100:
        logger.warning(f"  ⚠️  WARNING: Only {attack_count} attacks found!")
        logger.warning(f"  ⚠️  This dataset may have very limited signal for 'Is Account Takeover'")
        logger.warning(f"  ⚠️  Consider using 'Is Attack IP' if that has more signal")
        logger.warning(f"  ⚠️  Or check if attacks are labeled differently in your dataset")
    
    if attack_rate < 0.001:
        logger.warning(f"  ⚠️  WARNING: Attack rate is very low ({attack_rate:.4%})")
        logger.warning(f"  ⚠️  Models may struggle to learn with such imbalanced data")
    
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features for Bayesian RBA models.

    Design principle: maximise CONTINUOUS variation so scores spread across
    users, not just across discrete feature combinations.  The original 6
    features had only ~16 discrete buckets (2 login outcomes × 4 device
    types × 2 attack-IP flags), causing 8%+ of legit users to share the
    exact same logit score and making threshold calibration impossible.

    New features added
    ------------------
    Per-user novelty (continuous, user-specific):
      - user_ip_novelty      : is this IP new for THIS user?  (1/count)
      - user_country_novelty : is this country new for THIS user?
      - user_browser_novelty : is this browser new for THIS user?
      - user_os_novelty      : is this OS new for THIS user?

    Global rarity (continuous):
      - asn_rarity           : rare ASNs → higher risk
      - browser_rarity       : rare browsers → higher risk
      - os_rarity            : rare OS versions → higher risk
      - region_rarity        : rare regions → higher risk

    Temporal (continuous):
      - hour_of_day          : logins at unusual hours are higher risk
      - is_weekend           : weekend logins may differ in distribution

    Kept from original:
      - login_success, is_attack_ip, device_type, rtt_normalized
      (country_rarity and ip_rarity replaced by per-user versions which
       are strictly more informative for RBA)
    """
    logger.info("Engineering features...")
    logger.info(f"  Available columns: {list(df.columns)}")

    features = pd.DataFrame(index=df.index)

    # ------------------------------------------------------------------
    # Helper: global rarity score — log(1 + 1/count), range (0, log2]
    # Log scale prevents high-frequency items from all clustering near 0
    # ------------------------------------------------------------------
    def global_rarity(col_name):
        counts = df.groupby(col_name).transform('size')
        return np.log1p(1.0 / counts)

    # ------------------------------------------------------------------
    # Helper: per-user novelty — log(1 + 1/user_count)
    # First time a user uses a value → log(2) ≈ 0.693
    # Seen 9 times before → log(1.1) ≈ 0.095
    # ------------------------------------------------------------------
    def user_novelty(user_col, feature_col):
        counts = df.groupby([user_col, feature_col]).transform('size')
        return np.log1p(1.0 / counts)

    # ------------------------------------------------------------------
    # Original features (kept)
    # ------------------------------------------------------------------
    if 'Login Successful' in df.columns:
        features['login_success'] = df['Login Successful'].astype(float)
    else:
        features['login_success'] = 1.0

    if 'Is Attack IP' in df.columns:
        features['is_attack_ip'] = df['Is Attack IP'].astype(float)
    else:
        features['is_attack_ip'] = 0.0

    if 'Device Type' in df.columns:
        device_map = {'desktop': 0, 'mobile': 1, 'tablet': 2, 'bot': 3, 'unknown': 4}
        features['device_type'] = (
            df['Device Type'].fillna('unknown').map(lambda x: device_map.get(x, 4))
        )
    else:
        features['device_type'] = 0

    rtt_col = next(
        (c for c in ['Round-Trip Time (RTT) [ms]', 'Round-Trip Time [ms]', 'RTT [ms]', 'RTT']
         if c in df.columns), None
    )
    if rtt_col:
        features['rtt_normalized'] = df[rtt_col].fillna(0) / 1000.0
    else:
        features['rtt_normalized'] = 0.1

    # ------------------------------------------------------------------
    # Per-user novelty features  (continuous, break discrete clusters)
    # ------------------------------------------------------------------
    has_user = 'User ID' in df.columns

    if 'IP Address' in df.columns:
        if has_user:
            features['user_ip_novelty'] = user_novelty('User ID', 'IP Address')
        else:
            features['user_ip_novelty'] = global_rarity('IP Address')

    if 'Country' in df.columns:
        if has_user:
            features['user_country_novelty'] = user_novelty('User ID', 'Country')
        else:
            features['user_country_novelty'] = global_rarity('Country')

    if 'Browser Name and Version' in df.columns:
        if has_user:
            features['user_browser_novelty'] = user_novelty('User ID', 'Browser Name and Version')
        else:
            features['user_browser_novelty'] = global_rarity('Browser Name and Version')

    if 'OS Name and Version' in df.columns:
        if has_user:
            features['user_os_novelty'] = user_novelty('User ID', 'OS Name and Version')
        else:
            features['user_os_novelty'] = global_rarity('OS Name and Version')

    # ------------------------------------------------------------------
    # Global rarity features  (continuous)
    # ------------------------------------------------------------------
    if 'ASN' in df.columns:
        features['asn_rarity'] = global_rarity('ASN')

    if 'Browser Name and Version' in df.columns:
        features['browser_rarity'] = global_rarity('Browser Name and Version')

    if 'OS Name and Version' in df.columns:
        features['os_rarity'] = global_rarity('OS Name and Version')

    if 'Region' in df.columns:
        features['region_rarity'] = global_rarity('Region')

    # ------------------------------------------------------------------
    # Temporal features  (continuous)
    # ------------------------------------------------------------------
    ts_col = next(
        (c for c in ['Login Timestamp', 'Timestamp', 'timestamp'] if c in df.columns), None
    )
    if ts_col:
        ts = pd.to_datetime(df[ts_col], unit='ms', errors='coerce')
        if ts.isna().all():
            ts = pd.to_datetime(df[ts_col], errors='coerce')
        features['hour_of_day'] = ts.dt.hour.fillna(12).astype(float) / 23.0
        features['is_weekend']  = ts.dt.dayofweek.fillna(0).isin([5, 6]).astype(float)

    # ------------------------------------------------------------------
    features = features.fillna(0)
    logger.info(f"  Created {features.shape[1]} features: {list(features.columns)}")
    return features


def run_bayesian_comparison(
    df: pd.DataFrame,
    test_size: float = 0.3,
    val_size: float = 0.15,
    friction_budget: float = 0.05,
    random_state: int = 42,
    quick_mode: bool = False,
    target_col: str = 'Is Account Takeover',
) -> pd.DataFrame:
    """
    Run all three Bayesian models and compare.
    
    Parameters
    ----------
    df : DataFrame
        Full dataset with features and labels
    test_size : float
        Fraction for test set
    val_size : float
        Fraction for validation set (from remaining after test)
    friction_budget : float
        Maximum legitimate user friction rate
    random_state : int
        Random seed
    quick_mode : bool
        If True, use fewer samples for faster runtime
        
    Returns
    -------
    results_df : DataFrame
        Comparison metrics for all models
    """
    logger.info("="*70)
    logger.info("BAYESIAN RBA COMPARISON")
    logger.info("="*70)
    logger.info(f"Target column: '{target_col}'")
    
    # Prepare features and labels
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split data
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    
    val_frac = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_frac, stratify=y_trainval, random_state=random_state
    )
    
    logger.info(f"Split: train={len(X_train):,} | val={len(X_val):,} | test={len(X_test):,}")
    logger.info(f"Attack rates: train={y_train.mean():.2%} | val={y_val.mean():.2%} | test={y_test.mean():.2%}")
    
    # Adjust sampling for quick mode
    if quick_mode:
        n_samples, n_tune = 200, 100
        logger.info("⚡ QUICK MODE: Using fewer samples (200 draws, 100 tune)")
    else:
        n_samples, n_tune = 1000, 500
    
    results = []
    
    # ========================================================================
    # MODEL 1: Bayesian Logistic Regression
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("MODEL 1: BAYESIAN LOGISTIC REGRESSION")
    logger.info("="*70)
    
    try:
        t0 = time.time()
        
        model1 = BayesianLogisticRBA(
            n_samples=n_samples,
            n_tune=n_tune,
            random_state=random_state
        )
        model1.fit(X_train, y_train)
        threshold1 = model1.calibrate_threshold(X_val, y_val, friction_budget)
        
        metrics1 = evaluate_bayesian_logistic(model1, X_test, y_test, threshold1, verbose=True)
        metrics1['training_time_sec'] = time.time() - t0
        metrics1['model_name'] = 'Bayesian Logistic Regression'
        metrics1['threshold'] = threshold1
        
        results.append(metrics1)
        
        # Feature importance
        feat_importance = model1.get_feature_importance()
        logger.info("Top 3 features:")
        for _, row in feat_importance.head(3).iterrows():
            logger.info(f"  {row['feature']:25s}: {row['posterior_mean']:+.3f} (P(>0)={row['prob_positive']:.2%})")
        
    except Exception as e:
        logger.error(f"❌ Bayesian Logistic Regression failed: {e}")
        results.append({
            'model_name': 'Bayesian Logistic Regression',
            'model_type': 'bayesian_logistic',
            'pr_auc': np.nan,
            'error': str(e),
        })
    
    # ========================================================================
    # MODEL 2: Dirichlet Process Mixture Model
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("MODEL 2: DIRICHLET PROCESS MIXTURE MODEL")
    logger.info("="*70)
    
    try:
        t0 = time.time()
        
        model2 = DirichletProcessRBA(
            max_clusters=4 if quick_mode else 6,
            n_samples=n_samples,
            n_tune=max(n_tune, 1000),  # DPMM needs more tuning than other models
            random_state=random_state
        )
        model2.fit(X_train, y_train, concentration=2.0)
        threshold2 = model2.calibrate_threshold(X_val, y_val, friction_budget)
        
        metrics2 = evaluate_dpmm(model2, X_test, y_test, threshold2, verbose=True)
        metrics2['training_time_sec'] = time.time() - t0
        metrics2['model_name'] = 'Dirichlet Process Mixture'
        metrics2['threshold'] = threshold2
        
        results.append(metrics2)
        
    except Exception as e:
        logger.error(f"❌ Dirichlet Process Mixture failed: {e}")
        results.append({
            'model_name': 'Dirichlet Process Mixture',
            'model_type': 'dirichlet_process',
            'pr_auc': np.nan,
            'error': str(e),
        })
    
    # ========================================================================
    # MODEL 3: Bayesian Network
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("MODEL 3: BAYESIAN NETWORK")
    logger.info("="*70)
    
    try:
        t0 = time.time()
        
        model3 = BayesianNetworkRBA(
            n_samples=n_samples,
            n_tune=n_tune,
            random_state=random_state
        )
        model3.fit(X_train, y_train)
        threshold3 = model3.calibrate_threshold(X_val, y_val, friction_budget)
        
        metrics3 = evaluate_bayesian_network(model3, X_test, y_test, threshold3, verbose=True)
        metrics3['training_time_sec'] = time.time() - t0
        metrics3['model_name'] = 'Bayesian Network'
        metrics3['threshold'] = threshold3
        
        results.append(metrics3)
        
    except Exception as e:
        logger.error(f"❌ Bayesian Network failed: {e}")
        results.append({
            'model_name': 'Bayesian Network',
            'model_type': 'bayesian_network',
            'pr_auc': np.nan,
            'error': str(e),
        })
    
    # ========================================================================
    # Comparison Summary
    # ========================================================================
    results_df = pd.DataFrame(results)
    
    logger.info("\n" + "="*70)
    logger.info("COMPARISON SUMMARY")
    logger.info("="*70)
    
    # Sort by PR-AUC
    results_df = results_df.sort_values('pr_auc', ascending=False)
    
    cols_to_show = ['model_name', 'pr_auc', 'roc_auc', 'precision', 'recall', 
                    'friction_rate', 'attack_recall', 'training_time_sec']
    
    print("\n" + results_df[cols_to_show].to_string(index=False))
    print("\n")
    
    return results_df, (model1, model2, model3), (X_test, y_test)


def create_comparison_plots(
    results_df: pd.DataFrame,
    output_dir: str = "bayesian_results"
):
    """
    Create visualization comparing the three models.
    """
    Path(output_dir).mkdir(exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Bayesian RBA Model Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: PR-AUC comparison
    ax = axes[0, 0]
    results_clean = results_df[results_df['pr_auc'].notna()].copy()
    ax.barh(results_clean['model_name'], results_clean['pr_auc'], color=['#3498db', '#e74c3c', '#2ecc71'])
    ax.set_xlabel('PR-AUC')
    ax.set_title('Model Performance (PR-AUC)')
    ax.set_xlim(0, 1)
    for i, v in enumerate(results_clean['pr_auc']):
        ax.text(v + 0.01, i, f'{v:.3f}', va='center')
    
    # Plot 2: Precision-Recall tradeoff
    ax = axes[0, 1]
    results_clean = results_df[results_df['precision'].notna()].copy()
    for _, row in results_clean.iterrows():
        ax.scatter(row['recall'], row['precision'], s=200, alpha=0.7, label=row['model_name'])
    ax.set_xlabel('Recall (Attack Detection Rate)')
    ax.set_ylabel('Precision')
    ax.set_title('Precision vs Recall')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Friction vs Attack Recall
    ax = axes[1, 0]
    results_clean = results_df[results_df['friction_rate'].notna()].copy()
    for _, row in results_clean.iterrows():
        ax.scatter(row['friction_rate'], row['attack_recall'], s=200, alpha=0.7, label=row['model_name'])
    ax.axvline(0.05, color='red', linestyle='--', alpha=0.5, label='5% Friction Budget')
    ax.set_xlabel('Friction Rate (Legit Users Challenged)')
    ax.set_ylabel('Attack Recall')
    ax.set_title('Security vs Friction Tradeoff')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Training time
    ax = axes[1, 1]
    results_clean = results_df[results_df['training_time_sec'].notna()].copy()
    ax.barh(results_clean['model_name'], results_clean['training_time_sec'], color=['#3498db', '#e74c3c', '#2ecc71'])
    ax.set_xlabel('Training Time (seconds)')
    ax.set_title('Computational Cost')
    for i, v in enumerate(results_clean['training_time_sec']):
        ax.text(v + 5, i, f'{v:.0f}s', va='center')
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'bayesian_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved comparison plot: {output_path}")
    plt.close()


def create_posterior_plots(
    models: tuple,
    output_dir: str = "bayesian_results",
):
    """
    Diagnostic plots for posterior distributions of all three models.

    Plots produced
    --------------
    1. bayesian_logistic_posteriors.png
       - Posterior distributions (KDE) for each feature coefficient
       - Shows multimodality, width, and direction of each effect
       - Vertical lines at 0 (no effect) and posterior mean

    2. dpmm_posteriors.png
       - Cluster weights across posterior samples (do chains agree?)
       - Per-cluster mean for top 4 features (label switching visible as
         crossing lines between chains)
       - Risk score distribution: legit vs attack separation

    3. bayesian_network_posteriors.png
       - Posterior for each group effect vector (novelty, geo, reputation)
       - Cross-chain trace to show convergence / divergence
    """
    import arviz as az
    Path(output_dir).mkdir(exist_ok=True)

    model1, model2, model3 = models

    # ------------------------------------------------------------------
    # Plot 1: Bayesian Logistic Regression posteriors
    # ------------------------------------------------------------------
    if model1 is not None and model1._is_fitted:
        try:
            feat_names = model1.feature_names
            n_feats = len(feat_names)
            ncols = 4
            nrows = int(np.ceil(n_feats / ncols))

            fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
            fig.suptitle('Bayesian Logistic Regression — Feature Coefficient Posteriors',
                         fontsize=13, fontweight='bold', y=1.01)
            axes = axes.flatten()

            for i, feat in enumerate(feat_names):
                ax = axes[i]
                samples = model1.trace.posterior[f'beta_{feat}'].values.flatten()
                ax.hist(samples, bins=60, density=True, alpha=0.7, color='#3498db', edgecolor='none')
                ax.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='zero')
                ax.axvline(samples.mean(), color='#e74c3c', linewidth=1.5, label=f'mean={samples.mean():.2f}')
                p_pos = (samples > 0).mean()
                ax.set_title(f'{feat}\nP(>0)={p_pos:.0%}', fontsize=8)
                ax.set_xlabel('Coefficient value', fontsize=7)
                ax.tick_params(labelsize=7)

                # Shade multimodal regions if std dev is large relative to range
                if samples.std() > 0.5 * abs(samples.mean()) and abs(samples.mean()) > 0.1:
                    ax.set_facecolor('#fff8e1')  # yellow tint = high uncertainty

            for j in range(i + 1, len(axes)):
                axes[j].set_visible(False)

            # Also plot intercept
            intercept_samples = model1.trace.posterior['intercept'].values.flatten()
            fig2, ax2 = plt.subplots(figsize=(6, 3))
            ax2.hist(intercept_samples, bins=60, density=True, color='#9b59b6', alpha=0.7)
            ax2.axvline(intercept_samples.mean(), color='#e74c3c', linewidth=2,
                        label=f'mean={intercept_samples.mean():.2f}')
            ax2.set_title('Intercept posterior (= base log-odds of attack)', fontsize=11)
            ax2.set_xlabel('Log-odds')
            ax2.legend()
            fig2.tight_layout()
            fig2.savefig(Path(output_dir) / 'logistic_intercept_posterior.png', dpi=150, bbox_inches='tight')
            plt.close(fig2)

            fig.tight_layout()
            out = Path(output_dir) / 'bayesian_logistic_posteriors.png'
            fig.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"Saved: {out}")
        except Exception as e:
            logger.warning(f"Logistic posterior plot failed: {e}")

    # ------------------------------------------------------------------
    # Plot 2: DPMM — cluster weights and label switching diagnostic
    # ------------------------------------------------------------------
    if model2 is not None and model2._is_fitted:
        try:
            K = model2.max_clusters
            posterior = model2.trace.posterior

            # Reshape w samples: (chains, draws, K)
            w_samples = posterior['w'].values   # (chains, draws, K)
            n_chains, n_draws, _ = w_samples.shape

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            fig.suptitle('DPMM — Cluster Weight Posteriors & Label Switching Diagnostic',
                         fontsize=12, fontweight='bold')

            # Left: weight posteriors per cluster, coloured by chain
            ax = axes[0]
            colors = plt.cm.tab10(np.linspace(0, 1, n_chains))
            for chain_idx in range(n_chains):
                for k in range(K):
                    w_k = w_samples[chain_idx, :, k]
                    ax.plot(w_k, alpha=0.3, linewidth=0.5,
                            color=colors[chain_idx],
                            label=f'Chain {chain_idx}' if k == 0 else '')
            ax.set_xlabel('Draw')
            ax.set_ylabel('Cluster weight')
            ax.set_title('Cluster weights over draws (per chain)\nCrossing lines = label switching')
            handles = [plt.Line2D([0], [0], color=colors[c], label=f'Chain {c}')
                       for c in range(n_chains)]
            ax.legend(handles=handles, fontsize=8)
            ax.grid(True, alpha=0.2)

            # Right: weight distributions as violin per cluster
            ax = axes[1]
            w_all = w_samples.reshape(-1, K)   # (S, K)
            parts = ax.violinplot([w_all[:, k] for k in range(K)],
                                   positions=range(K), showmedians=True)
            for pc in parts['bodies']:
                pc.set_facecolor('#3498db')
                pc.set_alpha(0.6)
            ax.set_xlabel('Cluster index')
            ax.set_ylabel('Weight')
            ax.set_title('Weight distribution per cluster\n(uniform = non-convergence)')
            ax.set_xticks(range(K))
            ax.grid(True, alpha=0.2)

            fig.tight_layout()
            out = Path(output_dir) / 'dpmm_posteriors.png'
            fig.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"Saved: {out}")

            # Additional: Rhat per parameter as a convergence heatmap
            try:
                summary = az.summary(model2.trace, var_names=['w', 'cluster_means'])
                rhats = summary['r_hat'].values
                fig3, ax3 = plt.subplots(figsize=(8, 3))
                ax3.hist(rhats[~np.isnan(rhats)], bins=40, color='#e74c3c', alpha=0.7)
                ax3.axvline(1.01, color='black', linestyle='--', label='Rhat=1.01 threshold')
                ax3.axvline(1.1, color='red', linestyle='--', label='Rhat=1.1 (bad)')
                ax3.set_xlabel('R-hat')
                ax3.set_title('DPMM R-hat distribution (all parameters)\nValues >1.01 indicate non-convergence')
                ax3.legend()
                fig3.tight_layout()
                fig3.savefig(Path(output_dir) / 'dpmm_rhat.png', dpi=150, bbox_inches='tight')
                plt.close(fig3)
                logger.info(f"Saved: {Path(output_dir) / 'dpmm_rhat.png'}")
            except Exception as e:
                logger.warning(f"Rhat plot failed: {e}")

        except Exception as e:
            logger.warning(f"DPMM posterior plot failed: {e}")

    # ------------------------------------------------------------------
    # Plot 3: Bayesian Network — group effect posteriors
    # ------------------------------------------------------------------
    if model3 is not None and model3._is_fitted:
        try:
            groups = list(model3.feature_groups.keys())
            fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4))
            if len(groups) == 1:
                axes = [axes]
            fig.suptitle('Bayesian Network — Group Effect Posteriors',
                         fontsize=12, fontweight='bold')

            for ax, group in zip(axes, groups):
                param_name = f'{group}_effect'
                if param_name not in model3.trace.posterior:
                    continue
                samples = model3.trace.posterior[param_name].values  # (chains, draws, n_feats)
                feat_names = model3.feature_groups[group]
                n_feats = len(feat_names)

                for i, feat in enumerate(feat_names):
                    s = samples[:, :, i].flatten()
                    ax.hist(s, bins=50, density=True, alpha=0.5,
                            label=feat.replace('_', ' '), histtype='stepfilled')

                ax.axvline(0, color='black', linestyle='--', linewidth=1)
                ax.set_title(f'{group.capitalize()} group\n({n_feats} features)', fontsize=9)
                ax.set_xlabel('Effect size')
                ax.legend(fontsize=6, loc='upper left')
                ax.grid(True, alpha=0.2)

            fig.tight_layout()
            out = Path(output_dir) / 'bayesian_network_posteriors.png'
            fig.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"Saved: {out}")
        except Exception as e:
            logger.warning(f"Bayesian Network posterior plot failed: {e}")

    logger.info("Posterior diagnostic plots complete.")


def main():
    parser = argparse.ArgumentParser(description='Bayesian RBA Comparison')
    parser.add_argument('--data', type=str, required=True, help='Path to RBA dataset CSV')
    parser.add_argument('--sample', type=float, default=0.01, help='Legitimate login sampling fraction (default: 0.01 = 1%)')
    parser.add_argument('--sample-attacks', action='store_true', help='Also downsample attacks (default: keep all)')
    parser.add_argument('--target', type=str, default='Is Account Takeover', 
                        help='Target column name (default: "Is Account Takeover", alternative: "Is Attack IP")')
    parser.add_argument('--quick', action='store_true', help='Quick mode (fewer MCMC samples)')
    parser.add_argument('--output', type=str, default='bayesian_results', help='Output directory')
    
    args = parser.parse_args()
    
    # Load data
    df_raw = load_and_prepare_data(
        args.data, 
        sample_frac=args.sample,
        keep_all_attacks=not args.sample_attacks
    )
    
    # Check if target column exists
    if args.target not in df_raw.columns:
        logger.error(f"Target column '{args.target}' not found in dataset!")
        logger.error(f"Available columns: {list(df_raw.columns)}")
        return
    
    # Warn if using Is Attack IP
    if args.target == 'Is Attack IP':
        logger.warning("⚠️  Using 'Is Attack IP' as target (this is a FEATURE, not ideal)")
        logger.warning("⚠️  This predicts 'is IP in attacker list' not 'is this login an attack'")
        logger.warning("⚠️  Use only if 'Is Account Takeover' has insufficient data")
    
    logger.info(f"Using target column: '{args.target}'")
    
    # Engineer features
    X = engineer_features(df_raw)
    X[args.target] = df_raw[args.target].values
    
    # Run comparison
    results_df, models, test_data = run_bayesian_comparison(
        X,
        quick_mode=args.quick,
        target_col=args.target,
    )
    
    # Save results
    Path(args.output).mkdir(exist_ok=True)
    results_df.to_csv(f"{args.output}/bayesian_comparison_results.csv", index=False)
    logger.info(f"Saved results to {args.output}/bayesian_comparison_results.csv")

    # Save artefacts needed by make_plots.py (scores, thresholds, feature matrix)
    def _thresh(name):
        row = results_df[results_df['model_name'] == name]
        if row.empty or 'threshold' not in row.columns:
            return 0.0
        return float(row['threshold'].iloc[0])

    save_plot_artefacts(
        output_dir = args.output,
        models     = models,
        X_test     = test_data[0],
        y_test     = test_data[1],
        thresholds = (
            _thresh('Bayesian Logistic Regression'),
            _thresh('Dirichlet Process Mixture'),
            _thresh('Bayesian Network'),
        ),
    )

    # Create plots
    create_comparison_plots(results_df, args.output)
    create_posterior_plots(models, args.output)
    
    logger.info("\n✅ Bayesian comparison complete!")
    logger.info(f"📊 Results saved to: {args.output}/")


if __name__ == '__main__':
    main()
