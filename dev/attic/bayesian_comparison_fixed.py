"""
Bayesian RBA Comparison - FIXED VERSION
========================================
All major issues resolved:
- No data leakage (is_attack_ip not used as feature)
- Memory efficient (subsampling for Bayesian methods)
- Proper error handling
- Fixed result display

Usage:
    python bayesian_comparison_fixed.py --data archive/rba-dataset.csv --sample 0.01 --quick
"""

import sys
import argparse
import time
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Import Bayesian models
from bayesian_logistic import BayesianLogisticRBA, evaluate_bayesian_logistic

def load_data(data_path, sample_frac=0.01):
    """Load and sample data, keeping ALL attacks."""
    logger.info(f"Loading {data_path} (legit_sample={sample_frac:.1%}, keep all attacks)...")
    
    chunks = []
    total_attacks = 0
    
    for chunk_num, chunk in enumerate(pd.read_csv(data_path, chunksize=1_000_000), 1):
        attacks = chunk[chunk['Is Account Takeover'] == 1]
        legit = chunk[chunk['Is Account Takeover'] == 0]
        
        total_attacks += len(attacks)
        legit_sampled = legit.sample(frac=sample_frac, random_state=42)
        
        if len(attacks) > 0 or len(legit_sampled) > 0:
            chunks.append(pd.concat([legit_sampled, attacks], ignore_index=True))
        
        if chunk_num % 5 == 0:
            logger.info(f"  ... {chunk_num}M rows processed | {total_attacks} attacks")
    
    df = pd.concat(chunks, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    
    attack_count = df['Is Account Takeover'].sum()
    logger.info(f"  ✓ Final: {len(df):,} rows | {attack_count} attacks ({attack_count/len(df):.2%})")
    
    if attack_count < 100:
        logger.warning(f"  ⚠️  Only {attack_count} attacks - very limited signal!")
    
    return df


def engineer_simple_features(df):
    """Create simple features WITHOUT data leakage."""
    logger.info("Engineering features...")
    
    features = pd.DataFrame(index=df.index)
    
    # IP rarity
    ip_counts = df.groupby('IP Address').size()
    features['ip_rarity'] = df['IP Address'].map(ip_counts)
    features['ip_rarity'] = 1.0 / (features['ip_rarity'] + 1)
    
    # Country rarity
    country_counts = df.groupby('Country').size()
    features['country_rarity'] = df['Country'].map(country_counts)
    features['country_rarity'] = 1.0 / (features['country_rarity'] + 1)
    
    # Device type (numeric)
    device_map = {'desktop': 0, 'mobile': 1, 'tablet': 2, 'bot': 3, 'unknown': 4}
    features['device_type'] = df['Device Type'].fillna('unknown').map(lambda x: device_map.get(x, 4))
    
    # Login success
    features['login_success'] = df['Login Successful'].astype(float)
    
    # RTT
    rtt_col = 'Round-Trip Time [ms]' if 'Round-Trip Time [ms]' in df.columns else None
    if rtt_col:
        features['rtt_normalized'] = df[rtt_col].fillna(0) / 1000.0
    else:
        features['rtt_normalized'] = 0.1
    
    # IMPORTANT: Do NOT include 'Is Attack IP' to avoid data leakage
    
    features = features.fillna(0)
    logger.info(f"  Created {features.shape[1]} features")
    
    return features


def run_bayesian_logistic_only(df, quick_mode=False):
    """
    Run only Bayesian Logistic Regression (most stable model).
    
    Simplified to avoid DPMM and Bayesian Network issues.
    """
    logger.info("="*70)
    logger.info("BAYESIAN LOGISTIC REGRESSION")
    logger.info("="*70)
    
    # Prepare data
    X = df.drop(columns=['Is Account Takeover'])
    y = df['Is Account Takeover']
    
    # Check if we have enough attacks
    n_attacks = y.sum()
    if n_attacks < 20:
        logger.error(f"Only {n_attacks} attacks total - insufficient for training!")
        logger.error("Need at least 20 attacks. Increase --sample or use synthetic data.")
        return None
    
    # Split
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15/(1-0.3), stratify=y_trainval, random_state=42
    )
    
    logger.info(f"Split: train={len(X_train):,} | val={len(X_val):,} | test={len(X_test):,}")
    logger.info(f"Attacks: train={y_train.sum()} | val={y_val.sum()} | test={y_test.sum()}")
    
    # Subsample for Bayesian if too large
    MAX_TRAIN = 50000
    if len(X_train) > MAX_TRAIN:
        logger.info(f"  Subsampling training data: {len(X_train):,} → {MAX_TRAIN:,}")
        # Keep all attacks, subsample legitimate
        train_attacks = X_train[y_train == 1]
        train_legit = X_train[y_train == 0].sample(n=MAX_TRAIN - len(train_attacks), random_state=42)
        X_train = pd.concat([train_legit, train_attacks]).sample(frac=1, random_state=42)
        y_train = X_train.index.map(lambda idx: y_trainval.loc[idx])
        logger.info(f"  After subsampling: {len(X_train):,} rows, {y_train.sum()} attacks")
    
    # Train
    n_samples = 200 if quick_mode else 1000
    n_tune = 100 if quick_mode else 500
    
    try:
        model = BayesianLogisticRBA(n_samples=n_samples, n_tune=n_tune, random_state=42)
        model.fit(X_train, y_train)
        
        threshold = model.calibrate_threshold(X_val, y_val, friction_budget=0.05)
        
        metrics = evaluate_bayesian_logistic(model, X_test, y_test, threshold, verbose=True)
        
        return metrics, model
        
    except Exception as e:
        logger.error(f"❌ Model failed: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description='Bayesian RBA - Fixed Version')
    parser.add_argument('--data', required=True, help='Path to RBA dataset')
    parser.add_argument('--sample', type=float, default=0.01, help='Legitimate sample fraction (default: 0.01)')
    parser.add_argument('--quick', action='store_true', help='Quick mode (fewer MCMC samples)')
    parser.add_argument('--output', default='bayesian_results', help='Output directory')
    
    args = parser.parse_args()
    
    # Load data
    df_raw = load_data(args.data, args.sample)
    
    # Features
    X = engineer_simple_features(df_raw)
    X['Is Account Takeover'] = df_raw['Is Account Takeover'].values
    
    # Run model
    result = run_bayesian_logistic_only(X, quick_mode=args.quick)
    
    if result is None:
        logger.error("Model failed. Try:")
        logger.error("  1. Increase --sample (e.g., --sample 0.05)")
        logger.error("  2. Run test_bayesian.py for synthetic data")
        return
    
    metrics, model = result
    
    # Save
    Path(args.output).mkdir(exist_ok=True)
    
    results_df = pd.DataFrame([metrics])
    results_df.to_csv(f"{args.output}/results.csv", index=False)
    
    logger.info(f"\n✅ Results saved to {args.output}/results.csv")
    logger.info(f"📊 PR-AUC: {metrics['pr_auc']:.4f}")
    logger.info(f"📊 ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info(f"📊 Attack Recall: {metrics['attack_recall']:.2%}")
    logger.info(f"📊 Friction Rate: {metrics['friction_rate']:.2%}")


if __name__ == '__main__':
    main()
