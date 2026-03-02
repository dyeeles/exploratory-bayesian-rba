"""
Test Bayesian RBA Framework with Synthetic Data
================================================
Creates synthetic RBA-like data to test all three models quickly.

Run this first to verify everything is working before running on real data.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_synthetic_rba_data(n_samples=5000, attack_rate=0.1, random_state=42):
    """
    Create synthetic RBA data with known structure.
    
    Ground truth:
    - Attacks have: high ip_rarity, high device novelty, high velocity
    - Legitimate: low on all signals
    """
    np.random.seed(random_state)
    logger.info(f"Creating synthetic data: {n_samples} samples, {attack_rate:.1%} attacks")
    
    n_attacks = int(n_samples * attack_rate)
    n_legit = n_samples - n_attacks
    
    data = []
    
    # Legitimate users
    for i in range(n_legit):
        data.append({
            'ip_rarity': np.random.beta(2, 8),  # Low rarity (known IPs)
            'country_rarity': np.random.beta(2, 8),
            'device_type': np.random.choice([0, 1, 2], p=[0.6, 0.3, 0.1]),
            'login_success': 1.0,
            'is_attack_ip': 0.0,
            'rtt_normalized': np.random.gamma(2, 0.05),
            'Is Account Takeover': 0
        })
    
    # Attacks
    for i in range(n_attacks):
        data.append({
            'ip_rarity': np.random.beta(8, 2),  # High rarity (new IPs)
            'country_rarity': np.random.beta(8, 2),
            'device_type': np.random.choice([0, 1, 2, 3], p=[0.2, 0.2, 0.1, 0.5]),
            'login_success': np.random.choice([0.0, 1.0], p=[0.7, 0.3]),
            'is_attack_ip': np.random.choice([0.0, 1.0], p=[0.4, 0.6]),
            'rtt_normalized': np.random.gamma(4, 0.08),
            'Is Account Takeover': 1
        })
    
    df = pd.DataFrame(data).sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    logger.info(f"  Created {len(df)} samples")
    logger.info(f"  Attack rate: {df['Is Account Takeover'].mean():.2%}")
    logger.info(f"  Feature ranges:")
    for col in df.columns:
        if col != 'Is Account Takeover':
            logger.info(f"    {col:20s}: [{df[col].min():.3f}, {df[col].max():.3f}]")
    
    return df


def main():
    logger.info("="*70)
    logger.info("TESTING BAYESIAN RBA FRAMEWORK")
    logger.info("="*70)
    
    # Create synthetic data
    df = create_synthetic_rba_data(n_samples=2000, attack_rate=0.15)
    
    # Run comparison
    from bayesian_comparison import run_bayesian_comparison, create_comparison_plots
    
    logger.info("\nRunning Bayesian comparison (quick mode)...\n")
    
    results_df, models, test_data = run_bayesian_comparison(
        df,
        test_size=0.3,
        val_size=0.15,
        quick_mode=True,  # Fast mode for testing
    )
    
    # Save results
    output_dir = "test_results"
    Path(output_dir).mkdir(exist_ok=True)
    
    results_df.to_csv(f"{output_dir}/test_results.csv", index=False)
    logger.info(f"\n✅ Test results saved to {output_dir}/test_results.csv")
    
    # Create plots
    create_comparison_plots(results_df, output_dir)
    
    logger.info("\n" + "="*70)
    logger.info("TEST COMPLETE")
    logger.info("="*70)
    logger.info("\n✅ All three models ran successfully!")
    logger.info(f"📊 Results: {output_dir}/")
    logger.info("\n💡 Next steps:")
    logger.info("   1. Review test_results/test_results.csv")
    logger.info("   2. Check test_results/bayesian_comparison.png")
    logger.info("   3. Run on real data:")
    logger.info("      python bayesian_comparison.py --data /path/to/rba-dataset.csv --sample 0.005 --quick")


if __name__ == '__main__':
    main()
