# Bayesian RBA Comparison Framework

Compares three Bayesian approaches to Risk-Based Authentication (RBA) on login event data with a highly imbalanced attack rate (~0.05–0.1%).

## Models

- **Bayesian Logistic Regression** (`bayesian_logistic.py`) — per-feature coefficients with domain-informed priors; uses ADVI (full-rank with mean-field fallback). Thresholding is done in logit space to avoid sigmoid compression at low base rates.
- **Bayesian Network** (`bayesian_network.py`) — group-structured additive model (novelty, geo, reputation, velocity, history); mean-field ADVI.
- **Dirichlet Process Mixture Model** (`dirichlet_process.py`) — fits clusters over legitimate logins; risk = 1 − max cluster assignment probability. Attacks score high by failing to fit any known cluster.

All three use Bayesian surprise scores (KL divergence under conjugate models) as features rather than raw counts.

## Usage

```bash
python comparison_wrapper.py \
    --data archive/rba-dataset.csv \
    --sample 0.1 \
    --target "Is Account Takeover" \
    --output results_sample0.1
```

### Arguments

| Argument | Description |
|---|---|
| `--data` | Path to the CSV dataset |
| `--sample` | Fraction of **legitimate** logins to keep (attacks are always kept in full) |
| `--target` | Name of the binary target column |
| `--output` | Output directory for results, plots, and metrics |

## Output

Results are written to the `--output` directory and include per-model metrics (PR-AUC, ROC-AUC, precision, recall, F1, friction rate, attack recall) and comparison plots.

## Dependencies

```
pymc
arviz
pytensor
pandas
numpy
scikit-learn
matplotlib
```

## Notes

- At ~0.05% attack rates, NUTS/HMC diverges — all models use ADVI.
- The DPMM is fit on legitimate logins only; max ~5,000 rows are used due to the `O(n × K × F)` memory cost of marginalized cluster assignments.
- Thresholds are calibrated to a 5% friction budget (i.e. ≤5% of legitimate logins are flagged).
- Use `--sample` to control memory and runtime. `0.1` (10% of legit logins) is a reasonable starting point for exploration.
