"""
run_ablation_parallel.py
========================
Drop-in replacement for run_ablation() in rba_wrapper.py.

Speedups:
  1. Feature-matrix caching — Layer 1 + Layer 2 are re-used across all
     configs that share the same (use_decay, use_velocity) combo.
     Was: 16 full pipeline fits.
     Now: 4 feature fits + 16 cheap Layer 3 fits.

  2. Parallel Layer 3 training — all 16 configs train their classifiers
     concurrently across CPU cores via ProcessPoolExecutor.

Usage: replace run_ablation() in rba_wrapper.py with this version,
or just import and call it instead.

    from run_ablation_parallel import run_ablation_parallel as run_ablation
"""

import time
import logging
import warnings
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# These imports assume the layer files are in the same directory.
from layer1_bayesian_surprisal import BayesianSurprisalEngine
from layer2_velocity_features import VelocityFeatureEngine
from layer3_combination_models import CombinationModel

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

TARGET_COL = "Is Account Takeover"


# -----------------------------------------------------------------------
# Feature builder (Layers 1 + 2 only)
# -----------------------------------------------------------------------

def _build_feature_matrices(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    use_decay: bool,
    use_velocity: bool,
) -> dict:
    """
    Fit Layer 1 + Layer 2 on legitimate training rows, then transform
    train / val / test splits.  Returns feature matrices as plain dicts
    (picklable for multiprocessing).
    """
    df_legit = df_train[df_train[TARGET_COL] == 0]

    layer1 = BayesianSurprisalEngine(use_decay=use_decay)
    layer1.fit(df_legit)

    layer2 = VelocityFeatureEngine(
        use_velocity=use_velocity,
        use_impossible_travel=use_velocity,
    )
    layer2.fit(df_legit)

    def build(df):
        s = layer1.transform(df)
        v = layer2.transform(df)
        X = pd.concat([s, v], axis=1).fillna(0.0)
        X = X.drop(columns=[c for c in X.columns if X[c].dtype == object])
        return X

    return {
        "X_train": build(df_train),
        "X_val":   build(df_val),
        "X_test":  build(df_test),
        "y_train": df_train[TARGET_COL],
        "y_val":   df_val[TARGET_COL],
        "y_test":  df_test[TARGET_COL],
    }


# -----------------------------------------------------------------------
# Worker function (runs in a subprocess)
# -----------------------------------------------------------------------

def _train_and_eval_worker(args: dict) -> dict:
    """
    Receives pre-built feature matrices; fits and evaluates one
    Layer 3 config. Designed to run in a subprocess — no shared state.
    """
    warnings.filterwarnings("ignore")

    use_decay      = args["use_decay"]
    use_velocity   = args["use_velocity"]
    use_sep        = args["use_sep"]
    mtype          = args["mtype"]
    random_state   = args["random_state"]
    X_train        = args["X_train"]
    X_val          = args["X_val"]
    X_test         = args["X_test"]
    y_train        = args["y_train"]
    y_val          = args["y_val"]
    y_test         = args["y_test"]

    label = (
        f"{mtype} | decay={'Y' if use_decay else 'N'} | "
        f"vel={'Y' if use_velocity else 'N'} | "
        f"sep={'Y' if use_sep else 'N'}"
    )
    t0 = time.time()

    try:
        model = CombinationModel(
            model_type=mtype,
            use_separate_thresholds=use_sep,
            random_state=random_state,
        )
        model.fit(X_train, y_train, X_val, y_val)
        metrics = model.evaluate(X_test, y_test, verbose=False)
        metrics.update({
            "use_decay":              use_decay,
            "use_velocity":           use_velocity,
            "use_separate_thresholds": use_sep,
            "elapsed_sec":            round(time.time() - t0, 1),
            "label":                  label,
        })
    except Exception as e:
        metrics = {
            "label":                  label,
            "pr_auc":                 np.nan,
            "model_type":             mtype,
            "use_decay":              use_decay,
            "use_velocity":           use_velocity,
            "use_separate_thresholds": use_sep,
            "friction_rate":          np.nan,
            "challenge_recall":       np.nan,
            "error":                  str(e),
            "elapsed_sec":            round(time.time() - t0, 1),
        }

    return metrics


# -----------------------------------------------------------------------
# Main parallel ablation
# -----------------------------------------------------------------------

def run_ablation_parallel(
    df: pd.DataFrame,
    model_types: list = ("logistic", "lightgbm"),
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    max_workers: int = None,   # None → use all logical CPUs
):
    """
    Parallel, cached drop-in replacement for run_ablation().

    Strategy
    --------
    Step 1 — Pre-build feature matrices.
      There are only 4 unique (use_decay, use_velocity) combos in the grid.
      We fit Layers 1+2 once per combo and cache the resulting DataFrames.
      This alone cuts Layer 1+2 work from 16× to 4×.

    Step 2 — Train Layer 3 in parallel.
      Each of the 16 configs gets its pre-built feature matrices and trains
      its classifier independently. ProcessPoolExecutor fans these out across
      all available CPU cores.

    Returns the same (results_df, df_test, df_train, df_val) tuple as the
    original run_ablation() so the rest of main() is unchanged.
    """
    logger.info("Starting parallel ablation study...")

    df_trainval, df_test = train_test_split(
        df, test_size=test_size, stratify=df[TARGET_COL], random_state=random_state
    )
    val_frac = val_size / (1 - test_size)
    df_train, df_val = train_test_split(
        df_trainval, test_size=val_frac,
        stratify=df_trainval[TARGET_COL], random_state=random_state,
    )

    logger.info(
        f"Split — train: {len(df_train):,} | val: {len(df_val):,} | test: {len(df_test):,}"
    )

    grid = list(product(
        [True, False],  # use_decay
        [True, False],  # use_velocity
        [True, False],  # use_separate_thresholds
        model_types,
    ))
    logger.info(f"Grid size: {len(grid)} configs × {len(model_types)} model types")

    # ------------------------------------------------------------------
    # Step 1: Build feature matrices — 4 unique (decay, velocity) combos
    # ------------------------------------------------------------------
    feature_cache: dict = {}
    unique_combos = list({(d, v) for d, v, _, _ in grid})
    logger.info(
        f"Pre-building feature matrices for {len(unique_combos)} unique "
        f"(use_decay, use_velocity) combos..."
    )

    for use_decay, use_velocity in unique_combos:
        key = (use_decay, use_velocity)
        logger.info(f"  Building features: decay={use_decay}, velocity={use_velocity}")
        t0 = time.time()
        feature_cache[key] = _build_feature_matrices(
            df_train, df_val, df_test, use_decay, use_velocity
        )
        logger.info(f"    Done in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    # Step 2: Train all Layer 3 configs in parallel
    # ------------------------------------------------------------------
    worker_args = []
    for use_decay, use_velocity, use_sep, mtype in grid:
        matrices = feature_cache[(use_decay, use_velocity)]
        worker_args.append({
            "use_decay":    use_decay,
            "use_velocity": use_velocity,
            "use_sep":      use_sep,
            "mtype":        mtype,
            "random_state": random_state,
            # Pass copies of the DataFrames — ProcessPoolExecutor pickles them.
            # Each worker is independent so this is safe.
            "X_train": matrices["X_train"],
            "X_val":   matrices["X_val"],
            "X_test":  matrices["X_test"],
            "y_train": matrices["y_train"],
            "y_val":   matrices["y_val"],
            "y_test":  matrices["y_test"],
        })

    logger.info(
        f"Training {len(worker_args)} Layer 3 configs in parallel "
        f"(max_workers={max_workers or 'all CPUs'})..."
    )

    all_results = []
    completed = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_train_and_eval_worker, args): args
            for args in worker_args
        }
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            status = (
                f"PR-AUC={result.get('pr_auc', float('nan')):.4f} | "
                f"Friction={result.get('friction_rate', float('nan')):.2%} | "
                f"Recall={result.get('challenge_recall', float('nan')):.2%} | "
                f"{result.get('elapsed_sec', '?')}s"
                if "error" not in result
                else f"FAILED: {result.get('error', '?')}"
            )
            logger.info(
                f"  [{completed}/{len(worker_args)}] {result['label']} | {status}"
            )
            all_results.append(result)

    results_df = pd.DataFrame(all_results).sort_values("pr_auc", ascending=False)
    return results_df, df_test, df_train, df_val
