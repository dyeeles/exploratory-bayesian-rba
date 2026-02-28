"""
RBA System: Main Wrapper & Experiment Runner
============================================
Orchestrates the full pipeline:
  Layer 1 → Bayesian Surprisal (the Freeman 2016 model)
  Layer 2 → Velocity Features
  Layer 3 → Combination Model (Logistic / LightGBM / MLP)

Evaluation framing
------------------
The RBA dataset was designed to evaluate Freeman-style scoring models,
not supervised classifiers.  This wrapper implements both:

  1. Freeman baseline (evaluate_freeman_baseline):
     Uses total_surprisal directly as the risk score — no Layer 3 at all.
     This is the conceptually correct use of the dataset.  Evaluated against:
       - Is Account Takeover  (primary — sparse/noisy label)
       - Login Successful     (secondary — operational validation signal)

  2. Combination models (run_ablation):
     Trains Logistic / LightGBM / MLP on top of surprisal + velocity features.
     The research question is: does a LEARNED combination of surprisal features
     beat raw total_surprisal alone?  The ablation answers this for:
       - decay vs no decay
       - velocity features vs none
       - separate thresholds vs shared

Target: Is Account Takeover (not Is Attack IP — that is a network-feed label
with no correlation to the behavioural features in Layer 1 or 2).

Tuned for the H-BRS RBA dataset on a 14GB RAM laptop:
  - Labels are True/False (capitalised)
  - First column is 'index' (dropped on load)
  - Use dataset-recut.csv (pre-sampled: all attacks + ~5% legit rows)

Usage:
    python rba_wrapper.py --data dataset-recut.csv

    # Skip MLP if you want faster runs:
    python rba_wrapper.py --data dataset-recut.csv --no-mlp
"""

import argparse
import time
import warnings
import logging
from itertools import product
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for all environments
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.metrics import precision_score, recall_score

from layer1_bayesian_surprisal import BayesianSurprisalEngine
from layer2_velocity_features import VelocityFeatureEngine
from layer3_combination_models import CombinationModel

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Primary target: Is Attack IP — IP found in known attacker dataset.
# This is the operationally meaningful label for RBA: ~10% of logins,
# enough positive cases to train and evaluate classifiers reliably.
TARGET_COL = "Is Attack IP"

# Secondary validation: confirmed account takeovers (very sparse: ~141 total).
# Used only in the Freeman baseline plot for context.
SECONDARY_TARGET_COL = "Is Account Takeover"

# dtypes for memory-efficient loading (~40% less RAM than default)
DTYPE_MAP = {
    "User ID":                  "int32",
    "Round-Trip Time [ms]":     "float32",
    "ASN":                      "int32",
    "Login Successful":         "bool",
    "Is Attack IP":             "bool",
    "Is Account Takeover":      "bool",
    "Country":                  "category",
    "Region":                   "category",
    "City":                     "category",
    "OS Name and Version":      "category",
    "Browser Name and Version": "category",
    "Device Type":              "category",
}


# -----------------------------------------------------------------------
# Data Loading
# -----------------------------------------------------------------------

def load_data(
    path: str,
    sample: float = 1.0,
    attack_sample: float = 1.0,
    random_state: int = 42,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    """
    Load the RBA dataset without ever holding the full file in memory.

    Uses chunked reading: processes the CSV in chunks of `chunksize` rows,
    sampling both legitimate and attack rows per chunk.
    Peak RAM = one chunk (~50MB per 100k rows), regardless of file size.

    sample : float (0.0 - 1.0)
        Fraction of LEGITIMATE rows to keep per chunk.
        e.g. --sample 0.10 on the full file -> ~2.8M legit rows kept.

    attack_sample : float (0.0 - 1.0)
        Fraction of ATTACK rows to keep per chunk (default: 1.0 = keep all).
        Use this to prevent attack rows dominating when TARGET_COL = "Is Attack IP"
        (9.9% of 31M rows = 3.1M attacks).
        Tip: set equal to sample to preserve the natural ~10% attack rate.
        e.g. --sample 0.10 --attack-sample 0.10 -> ~310k attacks + ~2.8M legit.
    """
    logger.info(
        f"Loading {path} (chunked, sample={sample:.0%}, attack_sample={attack_sample:.0%}) ..."
    )

    rng = np.random.default_rng(random_state)
    kept_chunks = []
    total_rows = 0
    total_attacks = 0

    for i, chunk in enumerate(pd.read_csv(path, chunksize=chunksize, low_memory=False)):

        if "index" in chunk.columns:
            chunk = chunk.drop(columns=["index"])

        for bool_col in ("Login Successful", "Is Attack IP", TARGET_COL):
            if bool_col in chunk.columns:
                if chunk[bool_col].dtype == object:
                    chunk[bool_col] = chunk[bool_col].map(
                        {"True": True, "False": False}
                    ).astype(bool)
                else:
                    chunk[bool_col] = chunk[bool_col].astype(bool)

        if TARGET_COL not in chunk.columns:
            continue

        attacks = chunk[chunk[TARGET_COL] == True]
        legit   = chunk[chunk[TARGET_COL] == False]

        if sample < 1.0 and len(legit) > 0:
            n_keep = max(1, int(len(legit) * sample))
            legit  = legit.iloc[rng.choice(len(legit), n_keep, replace=False)]

        if attack_sample < 1.0 and len(attacks) > 0:
            n_keep = max(1, int(len(attacks) * attack_sample))
            attacks = attacks.iloc[rng.choice(len(attacks), n_keep, replace=False)]

        kept = pd.concat([attacks, legit], ignore_index=True)
        kept_chunks.append(kept)
        total_rows    += len(kept)
        total_attacks += len(attacks)

        if (i + 1) % 20 == 0:
            logger.info(f"  ... {(i + 1) * chunksize:,} rows scanned, "
                        f"{total_rows:,} kept so far")

    logger.info("Concatenating chunks ...")
    df = pd.concat(kept_chunks, ignore_index=True)

    for col, dtype in DTYPE_MAP.items():
        if col in df.columns and col not in (
            "Login Successful", "Is Attack IP", "Is Account Takeover"
        ):
            try:
                df[col] = df[col].astype(dtype)
            except (ValueError, TypeError):
                pass

    df[TARGET_COL] = df[TARGET_COL].astype(int)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    n_attacks = df[TARGET_COL].sum()
    n_total   = len(df)
    logger.info(
        f"  Final: {n_total:,} rows | "
        f"{n_attacks} attacks ({n_attacks / n_total:.4%})"
    )
    return df



# -----------------------------------------------------------------------
# Pipeline
# -----------------------------------------------------------------------

class RBAPipeline:
    """
    Full RBA pipeline: Layer 1 + Layer 2 + Layer 3.
    """

    def __init__(
        self,
        use_decay: bool = True,
        use_velocity: bool = True,
        use_impossible_travel: bool = True,
        use_separate_thresholds: bool = True,
        model_type: str = "lightgbm",
        decay_rate: float = 0.995,
        friction_budget: float = 0.05,
        random_state: int = 42,
    ):
        self.config = dict(
            use_decay=use_decay,
            use_velocity=use_velocity,
            use_impossible_travel=use_impossible_travel,
            use_separate_thresholds=use_separate_thresholds,
            model_type=model_type,
            decay_rate=decay_rate,
            friction_budget=friction_budget,
        )
        self.random_state = random_state

        self.layer1 = BayesianSurprisalEngine(
            decay_rate=decay_rate,
            use_decay=use_decay,
        )
        self.layer2 = VelocityFeatureEngine(
            use_velocity=use_velocity,
            use_impossible_travel=use_impossible_travel,
        )
        self.layer3 = CombinationModel(
            model_type=model_type,
            use_separate_thresholds=use_separate_thresholds,
            friction_budget=friction_budget,
            random_state=random_state,
        )

    def fit(
        self,
        df_train: pd.DataFrame,
        df_val: Optional[pd.DataFrame] = None,
    ) -> "RBAPipeline":
        # Fit Bayesian and velocity layers on legitimate logins only
        df_legit = df_train[df_train[TARGET_COL] == 0]
        self.layer1.fit(df_legit)
        self.layer2.fit(df_legit)

        X_train = self._build_features(df_train)
        y_train = df_train[TARGET_COL]

        if df_val is not None:
            X_val = self._build_features(df_val)
            y_val = df_val[TARGET_COL]
            self.layer3.fit(X_train, y_train, X_val, y_val)
        else:
            self.layer3.fit(X_train, y_train)

        return self

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        surprisal_df = self.layer1.transform(df)
        velocity_df  = self.layer2.transform(df)
        X = pd.concat([surprisal_df, velocity_df], axis=1).fillna(0.0)
        # Drop non-numeric columns explicitly by name rather than select_dtypes
        # (select_dtypes can silently return empty df if dtypes are unexpected)
        drop_cols = [c for c in X.columns if X[c].dtype == object]
        X = X.drop(columns=drop_cols)
        if X.empty or X.shape[1] == 0:
            raise ValueError(
                f"Feature matrix is empty after dropping object columns: {drop_cols}. "
                f"Surprisal columns: {list(surprisal_df.columns)}"
            )
        return X

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.layer3.predict_proba(self._build_features(df))

    def decide(self, df: pd.DataFrame) -> np.ndarray:
        return self.layer3.decide(self.predict_proba(df))

    def evaluate(self, df_test: pd.DataFrame, verbose: bool = True) -> dict:
        X_test = self._build_features(df_test)
        y_test = df_test[TARGET_COL]
        metrics = self.layer3.evaluate(X_test, y_test, verbose=verbose)
        metrics.update(self.config)
        return metrics

    def explain_login(self, row: pd.Series) -> dict:
        df_row = pd.DataFrame([row])
        surprisal_df = self.layer1.transform(df_row)
        velocity_df  = self.layer2.transform(df_row)
        X = pd.concat([surprisal_df, velocity_df], axis=1).fillna(0.0)
        X_num = X.drop(columns=[c for c in X.columns if X[c].dtype == object])

        prob     = self.layer3.predict_proba(X_num)[0]
        decision = self.layer3.decide(np.array([prob]))[0]

        surprisal_cols = {
            col: float(surprisal_df.iloc[0][col])
            for col in surprisal_df.columns
            if col.endswith("_surprisal")
        }

        return {
            "risk_score":        round(float(prob), 4),
            "decision":          decision,
            "risk_factor":       surprisal_df.iloc[0].get("dominant_risk_factor", "Unknown"),
            "feature_scores":    surprisal_cols,
            "total_surprisal":   float(surprisal_df.iloc[0].get("total_surprisal", 0.0)),
            "impossible_travel": float(velocity_df.iloc[0].get("impossible_travel_score", 0.0)),
            "is_attack_ip":      int(velocity_df.iloc[0].get("is_attack_ip", 0)),
        }


# -----------------------------------------------------------------------
# Ablation Study
# -----------------------------------------------------------------------

def _build_feature_matrices(df_train, df_val, df_test, use_decay, use_velocity):
    """Fit Layers 1+2 once and return pre-built feature matrices."""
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
        return X.drop(columns=[c for c in X.columns if X[c].dtype == object])

    return {
        "X_train": build(df_train), "y_train": df_train[TARGET_COL],
        "X_val":   build(df_val),   "y_val":   df_val[TARGET_COL],
        "X_test":  build(df_test),  "y_test":  df_test[TARGET_COL],
    }


def _train_and_eval_worker(args):
    """Fits one Layer 3 config. Designed to run in a subprocess."""
    import warnings; warnings.filterwarnings("ignore")
    use_decay, use_velocity, use_sep, mtype = (
        args["use_decay"], args["use_velocity"], args["use_sep"], args["mtype"]
    )
    label = (f"{mtype} | decay={'Y' if use_decay else 'N'} | "
             f"vel={'Y' if use_velocity else 'N'} | "
             f"sep={'Y' if use_sep else 'N'}")
    import time; t0 = time.time()
    try:
        model = CombinationModel(
            model_type=mtype,
            use_separate_thresholds=use_sep,
            random_state=args["random_state"],
        )
        model.fit(args["X_train"], args["y_train"], args["X_val"], args["y_val"])
        metrics = model.evaluate(args["X_test"], args["y_test"], verbose=False)
        metrics.update({"use_decay": use_decay, "use_velocity": use_velocity,
                        "use_separate_thresholds": use_sep,
                        "elapsed_sec": round(time.time() - t0, 1), "label": label})
    except Exception as e:
        metrics = {"label": label, "pr_auc": float("nan"), "model_type": mtype,
                   "use_decay": use_decay, "use_velocity": use_velocity,
                   "use_separate_thresholds": use_sep,
                   "friction_rate": float("nan"), "challenge_recall": float("nan"),
                   "error": str(e), "elapsed_sec": round(time.time() - t0, 1)}
    return metrics


def run_ablation(
    df: pd.DataFrame,
    model_types: list = ("logistic", "lightgbm"),
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    max_workers: int = None,
):
    """
    Ablation study with feature caching + parallel Layer 3 training.

    Layers 1+2 are fitted only 4 times (once per unique decay×velocity combo)
    instead of once per grid config.  All Layer 3 fits then run concurrently
    via ProcessPoolExecutor.

    max_workers: number of parallel processes for Layer 3 (default: n_cpus - 1,
                 min 1).  Set to 1 to disable parallelism entirely.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    logger.info("Starting ablation study (cached features + parallel Layer 3)...")

    df_trainval, df_test = train_test_split(
        df, test_size=test_size, stratify=df[TARGET_COL], random_state=random_state
    )
    val_frac = val_size / (1 - test_size)
    df_train, df_val = train_test_split(
        df_trainval, test_size=val_frac,
        stratify=df_trainval[TARGET_COL], random_state=random_state,
    )
    logger.info(f"Split — train: {len(df_train):,} | val: {len(df_val):,} | test: {len(df_test):,}")
    logger.info(f"Attacks — train: {df_train[TARGET_COL].sum()} | "
                f"val: {df_val[TARGET_COL].sum()} | test: {df_test[TARGET_COL].sum()}")

    grid = list(product(
        [True, False],  # use_decay
        [True, False],  # use_velocity
        [True, False],  # use_separate_thresholds
        model_types,
    ))

    # ------------------------------------------------------------------
    # Step 1: Build feature matrices — only 4 unique (decay, vel) combos
    # ------------------------------------------------------------------
    feature_cache = {}
    for use_decay, use_velocity in {(d, v) for d, v, _, _ in grid}:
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
            "use_decay": use_decay, "use_velocity": use_velocity,
            "use_sep": use_sep, "mtype": mtype, "random_state": random_state,
            **matrices,
        })

    # Use 1 fewer CPU than available so the machine stays responsive;
    # but don't spin up more workers than configs (wasteful).
    if max_workers is None:
        max_workers = max(1, min(len(worker_args), (os.cpu_count() or 2) - 1))
    logger.info(f"Training {len(worker_args)} Layer 3 configs "
                f"({max_workers} parallel workers)...")

    all_results = []
    completed = 0

    # With only 8 configs and large DataFrames, the pickle overhead of
    # multiprocessing can dominate. Use sequential execution when max_workers==1
    # or when the overhead would likely exceed the gain (few configs, fast model).
    if max_workers == 1 or len(worker_args) <= 2:
        for args in worker_args:
            result = _train_and_eval_worker(args)
            completed += 1
            status = (f"PR-AUC={result.get('pr_auc', float('nan')):.4f} | "
                      f"Friction={result.get('friction_rate', float('nan')):.2%} | "
                      f"{result.get('elapsed_sec', '?')}s")
            logger.info(f"  [{completed}/{len(worker_args)}] {result['label']} | {status}")
            all_results.append(result)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_train_and_eval_worker, a): a for a in worker_args}
            for future in as_completed(futures):
                result = future.result()
                completed += 1
                status = (
                    f"PR-AUC={result.get('pr_auc', float('nan')):.4f} | "
                    f"Friction={result.get('friction_rate', float('nan')):.2%} | "
                    f"{result.get('elapsed_sec', '?')}s"
                    if "error" not in result else f"FAILED: {result.get('error')}"
                )
                logger.info(f"  [{completed}/{len(worker_args)}] {result['label']} | {status}")
                all_results.append(result)

    results_df = pd.DataFrame(all_results).sort_values("pr_auc", ascending=False)
    return results_df, df_test, df_train, df_val


# -----------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------

def plot_ablation_results(results_df: pd.DataFrame, save_path: str):
    if results_df["pr_auc"].isna().all():
        logger.warning("All PR-AUC values are NaN — skipping ablation plot.")
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("RBA Ablation Study — PR-AUC by Condition", fontsize=13, fontweight="bold")

    def bar_compare(ax, col, labels, title):
        grp = results_df.groupby(col)["pr_auc"]
        means = grp.mean()
        stds  = grp.std().fillna(0)
        vals  = [means.get(k, 0) for k in [False, True]]
        errs  = [stds.get(k, 0)  for k in [False, True]]
        bars = ax.bar(labels, vals, yerr=errs, capsize=5,
                      color=["#EF5350", "#66BB6A"], width=0.5)
        ax.set_title(title)
        ax.set_ylabel("Mean PR-AUC")
        ax.set_ylim(0, min(1.0, max(vals) * 1.3 + 0.05))
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005, f"{v:.3f}", ha="center", fontsize=9)

    # Model type
    ax = axes[0, 0]
    model_grp = results_df.groupby("model_type")["pr_auc"]
    means = model_grp.mean().sort_values(ascending=False)
    stds  = model_grp.std().fillna(0).reindex(means.index)
    colours = ["#2196F3", "#4CAF50", "#FF9800"][:len(means)]
    bars = ax.bar(means.index, means.values, yerr=stds.values,
                  capsize=5, color=colours)
    ax.set_title("By Model Type")
    ax.set_ylabel("Mean PR-AUC")
    ax.set_ylim(0, min(1.0, means.max() * 1.3 + 0.05))
    for bar, v in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005, f"{v:.3f}", ha="center", fontsize=9)

    bar_compare(axes[0, 1], "use_decay",
                ["No Decay", "With Decay"], "Effect of Temporal Decay")
    bar_compare(axes[1, 0], "use_velocity",
                ["No Velocity", "With Velocity"], "Effect of Velocity Features")
    bar_compare(axes[1, 1], "use_separate_thresholds",
                ["Shared Threshold", "Separate Thresholds"],
                "Effect of Separate Threshold Calibration")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {save_path}")
    plt.close()


def plot_pr_curves(pipelines: dict, df_test: pd.DataFrame, save_path: str):
    fig, ax = plt.subplots(figsize=(9, 6))
    colours = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    y_test = df_test[TARGET_COL]

    for (label, pipeline), colour in zip(pipelines.items(), colours):
        probs = pipeline.predict_proba(df_test)
        precision, recall, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax.plot(recall, precision, label=f"{label} (AP={ap:.3f})",
                color=colour, linewidth=2)

        # Mark operating threshold
        t = pipeline.layer3.challenge_threshold
        t_prec = precision_score(y_test, (probs >= t).astype(int), zero_division=0)
        t_rec  = recall_score(y_test, (probs >= t).astype(int), zero_division=0)
        ax.scatter([t_rec], [t_prec], color=colour, s=100, zorder=5)

    ax.set_xlabel("Recall (Attack Coverage)", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curves\n(● = challenge threshold operating point)", fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {save_path}")
    plt.close()


def plot_frontier(results_df: pd.DataFrame, save_path: str):
    if results_df["pr_auc"].isna().all():
        logger.warning("All PR-AUC values are NaN — skipping frontier plot.")
        return
    """Security-Friction Frontier: the core product visualisation."""
    fig, ax = plt.subplots(figsize=(10, 7))
    colours = {"logistic": "#2196F3", "lightgbm": "#4CAF50", "mlp": "#FF9800"}
    markers = {True: "o", False: "^"}

    valid = results_df.dropna(subset=["friction_rate", "challenge_recall"])
    for _, row in valid.iterrows():
        colour = colours.get(row.get("model_type", ""), "grey")
        marker = markers.get(row.get("use_decay", True), "o")
        ax.scatter(
            row["friction_rate"], row["challenge_recall"],
            color=colour, marker=marker, s=90, alpha=0.8,
        )
        ax.annotate(
            row.get("label", ""),
            (row["friction_rate"], row["challenge_recall"]),
            fontsize=5, alpha=0.6,
            xytext=(4, 2), textcoords="offset points",
        )

    ax.axvline(x=0.05, color="red", linestyle="--", linewidth=1.5,
               label="5% friction budget")
    ax.set_xlabel("Friction Rate (legitimate users challenged)", fontsize=11)
    ax.set_ylabel("Attack Recall (attacks caught at challenge band)", fontsize=11)
    ax.set_title("The Security–Friction Frontier\n"
                 "(○ = with temporal decay  △ = without)", fontsize=12)

    for mtype, colour in colours.items():
        if mtype in valid["model_type"].values:
            ax.scatter([], [], color=colour, label=mtype, s=80)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax.annotate(
        "← Better",
        xy=(0.01, 0.9), fontsize=9, color="green",
        xycoords="axes fraction",
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {save_path}")
    plt.close()



def evaluate_freeman_baseline(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    use_decay_options: list = (True, False),
    save_path: str = None,
) -> dict:
    """
    Evaluate the Freeman (2016) model directly: total_surprisal as the
    risk score, no Layer 3 classifier.

    This is the conceptually correct baseline for the RBA dataset:
      - Fit Layer 1 on legitimate training logins
      - Score test logins by total_surprisal
      - Evaluate against Is Account Takeover (primary) and
        Login Successful (secondary, encoded as: failed=1)

    Returns dict of {"decay": bool, "ato_ap": float, "failed_ap": float}.
    """
    results = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Freeman Baseline: total_surprisal as Risk Score\n"
        "(no Layer 3 classifier — surprisal scored directly against labels)",
        fontsize=12, fontweight="bold",
    )
    colours = {True: "#2196F3", False: "#FF9800"}
    labels  = {True: "With temporal decay", False: "No decay"}

    df_legit = df_train[df_train[TARGET_COL] == 0]

    for use_decay in use_decay_options:
        engine = BayesianSurprisalEngine(use_decay=use_decay)
        engine.fit(df_legit)
        surprisal_df = engine.transform(df_test)
        scores = surprisal_df["total_surprisal"].fillna(0.0).values

        row = {"use_decay": use_decay}

        # -- Primary: Is Account Takeover --
        y_ato = df_test[TARGET_COL].values
        if y_ato.sum() > 0:
            prec, rec, _ = precision_recall_curve(y_ato, scores)
            ap = average_precision_score(y_ato, scores)
            row["ato_ap"] = ap
            axes[0].plot(rec, prec,
                         label=f"{labels[use_decay]} (AP={ap:.3f})",
                         color=colours[use_decay], linewidth=2)
        else:
            row["ato_ap"] = float("nan")

        # -- Secondary: Login Successful = False --
        if SECONDARY_TARGET_COL in df_test.columns:
            y_failed = (~df_test[SECONDARY_TARGET_COL].astype(bool)).astype(int).values
            if y_failed.sum() > 0:
                prec2, rec2, _ = precision_recall_curve(y_failed, scores)
                ap2 = average_precision_score(y_failed, scores)
                row["failed_login_ap"] = ap2
                axes[1].plot(rec2, prec2,
                             label=f"{labels[use_decay]} (AP={ap2:.3f})",
                             color=colours[use_decay], linewidth=2,
                             linestyle="--")
            else:
                row["failed_login_ap"] = float("nan")

        results.append(row)

    # Baseline (random) line for Is Account Takeover
    if df_test[TARGET_COL].sum() > 0:
        base_rate = df_test[TARGET_COL].mean()
        axes[0].axhline(base_rate, color="grey", linestyle=":", linewidth=1.2,
                       label=f"Random classifier (base={base_rate:.3f})")
    axes[0].set_title("Primary: Is Account Takeover", fontsize=11)
    axes[0].set_xlabel("Recall", fontsize=10)
    axes[0].set_ylabel("Precision", fontsize=10)
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    if SECONDARY_TARGET_COL in df_test.columns:
        base_rate2 = (~df_test[SECONDARY_TARGET_COL].astype(bool)).mean()
        axes[1].axhline(base_rate2, color="grey", linestyle=":", linewidth=1.2,
                       label=f"Random classifier (base={base_rate2:.3f})")
    axes[1].set_title("Secondary: Login Failure Rate\n(operational validation)", fontsize=11)
    axes[1].set_xlabel("Recall", fontsize=10)
    axes[1].set_ylabel("Precision", fontsize=10)
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {save_path}")
    plt.close()

    # Print summary
    print("\n" + "="*60)
    print("  FREEMAN BASELINE (pure surprisal, no classifier)")
    print("="*60)
    for r in results:
        decay_str = "decay=Y" if r["use_decay"] else "decay=N"
        ato_ap = r.get('ato_ap', float('nan'))
        fl_ap  = r.get('failed_login_ap', float('nan'))
        print(f"  {decay_str} | ATO AP: {ato_ap:.4f} | Failed-login AP: {fl_ap:.4f}")
    print("="*60)
    print("  Interpretation: AP > base_rate = surprisal predicts the label.")
    print("  ATO label is sparse/noisy; failed-login shows operational signal.")
    print("="*60 + "\n")

    return results


def print_summary_table(results_df: pd.DataFrame):
    cols = [
        "model_type", "use_decay", "use_velocity", "use_separate_thresholds",
        "pr_auc", "roc_auc", "friction_rate",
        "challenge_recall", "challenge_precision",
        "block_precision", "elapsed_sec",
    ]
    cols = [c for c in cols if c in results_df.columns]
    print("\n" + "="*95)
    print("ABLATION RESULTS (ranked by PR-AUC)")
    print("="*95)
    print(results_df[cols].round(4).to_string(index=False))
    print("="*95 + "\n")


# -----------------------------------------------------------------------
# Entry Point
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="RBA Ablation Runner")
    parser.add_argument("--data", required=True,
                        help="Path to dataset-recut.csv")
    parser.add_argument("--sample", type=float, default=1.0,
                        help="Fraction of legit rows to keep per chunk.")
    parser.add_argument("--attack-sample", type=float, default=1.0,
                        help="Fraction of attack rows to keep per chunk (default: 1.0 = keep all). "
                             "Set equal to --sample to preserve natural attack rate. "
                             "e.g. --sample 0.10 --attack-sample 0.10")
    parser.add_argument("--models", nargs="+",
                        default=["logistic", "lightgbm", "mlp"],
                        help="Model types: logistic lightgbm mlp")
    parser.add_argument("--no-mlp", action="store_true",
                        help="Exclude MLP (faster runs)")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="Parallel workers for Layer 3 (default: n_cpus-1). "
                             "Use 1 to disable parallelism.")
    parser.add_argument("--output-dir", default="results",
                        help="Directory for output files")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import os
    os.makedirs(args.output_dir, exist_ok=True)

    model_types = list(args.models)
    if args.no_mlp and "mlp" in model_types:
        model_types.remove("mlp")

    df = load_data(args.data, sample=args.sample, attack_sample=args.attack_sample, random_state=args.seed)

    results_df, df_test, df_train, df_val = run_ablation(
        df, model_types=model_types, random_state=args.seed,
        max_workers=args.max_workers,
    )

    results_df.to_csv(f"{args.output_dir}/ablation_results.csv", index=False)
    print_summary_table(results_df)

    plot_ablation_results(results_df, f"{args.output_dir}/ablation_comparison.png")
    plot_frontier(results_df,         f"{args.output_dir}/frontier_plot.png")

    # Freeman baseline: pure surprisal (no classifier) evaluated directly
    # This is the conceptually correct Freeman (2016) model.
    # The ablation models above answer: does a learned combination beat raw surprisal?
    evaluate_freeman_baseline(
        df_train=pd.concat([df_train, df_val]),
        df_test=df_test,
        save_path=f"{args.output_dir}/freeman_baseline.png",
    )

    # PR curves: best config per model type
    best_pipelines = {}
    for mtype in model_types:
        subset = results_df[results_df["model_type"] == mtype].dropna(subset=["pr_auc"])
        if subset.empty:
            continue
        best = subset.iloc[0]
        p = RBAPipeline(
            use_decay=bool(best.get("use_decay", True)),
            use_velocity=bool(best.get("use_velocity", True)),
            use_impossible_travel=bool(best.get("use_velocity", True)),
            use_separate_thresholds=bool(best.get("use_separate_thresholds", True)),
            model_type=mtype,
            random_state=args.seed,
        )
        p.fit(pd.concat([df_train, df_val]), df_val)
        best_pipelines[mtype] = p

    if best_pipelines:
        plot_pr_curves(best_pipelines, df_test,
                       f"{args.output_dir}/pr_curves.png")

    # Example explanation
    attack_rows = df_test[df_test[TARGET_COL] == 1]
    if not attack_rows.empty and best_pipelines:
        sample = attack_rows.iloc[0]
        p = list(best_pipelines.values())[0]
        exp = p.explain_login(sample)
        print("\n--- Example Attack Login Explanation ---")
        print(f"  Risk Score:        {exp['risk_score']}")
        print(f"  Decision:          {exp['decision']}")
        print(f"  Risk Factor:       {exp['risk_factor']}")
        print(f"  Impossible Travel: {exp['impossible_travel']:.2f}")
        print(f"  Attack IP:         {bool(exp['is_attack_ip'])}")
        print("-"*40)

    logger.info(f"All outputs written to ./{args.output_dir}/")

    # --- Analysis plots for presentation ---
    # Uses the best ablation config (ranked by PR-AUC) to produce all
    # signal distribution, decision logic, and worked-example plots.
    try:
        from rba_analysis import run_analysis
        best_row = results_df.iloc[0]
        run_analysis(
            df_train=df_train,
            df_val=df_val,
            df_test=df_test,
            output_dir=args.output_dir,
            use_decay=bool(best_row.get("use_decay", True)),
            use_velocity=bool(best_row.get("use_velocity", True)),
            model_type=str(best_row.get("model_type", "lightgbm")),
            random_state=args.seed,
        )
    except Exception as e:
        logger.warning(f"Analysis script failed: {e} — main results unaffected.")


if __name__ == "__main__":
    main()
