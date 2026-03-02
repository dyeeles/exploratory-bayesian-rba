"""
rba_analysis.py
===============
Produces all presentation plots from a fitted RBA pipeline.

Saves to {output_dir}/:
  signal_distributions.png   — how the 3 key signals differ: legit vs attack
  decision_logic.png          — how a score maps to Allow / Challenge / Block
  example_logins.png          — 3 worked examples (low / medium / high risk)
  example_logins.csv          — same examples as a table
  feature_importance.png      — LightGBM feature importance (if available)
  risk_score_distribution.png — full score distribution: legit vs attack
  threshold_calibration.png   — friction rate vs recall across threshold values
  signals_summary.csv         — mean signal values per risk band

Run automatically from rba_wrapper.py main(), or standalone:
    python rba_analysis.py --data archive/rba-dataset.csv \
        --sample 0.01 --attack-sample 0.01 --output-dir results
"""

import argparse
import logging
import warnings
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import precision_recall_curve

from layer1_bayesian_surprisal import BayesianSurprisalEngine
from layer2_velocity_features import VelocityFeatureEngine
from layer3_combination_models import CombinationModel, DECISION_ALLOW, DECISION_CHALLENGE, DECISION_BLOCK

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TARGET_COL = "Is Attack IP"

BAND_COLOURS = {
    DECISION_ALLOW:     "#4CAF50",   # green
    DECISION_CHALLENGE: "#FF9800",   # orange
    DECISION_BLOCK:     "#F44336",   # red
}


# -----------------------------------------------------------------------
# Build features from raw df
# -----------------------------------------------------------------------

def build_features(df_train: pd.DataFrame, df_eval: pd.DataFrame,
                   use_decay: bool = True, use_velocity: bool = True):
    """Fit Layer 1 + 2 on legit training rows, transform eval set."""
    df_legit = df_train[df_train[TARGET_COL] == 0]

    l1 = BayesianSurprisalEngine(use_decay=use_decay)
    l1.fit(df_legit)

    l2 = VelocityFeatureEngine(use_velocity=use_velocity,
                               use_impossible_travel=use_velocity)
    l2.fit(df_legit)

    s = l1.transform(df_eval)
    v = l2.transform(df_eval)
    X = pd.concat([s, v], axis=1).fillna(0.0)
    X = X.drop(columns=[c for c in X.columns if X[c].dtype == object])
    return X, l1, l2


# -----------------------------------------------------------------------
# Plot 1: Signal distributions — legit vs attack
# -----------------------------------------------------------------------

def plot_signal_distributions(X: pd.DataFrame, y: pd.Series,
                               save_path: str):
    """
    KDE / histogram of the 3 key signals split by label.
    Shows visually whether attacks score higher than legit logins.
    """
    signals = [
        ("total_surprisal",       "Total Surprisal\n(behavioural anomaly score)"),
        ("ip_failures_1hr",       "IP Failures — last 1 hour\n(network velocity signal)"),
        ("impossible_travel_score", "Impossible Travel Score\n(physical impossibility flag)"),
    ]
    # Fall back gracefully if a signal is missing
    signals = [(col, lbl) for col, lbl in signals if col in X.columns]

    fig, axes = plt.subplots(1, len(signals), figsize=(5 * len(signals), 5))
    if len(signals) == 1:
        axes = [axes]

    fig.suptitle("Key Signal Distributions: Legitimate vs Attack Sessions",
                 fontsize=13, fontweight="bold", y=1.02)

    legit_mask  = y == 0
    attack_mask = y == 1

    for ax, (col, label) in zip(axes, signals):
        legit_vals  = X.loc[legit_mask,  col].clip(upper=X[col].quantile(0.99))
        attack_vals = X.loc[attack_mask, col].clip(upper=X[col].quantile(0.99))

        bins = np.linspace(
            min(legit_vals.min(), attack_vals.min()),
            max(legit_vals.max(), attack_vals.max()),
            40,
        )

        ax.hist(legit_vals,  bins=bins, alpha=0.5, density=True,
                color="#4CAF50", label=f"Legitimate (n={legit_mask.sum():,})")
        ax.hist(attack_vals, bins=bins, alpha=0.5, density=True,
                color="#F44336", label=f"Attack (n={attack_mask.sum():,})")

        # Annotate means
        ax.axvline(legit_vals.mean(),  color="#2E7D32", linestyle="--",
                   linewidth=1.5, label=f"Legit mean={legit_vals.mean():.2f}")
        ax.axvline(attack_vals.mean(), color="#B71C1C", linestyle="--",
                   linewidth=1.5, label=f"Attack mean={attack_vals.mean():.2f}")

        ax.set_title(label, fontsize=10)
        ax.set_xlabel("Signal value", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {save_path}")
    plt.close()


# -----------------------------------------------------------------------
# Plot 2: Risk score distribution + decision bands
# -----------------------------------------------------------------------

def plot_risk_score_distribution(probs: np.ndarray, y: pd.Series,
                                  challenge_threshold: float,
                                  block_threshold: float,
                                  save_path: str):
    """
    Full risk score distribution split by label, with threshold bands shown.
    The clearest single plot showing how the system separates attacks from legit.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    legit_probs  = probs[y == 0]
    attack_probs = probs[y == 1]

    bins = np.linspace(0, 1, 60)
    ax.hist(legit_probs,  bins=bins, alpha=0.6, density=True,
            color="#4CAF50", label=f"Legitimate (n={len(legit_probs):,})")
    ax.hist(attack_probs, bins=bins, alpha=0.6, density=True,
            color="#F44336", label=f"Attack (n={len(attack_probs):,})")

    # Shade decision bands
    ymax = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1
    ax.axvspan(0,                   challenge_threshold, alpha=0.08,
               color="#4CAF50", label="Allow band")
    ax.axvspan(challenge_threshold, block_threshold,     alpha=0.08,
               color="#FF9800", label="Challenge band")
    ax.axvspan(block_threshold,     1.0,                 alpha=0.08,
               color="#F44336", label="Block band")

    ax.axvline(challenge_threshold, color="#FF9800", linewidth=2,
               linestyle="--", label=f"Challenge threshold ({challenge_threshold:.3f})")
    ax.axvline(block_threshold,     color="#F44336", linewidth=2,
               linestyle="--", label=f"Block threshold ({block_threshold:.3f})")

    ax.set_xlabel("Risk Score", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Risk Score Distribution with Decision Bands", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="upper center")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {save_path}")
    plt.close()


# -----------------------------------------------------------------------
# Plot 3: Decision logic diagram
# -----------------------------------------------------------------------

def plot_decision_logic(challenge_threshold: float, block_threshold: float,
                        example_scores: list, save_path: str):
    """
    Simple visual number line showing the three bands and where
    specific example logins fall.
    """
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Draw the number line
    bar_y, bar_h = 0.45, 0.15
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, bar_y), challenge_threshold, bar_h,
        boxstyle="square,pad=0", color="#4CAF50", alpha=0.7))
    ax.add_patch(mpatches.FancyBboxPatch(
        (challenge_threshold, bar_y), block_threshold - challenge_threshold, bar_h,
        boxstyle="square,pad=0", color="#FF9800", alpha=0.7))
    ax.add_patch(mpatches.FancyBboxPatch(
        (block_threshold, bar_y), 1.0 - block_threshold, bar_h,
        boxstyle="square,pad=0", color="#F44336", alpha=0.7))

    # Band labels
    ax.text(challenge_threshold / 2, bar_y + bar_h / 2,
            "ALLOW", ha="center", va="center", fontsize=11, fontweight="bold", color="white")
    ax.text((challenge_threshold + block_threshold) / 2, bar_y + bar_h / 2,
            "CHALLENGE\n(MFA)", ha="center", va="center", fontsize=10, fontweight="bold", color="white")
    ax.text((block_threshold + 1.0) / 2, bar_y + bar_h / 2,
            "BLOCK", ha="center", va="center", fontsize=11, fontweight="bold", color="white")

    # Threshold markers
    for thresh, label in [(challenge_threshold, f"Challenge\n{challenge_threshold:.3f}"),
                          (block_threshold,     f"Block\n{block_threshold:.3f}")]:
        ax.axvline(thresh, ymin=0.35, ymax=0.75, color="black", linewidth=2)
        ax.text(thresh, bar_y + bar_h + 0.05, label,
                ha="center", va="bottom", fontsize=8)

    # X-axis ticks
    for v in np.arange(0, 1.01, 0.1):
        ax.text(v, bar_y - 0.08, f"{v:.1f}", ha="center", va="top", fontsize=7, color="grey")

    # Plot example logins
    colours_ex = ["#1565C0", "#6A1B9A", "#00695C", "#BF360C"]
    for i, (score, label, decision) in enumerate(example_scores):
        col = colours_ex[i % len(colours_ex)]
        ax.annotate(
            f"{label}\nScore={score:.3f} → {decision.upper()}",
            xy=(score, bar_y),
            xytext=(score, bar_y - 0.28 - i * 0.12),
            fontsize=8, color=col, ha="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
        )

    ax.set_title("Decision Logic: How a Risk Score Maps to an Action",
                 fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {save_path}")
    plt.close()


# -----------------------------------------------------------------------
# Plot 4: Feature importance (LightGBM only)
# -----------------------------------------------------------------------

def plot_feature_importance(model: CombinationModel, feature_names: list,
                             save_path: str):
    """LightGBM feature importance — shows which signals drive decisions."""
    try:
        import lightgbm as lgb
        if not isinstance(model.model, lgb.LGBMClassifier):
            logger.info("Feature importance only available for LightGBM — skipping.")
            return
        importances = model.model.feature_importances_
        idx = np.argsort(importances)[-20:]  # top 20
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(np.array(feature_names)[idx], importances[idx],
                color="#2196F3", alpha=0.8)
        ax.set_xlabel("Feature Importance (gain)", fontsize=10)
        ax.set_title("Top 20 Features — LightGBM\n(which signals drive the risk score)",
                     fontsize=11, fontweight="bold")
        ax.grid(alpha=0.3, axis="x")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {save_path}")
        plt.close()
    except Exception as e:
        logger.warning(f"Could not plot feature importance: {e}")


# -----------------------------------------------------------------------
# Plot 5: Threshold calibration — friction vs recall tradeoff
# -----------------------------------------------------------------------

def plot_threshold_calibration(probs: np.ndarray, y: pd.Series,
                                challenge_threshold: float,
                                save_path: str):
    """
    Shows how friction rate and attack recall change as the challenge
    threshold moves. Demonstrates the security-friction tradeoff directly.
    """
    thresholds = np.linspace(0.01, 0.99, 200)
    frictions, recalls = [], []

    legit_mask  = (y == 0)
    attack_mask = (y == 1)

    for t in thresholds:
        challenged = probs >= t
        frictions.append(challenged[legit_mask].mean())
        recalls.append(challenged[attack_mask].mean() if attack_mask.any() else 0.0)

    frictions = np.array(frictions)
    recalls   = np.array(recalls)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    ax1.plot(thresholds, frictions, color="#FF9800", linewidth=2, label="Friction rate (legit challenged)")
    ax2.plot(thresholds, recalls,   color="#F44336", linewidth=2, label="Attack recall (attacks caught)")

    ax1.axhline(0.05, color="#FF9800", linestyle=":", linewidth=1.5, label="5% friction budget")
    ax1.axvline(challenge_threshold, color="black", linestyle="--", linewidth=1.5,
                label=f"Chosen threshold ({challenge_threshold:.3f})")

    ax1.set_xlabel("Challenge Threshold", fontsize=11)
    ax1.set_ylabel("Friction Rate", fontsize=11, color="#FF9800")
    ax2.set_ylabel("Attack Recall", fontsize=11, color="#F44336")
    ax1.set_title("Security–Friction Tradeoff\n(moving the challenge threshold)",
                  fontsize=12, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center right")
    ax1.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {save_path}")
    plt.close()


# -----------------------------------------------------------------------
# Table + Plot 6: Worked examples
# -----------------------------------------------------------------------

def produce_example_logins(df_test: pd.DataFrame, X_test: pd.DataFrame,
                            probs: np.ndarray, decisions: np.ndarray,
                            l1: BayesianSurprisalEngine,
                            l2: VelocityFeatureEngine,
                            challenge_threshold: float,
                            block_threshold: float,
                            output_dir: str):
    """
    Selects one representative login from each decision band,
    produces a human-readable table and a visual summary card.
    """
    df_test = df_test.copy().reset_index(drop=True)
    X_test  = X_test.copy().reset_index(drop=True)
    prob_s  = pd.Series(probs)
    dec_s   = pd.Series(decisions)

    examples = []
    for band, label in [
        (DECISION_ALLOW,     "Low Risk — Allow"),
        (DECISION_CHALLENGE, "Medium Risk — Challenge"),
        (DECISION_BLOCK,     "High Risk — Block"),
    ]:
        mask = dec_s == band
        if not mask.any():
            continue
        # Pick the example closest to the middle of its band
        band_probs = prob_s[mask]
        if band == DECISION_ALLOW:
            mid = challenge_threshold / 2
        elif band == DECISION_CHALLENGE:
            mid = (challenge_threshold + block_threshold) / 2
        else:
            mid = (block_threshold + 1.0) / 2
        idx = (band_probs - mid).abs().idxmin()

        row     = df_test.iloc[idx]
        x_row   = X_test.iloc[idx]
        score   = float(prob_s[idx])

        # Get surprisal breakdown for this row
        s_df = l1.transform(pd.DataFrame([row]))
        v_df = l2.transform(pd.DataFrame([row]))

        risk_factor = s_df.iloc[0].get("dominant_risk_factor", "Unknown")
        total_surp  = float(s_df.iloc[0].get("total_surprisal", 0.0))
        imp_travel  = float(v_df.iloc[0].get("impossible_travel_score", 0.0))
        ip_fail_1hr = float(x_row.get("ip_failures_1hr", 0.0))

        examples.append({
            "Band":                   label,
            "Risk Score":             round(score, 4),
            "Decision":               band.upper(),
            "Country":                str(row.get("Country", "?")),
            "OS":                     str(row.get("OS Name and Version", "?"))[:30],
            "Browser":                str(row.get("Browser Name and Version", "?"))[:30],
            "Device":                 str(row.get("Device Type", "?")),
            "Login Successful":       bool(row.get("Login Successful", False)),
            "Is Attack IP":           bool(row.get("Is Attack IP", False)),
            "Total Surprisal":        round(total_surp, 3),
            "IP Failures (1hr)":      int(ip_fail_1hr),
            "Impossible Travel":      round(imp_travel, 2),
            "Primary Risk Factor":    risk_factor,
        })

    if not examples:
        logger.warning("No examples found — skipping example logins output.")
        return []

    df_ex = pd.DataFrame(examples)
    csv_path = f"{output_dir}/example_logins.csv"
    df_ex.to_csv(csv_path, index=False)
    logger.info(f"Saved: {csv_path}")

    # Visual summary cards
    fig, axes = plt.subplots(1, len(examples), figsize=(6 * len(examples), 7))
    if len(examples) == 1:
        axes = [axes]

    for ax, ex in zip(axes, examples):
        ax.axis("off")
        colour = {
            DECISION_ALLOW:     "#E8F5E9",
            DECISION_CHALLENGE: "#FFF3E0",
            DECISION_BLOCK:     "#FFEBEE",
        }.get(ex["Decision"].lower(), "#FAFAFA")

        ax.set_facecolor(colour)
        fig.patch.set_facecolor("white")

        lines = [
            (ex["Band"], 14, "bold", "#212121"),
            (f"Risk Score: {ex['Risk Score']}", 20, "bold",
             {"ALLOW": "#2E7D32", "CHALLENGE": "#E65100", "BLOCK": "#B71C1C"}
             .get(ex["Decision"], "#212121")),
            ("", 10, "normal", "#212121"),
            (f"Country:          {ex['Country']}", 9, "normal", "#424242"),
            (f"OS:               {ex['OS'][:25]}", 9, "normal", "#424242"),
            (f"Browser:          {ex['Browser'][:25]}", 9, "normal", "#424242"),
            (f"Device:           {ex['Device']}", 9, "normal", "#424242"),
            (f"Login succeeded:  {ex['Login Successful']}", 9, "normal", "#424242"),
            (f"Attack IP:        {ex['Is Attack IP']}", 9, "normal", "#424242"),
            ("", 10, "normal", "#212121"),
            ("── Signals ──", 9, "bold", "#616161"),
            (f"Total Surprisal:  {ex['Total Surprisal']}", 9, "normal", "#424242"),
            (f"IP Failures/hr:   {ex['IP Failures (1hr)']}", 9, "normal", "#424242"),
            (f"Impossible Travel:{ex['Impossible Travel']}", 9, "normal", "#424242"),
            ("", 10, "normal", "#212121"),
            ("── Why flagged ──", 9, "bold", "#616161"),
            (ex["Primary Risk Factor"], 9, "normal", "#B71C1C"),
        ]

        y_pos = 0.97
        for text, size, weight, color in lines:
            ax.text(0.05, y_pos, text, transform=ax.transAxes,
                    fontsize=size, fontweight=weight, color=color, va="top",
                    fontfamily="monospace" if "──" not in text else "sans-serif")
            y_pos -= 0.055 if size >= 12 else 0.048

    plt.suptitle("Worked Examples: One Login from Each Risk Band",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/example_logins.png", dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {output_dir}/example_logins.png")
    plt.close()

    return examples


# -----------------------------------------------------------------------
# Signals summary table
# -----------------------------------------------------------------------

def produce_signals_summary(X_test: pd.DataFrame, decisions: np.ndarray,
                             y_test: pd.Series, output_dir: str):
    """
    Mean signal values per decision band and per true label.
    Useful for demonstrating predictive power in prose.
    """
    signals = [c for c in [
        "total_surprisal", "ip_failures_1min", "ip_failures_1hr",
        "asn_failures_1hr", "impossible_travel_score", "is_attack_ip",
        "user_failures_1hr",
    ] if c in X_test.columns]

    df = X_test[signals].copy()
    df["decision"] = decisions
    df["true_label"] = y_test.values

    by_band  = df.groupby("decision")[signals].mean().round(3)
    by_label = df.groupby("true_label")[signals].mean().round(3)
    by_label.index = ["Legitimate", "Attack"]

    path1 = f"{output_dir}/signals_by_band.csv"
    path2 = f"{output_dir}/signals_by_label.csv"
    by_band.to_csv(path1)
    by_label.to_csv(path2)
    logger.info(f"Saved: {path1}")
    logger.info(f"Saved: {path2}")

    print("\n" + "="*60)
    print("  SIGNAL MEANS BY DECISION BAND")
    print("="*60)
    print(by_band.to_string())
    print("\n  SIGNAL MEANS BY TRUE LABEL")
    print("="*60)
    print(by_label.to_string())
    print("="*60 + "\n")


# -----------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------

def run_analysis(df_train: pd.DataFrame,
                 df_val: pd.DataFrame,
                 df_test: pd.DataFrame,
                 output_dir: str = "results",
                 use_decay: bool = True,
                 use_velocity: bool = True,
                 model_type: str = "lightgbm",
                 random_state: int = 42):
    """
    Full analysis pipeline. Called from rba_wrapper.main() or standalone.
    Fits the best config, produces all plots and tables.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger.info("Running analysis pipeline...")

    df_trainval = pd.concat([df_train, df_val])

    # Build features
    logger.info("Building features for analysis...")
    X_train, l1, l2 = build_features(df_trainval, df_train,
                                      use_decay=use_decay,
                                      use_velocity=use_velocity)
    X_val,  _,  _   = build_features(df_trainval, df_val,
                                      use_decay=use_decay,
                                      use_velocity=use_velocity)
    X_test, _,  _   = build_features(df_trainval, df_test,
                                      use_decay=use_decay,
                                      use_velocity=use_velocity)

    y_train = df_train[TARGET_COL]
    y_val   = df_val[TARGET_COL]
    y_test  = df_test[TARGET_COL]

    # Fit best model
    logger.info(f"Fitting {model_type} for analysis...")
    model = CombinationModel(model_type=model_type, use_separate_thresholds=True,
                             random_state=random_state)
    model.fit(X_train, y_train, X_val, y_val)

    probs     = model.predict_proba(X_test)
    decisions = model.decide(probs)
    ct = model.challenge_threshold
    bt = model.block_threshold

    logger.info(f"  Challenge threshold: {ct:.4f} | Block threshold: {bt:.4f}")
    logger.info(f"  Friction rate: {(decisions[y_test==0] != DECISION_ALLOW).mean():.2%}")
    logger.info(f"  Attack recall: {(decisions[y_test==1] != DECISION_ALLOW).mean():.2%}")

    # -- Plot 1: Signal distributions
    plot_signal_distributions(
        X_test, y_test,
        save_path=f"{output_dir}/signal_distributions.png",
    )

    # -- Plot 2: Risk score distribution with bands
    plot_risk_score_distribution(
        probs, y_test, ct, bt,
        save_path=f"{output_dir}/risk_score_distribution.png",
    )

    # -- Plot 3: Decision logic diagram
    # Build 3 representative examples for the diagram
    ex_scores = []
    for band, label in [(DECISION_ALLOW, "Low risk"),
                        (DECISION_CHALLENGE, "Medium risk"),
                        (DECISION_BLOCK, "High risk")]:
        mask = decisions == band
        if mask.any():
            band_probs = probs[mask]
            mid = {DECISION_ALLOW: ct/2,
                   DECISION_CHALLENGE: (ct+bt)/2,
                   DECISION_BLOCK: (bt+1)/2}[band]
            idx = np.argmin(np.abs(band_probs - mid))
            ex_scores.append((float(band_probs[idx]), label, band))

    plot_decision_logic(ct, bt, ex_scores,
                        save_path=f"{output_dir}/decision_logic.png")

    # -- Plot 4: Feature importance
    plot_feature_importance(
        model, list(X_test.columns),
        save_path=f"{output_dir}/feature_importance.png",
    )

    # -- Plot 5: Threshold calibration
    plot_threshold_calibration(
        probs, y_test, ct,
        save_path=f"{output_dir}/threshold_calibration.png",
    )

    # -- Worked examples (cards + CSV)
    examples = produce_example_logins(
        df_test, X_test, probs, decisions, l1, l2, ct, bt, output_dir
    )

    # -- Signals summary table
    produce_signals_summary(X_test, decisions, y_test, output_dir)

    logger.info("Analysis complete.")
    return examples


# -----------------------------------------------------------------------
# Standalone entry point
# -----------------------------------------------------------------------

if __name__ == "__main__":
    from rba_wrapper import load_data
    from sklearn.model_selection import train_test_split

    parser = argparse.ArgumentParser(description="RBA Analysis — produces all presentation plots")
    parser.add_argument("--data",         required=True)
    parser.add_argument("--sample",       type=float, default=0.01)
    parser.add_argument("--attack-sample",type=float, default=0.01, dest="attack_sample")
    parser.add_argument("--output-dir",   default="results")
    parser.add_argument("--model",        default="lightgbm",
                        choices=["logistic", "lightgbm", "mlp"])
    parser.add_argument("--no-decay",     action="store_true")
    parser.add_argument("--no-velocity",  action="store_true")
    parser.add_argument("--seed",         type=int, default=42)
    args = parser.parse_args()

    df = load_data(args.data, sample=args.sample,
                   attack_sample=args.attack_sample, random_state=args.seed)

    df_trainval, df_test = train_test_split(
        df, test_size=0.2, stratify=df[TARGET_COL], random_state=args.seed)
    df_train, df_val = train_test_split(
        df_trainval, test_size=0.125, stratify=df_trainval[TARGET_COL],
        random_state=args.seed)

    run_analysis(
        df_train, df_val, df_test,
        output_dir=args.output_dir,
        use_decay=not args.no_decay,
        use_velocity=not args.no_velocity,
        model_type=args.model,
        random_state=args.seed,
    )
