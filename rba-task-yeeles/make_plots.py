"""
make_plots.py
=============
Standalone script — run after bayesian_comparison.py has completed.

Produces three groups of presentation-quality plots:

  1. Measuring Success
       pr_curves.png                  Precision-recall curves for all three
                                      models with calibrated operating points
       friction_recall_frontier.png   Attack recall vs friction rate, with the
                                      5% constraint marked

  2. Three Most Discriminative Signals — coefficient forest plot
       coefficient_plot.png           Posterior mean +/- 95% CI per feature.
                                      Top 3 features are selected at runtime
                                      by max(P(>0), 1-P(>0)) — the probability
                                      mass furthest from zero regardless of sign.
                                      Negative predictors (e.g. login_success)
                                      are highlighted equally to positive ones.

  3. Signal behaviour across risk bands
       signal_by_band.png             Three sub-plots, one per top-3 signal.
                                      Chart type is chosen by data distribution:
                                        • Surprise scores (continuous) → overlaid KDE
                                        • Binary flags (0/1)           → % bar
                                      Panels are built dynamically from the
                                      runtime top-3 selection, not hardcoded.

Usage
-----
    python make_plots.py --results results_account_takeover_0.1_advi

Reads from the results directory:
    plot_artefacts.npz              scores, labels, features, thresholds
    feature_importance.csv          logistic posterior summary
    bayesian_comparison_results.csv summary metrics table

All plots are saved back into the same directory.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve, average_precision_score


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
COLOURS = {
    "logistic":  "#2196F3",   # blue
    "dpmm":      "#FF5722",   # deep orange
    "network":   "#4CAF50",   # green
    "allow":     "#4CAF50",
    "challenge": "#FF9800",
    "block":     "#F44336",
    "top3":      "#E91E63",   # pink — top 3 features
    "other":     "#90A4AE",   # grey — other features
}

MODEL_LABELS = {
    "logistic": "Bayesian Logistic Regression",
    "dpmm":     "Dirichlet Process Mixture",
    "network":  "Bayesian Network",
}

NAME_MAP = {
    # Bayesian surprise — per-user (Beta-Binomial KL)
    "ip_surprise_user":      "IP surprise (per-user)",
    "country_surprise_user": "Country surprise (per-user)",
    "browser_surprise_user": "Browser surprise (per-user)",
    "os_surprise_user":      "OS surprise (per-user)",
    # Bayesian surprise — global (Gamma-Poisson KL)
    "asn_surprise_global":     "ASN surprise (global)",
    "browser_surprise_global": "Browser surprise (global)",
    "os_surprise_global":      "OS surprise (global)",
    "region_surprise_global":  "Region surprise (global)",
    # Other features
    "login_success":  "Login success",
    "is_attack_ip":   "Threat feed flag",
    "device_type":    "Device type",
    "rtt_normalized": "Round-trip time",
    "hour_of_day":    "Hour of day",
    "is_weekend":     "Weekend login",
}

# TOP3 is derived at runtime from feature_importance.csv — see _select_top3()
TOP3_FEATURES: list = []
TOP3_LABELS:   list = []


def _select_top3(feat_imp: pd.DataFrame) -> tuple:
    """
    Select the three most discriminative features from the posterior summary.

    Discriminative power = max(P(>0), 1 - P(>0)), i.e. the probability mass
    that is clearly on one side of zero.  A coefficient with P(>0)=0.99 and
    one with P(>0)=0.01 are equally discriminative — the sign just tells you
    the direction.  Selecting by posterior_mean or |posterior_mean| alone
    would miss strong negative predictors (e.g. login_success, where failure
    raises risk).
    """
    df = feat_imp.copy()
    df["discriminative_mass"] = df["prob_positive"].apply(lambda p: max(p, 1.0 - p))
    df = df.sort_values("discriminative_mass", ascending=False)
    top      = df.head(3)
    features = list(top["feature"])
    labels   = [NAME_MAP.get(f, f) for f in features]
    return features, labels


# ---------------------------------------------------------------------------
# Load artefacts
# ---------------------------------------------------------------------------

def load_artefacts(results_dir):
    npz_path = results_dir / "plot_artefacts.npz"
    if not npz_path.exists():
        sys.exit(
            f"\n[ERROR] plot_artefacts.npz not found in {results_dir}\n"
            "Run bayesian_comparison.py with save_artefacts_patch applied first.\n"
        )

    data = np.load(npz_path, allow_pickle=True)

    d = {
        "y_test":                data["y_test"].astype(int),
        "logit_scores_logistic": data["logit_scores_logistic"].astype(float),
        "proba_scores_dpmm":     data["proba_scores_dpmm"].astype(float),
        "proba_scores_network":  data["proba_scores_network"].astype(float),
        "threshold_logistic":    float(data["threshold_logistic"][0]),
        "threshold_dpmm":        float(data["threshold_dpmm"][0]),
        "threshold_network":     float(data["threshold_network"][0]),
        "feature_matrix":        data["feature_matrix"].astype(float),
        "feature_names":         list(data["feature_names"]),
    }

    feat_csv = results_dir / "feature_importance.csv"
    d["feat_imp"] = pd.read_csv(feat_csv) if feat_csv.exists() else None
    if d["feat_imp"] is None:
        print("[WARNING] feature_importance.csv not found — coefficient plot will be skipped")
    else:
        global TOP3_FEATURES, TOP3_LABELS
        TOP3_FEATURES, TOP3_LABELS = _select_top3(d["feat_imp"])
        print(f"  Top 3 (by discriminative mass): {TOP3_FEATURES}")

    print(f"Loaded artefacts from {results_dir}")
    print(f"  Test set : {len(d['y_test']):,} rows | Attacks: {d['y_test'].sum():,} ({d['y_test'].mean():.4%})")
    print(f"  Features : {len(d['feature_names'])}")
    return d


# ---------------------------------------------------------------------------
# Plot 1a: Precision-Recall curves
# ---------------------------------------------------------------------------

def plot_pr_curves(d, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    base_rate = d["y_test"].mean()

    specs = [
        ("logistic", d["logit_scores_logistic"], d["threshold_logistic"]),
        ("network",  d["proba_scores_network"],  d["threshold_network"]),
        ("dpmm",     d["proba_scores_dpmm"],     d["threshold_dpmm"]),
    ]

    for key, scores, threshold in specs:
        prec, rec, _ = precision_recall_curve(d["y_test"], scores)
        ap = average_precision_score(d["y_test"], scores)
        ax.plot(rec, prec, color=COLOURS[key], linewidth=2,
                label=f"{MODEL_LABELS[key]}  (AP={ap:.3f})")

        op_mask = scores >= threshold
        if op_mask.sum() > 0:
            op_prec = float(d["y_test"][op_mask].mean())
            op_rec  = float(d["y_test"][op_mask].sum() / d["y_test"].sum())
            ax.scatter(op_rec, op_prec, color=COLOURS[key], s=120, zorder=5,
                       edgecolors="white", linewidths=1.5)

    ax.axhline(base_rate, color="grey", linestyle="--", linewidth=1,
               label=f"Random classifier (base rate={base_rate:.4%})")

    ax.set_xlabel("Recall  (fraction of attacks caught)", fontsize=12)
    ax.set_ylabel("Precision  (fraction of flags that are attacks)", fontsize=12)
    ax.set_title("Precision-Recall Curves\nFilled circles = calibrated 5%-friction operating point",
                 fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, min(1.0, ax.get_ylim()[1] * 1.3 + 0.005))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out_dir / "pr_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")


# ---------------------------------------------------------------------------
# Plot 1b: Friction vs Recall frontier
# ---------------------------------------------------------------------------

def plot_frontier(d, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    y = d["y_test"]
    legit_mask  = y == 0
    attack_mask = y == 1
    n_attacks   = attack_mask.sum()

    specs = [
        ("logistic", d["logit_scores_logistic"], d["threshold_logistic"]),
        ("network",  d["proba_scores_network"],  d["threshold_network"]),
        ("dpmm",     d["proba_scores_dpmm"],     d["threshold_dpmm"]),
    ]

    for key, scores, t_cal in specs:
        thresholds = np.quantile(scores, np.linspace(0, 1, 300))
        frictions, recalls = [], []
        for t in thresholds:
            frictions.append(float((scores[legit_mask] >= t).mean()))
            recalls.append(float((scores[attack_mask] >= t).sum() / n_attacks))
        ax.plot(frictions, recalls, color=COLOURS[key], linewidth=2,
                label=MODEL_LABELS[key])

        op_f = float((scores[legit_mask] >= t_cal).mean())
        op_r = float((scores[attack_mask] >= t_cal).sum() / n_attacks)
        ax.scatter(op_f, op_r, color=COLOURS[key], s=140, zorder=5,
                   edgecolors="white", linewidths=1.5)

    ax.axvline(0.05, color="black", linestyle="--", linewidth=1.5,
               label="5% friction budget")
    ax.fill_betweenx([0, 1], 0.05, 0.25, color="red", alpha=0.05)

    ax.set_xlabel("Friction rate  (fraction of legit users flagged)", fontsize=12)
    ax.set_ylabel("Attack recall  (fraction of attacks caught)", fontsize=12)
    ax.set_title("Attack Recall vs Friction Rate\nFilled circles = calibrated operating points",
                 fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim(0, 0.25)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out_dir / "friction_recall_frontier.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")


# ---------------------------------------------------------------------------
# Plot 2: Coefficient forest plot
# ---------------------------------------------------------------------------

def plot_coefficients(d, out_dir):
    if d["feat_imp"] is None:
        print("  Skipping coefficient plot — no feature_importance.csv")
        return

    df = d["feat_imp"].sort_values("posterior_mean").reset_index(drop=True)
    df["display_name"] = df["feature"].map(lambda x: NAME_MAP.get(x, x))
    # Mark top3 features — identified by discriminative mass (max(P>0, 1-P>0)),
    # not by sign, so strong negative predictors are highlighted equally.
    df["discriminative_mass"] = df["prob_positive"].apply(lambda p: max(p, 1.0 - p))
    colours = [COLOURS["top3"] if f in TOP3_FEATURES else COLOURS["other"]
               for f in df["feature"]]

    # Star label: append ★ + direction arrow to top3 display names
    def _annotate_name(row):
        name = row["display_name"]
        if row["feature"] not in TOP3_FEATURES:
            return name
        arrow = "↑ risk" if row["posterior_mean"] > 0 else "↓ risk"
        return f"{name}  ★ ({arrow})"

    df["display_name"] = df.apply(_annotate_name, axis=1)

    fig, ax = plt.subplots(figsize=(7.5, 0.48 * len(df) + 2.0))
    y_pos = list(range(len(df)))

    # CI bars
    ax.barh(y_pos,
            df["ci_97.5%"] - df["ci_2.5%"],
            left=df["ci_2.5%"],
            height=0.5, color=colours, alpha=0.25)

    # Mean dots
    ax.scatter(df["posterior_mean"], y_pos, color=colours, s=55, zorder=4)

    # Annotation: discriminative mass (not just P(>0)) — shows how certain
    # we are that the effect is non-zero, regardless of direction
    for i, row in df.iterrows():
        dm = row["discriminative_mass"]
        p  = row["prob_positive"]
        # Show P(>0) if positive-dominant, P(<0) if negative-dominant
        label = f"P(+)={p:.0%}" if p >= 0.5 else f"P(−)={1-p:.0%}"
        ax.text(df["ci_97.5%"].max() + 0.05, i, label,
                va="center", ha="left", fontsize=7.5,
                color=COLOURS["top3"] if row["feature"] in TOP3_FEATURES
                      else COLOURS["other"])

    ax.axvline(0, color="black", linewidth=0.9, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["display_name"], fontsize=10)
    ax.set_xlabel("Posterior coefficient  (log-odds contribution to risk score)", fontsize=11)
    ax.set_title("Feature Coefficients — Bayesian Logistic Regression\n"
                 "Bars = 95% credible interval  ★ = top 3 by discriminative mass  (↑/↓ = direction)",
                 fontsize=11)
    ax.grid(True, axis="x", alpha=0.3)

    legend_elems = [
        mpatches.Patch(color=COLOURS["top3"],  label="Top 3 signals (by |P − 0.5|)"),
        mpatches.Patch(color=COLOURS["other"], label="Other features"),
        Line2D([0], [0], color="black", linestyle="--", label="Zero effect"),
    ]
    ax.legend(handles=legend_elems, fontsize=9, loc="lower right")
    ax.set_xlim(left=ax.get_xlim()[0], right=df["ci_97.5%"].max() + 0.55)
    fig.tight_layout()
    path = out_dir / "coefficient_plot.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")


# ---------------------------------------------------------------------------
# Plot 3 + Summary table: Signal behaviour across risk bands
# ---------------------------------------------------------------------------
#
# Design rationale
# ----------------
# The goal is to answer: "give specific examples of how signal behaviour
# differs across risk scenarios."  Three things make that answer land:
#
#   1. The right chart type for each signal's data distribution
#   2. Quoted numbers annotated directly on each panel — no eyeballing
#   3. A plain-English finding sentence on each panel stating the
#      conclusion explicitly, ready to read aloud or quote in a write-up
#
# user_country_novelty  — continuous [0,1], right-skewed.
#   Chart: ECDF with per-band median drop-lines and a shaded separation
#   zone between the Allow and Block medians.  Drop-lines give exact
#   median values without reading axes; the shaded zone makes the gap
#   the dominant visual element.
#
# login_success, is_attack_ip  — binary flags (0/1).
#   Chart: horizontal % positive bars (one bar per band, length = fraction
#   of 1s).  A population-average reference line shows the direction of
#   deviation.  Each bar is labelled with its exact percentage + N.
#   Simpler than a stacked bar — no mental arithmetic required.
# ---------------------------------------------------------------------------

BAND_ORDER  = ["Allow", "Challenge", "Block"]
BAND_COLOUR = [COLOURS["allow"], COLOURS["challenge"], COLOURS["block"]]


def _compute_bands(d):
    """Assign each test observation to Allow / Challenge / Block."""
    y      = d["y_test"]
    scores = d["proba_scores_network"]
    t_chal = d["threshold_network"]

    sorted_unique = np.sort(np.unique(scores))[::-1]
    block_threshold = float(sorted_unique[0])
    for t in sorted_unique:
        flagged = scores >= t
        if flagged.sum() > 0 and float(y[flagged].mean()) >= 0.50:
            block_threshold = float(t)
        else:
            if float(t) < t_chal:
                break

    bands = np.where(scores >= block_threshold, "Block",
             np.where(scores >= t_chal, "Challenge", "Allow"))
    return bands, block_threshold


def _band_stats(feat_vals, bands, y_test, is_binary=False):
    """Per-band summary statistics for one feature. Used by plots and table."""
    stats = {}
    for band in BAND_ORDER:
        mask  = bands == band
        vals  = feat_vals[mask]
        n     = len(vals)
        n_atk = int(y_test[mask].sum())
        atk_rate = n_atk / n if n > 0 else 0.0
        if is_binary:
            pct_pos = float(vals.mean()) if n > 0 else 0.0
            stats[band] = dict(n=n, n_atk=n_atk, atk_rate=atk_rate,
                               pct_positive=pct_pos, median=pct_pos)
        else:
            stats[band] = dict(n=n, n_atk=n_atk, atk_rate=atk_rate,
                               median=float(np.median(vals)) if n > 0 else 0.0,
                               p25=float(np.percentile(vals, 25)) if n > 0 else 0.0,
                               p75=float(np.percentile(vals, 75)) if n > 0 else 0.0)
    return stats


def _panel_kde(ax, feat_vals, bands, stats, feat_label):
    """
    Overlaid KDE per risk band, with median lines dropped to the x-axis.

    Why KDE over ECDF:
      The y-axis of a KDE ("how common is this score?") is immediately
      readable without statistical training.  The ECDF y-axis
      ("fraction of logins ≤ x") requires a mental translation step
      that breaks presentation flow.

    Why log x-axis:
      Bayesian surprise scores are right-skewed — most logins sit near
      zero (expected behaviour) with a long tail of genuinely surprising
      events.  A linear axis compresses the interesting tail into one
      corner.  Log scale spreads both the bulk and the tail legibly.
      We use log1p(x) to handle the x=0 spike without -inf.

    Design:
      • Each band gets a filled KDE (low alpha) + solid outline
      • A vertical dashed line at each band's median is labelled
        directly on the x-axis so exact values are readable
      • The gap between Allow and Block medians is shaded
      • A plain-English finding box states the conclusion explicitly
    """
    from scipy.stats import gaussian_kde

    # Work in log1p space so the x=0 mass doesn't dominate bandwidth selection
    x_transformed = np.log1p(feat_vals)
    x_max_raw = np.percentile(feat_vals[feat_vals > 0], 99) if (feat_vals > 0).any() else 1.0
    x_grid_log = np.linspace(0, np.log1p(x_max_raw * 1.1), 400)
    x_grid_raw = np.expm1(x_grid_log)  # back-transform for axis labels

    allow_med = stats["Allow"]["median"]
    block_med = stats["Block"]["median"]

    peak_densities = []
    for band, col in zip(BAND_ORDER, BAND_COLOUR):
        mask = bands == band
        vals_log = x_transformed[mask]
        if len(vals_log) < 5:
            continue
        try:
            kde = gaussian_kde(vals_log, bw_method="scott")
            density = kde(x_grid_log)
            peak_densities.append(density.max())
        except Exception:
            pass

    y_max = max(peak_densities) * 1.35 if peak_densities else 1.0

    # Shaded gap between Allow and Block medians
    ax.axvspan(allow_med, block_med, ymin=0, ymax=1,
               color="grey", alpha=0.08, zorder=0,
               label=f"Median gap  ({allow_med:.3f}→{block_med:.3f})")

    for band, col in zip(BAND_ORDER, BAND_COLOUR):
        mask = bands == band
        n = stats[band]["n"]
        vals_log = x_transformed[mask]
        if n < 5:
            continue
        try:
            kde = gaussian_kde(vals_log, bw_method="scott")
            density = kde(x_grid_log)
        except Exception:
            continue

        ax.fill_between(x_grid_raw, density, alpha=0.18, color=col)
        ax.plot(x_grid_raw, density, color=col, linewidth=2.0,
                label=f"{band}  (n={n:,})")

        # Median drop-line to x-axis
        med = stats[band]["median"]
        med_density = float(gaussian_kde(vals_log, bw_method="scott")(np.log1p(med)))
        ax.plot([med, med], [0, med_density], color=col, lw=1.3, ls="--", alpha=0.8, zorder=4)
        ax.scatter([med], [0], color=col, s=50, zorder=5, clip_on=False)
        ax.text(med, -y_max * 0.07, f"{med:.3f}", color=col,
                ha="center", va="top", fontsize=8, fontweight="bold")

    # Plain-English finding box — direction-aware
    gap = block_med - allow_med
    direction = "higher" if gap >= 0 else "lower"
    finding = (f"Block median {abs(gap):.3f} {direction} than Allow\n"
               f"({allow_med:.3f} → {block_med:.3f})")
    ax.text(0.97, 0.97, finding, transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="#333",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#ccc", alpha=0.92))

    ax.set_xlabel("Surprise score  (nats, 0 = fully expected)", fontsize=9)
    ax.set_ylabel("Density  (how common is this score?)", fontsize=9)
    ax.set_title(feat_label, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlim(left=0, right=x_max_raw * 1.05)
    ax.set_ylim(bottom=-y_max * 0.12, top=y_max)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.25)
    ax.yaxis.set_ticklabels([])  # density values aren't meaningful to readers


def _panel_pct_bar(ax, feat_vals, bands, stats, feat_label, value_label="flag = 1"):
    """
    Horizontal % positive bars for a binary signal.

    One bar per band, length = fraction of 1s, labelled with the exact
    percentage.  A population-average reference line shows direction of
    deviation at a glance.  Horizontal orientation lets labels sit
    naturally to the right without rotation.
    """
    import matplotlib.ticker as mticker

    pop_avg = float(feat_vals.mean())
    pcts    = [stats[b]["pct_positive"] for b in BAND_ORDER]
    ns      = [stats[b]["n"]            for b in BAND_ORDER]

    y_pos = np.arange(len(BAND_ORDER))
    x_max = 1#max(max(pcts) * 1.5, pop_avg * 2.0, 0.15)

    # Background 100% bars
    ax.barh(y_pos, [x_max] * 3, 0.55, color=BAND_COLOUR, alpha=0.08)

    # Foreground % positive bars
    ax.barh(y_pos, pcts, 0.55, color=BAND_COLOUR, alpha=0.82)

    # Population-average reference line
    ax.axvline(pop_avg, color="#555", lw=1.5, ls="--",
               label=f"Population avg  {pop_avg:.1%}")

    # Bar labels
    for i, (pct, n) in enumerate(zip(pcts, ns)):
        ax.text(pct + x_max * 0.025, i,
                f"  {pct:.1%}  (n={n:,})",
                va="center", ha="left", fontsize=8.5, color="#222")

    # Plain-English finding box
    allow_pct = stats["Allow"]["pct_positive"]
    block_pct = stats["Block"]["pct_positive"]
    ratio     = (block_pct / allow_pct) if allow_pct > 0 else float("inf")
    if np.isfinite(ratio):
        finding = (f"Block band: {block_pct:.1%} positive\n"
                   f"Allow band: {allow_pct:.1%} positive\n"
                   f"({ratio:.1f}\u00d7 higher in Block)")
    else:
        finding = (f"Block band: {block_pct:.1%} positive\n"
                   f"Allow band: {allow_pct:.1%} positive")
    ax.text(0.97, 0.08, finding, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="#333",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#ccc", alpha=0.92))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(BAND_ORDER, fontsize=11)
    ax.set_xlabel(f"Fraction of logins where {value_label}", fontsize=9)
    ax.set_title(feat_label, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlim(0, x_max)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, axis="x", alpha=0.25)


def plot_signal_by_band(d, out_dir):
    bands, _ = _compute_bands(d)

    feat_names  = d["feature_names"]
    feat_matrix = d["feature_matrix"]
    y_test      = d["y_test"]

    if not TOP3_FEATURES:
        print("  [WARNING] TOP3_FEATURES not populated — skipping signal_by_band plot")
        return {}

    # Binary features are integer-valued 0/1; everything else is continuous.
    # Surprise scores are always continuous (non-negative floats).
    BINARY_FEATURES = {"login_success", "is_attack_ip", "is_weekend", "device_type"}

    panel_specs = []
    for feat_name, feat_label in zip(TOP3_FEATURES, TOP3_LABELS):
        is_binary   = feat_name in BINARY_FEATURES
        value_label = feat_name.replace("_", " ") if is_binary else None
        panel_specs.append((feat_name, feat_label, is_binary, value_label))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    fig.subplots_adjust(wspace=0.40)

    all_stats = {}
    for ax, (feat_name, feat_label, is_binary, value_label) in zip(axes, panel_specs):
        if feat_name not in feat_names:
            ax.set_visible(False)
            print(f"  [WARNING] {feat_name} not in features — panel hidden")
            continue

        feat_idx  = list(feat_names).index(feat_name)
        feat_vals = feat_matrix[:, feat_idx]
        stats     = _band_stats(feat_vals, bands, y_test, is_binary=is_binary)
        all_stats[feat_name] = stats

        if is_binary:
            _panel_pct_bar(ax, feat_vals, bands, stats, feat_label,
                           value_label=value_label)
        else:
            _panel_kde(ax, feat_vals, bands, stats, feat_label)

    legend_elems = [
        mpatches.Patch(color=COLOURS["allow"],     label="Allow — silent pass"),
        mpatches.Patch(color=COLOURS["challenge"], label="Challenge — MFA prompt"),
        mpatches.Patch(color=COLOURS["block"],     label="Block — login rejected"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(
        "How the Three Most Discriminative Signals Differ Across Risk Bands\n"
        "(Bayesian Network scores  •  calibrated at 5% friction budget)",
        fontsize=12, y=1.03,
    )
    path = out_dir / "signal_by_band.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")
    return all_stats


# ---------------------------------------------------------------------------
# Signal summary table
# ---------------------------------------------------------------------------

def print_signal_summary(all_stats, out_dir):
    """
    Print per-band statistics for each signal and save signal_summary.csv.

    Top 3 features are selected at runtime by discriminative mass
    (max(P(>0), 1-P(>0))), so this correctly handles both positive and
    negative predictors.
    """
    rows = []
    for feat_name, feat_label in zip(TOP3_FEATURES, TOP3_LABELS):
        if feat_name not in all_stats:
            continue
        stats     = all_stats[feat_name]
        is_binary = "pct_positive" in stats["Allow"]
        for band in BAND_ORDER:
            s   = stats[band]
            row = {"Signal": feat_label, "Band": band,
                   "N": s["n"], "Attack count": s["n_atk"],
                   "Attack rate": f"{s['atk_rate']:.2%}",
                   "% positive": f"{s['pct_positive']:.1%}" if is_binary else "—",
                   "Median":     "—" if is_binary else f"{s['median']:.3f}"}
            rows.append(row)

    df  = pd.DataFrame(rows)
    col_w = {"Signal": 22, "Band": 11, "N": 9, "Attack count": 13,
              "Attack rate": 12, "% positive": 12, "Median": 8}
    header = "".join(k.ljust(v) for k, v in col_w.items())
    sep    = "-" * len(header)

    print(f"\n{'='*len(header)}")
    print("  SIGNAL SUMMARY BY RISK BAND")
    print(f"{'='*len(header)}")
    print(header)
    print(sep)
    prev = None
    for _, row in df.iterrows():
        if row["Signal"] != prev and prev is not None:
            print(sep)
        prev = row["Signal"]
        print("".join(str(row[k]).ljust(v) for k, v in col_w.items()))
    print(f"{'='*len(header)}\n")

    print("  KEY FINDINGS (quotable)\n")
    for feat_name, feat_label in zip(TOP3_FEATURES, TOP3_LABELS):
        if feat_name not in all_stats:
            continue
        s         = all_stats[feat_name]
        is_binary = "pct_positive" in s["Allow"]
        print(f"  {feat_label}:")
        if is_binary:
            a, b  = s["Allow"]["pct_positive"], s["Block"]["pct_positive"]
            ratio = (b / a) if a > 0 else float("inf")
            print(f"    Allow:  {a:.1%}  |  Block: {b:.1%}  ({ratio:.1f}\u00d7 higher in Block)")
        else:
            a_med, b_med = s["Allow"]["median"], s["Block"]["median"]
            print(f"    Allow median: {a_med:.3f}  |  Block median: {b_med:.3f}  (gap = {b_med-a_med:+.3f})")
        print()

    csv_path = out_dir / "signal_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved -> {csv_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate presentation plots from saved pipeline artefacts."
    )
    parser.add_argument(
        "--results", type=str, required=True,
        help="Path to the pipeline output directory (must contain plot_artefacts.npz)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)
    out_dir = Path(args.results)
    if not out_dir.exists():
        sys.exit(f"[ERROR] Directory not found: {out_dir}")

    print(f"\n=== make_plots.py | results dir: {out_dir} ===\n")

    d = load_artefacts(out_dir)

    print("\n--- Plot 1a: Precision-Recall Curves ---")
    plot_pr_curves(d, out_dir)

    print("\n--- Plot 1b: Friction-Recall Frontier ---")
    plot_frontier(d, out_dir)

    print("\n--- Plot 2: Coefficient Forest Plot ---")
    plot_coefficients(d, out_dir)

    print("\n--- Plot 3: Signal Behaviour by Risk Band ---")
    all_stats = plot_signal_by_band(d, out_dir)

    print("\n--- Signal Summary Table ---")
    print_signal_summary(all_stats, out_dir)

    print(f"\n\u2705  All outputs written to: {out_dir}\n")
    for p in sorted(list(out_dir.glob("*.png")) + list(out_dir.glob("*.csv"))):
        print(f"   {p.name}")


if __name__ == "__main__":
    main()
