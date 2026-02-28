"""
Layer 1: Hierarchical Bayesian Surprisal Engine
===============================================
Memory-efficient implementation.

Key insight on memory:
  The dense user x value matrix is only feasible for LOW-cardinality
  features. High-cardinality features (ASN: ~50k values, IP: millions)
  would require arrays too large to fit in RAM.

Feature handling strategy:
  LOW cardinality  (< MAX_DENSE_VALUES unique values):
    → Dense numpy array (n_users, n_values): fast, vectorised
    → Country, OS, Browser, Device Type

  HIGH cardinality (>= MAX_DENSE_VALUES):
    → Per-user set membership only: "have I seen this value before?"
    → Surprisal = binary: seen (low score) vs unseen (high score)
    → Stored as a dict of sets, but only one set per user not one per feature
    → ASN falls here

  RTT: handled as z-score (continuous), not Dirichlet

This gives the full surprisal signal for the features that matter most
(country, device, browser) while staying within ~2GB RAM.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Set
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Features to include in surprisal scoring
# ASN moved to high-cardinality set-based treatment
DENSE_FEATURES = [
    "Country",
    "OS Name and Version",
    "Browser Name and Version",
    "Device Type",
]

# High-cardinality features: track as per-user seen/unseen sets
# Surprisal is binary: log2(global_freq) if seen, log2(1/n_unique) if unseen
HIGH_CARD_FEATURES = [
    "ASN",
]

# If a feature has more unique values than this, refuse dense allocation
MAX_DENSE_VALUES = 2000

FEATURE_LABELS = {
    "Country":                  "Login from unusual location",
    "ASN":                      "Unusual network provider",
    "OS Name and Version":      "Unrecognized operating system",
    "Browser Name and Version": "Unrecognized browser",
    "Device Type":              "Unrecognized device type",
    "RTT":                      "Network latency inconsistent with stated location",
}


class BayesianSurprisalEngine:

    def __init__(
        self,
        dense_features: list = DENSE_FEATURES,
        high_card_features: list = HIGH_CARD_FEATURES,
        alpha_concentration: float = 1.0,
        decay_rate: float = 0.995,
        use_decay: bool = True,
        rtt_col: Optional[str] = "Round-Trip Time [ms]",
        timestamp_col: Optional[str] = "Login Timestamp",
        user_col: str = "User ID",
    ):
        self.dense_features     = dense_features
        self.high_card_features = high_card_features
        self.all_features       = dense_features + high_card_features
        self.alpha_concentration = alpha_concentration
        self.decay_rate  = decay_rate
        self.use_decay   = use_decay
        self.rtt_col     = rtt_col
        self.timestamp_col = timestamp_col
        self.user_col    = user_col

        # Dense arrays (set during fit)
        self.user_index: Dict[int, int] = {}
        self.value_index: Dict[str, Dict] = {}
        self.user_counts: Dict[str, np.ndarray] = {}
        self.user_row_sums: Dict[str, np.ndarray] = {}   # precomputed row totals
        self.prior: Dict[str, np.ndarray] = {}

        # High-cardinality: per-user seen-value sets
        # {user_id: {feat: set_of_seen_values}}
        self.user_seen: Dict[int, Dict[str, Set]] = {}
        # Global frequency for high-card features (for population prior)
        self.hcard_global_freq: Dict[str, Dict] = {}
        self.hcard_n_unique: Dict[str, int] = {}

        # RTT
        self.user_rtt_mean: np.ndarray = np.array([])
        self.user_rtt_std:  np.ndarray = np.array([])
        self.global_rtt_mean: float = 0.0
        self.global_rtt_std:  float = 1.0

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "BayesianSurprisalEngine":
        logger.info(f"Fitting BayesianSurprisalEngine on {len(df):,} rows...")

        if self.timestamp_col and self.timestamp_col in df.columns:
            df = df.sort_values([self.user_col, self.timestamp_col])

        unique_users = df[self.user_col].unique()
        self.user_index = {uid: i for i, uid in enumerate(unique_users)}
        n_users = len(unique_users)
        logger.info(f"  {n_users:,} unique users")

        user_ids  = df[self.user_col].values
        user_rows = np.array(
            [self.user_index[u] for u in user_ids], dtype=np.int32
        )

        # --- Dense features ---
        available_dense = []
        for feat in self.dense_features:
            if feat not in df.columns:
                logger.warning(f"  Skipping '{feat}' — not in dataframe")
                continue
            n_unique = df[feat].nunique()
            if n_unique > MAX_DENSE_VALUES:
                logger.warning(
                    f"  '{feat}' has {n_unique:,} unique values — "
                    f"too high for dense array, moving to set-based treatment"
                )
                self.high_card_features = list(self.high_card_features) + [feat]
                continue
            logger.info(f"  Dense feature '{feat}': {n_unique} unique values")
            available_dense.append(feat)

        self._fit_dense(df, user_rows, available_dense, n_users)

        # Precompute per-user row sums for each dense feature.
        # This avoids materialising counts[kr] (shape: n_rows × n_vals)
        # during transform(), which caused the 18.7 GiB OOM on large datasets.
        for feat in self.user_counts:
            self.user_row_sums[feat] = self.user_counts[feat].sum(axis=1)

        # --- High-cardinality features ---
        available_hcard = [
            f for f in self.high_card_features if f in df.columns
        ]
        if available_hcard:
            logger.info(f"  Fitting high-cardinality features: {available_hcard}")
            self._fit_high_card(df, available_hcard)

        # --- RTT ---
        if self.rtt_col and self.rtt_col in df.columns:
            rtt = df[self.rtt_col].dropna()
            self.global_rtt_mean = float(rtt.mean())
            self.global_rtt_std  = float(rtt.std()) + 1e-9
            self.user_rtt_mean = np.full(n_users, self.global_rtt_mean, dtype=np.float32)
            self.user_rtt_std  = np.full(n_users, self.global_rtt_std,  dtype=np.float32)

            rtt_df = pd.DataFrame({"ur": user_rows, "rtt": df[self.rtt_col].values})
            stats  = rtt_df.groupby("ur")["rtt"].agg(["mean", "std"]).fillna(
                {"mean": self.global_rtt_mean, "std": self.global_rtt_std}
            )
            self.user_rtt_mean[stats.index] = stats["mean"].values.astype(np.float32)
            self.user_rtt_std[stats.index]  = stats["std"].fillna(
                self.global_rtt_std
            ).values.astype(np.float32)

        logger.info("  Fit complete.")
        return self

    def _fit_dense(self, df, user_rows, features, n_users):
        for feat in features:
            vals  = df[feat].dropna().unique()
            vidx  = {v: i for i, v in enumerate(vals)}
            n_vals = len(vals) + 1  # +1 for unseen

            vc    = df[feat].value_counts()
            total = len(df) + 1e-9
            prior = np.zeros(n_vals, dtype=np.float32)
            for v, i in vidx.items():
                prior[i] = self.alpha_concentration * (vc.get(v, 0) / total)
            prior[-1] = self.alpha_concentration / (total + 1)

            self.value_index[feat] = vidx
            self.prior[feat]       = prior

            # Estimate array size before allocating
            size_mb = (n_users * n_vals * 4) / (1024 ** 2)
            logger.info(f"    Allocating '{feat}' array: "
                        f"{n_users:,} x {n_vals} = {size_mb:.0f} MB")

            self.user_counts[feat] = np.zeros(
                (n_users, n_vals), dtype=np.float32
            )

            raw_vals    = df[feat].values
            col_indices = np.array(
                [vidx.get(v, n_vals - 1) for v in raw_vals], dtype=np.int32
            )

            if self.use_decay and self.decay_rate < 1.0:
                self._fit_dense_with_decay(feat, user_rows, col_indices)
            else:
                np.add.at(self.user_counts[feat], (user_rows, col_indices), 1.0)

    def _fit_dense_with_decay(self, feat, user_rows, col_indices):
        """
        Vectorised decay via geometric series weights.

        Instead of the per-row Python loop (which decays the entire array
        at every step), we compute each event's decayed weight analytically:
        event k (0=oldest) in a sequence of n events contributes decay^(n-1-k).
        np.add.at then scatters all weighted contributions in one call.
        Typical speedup over the Python loop: 20-50x.
        """
        counts = self.user_counts[feat]
        decay  = float(self.decay_rate)
        unique_users, starts = np.unique(user_rows, return_index=True)
        ends = np.concatenate([starts[1:], [len(user_rows)]])
        for u, start, end in zip(unique_users, starts, ends):
            n = end - start
            if n == 0:
                continue
            k = np.arange(n, dtype=np.float64)
            weights = np.power(decay, (n - 1) - k).astype(np.float32)
            np.add.at(counts[u], col_indices[start:end], weights)

    def _fit_high_card(self, df, features):
        """
        For high-cardinality features, store only which values each user
        has seen. RAM cost: O(n_users x avg_unique_vals_per_user) — 
        much smaller than O(n_users x n_global_unique_vals).
        """
        for feat in features:
            self.hcard_global_freq[feat] = (
                df[feat].value_counts(normalize=True).to_dict()
            )
            self.hcard_n_unique[feat] = df[feat].nunique()
            logger.info(
                f"    High-card '{feat}': {self.hcard_n_unique[feat]:,} unique values"
            )

        # Build per-user seen sets — vectorised per feature.
        # The old approach called df.groupby(user_col) once and iterated
        # ~900k Python loop bodies (one per user).  This version does one
        # groupby per feature using pandas C internals (agg with set), then
        # a single dict-merge pass.  Typical speedup: 10-20x.
        logger.info("    Building per-user seen-value sets (vectorised)...")
        for feat in features:
            if feat not in df.columns:
                continue
            sub = df[[self.user_col, feat]].dropna(subset=[feat])
            # groupby + agg(set) runs in pandas C layer, no Python per-group loop
            user_sets = sub.groupby(self.user_col, sort=False)[feat].agg(set)
            for user_id, val_set in user_sets.items():
                if user_id not in self.user_seen:
                    self.user_seen[user_id] = {}
                self.user_seen[user_id][feat] = val_set

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.timestamp_col and self.timestamp_col in df.columns:
            df = df.sort_values([self.user_col, self.timestamp_col])

        user_ids  = df[self.user_col].values
        user_rows = np.array(
            [self.user_index.get(u, -1) for u in user_ids], dtype=np.int32
        )
        is_new = user_rows == -1
        n_rows = len(df)
        result = {}

        # Dense features (vectorised)
        for feat in self.value_index:
            counts  = self.user_counts[feat]
            prior   = self.prior[feat]
            vidx    = self.value_index[feat]
            n_cols  = counts.shape[1]

            col_indices = np.array(
                [vidx.get(v, n_cols - 1) for v in df[feat].values],
                dtype=np.int32,
            )
            surprisals = np.empty(n_rows, dtype=np.float32)

            known = ~is_new
            if known.any():
                kr     = user_rows[known]
                kc     = col_indices[known]
                # Use precomputed row sums — avoids materialising counts[kr]
                # as an (n_known × n_vals) intermediate array (was 18.7 GiB).
                user_c = counts[kr, kc] + prior[kc]
                total  = self.user_row_sums[feat][kr] + prior.sum()
                p      = user_c / (total + 1e-9)
                surprisals[known] = -np.log2(p + 1e-12)

            if is_new.any():
                nc        = col_indices[is_new]
                pop_total = prior.sum() + 1e-9
                p_new     = prior[nc] / pop_total
                surprisals[is_new] = -np.log2(p_new + 1e-12)

            result[f"{feat}_surprisal"] = surprisals

        # High-cardinality features (row-wise, but fast per row)
        for feat in self.hcard_global_freq:
            if feat not in df.columns:
                continue
            freq      = self.hcard_global_freq[feat]
            n_unique  = self.hcard_n_unique[feat]
            surprisals = np.empty(n_rows, dtype=np.float32)

            for i, (uid, val) in enumerate(zip(user_ids, df[feat].values)):
                seen = self.user_seen.get(uid, {}).get(feat, set())
                if val in seen:
                    # Seen: surprisal proportional to global rarity
                    p = freq.get(val, 1.0 / (n_unique + 1))
                    surprisals[i] = float(-np.log2(p + 1e-12))
                else:
                    # Unseen: maximum surprisal — rarest possible value
                    p = 1.0 / (n_unique + 1)
                    surprisals[i] = float(-np.log2(p + 1e-12))

            result[f"{feat}_surprisal"] = surprisals

        # RTT z-score
        rtt_zscore = np.zeros(n_rows, dtype=np.float32)
        if self.rtt_col and self.rtt_col in df.columns:
            rtt_vals = df[self.rtt_col].fillna(
                self.global_rtt_mean
            ).values.astype(np.float32)
            known = ~is_new
            if known.any():
                kr    = user_rows[known]
                means = self.user_rtt_mean[kr]
                stds  = np.where(
                    self.user_rtt_std[kr] > 0,
                    self.user_rtt_std[kr],
                    self.global_rtt_std,
                )
                rtt_zscore[known] = np.abs((rtt_vals[known] - means) / stds)
            if is_new.any():
                rtt_zscore[is_new] = np.abs(
                    (rtt_vals[is_new] - self.global_rtt_mean) / self.global_rtt_std
                )
        result["rtt_zscore"] = rtt_zscore

        # Total surprisal
        s_cols = [v for k, v in result.items() if k.endswith("_surprisal")]
        result["total_surprisal"] = np.sum(s_cols, axis=0).astype(np.float32)

        # Dominant risk factor
        all_feat_names = (
            [f for f in self.value_index]
            + [f for f in self.hcard_global_freq if f in df.columns]
        )
        s_arrays = [result[f"{f}_surprisal"] for f in all_feat_names
                    if f"{f}_surprisal" in result]
        if s_arrays:
            stacked  = np.stack(s_arrays, axis=1)
            dominant = np.argmax(stacked, axis=1)
            labels   = [FEATURE_LABELS.get(f, f) for f in all_feat_names
                        if f"{f}_surprisal" in result]
            result["dominant_risk_factor"] = [labels[i] for i in dominant]
        else:
            result["dominant_risk_factor"] = ["Unknown"] * n_rows

        result["is_new_user"] = is_new.astype(np.int8)
        return pd.DataFrame(result, index=df.index)

    def get_surprisal_feature_names(self) -> list:
        cols  = [f"{f}_surprisal" for f in self.all_features]
        cols += ["rtt_zscore", "total_surprisal", "is_new_user"]
        return cols
