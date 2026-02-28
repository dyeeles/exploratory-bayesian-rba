"""
Layer 2: Velocity Features & Impossible Travel
===============================================
Memory-safe implementation for large datasets on laptops.

Key design decisions to control RAM:
  - Per-user rolling uses pandas rolling (low cardinality, safe)
  - Per-IP and per-ASN use sort+searchsorted instead of groupby-rolling,
    avoiding large intermediate structures that caused 13GB RAM spikes
  - 24hr window dropped for IP/ASN (attackers act in minutes/hours;
    24hr cross-user windows also have the highest memory cost)
  - Impossible travel uses vectorised shift() within user groups

Usage:
    vfe = VelocityFeatureEngine(use_velocity=True, use_impossible_travel=True)
    vfe.fit(df_train)
    velocity_df = vfe.transform(df_eval)
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Per-user: safe to use 24hr (user cardinality is manageable)
USER_WINDOWS = {"1min": 60, "1hr": 3600, "24hr": 86400}
# Per-IP/ASN: drop 24hr — high cardinality makes it memory-dangerous
NETWORK_WINDOWS = {"1min": 60, "1hr": 3600}

IMPOSSIBLE_TRAVEL_THRESHOLD_HRS = 1.0


class VelocityFeatureEngine:

    def __init__(
        self,
        use_velocity: bool = True,
        use_impossible_travel: bool = True,
        timestamp_col: str = "Login Timestamp",
        user_col: str = "User ID",
        ip_col: str = "IP Address",
        asn_col: str = "ASN",
        success_col: str = "Login Successful",
        attack_ip_col: str = "Is Attack IP",
        country_col: str = "Country",
    ):
        self.use_velocity = use_velocity
        self.use_impossible_travel = use_impossible_travel
        self.timestamp_col = timestamp_col
        self.user_col = user_col
        self.ip_col = ip_col
        self.asn_col = asn_col
        self.success_col = success_col
        self.attack_ip_col = attack_ip_col
        self.country_col = country_col
        self._last_user_state: pd.DataFrame = pd.DataFrame()

    def fit(self, df: pd.DataFrame) -> "VelocityFeatureEngine":
        logger.info(f"Fitting VelocityFeatureEngine on {len(df):,} rows...")
        if self.use_impossible_travel and self.country_col in df.columns:
            df_sorted = df.sort_values([self.user_col, self.timestamp_col])
            self._last_user_state = (
                df_sorted.groupby(self.user_col)
                .last()[[self.timestamp_col, self.country_col]]
                .reset_index()
                .rename(columns={
                    self.timestamp_col: "prev_timestamp",
                    self.country_col:   "prev_country",
                })
            )
        logger.info("VelocityFeatureEngine fitted.")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        original_index = df.index.copy()
        df = df.copy().reset_index(drop=True)
        parts = []

        if self.use_velocity:
            logger.info("Computing user velocity features...")
            parts.append(self._user_velocity(df))
            logger.info("Computing network velocity features (IP/ASN, memory-safe)...")
            parts.append(self._network_velocity(df))

        if self.use_impossible_travel:
            logger.info("Computing impossible travel features...")
            parts.append(self._impossible_travel(df))

        if self.attack_ip_col in df.columns:
            parts.append(df[self.attack_ip_col].astype(int).rename("is_attack_ip"))
        else:
            parts.append(pd.Series(0, index=df.index, name="is_attack_ip"))

        result = pd.concat(parts, axis=1)
        result.index = original_index
        return result

    def _user_velocity(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rolling failure counts per user.

        Replaced groupby().transform(lambda: rolling()) with the same
        searchsorted+cumsum approach used by _network_velocity.
        The old version called a Python lambda once per user group
        (~883k calls x 3 windows = 2.6M Python calls) taking ~12 minutes.
        The new version is pure numpy: O(n log n), runs in ~10 seconds.
        """
        ts_series = df[self.timestamp_col]
        if pd.api.types.is_numeric_dtype(ts_series):
            timestamps = ts_series.astype(np.int64).values
        else:
            timestamps = pd.to_datetime(
                ts_series, infer_datetime_format=True
            ).astype(np.int64).values // 10**9

        if self.success_col in df.columns:
            failed = (~df[self.success_col].astype(bool)).astype(np.int8).values
        else:
            failed = np.zeros(len(df), dtype=np.int8)

        _, user_codes = np.unique(df[self.user_col].values, return_inverse=True)
        user_codes = user_codes.astype(np.int32)

        result = {}
        for wname, wsec in USER_WINDOWS.items():
            result[f"user_failures_{wname}"] = _searchsorted_window_counts(
                user_codes, timestamps, failed, wsec
            )

        return pd.DataFrame(result, index=df.index)

    def _network_velocity(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Count failures per IP and per ASN in preceding time windows.

        Uses sort + searchsorted + cumulative sum — O(n log n) time,
        O(n) memory. Avoids pandas groupby-rolling on high-cardinality
        columns which caused 13GB RAM usage.
        """
        if self.success_col in df.columns:
            failed = (~df[self.success_col].astype(bool)).astype(np.int8).values
        else:
            failed = np.zeros(len(df), dtype=np.int8)

        ts_series = df[self.timestamp_col]
        if pd.api.types.is_numeric_dtype(ts_series):
            timestamps = ts_series.astype(np.int64).values
        else:
            timestamps = pd.to_datetime(ts_series, infer_datetime_format=True).astype(np.int64).values // 10**9
        result = {}

        for group_col, prefix in [(self.ip_col, "ip"), (self.asn_col, "asn")]:
            if group_col not in df.columns:
                for wname in NETWORK_WINDOWS:
                    result[f"{prefix}_failures_{wname}"] = np.zeros(len(df), dtype=np.int32)
                continue

            # Convert to integer codes for fast numpy operations
            group_series = df[group_col]
            if hasattr(group_series, "cat"):
                group_codes = group_series.cat.codes.values.astype(np.int32)
            else:
                _, group_codes = np.unique(group_series.values, return_inverse=True)
                group_codes = group_codes.astype(np.int32)

            for wname, wsec in NETWORK_WINDOWS.items():
                result[f"{prefix}_failures_{wname}"] = _searchsorted_window_counts(
                    group_codes, timestamps, failed, wsec
                )

        return pd.DataFrame(result, index=df.index)

    def _impossible_travel(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.country_col not in df.columns:
            return pd.DataFrame({"impossible_travel_score": 0.0}, index=df.index)

        df_s = df.sort_values([self.user_col, self.timestamp_col]).copy()

        if not self._last_user_state.empty:
            prev = self._last_user_state.copy().rename(columns={
                "prev_timestamp": self.timestamp_col,
                "prev_country":   self.country_col,
            })
            for col in df_s.columns:
                if col not in prev.columns:
                    prev[col] = np.nan
            df_s = pd.concat(
                [prev[df_s.columns], df_s], ignore_index=True
            ).sort_values([self.user_col, self.timestamp_col])

        grp = df_s.groupby(self.user_col, sort=False)
        prev_country   = grp[self.country_col].shift(1)
        prev_timestamp = grp[self.timestamp_col].shift(1)

        # Convert to numeric seconds before subtracting regardless of dtype
        ts_num      = pd.to_datetime(df_s[self.timestamp_col], infer_datetime_format=True, errors='coerce').astype(np.int64) // 10**9
        prev_ts_num = pd.to_datetime(prev_timestamp,           infer_datetime_format=True, errors='coerce').astype(np.int64) // 10**9
        time_delta_hrs = (ts_num - prev_ts_num) / 3600.0
        country_changed = (
            (df_s[self.country_col].astype(str) != prev_country.astype(str))
            & prev_country.notna()
        )

        score = pd.Series(0.0, index=df_s.index)
        score[country_changed & (time_delta_hrs < IMPOSSIBLE_TRAVEL_THRESHOLD_HRS)]  = 2.0
        score[country_changed & (time_delta_hrs >= IMPOSSIBLE_TRAVEL_THRESHOLD_HRS)] = 1.0

        return pd.DataFrame(
            {"impossible_travel_score": score.reindex(df.index, fill_value=0.0)},
            index=df.index,
        )

    def get_feature_names(self) -> list:
        names = []
        if self.use_velocity:
            for w in USER_WINDOWS:
                names.append(f"user_failures_{w}")
            for w in NETWORK_WINDOWS:
                names += [f"ip_failures_{w}", f"asn_failures_{w}"]
        if self.use_impossible_travel:
            names.append("impossible_travel_score")
        names.append("is_attack_ip")
        return names


def _searchsorted_window_counts(
    group_codes: np.ndarray,
    timestamps: np.ndarray,
    failed: np.ndarray,
    window_sec: int,
) -> np.ndarray:
    """
    For each row i, count failed rows j where:
      group_codes[j] == group_codes[i]
      timestamps[i] - window_sec <= timestamps[j] < timestamps[i]

    Algorithm: sort by (group, timestamp), then per unique group
    use searchsorted + cumsum for O(log n) per row range queries.
    Total: O(n log n) time, O(n) memory.
    """
    n = len(timestamps)
    counts = np.zeros(n, dtype=np.int32)

    sort_idx      = np.lexsort((timestamps, group_codes))
    sorted_groups = group_codes[sort_idx]
    sorted_ts     = timestamps[sort_idx]
    sorted_failed = failed[sort_idx]
    cumsum        = np.concatenate([[0], sorted_failed.cumsum()])

    unique_groups, first_occurrences = np.unique(sorted_groups, return_index=True)
    last_occurrences = np.concatenate([first_occurrences[1:], [n]])

    for g_idx, g in enumerate(unique_groups):
        g_start = first_occurrences[g_idx]
        g_end   = last_occurrences[g_idx]

        g_ts        = sorted_ts[g_start:g_end]
        g_orig_idx  = sort_idx[g_start:g_end]

        window_starts = g_ts - window_sec
        left_pos  = np.searchsorted(g_ts, window_starts, side="left")
        right_pos = np.arange(len(g_ts))  # closed="left": exclude current row

        group_counts = cumsum[g_start + right_pos] - cumsum[g_start + left_pos]
        counts[g_orig_idx] = group_counts.astype(np.int32)

    return counts
