"""
Trend detection for incident dimensions (airline, branch, area, subcategory).

Uses linear regression on weekly-binned incident counts per entity to detect
statistically significant rising or falling trends. Avoids the need for
external dependencies beyond scipy (already installed via statsmodels).

Output: {"rising": [...], "falling": [...], "stable": [...], "metadata": {...}}
Each entry: {entity, slope_per_week, percent_change, p_value, r_squared,
             recent_count, baseline_count, data_weeks}
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from config import today


def _build_weekly_series(
    df: pd.DataFrame,
    date_col: str,
    entity_col: str,
) -> pd.DataFrame:
    """
    Return a (week_start, entity) pivot table of incident counts.
    Fills missing weeks with 0.
    """
    df = df.copy()
    df["__date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["__date"])
    # Clamp to today: a single future-dated row would otherwise shift the
    # whole analysis window into a period with no data.
    df = df[df["__date"] <= today()]
    df["__week"] = df["__date"].dt.to_period("W").dt.start_time

    counts = (
        df.groupby(["__week", entity_col])
        .size()
        .reset_index(name="count")
    )

    all_weeks = pd.date_range(
        counts["__week"].min(), counts["__week"].max(), freq="W-MON"
    )
    entities = counts[entity_col].unique()
    idx = pd.MultiIndex.from_product([all_weeks, entities], names=["__week", entity_col])
    counts = (
        counts.set_index(["__week", entity_col])["count"]
        .reindex(idx, fill_value=0)
        .reset_index()
    )
    return counts


def detect_trends(
    df: pd.DataFrame,
    schema: dict,
    dimension: str = "airline",
    window_weeks: int = 8,
    significance: float = 0.10,
    min_total_incidents: int = 5,
) -> dict:
    """
    Detect rising / falling trends per entity in a given dimension.

    Parameters
    ----------
    dimension : str
        Schema role to group by: 'airline', 'branch', 'area', 'subcategory', 'category'.
    window_weeks : int
        Number of most-recent weeks to analyse for trend direction.
    significance : float
        p-value threshold for a trend to be considered significant.
    min_total_incidents : int
        Minimum total incidents in the window for an entity to be included.

    Returns
    -------
    dict with keys: rising, falling, stable, metadata
    """
    date_col   = schema.get("date")
    entity_col = schema.get(dimension)

    if not date_col or date_col not in df.columns:
        return {"error": "date column not found", "rising": [], "falling": [], "stable": []}
    if not entity_col or entity_col not in df.columns:
        return {"error": f"dimension column '{dimension}' not found in schema",
                "rising": [], "falling": [], "stable": []}

    sub = df[[date_col, entity_col]].dropna(subset=[entity_col])
    sub = sub[sub[entity_col].astype(str).str.strip().ne("")]

    if len(sub) < 10:
        return {"error": "insufficient data", "rising": [], "falling": [], "stable": []}

    weekly = _build_weekly_series(sub, date_col, entity_col)

    # Work only on the most recent window_weeks
    max_week = weekly["__week"].max()
    window_start = max_week - pd.Timedelta(weeks=window_weeks)
    baseline_start = window_start - pd.Timedelta(weeks=window_weeks)

    windowed  = weekly[weekly["__week"] > window_start]
    baseline  = weekly[(weekly["__week"] > baseline_start) & (weekly["__week"] <= window_start)]

    results = []
    for entity in weekly[entity_col].unique():
        entity_str = str(entity).strip()
        if not entity_str or entity_str.lower() in ("none", "nan", ""):
            continue

        w_data = windowed[windowed[entity_col] == entity]["count"].values
        b_data = baseline[baseline[entity_col] == entity]["count"].values

        total = int(w_data.sum())
        if total < min_total_incidents:
            continue

        if len(w_data) < 3:
            continue

        x = np.arange(len(w_data), dtype=float)
        slope, intercept, r_value, p_value, _ = stats.linregress(x, w_data.astype(float))

        # Compare first half vs second half for practical significance
        half = max(1, len(w_data) // 2)
        first_half_mean  = float(w_data[:half].mean())
        second_half_mean = float(w_data[half:].mean())
        recent_mean      = float(w_data.mean())

        baseline_mean = float(b_data.mean()) if len(b_data) > 0 else first_half_mean
        pct_change = (
            ((recent_mean - baseline_mean) / baseline_mean * 100)
            if baseline_mean > 0.001
            else (100.0 if recent_mean > 0 else 0.0)
        )
        half_pct_change = (
            ((second_half_mean - first_half_mean) / first_half_mean * 100)
            if first_half_mean > 0.001
            else (100.0 if second_half_mean > 0 else 0.0)
        )

        # Statistical significance OR practical significance (≥25% change in recent half)
        stat_sig = bool(p_value < significance)
        prac_sig = bool(abs(half_pct_change) >= 25.0 and total >= 3)
        is_notable = stat_sig or prac_sig

        # Direction: slope for stat-sig results; half-period change for practical-only.
        # Using half_pct_change when stat_sig is False prevents the case where a
        # slightly-negative slope contradicts an obvious recent acceleration.
        if stat_sig:
            is_rising = slope > 0
        else:
            is_rising = half_pct_change > 0

        results.append({
            "entity":              entity_str,
            "direction":           "rising" if is_rising else "falling",
            "slope_per_week":      round(float(slope), 4),
            "percent_change":      round(pct_change, 1),
            "half_period_change":  round(half_pct_change, 1),
            "p_value":             round(float(p_value), 4),
            "r_squared":           round(float(r_value ** 2), 4),
            "recent_count":        total,
            "baseline_count":      int(b_data.sum()),
            "recent_avg_week":     round(recent_mean, 2),
            "data_weeks":          len(w_data),
            "statistically_significant": stat_sig,
            "practically_significant":   prac_sig,
            "notable":             is_notable,
        })

    # Sort: statistically-significant first, then by magnitude of change
    def _sort_key(r):
        return (not r["statistically_significant"], not r["practically_significant"],
                -abs(r["slope_per_week"]))

    rising  = sorted(
        [r for r in results if r["direction"] == "rising" and r["notable"]],
        key=_sort_key,
    )
    falling = sorted(
        [r for r in results if r["direction"] == "falling" and r["notable"]],
        key=_sort_key,
    )
    stable  = sorted(
        [r for r in results if not r["notable"]],
        key=lambda r: r["recent_count"], reverse=True,
    )

    return {
        "dimension":          dimension,
        "column":             entity_col,
        "window_weeks":       window_weeks,
        "analysis_from":      window_start.strftime("%Y-%m-%d"),
        "analysis_to":        max_week.strftime("%Y-%m-%d"),
        "significance_level": significance,
        "rising":             rising,
        "falling":            falling,
        "stable":             stable,
        "total_entities":     len(results),
    }
