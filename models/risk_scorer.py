"""
Deterministic weighted risk scoring: R = Σ(wᵢ × Cᵢ)
No ML — pure formula as defined in the research paper.
Groups by airline, branch, and area, then ranks by composite risk score.
"""
from typing import Optional

import pandas as pd

from config import today


# Weight factors (Cᵢ → wᵢ)
# Each component contributes to the final risk score
WEIGHTS = {
    "incident_volume":    0.40,  # raw count of incidents
    "open_rate":          0.35,  # proportion still open/pending
    "recency_rate":       0.25,  # proportion of incidents in last 30 days
}


def _compute_group_scores(df: pd.DataFrame, group_col: str, date_col: Optional[str], status_col: Optional[str]) -> pd.DataFrame:
    grp = df.groupby(group_col)

    # C1: incident volume (normalized 0–100)
    volume = grp.size().rename("volume")

    # C2: open rate — shrunk toward the global rate (Bayesian smoothing with
    # pseudo-count k). Without this, an entity with a single open incident gets
    # open_rate=1.0 and outranks entities with hundreds of closed incidents.
    _SHRINK_K = 5
    if status_col and status_col in df.columns:
        open_mask = df[status_col].astype(str).str.lower().isin(
            {"open", "pending", "in progress", "proses", "buka"}
        )
        open_count = df[open_mask].groupby(group_col).size().reindex(volume.index, fill_value=0)
        global_open = float(open_mask.sum()) / max(len(df), 1)
        open_rate = (open_count + _SHRINK_K * global_open) / (volume + _SHRINK_K)
    else:
        open_rate = pd.Series(0.5, index=volume.index)  # unknown → neutral

    # C3: recency rate (incidents in last 30 days / total).
    # Anchored to *today*, never to the max date in the sheet — one
    # future-dated row would otherwise make only itself "recent".
    if date_col and date_col in df.columns:
        df = df.copy()
        df["_date"] = pd.to_datetime(df[date_col].astype(str), errors="coerce", dayfirst=False)
        _today = today()
        df.loc[df["_date"] > _today, "_date"] = pd.NaT  # ignore future-dated rows
        cutoff = _today - pd.Timedelta(days=30)
        recent = df[df["_date"] >= cutoff].groupby(group_col).size().reindex(volume.index, fill_value=0)
        # Same shrinkage as open_rate: one lone recent incident must not
        # produce recency_rate=1.0 and vault a 1-incident entity to the top.
        global_recent = float(recent.sum()) / max(len(df), 1)
        recency_rate = (recent + _SHRINK_K * global_recent) / (volume + _SHRINK_K)
    else:
        recency_rate = pd.Series(0.5, index=volume.index)

    # Normalize volume to 0–1
    vol_norm = (volume - volume.min()) / (volume.max() - volume.min() + 1e-9)

    # Composite score
    risk = (
        WEIGHTS["incident_volume"] * vol_norm * 100
        + WEIGHTS["open_rate"] * open_rate * 100
        + WEIGHTS["recency_rate"] * recency_rate * 100
    ).round(2)

    result = pd.DataFrame({
        group_col: volume.index,
        "incident_count": volume.values,
        "open_rate": open_rate.round(4).values,
        "recency_rate": recency_rate.round(4).values,
        "risk_score": risk.values,
    }).sort_values("risk_score", ascending=False).reset_index(drop=True)

    result["rank"] = range(1, len(result) + 1)
    return result


def score(df: pd.DataFrame, schema: dict) -> dict:
    """
    Returns risk rankings grouped by each available dimension.
    Output: {"airline": [...], "branch": [...], "area": [...]}
    """
    date_col = schema.get("date")
    status_col = schema.get("status")
    results = {}

    for role in ["airline", "branch", "area"]:
        col = schema.get(role)
        if col and col in df.columns:
            ranked = _compute_group_scores(df, col, date_col, status_col)
            results[role] = ranked.to_dict(orient="records")

    return results
