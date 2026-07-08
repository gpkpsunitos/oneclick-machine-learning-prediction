"""
Time-series forecasting using Holt-Winters ExponentialSmoothing.

Global forecast: predict total daily incident count for the next N days.
Per-dimension forecast: predict incident volume per entity (area/airline/branch)
  using weekly-aggregated data + Holt-Winters or linear-trend fallback.
"""
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from config import DATA_DIR, today
MODEL_PATH = DATA_DIR / "forecaster.joblib"
MIN_ROWS = 14  # minimum days needed


def _fit_hw(values: np.ndarray, use_seasonal: bool):
    return ExponentialSmoothing(
        values,
        trend="add",
        seasonal="add" if use_seasonal else None,
        seasonal_periods=7 if use_seasonal else None,
        initialization_method="estimated",
    ).fit(optimized=True)


def train(ts: pd.Series) -> dict:
    """
    Fit Holt-Winters. Metrics come from a rolling-origin backtest (up to 8
    folds × 7-day horizon) — far more honest than a single lucky holdout.
    Also reports weekly-total error, the number the dashboard actually shows.
    """
    if len(ts) < MIN_ROWS:
        raise ValueError(f"Need >= {MIN_ROWS} days of data, got {len(ts)}")

    horizon = 7
    use_seasonal = len(ts) >= 14 + horizon

    n_folds = int(min(8, max(1, (len(ts) - 28) // horizon)))
    maes, rmses, weekly_errs, weekly_actuals = [], [], [], []
    for fold in range(n_folds):
        cut = len(ts) - horizon * (n_folds - fold)
        if cut < 14:
            continue
        tr, te = ts.iloc[:cut], ts.iloc[cut:cut + horizon]
        try:
            pred = np.clip(_fit_hw(tr.values.astype(float),
                                   use_seasonal and cut >= 14).forecast(len(te)), 0, None)
        except Exception:
            continue
        err = te.values.astype(float) - pred
        maes.append(float(np.mean(np.abs(err))))
        rmses.append(float(np.sqrt(np.mean(err ** 2))))
        weekly_errs.append(abs(float(te.sum()) - float(pred.sum())))
        weekly_actuals.append(float(te.sum()))

    metrics = {
        "mae":  round(float(np.mean(maes)), 4) if maes else None,
        "rmse": round(float(np.mean(rmses)), 4) if rmses else None,
        "backtest_folds": len(maes),
        "weekly_abs_err": round(float(np.mean(weekly_errs)), 2) if weekly_errs else None,
        "weekly_wape": (round(float(np.sum(weekly_errs) / max(np.sum(weekly_actuals), 1)) * 100, 1)
                        if weekly_errs else None),
    }

    # Production model on the full series
    full_model = _fit_hw(ts.values.astype(float), use_seasonal)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": full_model,
            "last_date": ts.index[-1],
            "resid_std": metrics["rmse"] or float(ts.std()),  # backtest error → honest band
            "daily_mean": float(ts.mean()),
        },
        MODEL_PATH,
    )
    print(f"[forecaster] Trained on {len(ts)} days. Backtest metrics: {metrics}")
    return metrics


def forecast_by_dimension(
    df: pd.DataFrame,
    schema: dict,
    dimension: str = "subcategory",
    n_weeks: int = 4,
    min_total: int = 8,
) -> dict:
    """
    Forecast incident volume per entity in a dimension for the next n_weeks.

    Uses weekly aggregation (daily counts are too sparse per-entity).
    - If entity has ≥ 14 weekly points: Holt-Winters forecast
    - Otherwise: linear trend projection from scipy.stats.linregress

    Returns list of {entity, forecast: [{week, predicted_count}], method, trend_direction}
    sorted by predicted total (highest first).
    """
    date_col   = schema.get("date")
    entity_col = schema.get(dimension)

    if not date_col or date_col not in df.columns:
        return {"error": "date column not found", "forecasts": []}
    if not entity_col or entity_col not in df.columns:
        return {"error": f"'{dimension}' column not in schema", "forecasts": []}

    # Build weekly series per entity
    sub = df[[date_col, entity_col]].copy()
    sub["__date"] = pd.to_datetime(sub[date_col], errors="coerce")
    sub = sub.dropna(subset=["__date", entity_col])
    # Future-dated rows would anchor the forecast horizon months ahead and
    # pad every entity's history with phantom zero-weeks.
    sub = sub[sub["__date"] <= today()]
    sub = sub[sub[entity_col].astype(str).str.strip().ne("")]
    sub["__week"] = sub["__date"].dt.to_period("W").dt.start_time

    weekly_pivot = (
        sub.groupby(["__week", entity_col])
        .size()
        .unstack(entity_col, fill_value=0)
        .sort_index()
    )
    if weekly_pivot.empty:
        return {"error": "no data after aggregation", "forecasts": []}

    last_week = weekly_pivot.index[-1]
    future_weeks = pd.date_range(
        last_week + pd.Timedelta(weeks=1), periods=n_weeks, freq="W-MON"
    )

    forecasts = []
    for entity in weekly_pivot.columns:
        ts = weekly_pivot[entity].values.astype(float)
        total = int(ts.sum())
        if total < min_total:
            continue

        entity_str = str(entity).strip()
        method = "unknown"
        predicted = np.zeros(n_weeks)

        if len(ts) >= 14:
            try:
                use_seasonal = len(ts) >= 26  # needs 2 seasonal cycles (26 weeks = ~6 months)
                model = ExponentialSmoothing(
                    ts,
                    trend="add",
                    seasonal="add" if use_seasonal else None,
                    seasonal_periods=4 if use_seasonal else None,
                    initialization_method="estimated",
                ).fit(optimized=True)
                predicted = np.clip(model.forecast(n_weeks), 0, None)
                method = "holt_winters"
            except Exception:
                pass  # fall through to linear

        if method != "holt_winters":
            x = np.arange(len(ts), dtype=float)
            slope, intercept, *_ = stats.linregress(x, ts)
            future_x = np.arange(len(ts), len(ts) + n_weeks, dtype=float)
            predicted = np.clip(intercept + slope * future_x, 0, None)
            method = "linear_trend"

        # Summarise trend direction from slope over last 8 weeks
        lookback = ts[-8:] if len(ts) >= 8 else ts
        slope_r, _, _, p_val, _ = stats.linregress(np.arange(len(lookback)), lookback)
        if p_val < 0.15:
            trend = "rising" if slope_r > 0.05 else ("falling" if slope_r < -0.05 else "stable")
        else:
            trend = "stable"

        forecasts.append({
            "entity":           entity_str,
            "forecast": [
                {
                    "week":            d.strftime("%Y-%m-%d"),
                    "predicted_count": round(float(v), 2),
                }
                for d, v in zip(future_weeks, predicted)
            ],
            "predicted_total":  round(float(predicted.sum()), 2),
            "current_avg_week": round(float(ts[-4:].mean()), 2),
            "trend_direction":  trend,
            "method":           method,
            "history_weeks":    len(ts),
        })

    forecasts.sort(key=lambda x: x["predicted_total"], reverse=True)
    return {
        "dimension":   dimension,
        "column":      entity_col,
        "n_weeks":     n_weeks,
        "from_week":   future_weeks[0].strftime("%Y-%m-%d"),
        "to_week":     future_weeks[-1].strftime("%Y-%m-%d"),
        "forecasts":   forecasts,
        "n_entities":  len(forecasts),
    }


def predict(n_days: int = 30) -> Optional[dict]:
    """Load saved model and forecast next n_days."""
    if not MODEL_PATH.exists():
        return None

    payload = joblib.load(MODEL_PATH)
    model: ExponentialSmoothing = payload["model"]
    last_date: pd.Timestamp = payload["last_date"]

    forecast = model.forecast(n_days)
    forecast = np.clip(forecast, 0, None).tolist()
    dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=n_days, freq="D")

    # Honest uncertainty band from holdout residual (±1.28σ ≈ 80%). Daily counts here
    # average ~2/day, so the band is wide on purpose — a point estimate alone would be
    # false precision.
    resid = float(payload.get("resid_std") or 0.0)
    z = 1.28

    return {
        "forecast": [
            {
                "date": d.strftime("%Y-%m-%d"),
                "predicted_count": round(max(v, 0.0), 2),
                "lower": round(max(v - z * resid, 0.0), 2),
                "upper": round(v + z * resid, 2),
            }
            for d, v in zip(dates, forecast)
        ],
        "trained_through": last_date.strftime("%Y-%m-%d"),
        "interval": "80%",
        "resid_std": round(resid, 3),
        "daily_mean": round(float(payload.get("daily_mean") or 0.0), 2),
    }
