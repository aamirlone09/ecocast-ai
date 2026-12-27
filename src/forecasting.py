"""Future demand forecasts built on the trained models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src import feature_engineering as fe
from src import model_training as mt
from src.preprocessing import DatasetError

HORIZON_OPTIONS = {"Next 24 hours": 24, "Next 7 days": 24 * 7, "Next 30 days": 24 * 30}


@dataclass
class Bundle:
    fitted: dict
    results: dict
    backtest: pd.DataFrame
    fingerprint: str

    @property
    def best_model(self) -> str:
        return self.results["best_model"]

    @property
    def model_names(self) -> list[str]:
        return list(self.fitted)


def load_bundle(dataset_id: int, scope: str, series: pd.Series) -> Bundle | None:
    """Load trained models for this scope if they match the current data, else None."""
    fp = mt.series_fingerprint(fe.prepare_series(series))
    loaded = mt.load_training(mt.model_dir(dataset_id, scope), fingerprint=fp)
    if loaded is None:
        return None
    fitted, results, backtest = loaded
    return Bundle(fitted, results, backtest, fp)


def train_bundle(dataset_id: int, scope: str, series: pd.Series, fast: bool = False,
                 progress: Callable[[float, str], None] | None = None) -> Bundle:
    prepared = fe.prepare_series(series)
    fitted, result, backtest = mt.train_and_evaluate(prepared, fast=fast, progress=progress)
    fp = mt.series_fingerprint(prepared)
    mt.save_training(mt.model_dir(dataset_id, scope), fitted, result, backtest, fp)
    return Bundle(fitted, result.to_json(), backtest, fp)


def forecast_future(bundle: Bundle, series: pd.Series, model_name: str | None = None, horizon_hours: int = 24) -> pd.DataFrame:
    """Recursive hourly forecast starting at the first midnight after the data.

    Columns: forecast, lower, upper (NaN where intervals are not statistically
    justified), lead_day.
    """
    name = model_name or bundle.best_model
    if name not in bundle.fitted:
        raise DatasetError(f"Model '{name}' has not been trained.")
    s = fe.prepare_series(series)
    if len(s) < fe.MAX_LAG:
        raise DatasetError("Not enough history to forecast (at least 7 days are needed).")
    window = s.iloc[-fe.MAX_LAG:]
    hist = fe.hour_of_week_fill(window.values, window.index)
    start = s.index[-1] + pd.Timedelta(hours=1)
    pred = mt.forecast_from_buffer(bundle.fitted[name], hist[None, :], pd.DatetimeIndex([start]), horizon_hours)[0]
    idx = pd.date_range(start, periods=horizon_hours, freq="h")
    out = pd.DataFrame({"forecast": pred}, index=idx)
    out.index.name = "timestamp"
    out["lead_day"] = np.arange(horizon_hours) // 24 + 1
    iv = (bundle.results.get("intervals") or {}).get(name)
    lower = np.full(horizon_hours, np.nan)
    upper = np.full(horizon_hours, np.nan)
    if iv:
        for d, (lo, hi) in iv["hourly"].items():
            m = out["lead_day"].values == int(d)
            lower[m] = np.maximum(pred[m] + lo, 0)
            upper[m] = pred[m] + hi
    out["lower"], out["upper"] = lower, upper
    return out


def daily_forecast(fc: pd.DataFrame, bundle: Bundle, model_name: str | None = None) -> pd.DataFrame:
    name = model_name or bundle.best_model
    d = fc["forecast"].resample("D").sum().to_frame("forecast")
    d["hours"] = fc["forecast"].resample("D").count()
    d = d[d["hours"] == 24]
    d["lead_day"] = np.arange(len(d)) + 1
    iv = (bundle.results.get("intervals") or {}).get(name)
    d["lower"], d["upper"] = np.nan, np.nan
    if iv:
        for k, (lo, hi) in iv["daily"].items():
            m = d["lead_day"] == int(k)
            d.loc[m, "lower"] = np.maximum(d.loc[m, "forecast"] + lo, 0)
            d.loc[m, "upper"] = d.loc[m, "forecast"] + hi
    return d.drop(columns="hours")


def weekly_forecast(fc: pd.DataFrame) -> pd.DataFrame:
    """Consecutive 7-day blocks (intervals are not validated at this level)."""
    n_blocks = len(fc) // 168
    rows = []
    for b in range(n_blocks):
        blk = fc.iloc[b * 168:(b + 1) * 168]
        rows.append({"week_start": blk.index[0], "forecast": blk["forecast"].sum()})
    return pd.DataFrame(rows)


def peak_summary(fc: pd.DataFrame) -> dict:
    hourly = fc["forecast"]
    top = hourly.nlargest(5)
    daily = hourly.resample("D").sum()
    peak_hour_each_day = hourly.groupby(hourly.index.date).idxmax().map(lambda t: t.hour)
    return {
        "peak_hour_ts": hourly.idxmax(),
        "peak_hour_kwh": float(hourly.max()),
        "peak_day": daily.idxmax(),
        "peak_day_kwh": float(daily.max()),
        "top_hours": top,
        "typical_peak_hour": int(peak_hour_each_day.mode().iloc[0]) if len(peak_hour_each_day) else None,
        "total_kwh": float(hourly.sum()),
    }


def metrics_table(results: dict, split: str = "test", horizon: str = "day_ahead") -> pd.DataFrame:
    rows = []
    base = results["metrics"][mt.BASELINE][split][horizon]["rmse"]
    for name, m in results["metrics"].items():
        x = m[split][horizon]
        rows.append({
            "Model": name, "MAE (kWh)": x["mae"], "RMSE (kWh)": x["rmse"], "R²": x["r2"],
            "MAPE (%)": x["mape"], "MAPE coverage": x["mape_coverage"] * 100,
            "RMSE vs baseline": (1 - x["rmse"] / base) * 100 if base else np.nan,
            "Selected": "★" if name == results["best_model"] else "",
        })
    return pd.DataFrame(rows)
