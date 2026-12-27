"""Model training, chronological validation and model selection.

Protocol (no data leakage)
--------------------------
* The hourly series is split CHRONOLOGICALLY: 70 % train, 15 % validation,
  15 % test (never shuffled).
* Models are fitted on the training part only.
* Model SELECTION uses the validation part only (day-ahead RMSE).
* Final numbers are reported on the untouched TEST part.
* Day-ahead / week-ahead scores come from *rolling-origin* forecasts: every
  midnight the model forecasts the next 168 hours recursively, using only data
  available before that midnight - exactly how it is used in production.
* After evaluation each model is re-fitted on all data for real forecasting.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from config import settings as cfg
from src import feature_engineering as fe
from src.preprocessing import DatasetError

BASELINE = "Baseline (seasonal naive)"
MODEL_ORDER = [BASELINE, "Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]
HORIZONS = {"hour_ahead": 1, "day_ahead": 24, "week_ahead": 168}
HORIZON_LABELS = {"hour_ahead": "1 hour ahead", "day_ahead": "24 hours ahead", "week_ahead": "7 days ahead"}


class SeasonalNaive(BaseEstimator, RegressorMixin):
    """Baseline: predict the value observed exactly one week earlier."""

    def __init__(self, lag_col: int = fe.LAG168_INDEX):
        self.lag_col = lag_col

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, self.lag_col]


def make_models(fast: bool = False) -> dict[str, BaseEstimator]:
    rs = cfg.RANDOM_STATE
    return {
        BASELINE: SeasonalNaive(),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=rs),
        "Random Forest": RandomForestRegressor(
            n_estimators=40 if fast else 150, max_depth=16, min_samples_leaf=5,
            max_features=0.5, n_jobs=-1, random_state=rs),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=60 if fast else 250, learning_rate=0.06, max_depth=3, subsample=0.8, random_state=rs),
    }


# ----------------------------------------------------------------- metrics
def regression_metrics(y_true, y_pred, floor_fraction: float = cfg.MAPE_FLOOR_FRACTION) -> dict:
    """MAE, RMSE, R2 and MAPE.

    MAPE is undefined when the actual value is (near) zero, so only points with
    ``|actual| >= floor_fraction * mean(|actual|)`` enter the MAPE; the share of
    points used is reported as ``mape_coverage``.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    n = len(y_true)
    if n == 0:
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "mape": np.nan, "mape_coverage": 0.0, "n": 0}
    err = y_true - y_pred
    floor = max(floor_fraction * np.mean(np.abs(y_true)), 1e-9)
    m = np.abs(y_true) >= floor
    mape = float(np.mean(np.abs(err[m]) / np.abs(y_true[m])) * 100) if m.any() else np.nan
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(r2_score(y_true, y_pred)) if n > 1 else np.nan,
        "mape": mape,
        "mape_coverage": float(m.mean()),
        "n": int(n),
    }


# ------------------------------------------------------------ split + eval
@dataclass
class Split:
    train_end: int
    val_end: int
    n: int


def _midnight_at_or_after(index: pd.DatetimeIndex, pos: int) -> int:
    while pos < len(index) and index[pos].hour != 0:
        pos += 1
    return pos


def make_split(index: pd.DatetimeIndex) -> Split:
    n = len(index)
    train_end = _midnight_at_or_after(index, int(n * cfg.TRAIN_FRACTION))
    val_end = _midnight_at_or_after(index, int(n * (cfg.TRAIN_FRACTION + cfg.VALIDATION_FRACTION)))
    return Split(train_end=train_end, val_end=val_end, n=n)


def forecast_from_buffer(model, history: np.ndarray, start_ts: pd.DatetimeIndex, horizon: int) -> np.ndarray:
    """Recursive multi-step forecast for several origins at once.

    ``history`` has shape (n_origins, 168): the 168 hours BEFORE each origin.
    Returns (n_origins, horizon).
    """
    n = history.shape[0]
    buf = np.full((n, fe.MAX_LAG + horizon), np.nan)
    buf[:, : fe.MAX_LAG] = history
    for h in range(horizon):
        pos = fe.MAX_LAG + h
        ts = start_ts + pd.Timedelta(hours=h)
        X = fe.step_features(buf, pos, ts)
        buf[:, pos] = np.clip(model.predict(X), 0.0, None)
    return buf[:, fe.MAX_LAG:]


def valid_origins(values: np.ndarray, index: pd.DatetimeIndex, start: int, end: int, horizon: int, step: int) -> np.ndarray:
    """Midnight origins in [start, end-horizon] whose preceding 168 h are fully observed."""
    first = _midnight_at_or_after(index, max(start, fe.MAX_LAG))
    out = []
    for o in range(first, end - horizon + 1, step):
        if np.isfinite(values[o - fe.MAX_LAG:o]).all():
            out.append(o)
    return np.asarray(out, dtype=int)


def rolling_forecast(model, values: np.ndarray, index: pd.DatetimeIndex, origins: np.ndarray, horizon: int):
    hist = np.vstack([values[o - fe.MAX_LAG:o] for o in origins])
    preds = forecast_from_buffer(model, hist, index[origins], horizon)
    actual = np.vstack([values[o:o + horizon] for o in origins])
    return preds, actual


# ------------------------------------------------------- intervals / eval
def _interval_quantiles(pred: np.ndarray, actual: np.ndarray) -> dict:
    """Empirical residual quantiles by lead day (hourly and daily-total errors)."""
    alpha = 1 - cfg.INTERVAL_LEVEL
    res = actual - pred
    out = {"hourly": {}, "daily": {}}
    days = res.shape[1] // 24
    for d in range(days):
        block = res[:, d * 24:(d + 1) * 24]
        h = block[np.isfinite(block)]
        if len(h) >= 100:
            out["hourly"][str(d + 1)] = [float(np.quantile(h, alpha / 2)), float(np.quantile(h, 1 - alpha / 2))]
        full = np.isfinite(block).all(axis=1)
        if full.sum() >= cfg.MIN_ORIGINS_FOR_INTERVALS:
            daily = block[full].sum(axis=1)
            out["daily"][str(d + 1)] = [float(np.quantile(daily, alpha / 2)), float(np.quantile(daily, 1 - alpha / 2))]
    return out


def _coverage(pred: np.ndarray, actual: np.ndarray, q: dict) -> dict:
    hits_h, tot_h, hits_d, tot_d = 0, 0, 0, 0
    for d in range(pred.shape[1] // 24):
        sl = slice(d * 24, (d + 1) * 24)
        lo_hi = q["hourly"].get(str(d + 1))
        if lo_hi:
            p, a = pred[:, sl], actual[:, sl]
            ok = np.isfinite(a)
            hits_h += int(((a >= p + lo_hi[0]) & (a <= p + lo_hi[1]) & ok).sum())
            tot_h += int(ok.sum())
        lo_hi = q["daily"].get(str(d + 1))
        if lo_hi:
            a = actual[:, sl]
            full = np.isfinite(a).all(axis=1)
            ps, as_ = pred[:, sl][full].sum(axis=1), a[full].sum(axis=1)
            hits_d += int(((as_ >= ps + lo_hi[0]) & (as_ <= ps + lo_hi[1])).sum())
            tot_d += int(full.sum())
    return {
        "hourly": hits_h / tot_h if tot_h else None,
        "daily": hits_d / tot_d if tot_d else None,
        "n_hourly": tot_h,
        "n_daily": tot_d,
    }


@dataclass
class TrainingResult:
    best_model: str
    metrics: dict
    intervals: dict
    split: dict
    feature_importance: dict
    n_hours: int
    n_training_rows: int
    fast: bool = False

    def to_json(self) -> dict:
        return {
            "best_model": self.best_model, "metrics": self.metrics, "intervals": self.intervals,
            "split": self.split, "feature_importance": self.feature_importance,
            "n_hours": self.n_hours, "n_training_rows": self.n_training_rows, "fast": self.fast,
        }


def series_fingerprint(series: pd.Series) -> str:
    s = series.dropna()
    raw = f"{len(series)}|{series.index.min()}|{series.index.max()}|{s.sum():.3f}|{s.iloc[-1] if len(s) else 0:.4f}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _importance(model) -> dict[str, float]:
    est = model
    if hasattr(model, "steps"):
        est = model.steps[-1][1]
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        imp = np.abs(np.asarray(est.coef_, dtype=float))  # on standardised inputs
        imp = imp / imp.sum() if imp.sum() else imp
    else:
        return {}
    return {c: float(v) for c, v in zip(fe.FEATURE_COLUMNS, imp)}


def train_and_evaluate(
    series: pd.Series,
    fast: bool = False,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[dict[str, BaseEstimator], TrainingResult, pd.DataFrame]:
    """Train all models, evaluate them chronologically and refit them on all data.

    Returns (fitted_models, result, backtest_frame).
    """
    def tick(frac, msg):
        if progress:
            progress(frac, msg)

    s = fe.prepare_series(series)
    if s.notna().sum() < cfg.MIN_HOURS_FOR_TRAINING:
        raise DatasetError(
            f"Not enough hourly data to train forecasting models: {int(s.notna().sum()):,} valid hours found, "
            f"at least {cfg.MIN_HOURS_FOR_TRAINING:,} (about 90 days) are required."
        )
    index = s.index
    values = s.values
    X, y, pos = fe.build_training_frame(s)
    split = make_split(index)
    tr = pos < split.train_end
    va = (pos >= split.train_end) & (pos < split.val_end)
    te = pos >= split.val_end
    if tr.sum() < 24 * 30 or va.sum() < 24 or te.sum() < 24:
        raise DatasetError("The dataset is too short (or has too many gaps) for a train/validation/test split. "
                           "Use a longer period or fill gaps.")

    H = cfg.EVAL_HORIZON_HOURS
    step = cfg.EVAL_ORIGIN_STEP_HOURS
    o_val = valid_origins(values, index, split.train_end, split.val_end, H, step)
    o_test = valid_origins(values, index, split.val_end, split.n, H, step)
    if len(o_val) < 2 or len(o_test) < 2:
        raise DatasetError("Not enough complete 7-day windows in the validation/test periods to evaluate the models. "
                           "The dataset needs more history (about 6 months or more is recommended).")

    models = make_models(fast)
    Xv = X.values
    yv = y.values
    metrics: dict = {}
    roll_preds: dict = {}
    intervals: dict = {}
    names = list(models)
    for i, name in enumerate(names):
        tick(0.05 + 0.65 * i / len(names), f"Training & validating {name}...")
        m = models[name]
        m.fit(Xv[tr], yv[tr])
        metrics[name] = {"validation": {}, "test": {}}
        for split_name, mask, origins in (("validation", va, o_val), ("test", te, o_test)):
            metrics[name][split_name]["hour_ahead"] = regression_metrics(yv[mask], m.predict(Xv[mask]))
            pred, actual = rolling_forecast(m, values, index, origins, H)
            roll_preds[(name, split_name)] = (pred, actual)
            metrics[name][split_name]["day_ahead"] = regression_metrics(actual[:, :24], pred[:, :24])
            metrics[name][split_name]["week_ahead"] = regression_metrics(actual, pred)
        pv, av = roll_preds[(name, "validation")]
        pt, at = roll_preds[(name, "test")]
        if len(o_val) >= cfg.MIN_ORIGINS_FOR_INTERVALS:
            q = _interval_quantiles(pv, av)
            intervals[name] = {**q, "n_origins_validation": int(len(o_val)), "coverage_test": _coverage(pt, at, q),
                               "level": cfg.INTERVAL_LEVEL}
        else:
            intervals[name] = None

    # model selection on VALIDATION day-ahead RMSE only
    best = min(names, key=lambda n: metrics[n]["validation"]["day_ahead"]["rmse"])

    # stitched day-ahead predictions for the backtest chart (val + test)
    rows = []
    for split_name, origins in (("validation", o_val), ("test", o_test)):
        ts = np.concatenate([index[o:o + 24].values for o in origins])
        frame = pd.DataFrame({"timestamp": ts, "split": split_name,
                              "actual": np.concatenate([values[o:o + 24] for o in origins])})
        for name in names:
            frame[name] = roll_preds[(name, split_name)][0][:, :24].ravel()
        rows.append(frame)
    backtest = pd.concat(rows, ignore_index=True).set_index("timestamp")

    # refit on ALL data for production forecasting
    tick(0.75, "Refitting models on all available data...")
    fitted: dict[str, BaseEstimator] = {}
    importance: dict = {}
    for i, (name, m) in enumerate(make_models(fast).items()):
        m.fit(Xv, yv)
        if name != BASELINE:
            m.set_params(**({"n_jobs": 1} if name == "Random Forest" else {}))
        fitted[name] = m
        importance[name] = _importance(m)
        tick(0.75 + 0.2 * (i + 1) / len(names), f"Refitting {name}...")

    result = TrainingResult(
        best_model=best, metrics=metrics, intervals=intervals,
        split={
            "train_end": str(index[split.train_end]), "val_end": str(index[split.val_end]),
            "start": str(index[0]), "end": str(index[-1]),
            "n_origins_validation": int(len(o_val)), "n_origins_test": int(len(o_test)),
        },
        feature_importance=importance, n_hours=int(len(s)), n_training_rows=int(tr.sum()), fast=fast,
    )
    tick(1.0, "Done")
    return fitted, result, backtest


# ----------------------------------------------------------------- storage
def model_dir(dataset_id: int, scope: str) -> Path:
    slug = "".join(ch if ch.isalnum() else "-" for ch in scope.lower()).strip("-") or "scope"
    return cfg.paths.models / f"ds{dataset_id}" / slug[:60]


def _model_file(name: str) -> str:
    return "model_" + "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_") + ".joblib"


def save_training(directory: Path, fitted: dict, result: TrainingResult, backtest: pd.DataFrame, fingerprint: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, m in fitted.items():
        joblib.dump(m, directory / _model_file(name))
    (directory / "results.json").write_text(json.dumps(result.to_json(), indent=2))
    (directory / "meta.json").write_text(json.dumps({"fingerprint": fingerprint, "models": list(fitted)}))
    backtest.to_parquet(directory / "backtest.parquet")


def load_training(directory: Path, fingerprint: str | None = None):
    """Return (fitted, results_dict, backtest) or None if missing/stale/corrupt."""
    try:
        meta = json.loads((directory / "meta.json").read_text())
        if fingerprint and meta.get("fingerprint") != fingerprint:
            return None
        results = json.loads((directory / "results.json").read_text())
        fitted = {n: joblib.load(directory / _model_file(n)) for n in meta["models"]}
        backtest = pd.read_parquet(directory / "backtest.parquet")
        return fitted, results, backtest
    except Exception:
        return None
