"""Feature engineering for hourly energy forecasting.

Leakage rule: every feature for the hour at time ``t`` is computed ONLY from
values at times ``< t`` (lags >= 1 and rolling statistics over the shifted
series) plus calendar information, which is known in advance.

The same definitions are implemented twice on purpose:
* ``build_training_frame``  - vectorised, uses pandas ``shift``/``rolling``
* ``step_features``         - used while forecasting recursively into the future
A unit test checks that both give identical numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 24, 48, 168)
MAX_LAG = 168
CALENDAR_COLS = [
    "hour", "dayofweek", "month", "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
]
LAG_COLS = [f"lag_{k}" for k in LAGS]
ROLL_COLS = ["roll_mean_24", "roll_std_24", "roll_mean_168"]
FEATURE_COLUMNS = CALENDAR_COLS + LAG_COLS + ROLL_COLS
LAG168_INDEX = FEATURE_COLUMNS.index("lag_168")

FEATURE_LABELS = {
    "hour": "Hour of day", "dayofweek": "Day of week", "month": "Month", "is_weekend": "Weekend flag",
    "hour_sin": "Hour (sin)", "hour_cos": "Hour (cos)", "dow_sin": "Weekday (sin)", "dow_cos": "Weekday (cos)",
    "month_sin": "Month (sin)", "month_cos": "Month (cos)",
    "lag_1": "Use 1 h ago", "lag_2": "Use 2 h ago", "lag_3": "Use 3 h ago", "lag_24": "Use 24 h ago",
    "lag_48": "Use 48 h ago", "lag_168": "Use 1 week ago",
    "roll_mean_24": "Mean of last 24 h", "roll_std_24": "Variability of last 24 h", "roll_mean_168": "Mean of last 7 days",
}


def calendar_features(index: pd.DatetimeIndex) -> np.ndarray:
    hour = index.hour.values.astype(float)
    dow = index.day_of_week.values.astype(float)
    month = index.month.values.astype(float)
    cols = [
        hour, dow, month, (dow >= 5).astype(float),
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12),
    ]
    return np.column_stack(cols)


def prepare_series(series: pd.Series) -> pd.Series:
    """Regular hourly index, trimmed to start at the first value and end at a day boundary (23:00)."""
    s = series.astype(float).sort_index()
    s = s[~s.index.duplicated(keep="first")]
    first, last = s.first_valid_index(), s.last_valid_index()
    if first is None:
        return s.iloc[0:0]
    s = s.loc[first:last].asfreq("h")
    # drop a trailing partial day so that forecasts start at midnight
    ends = s.index[s.index.hour == 23]
    if len(ends) == 0:
        return s.iloc[0:0]
    s = s.loc[: ends[-1]]
    starts = s.index[s.index.hour == 0]
    if len(starts):
        s = s.loc[starts[0]:]
    return s


def build_training_frame(series: pd.Series) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Return (X, y, positions) for rows where target and all features are known."""
    y = series.astype(float)
    feats = pd.DataFrame(calendar_features(y.index), index=y.index, columns=CALENDAR_COLS)
    for k in LAGS:
        feats[f"lag_{k}"] = y.shift(k)
    past = y.shift(1)
    feats["roll_mean_24"] = past.rolling(24, min_periods=24).mean()
    feats["roll_std_24"] = past.rolling(24, min_periods=24).std()
    feats["roll_mean_168"] = past.rolling(168, min_periods=168).mean()
    feats = feats[FEATURE_COLUMNS]
    ok = feats.notna().all(axis=1) & y.notna()
    positions = np.flatnonzero(ok.values)
    return feats.loc[ok], y.loc[ok], positions


def step_features(buf: np.ndarray, pos: int, timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Features for the target at column ``pos`` of ``buf`` (rows = independent forecast origins)."""
    cal = calendar_features(timestamps)
    lags = np.column_stack([buf[:, pos - k] for k in LAGS])
    w24 = buf[:, pos - 24:pos]
    w168 = buf[:, pos - 168:pos]
    rolls = np.column_stack([w24.mean(axis=1), w24.std(axis=1, ddof=1), w168.mean(axis=1)])
    return np.hstack([cal, lags, rolls])


def hour_of_week_fill(values: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
    """Fill NaNs in a short history window using the hour-of-week median of that window (or overall mean)."""
    s = pd.Series(values, index=index)
    if not s.isna().any():
        return values
    how = index.day_of_week * 24 + index.hour
    med = s.groupby(how).transform("median")
    out = s.fillna(med).fillna(s.mean())
    return out.fillna(0.0).values
