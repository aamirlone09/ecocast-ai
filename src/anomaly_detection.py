"""Anomaly detection: robust statistics + Isolation Forest.

How it works
------------
1. *Expected* consumption for each (weekday, hour) is the median of history;
   *spread* is a robust sigma (1.4826 x MAD).  This gives a z-score per hour.
2. An Isolation Forest looks at (z-score, log-ratio to expected, hour-on-hour
   change) and flags the most isolated ~``contamination`` share of hours.
3. An hour is reported only if BOTH the Isolation Forest flags it AND
   ``|z| >= z_threshold`` - this removes harmless statistical noise.
4. Consecutive flagged hours are merged into events.
5. Whole days are checked separately (robust z-score of the daily total
   against the same weekday) and so are week-over-week level shifts.

IMPORTANT: results are *statistical anomalies*.  They are NOT confirmed
equipment faults - an operator must investigate before drawing conclusions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from config import settings as cfg

DISCLAIMER = ("Statistical anomaly - not a confirmed equipment fault. Treat the explanation as a hypothesis "
              "to check on site.")

EXPLANATIONS = {
    "Unexpected spike": "Short-lived load well above the norm for this weekday and hour - e.g. equipment started "
                        "outside schedule, a test or maintenance run, or a metering glitch.",
    "Unusual overnight consumption": "Night-time use far above the usual baseload - lighting, HVAC or machinery may have "
                                     "been left running outside operating hours.",
    "Sudden consumption increase": "Abrupt step up versus the previous hour - a large load (chiller, motor, boiler) "
                                   "switched on, or an operating schedule changed.",
    "Unexpected drop": "Consumption far below normal - possible outage, planned shutdown, or a meter/communication fault.",
    "Abnormal daily usage": "Total use for the day sits outside the range seen on this weekday - consider events, "
                            "occupancy changes, holidays or abnormal weather/equipment behaviour.",
    "Consumption pattern change": "Weekly level differs markedly from the previous four weeks - check for schedule "
                                  "changes, new equipment or seasonal HVAC shifts.",
}


SEVERITY_BANDS = {  # |deviation %| thresholds for (Medium, High)
    "hourly": (40.0, 75.0),
    "daily": (20.0, 35.0),
    "weekly": (20.0, 35.0),
}


def _severity(abs_dev_pct: float, level: str = "hourly") -> str:
    """Severity is judged on the size of the deviation (practical impact), not only on the z-score."""
    medium, high = SEVERITY_BANDS[level]
    if abs_dev_pct >= high:
        return "High"
    if abs_dev_pct >= medium:
        return "Medium"
    return "Low"


LOCAL_WINDOW = 9  # weeks of the same weekday/hour used for the local baseline


def _robust_stats(df: pd.DataFrame, key: str, window: int = LOCAL_WINDOW) -> tuple[pd.Series, pd.Series]:
    """Seasonally adaptive baseline.

    For every group (e.g. "Tuesday 14:00") the expected value is the centred
    rolling median over ``window`` neighbouring weeks and the spread is the
    rolling median absolute deviation.  Using a *local* window means seasonal
    shifts (summer, term breaks) are not mistaken for anomalies.
    """
    med = pd.Series(np.nan, index=df.index)
    sig = pd.Series(np.nan, index=df.index)
    minp = max(5, window // 2)
    for _, g in df.groupby(key):
        v = g["value"]
        m = v.rolling(window, center=True, min_periods=minp).median()
        mad = (v - m).abs().rolling(window, center=True, min_periods=minp).median()
        med.loc[g.index] = m.values
        sig.loc[g.index] = 1.4826 * mad.values
    med = med.fillna(df["value"].median())
    sig = sig.fillna(sig.median() if sig.notna().any() else 1.0)
    sig = sig.clip(lower=0.03 * med.clip(lower=1e-6)).clip(lower=1e-6)
    return med, sig


def detect_anomalies(
    series: pd.Series,
    contamination: float = 0.01,
    z_threshold: float = 3.0,
    night_hours: tuple[int, int] = (0, 5),
    random_state: int = cfg.RANDOM_STATE,
    min_dev_pct: float = 25.0,
) -> pd.DataFrame:
    """Return a table of anomaly events (hourly events, abnormal days, level shifts)."""
    s = series.dropna().astype(float).sort_index()
    cols = ["start", "end", "type", "value_kwh", "expected_low", "expected_mid", "expected_high",
            "deviation_pct", "excess_kwh", "severity", "z_score", "explanation", "level"]
    if len(s) < 24 * 21:
        return pd.DataFrame(columns=cols)

    events = []
    df = pd.DataFrame({"value": s})
    df["key"] = df.index.day_of_week * 24 + df.index.hour
    df["expected"], df["sigma"] = _robust_stats(df, "key")
    df["z"] = (df["value"] - df["expected"]) / df["sigma"]

    # ---- hourly: Isolation Forest + z filter
    prev = s.shift(1)
    contiguous = (s.index.to_series().diff() == pd.Timedelta(hours=1))
    diff1 = (s - prev).where(contiguous, 0.0).fillna(0.0)
    diff_sigma = max(1.4826 * np.median(np.abs(diff1 - np.median(diff1))), 1e-6)
    feats = np.column_stack([
        df["z"].values,
        np.log1p(df["value"].values) - np.log1p(df["expected"].values),
        diff1.values / diff_sigma,
    ])
    feats = StandardScaler().fit_transform(feats)
    iso = IsolationForest(n_estimators=200, contamination=min(max(contamination, 0.0005), 0.2),
                          random_state=random_state)
    flagged = iso.fit_predict(feats) == -1
    df["iso_flag"] = flagged
    df["dev_pct"] = (df["value"] - df["expected"]) / df["expected"].clip(lower=1e-6) * 100
    cand = df[df["iso_flag"] & (df["z"].abs() >= z_threshold) & (df["dev_pct"].abs() >= min_dev_pct)].copy()
    cand["diff_z"] = (diff1.loc[cand.index] / diff_sigma).values

    if len(cand):
        # merge consecutive hours into events
        grp = (cand.index.to_series().diff() != pd.Timedelta(hours=1)).cumsum()
        for _, ev in cand.groupby(grp.values):
            peak = ev.loc[ev["z"].abs().idxmax()]
            z = float(peak["z"])
            hr = peak.name.hour
            hrs = ev.index.hour
            if night_hours[0] < night_hours[1]:
                night_mask = (hrs >= night_hours[0]) & (hrs < night_hours[1])
            else:  # window wraps midnight
                night_mask = (hrs >= night_hours[0]) | (hrs < night_hours[1])
            in_night = bool(np.mean(night_mask) >= 0.5)  # most of the event happens at night
            first = ev.iloc[0]
            if z < 0:
                kind = "Unexpected drop"
            elif in_night:
                kind = "Unusual overnight consumption"
            elif first["diff_z"] >= z_threshold * 1.5 and len(ev) >= 2:
                kind = "Sudden consumption increase"
            else:
                kind = "Unexpected spike"
            exp, sig = float(peak["expected"]), float(peak["sigma"])
            events.append({
                "start": ev.index[0], "end": ev.index[-1] + pd.Timedelta(hours=1), "type": kind,
                "value_kwh": float(peak["value"]),
                "expected_low": max(exp - z_threshold * sig, 0.0), "expected_mid": exp,
                "expected_high": exp + z_threshold * sig,
                "deviation_pct": (float(peak["value"]) - exp) / exp * 100 if exp > 0 else np.nan,
                "excess_kwh": float(np.clip(ev["value"] - ev["expected"], 0, None).sum()),
                "severity": _severity(abs(float(peak["dev_pct"])), "hourly"), "z_score": z,
                "explanation": EXPLANATIONS[kind], "level": "Hourly event",
            })

    # ---- daily totals (complete days only)
    cnt = s.resample("D").count()
    daily = s.resample("D").sum()[cnt == 24]
    if len(daily) >= 28:
        d = pd.DataFrame({"value": daily})
        d["key"] = d.index.day_of_week
        d["expected"], d["sigma"] = _robust_stats(d, "key")
        d["z"] = (d["value"] - d["expected"]) / d["sigma"]
        d["dev_pct"] = (d["value"] - d["expected"]) / d["expected"].clip(lower=1e-6) * 100
        for ts, r in d[(d["z"].abs() >= z_threshold) & (d["dev_pct"].abs() >= 10.0)].iterrows():
            exp, sig = float(r["expected"]), float(r["sigma"])
            events.append({
                "start": ts, "end": ts + pd.Timedelta(days=1), "type": "Abnormal daily usage",
                "value_kwh": float(r["value"]),
                "expected_low": max(exp - z_threshold * sig, 0.0), "expected_mid": exp,
                "expected_high": exp + z_threshold * sig,
                "deviation_pct": (float(r["value"]) - exp) / exp * 100 if exp > 0 else np.nan,
                "excess_kwh": max(float(r["value"]) - exp, 0.0),
                "severity": _severity(abs(float(r["dev_pct"])), "daily"), "z_score": float(r["z"]),
                "explanation": EXPLANATIONS["Abnormal daily usage"], "level": "Daily",
            })

    # ---- weekly level shifts (full Mon-Sun weeks)
    wk_cnt = s.resample("W-SUN", label="left", closed="left").count()
    wk = s.resample("W-SUN", label="left", closed="left").sum()[wk_cnt == 168]
    if len(wk) >= 10:
        prior = wk.shift(1).rolling(4, min_periods=4).median()
        delta = wk - prior
        sig = max(1.4826 * np.nanmedian(np.abs(delta - np.nanmedian(delta))), 1e-6)
        zw = delta / sig
        for ts in zw.index[zw.abs() >= max(1.5 * z_threshold, 4.5)]:
            if np.isnan(prior.loc[ts]):
                continue
            exp = float(prior.loc[ts])
            if exp <= 0 or abs(float(wk.loc[ts]) - exp) / exp < 0.10:
                continue  # ignore shifts smaller than 10 %
            events.append({
                "start": ts, "end": ts + pd.Timedelta(days=7), "type": "Consumption pattern change",
                "value_kwh": float(wk.loc[ts]),
                "expected_low": max(exp - z_threshold * sig, 0.0), "expected_mid": exp,
                "expected_high": exp + z_threshold * sig,
                "deviation_pct": (float(wk.loc[ts]) - exp) / exp * 100 if exp > 0 else np.nan,
                "excess_kwh": max(float(wk.loc[ts]) - exp, 0.0),
                "severity": _severity(abs((float(wk.loc[ts]) - exp) / exp * 100), "weekly"), "z_score": float(zw.loc[ts]),
                "explanation": EXPLANATIONS["Consumption pattern change"], "level": "Weekly",
            })

    if not events:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(events)[cols].sort_values("start", ascending=False).reset_index(drop=True)
    return out


def hourly_expected_band(series: pd.Series, z_threshold: float = 3.0) -> pd.DataFrame:
    """Expected value and band per timestamp (for plotting context)."""
    s = series.dropna().astype(float)
    df = pd.DataFrame({"value": s})
    df["key"] = df.index.day_of_week * 24 + df.index.hour
    df["expected"], df["sigma"] = _robust_stats(df, "key")
    df["low"] = (df["expected"] - z_threshold * df["sigma"]).clip(lower=0)
    df["high"] = df["expected"] + z_threshold * df["sigma"]
    return df[["value", "expected", "low", "high"]]
