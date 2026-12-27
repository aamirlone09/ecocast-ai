"""Synthetic DEMO data generator.

IMPORTANT - this is NOT real measurement data.  It exists only so the app is
usable immediately (and offline).  Replace it with the real UCI dataset from
the *Dataset Management* page, or upload your own CSV.

Three buildings (office, university, apartments) are simulated for two years
with realistic structure (working hours, weekends, seasons, noise) plus a few
deliberately injected events so the anomaly module can be demonstrated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEMO_BUILDINGS = {
    "Demo Office Tower": dict(category="Office", area_m2=8200, floors=14, occupancy=520),
    "Demo University Block": dict(category="University", area_m2=21000, floors=8, occupancy=4200),
    "Demo Apartment Complex": dict(category="Residential", area_m2=12500, floors=10, occupancy=640),
}

# Events injected on purpose (used by the unit tests and shown in the docs)
INJECTED_EVENTS = [
    {"building": "Demo Office Tower", "start": "2025-03-18 14:00", "hours": 3, "extra_kwh": 85.0, "kind": "spike"},
    {"building": "Demo Office Tower", "start": "2025-06-07 01:00", "hours": 5, "extra_kwh": 60.0, "kind": "overnight"},
    {"building": "Demo University Block", "start": "2025-09-12 06:00", "hours": 4, "extra_kwh": 150.0, "kind": "step"},
    {"building": "Demo Apartment Complex", "start": "2025-02-20 03:00", "hours": 4, "extra_kwh": -9999.0, "kind": "outage"},
]


def _temperature(idx: pd.DatetimeIndex) -> np.ndarray:
    doy = idx.dayofyear.values
    hour = idx.hour.values
    return 14 + 10 * np.sin(2 * np.pi * (doy - 110) / 365) + 3.5 * np.sin(2 * np.pi * (hour - 9) / 24)


def _smoothstep(x: np.ndarray, a: float, b: float) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _office(idx, temp):
    h, dow = idx.hour.values, idx.day_of_week.values
    weekday = dow < 5
    occ = np.where(weekday, _smoothstep(h, 6.5, 9) * (1 - _smoothstep(h, 17, 19.5)), 0.04)
    hvac = 1.1 * np.maximum(temp - 21, 0) + 0.9 * np.maximum(12 - temp, 0)
    return 34 + 98 * occ + hvac * (0.35 + 0.65 * occ)


def _university(idx, temp):
    h, dow, m = idx.hour.values, idx.day_of_week.values, idx.month.values
    term = np.select([np.isin(m, [7, 8]), np.isin(m, [12, 1])], [0.35, 0.7], default=1.0)
    day = np.where(dow < 5, 1.0, np.where(dow == 5, 0.3, 0.1))
    occ = day * term * _smoothstep(h, 7, 9.5) * (1 - _smoothstep(h, 20, 22.5))
    hvac = 2.0 * np.maximum(temp - 21, 0) + 1.7 * np.maximum(11 - temp, 0)
    return 70 + 190 * occ + hvac * (0.4 + 0.6 * np.maximum(occ, 0.2 * term))


def _apartments(idx, temp):
    h, dow = idx.hour.values, idx.day_of_week.values
    weekend = dow >= 5
    morning = np.exp(-0.5 * ((h - np.where(weekend, 9.5, 7.2)) / 1.5) ** 2)
    evening = np.exp(-0.5 * ((h - 20) / 2.4) ** 2)
    hvac = 0.9 * np.maximum(temp - 22, 0) + 1.3 * np.maximum(13 - temp, 0)
    return 26 + 24 * morning + 46 * evening + 8 * (weekend & (h > 10) & (h < 17)) + hvac * (0.5 + 0.5 * evening)


_SHAPES = {"Office": _office, "University": _university, "Residential": _apartments}


def generate_demo_raw(seed: int = 42, start: str = "2024-01-01", end: str = "2025-12-31 23:00") -> pd.DataFrame:
    """Return raw hourly rows: timestamp, building, energy_kwh (with a few gaps/duplicates)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h")
    temp = _temperature(idx)
    frames = []
    for name, meta in DEMO_BUILDINGS.items():
        base = _SHAPES[meta["category"]](idx, temp)
        # AR(1) multiplicative noise keeps consecutive hours correlated
        eps = rng.normal(0, 0.04, len(idx))
        noise = np.zeros(len(idx))
        for i in range(1, len(idx)):
            noise[i] = 0.55 * noise[i - 1] + eps[i]
        energy = np.maximum(base * np.exp(noise), 0.5)

        for ev in INJECTED_EVENTS:
            if ev["building"] != name:
                continue
            sl = (idx >= pd.Timestamp(ev["start"])) & (idx < pd.Timestamp(ev["start"]) + pd.Timedelta(hours=ev["hours"]))
            if ev["kind"] == "outage":
                energy[sl] = energy[sl] * 0.03
            else:
                energy[sl] = energy[sl] + ev["extra_kwh"]

        df = pd.DataFrame({"timestamp": idx, "building": name, "energy_kwh": energy.round(3)})
        # random missing readings (~0.4 %) and two longer gaps
        miss = rng.random(len(df)) < 0.004
        df.loc[miss, "energy_kwh"] = np.nan
        gap_start = pd.Timestamp("2025-04-02 10:00") if "Office" in name else pd.Timestamp("2024-10-14 08:00")
        gap_hours = 6 if "Office" in name else 30
        gap = (df["timestamp"] >= gap_start) & (df["timestamp"] < gap_start + pd.Timedelta(hours=gap_hours))
        df = df.loc[~gap]  # rows absent altogether
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    # a handful of duplicated rows to exercise de-duplication
    dups = out.sample(25, random_state=seed)
    return pd.concat([out, dups], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
