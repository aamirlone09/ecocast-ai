"""Carbon-footprint and efficiency indicators.

Emissions (kg CO2e) = energy (kWh) x grid emission factor (kg CO2e / kWh).
The factor is configurable in Settings.  The shipped default (0.40) is an
illustrative placeholder - use the official factor for your country/region.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 8760.0


def monthly_emissions(energy: pd.Series, factor: float) -> pd.DataFrame:
    obs = energy.dropna()
    if obs.empty:
        return pd.DataFrame(columns=["month", "kwh", "co2_kg", "hours", "complete"])
    g = obs.groupby(obs.index.to_period("M")).agg(kwh="sum", hours="size")
    g["days"] = [p.days_in_month for p in g.index]
    g["complete"] = g["hours"] >= 0.95 * 24 * g["days"]
    g["co2_kg"] = g["kwh"] * factor
    g = g.reset_index()
    g.columns = ["month", "kwh", "hours", "days", "complete", "co2_kg"]
    return g[["month", "kwh", "co2_kg", "hours", "complete"]]


def annual_footprint(energy: pd.Series, factor: float) -> dict:
    """Last 12 months if available (measured), else annualised from the period (estimated)."""
    obs = energy.dropna()
    if obs.empty:
        return {"kwh": 0.0, "co2_kg": 0.0, "basis": "estimated", "days": 0.0}
    days = len(obs) / 24.0
    if days >= 360:
        last = obs[obs.index > obs.index.max() - pd.Timedelta(days=365)]
        kwh = float(last.sum()) * (365 / max(len(last) / 24, 1e-9))
        basis = "measured"
    else:
        kwh = float(obs.sum()) * 365.0 / days
        basis = "estimated"
    return {"kwh": kwh, "co2_kg": kwh * factor, "basis": basis, "days": days}


def efficiency_indicators(energy: pd.Series, factor: float, area_m2: float | None = None,
                          occupancy: float | None = None, benchmark_kwh_m2: float | None = None) -> dict:
    obs = energy.dropna()
    if obs.empty:
        return {}
    annual_kwh = float(obs.mean()) * HOURS_PER_YEAR
    mean, peak = float(obs.mean()), float(obs.max())
    base = float(obs.quantile(0.10))
    out = {
        "annualised_kwh": annual_kwh,
        "load_factor": mean / peak if peak else np.nan,  # closer to 1 = flatter demand
        "baseload_ratio": base / mean if mean else np.nan,  # share of average that is "always on"
        "peak_to_average": peak / mean if mean else np.nan,
        "kwh_per_m2_year": annual_kwh / area_m2 if area_m2 else np.nan,
        "co2_per_m2_year": annual_kwh * factor / area_m2 if area_m2 else np.nan,
        "kwh_per_occupant_year": annual_kwh / occupancy if occupancy else np.nan,
        "benchmark_kwh_m2": benchmark_kwh_m2,
    }
    if area_m2 and benchmark_kwh_m2:
        out["vs_benchmark_pct"] = (out["kwh_per_m2_year"] / benchmark_kwh_m2 - 1) * 100
    return out


def year_over_year(energy: pd.Series, factor: float) -> dict | None:
    """Compare the latest 12 months with the 12 months before (needs >= 24 months)."""
    obs = energy.dropna()
    if len(obs) < 24 * 700:
        return None
    end = obs.index.max()
    cur = obs[obs.index > end - pd.Timedelta(days=365)]
    prev = obs[(obs.index <= end - pd.Timedelta(days=365)) & (obs.index > end - pd.Timedelta(days=730))]
    if len(prev) < 24 * 300:
        return None
    cur_kwh = float(cur.sum()) * (365 * 24 / len(cur))
    prev_kwh = float(prev.sum()) * (365 * 24 / len(prev))
    return {"current_co2": cur_kwh * factor, "previous_co2": prev_kwh * factor,
            "change_pct": (cur_kwh / prev_kwh - 1) * 100}


def progress_to_target(annual_co2_kg: float, target_pct: float, potential_kg: float) -> dict:
    """How much of the reduction target is covered by the identified savings potential."""
    target_kg = annual_co2_kg * target_pct / 100.0
    covered = min(potential_kg / target_kg, 1.0) * 100 if target_kg > 0 else 0.0
    return {"target_kg": target_kg, "potential_kg": potential_kg, "covered_pct": covered,
            "potential_pct_of_annual": potential_kg / annual_co2_kg * 100 if annual_co2_kg else 0.0,
            "gap_kg": max(target_kg - potential_kg, 0.0)}


def equivalents(co2_kg: float) -> dict:
    """Rough, illustrative equivalences (documented assumptions: 0.21 kg CO2/km car, ~21 kg CO2/tree/yr)."""
    return {"car_km": co2_kg / 0.21, "tree_years": co2_kg / 21.0}
