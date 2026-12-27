"""Electricity cost calculations.

Terminology used throughout the app
-----------------------------------
* **Measured cost**  = measured kWh from the meter data x configured tariff.
  (It is a tariff calculation, not a utility invoice - demand charges, taxes
  and fixed fees are not modelled.)
* **Estimated cost** = anything based on a forecast, an extrapolation to a
  full year, or a what-if tariff.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Tariff:
    mode: str = "flat"  # flat | tou
    flat_rate: float = 0.15
    peak_rate: float = 0.22
    offpeak_rate: float = 0.10
    peak_start: int = 17
    peak_end: int = 21
    weekdays_only: bool = True

    def describe(self, currency: str = "$") -> str:
        if self.mode == "flat":
            return f"Flat {currency}{self.flat_rate:.3f}/kWh"
        return (f"Time-of-use: peak {currency}{self.peak_rate:.3f} ({self.peak_start:02d}:00-{self.peak_end:02d}:00"
                f"{', weekdays' if self.weekdays_only else ''}), off-peak {currency}{self.offpeak_rate:.3f}")


def tariff_from_row(row: Any, settings: dict) -> Tariff:
    """Build a Tariff from a buildings-table row (dict/Series) or fall back to defaults."""
    if row is None:
        return Tariff(settings["default_tariff_mode"], settings["default_flat_rate"], settings["default_peak_rate"],
                      settings["default_offpeak_rate"], settings["default_peak_start"], settings["default_peak_end"])
    g = row.get
    return Tariff(
        mode=g("tariff_mode") or "flat", flat_rate=float(g("flat_rate")), peak_rate=float(g("peak_rate")),
        offpeak_rate=float(g("offpeak_rate")), peak_start=int(g("peak_start")), peak_end=int(g("peak_end")),
    )


def peak_mask(index: pd.DatetimeIndex, t: Tariff) -> np.ndarray:
    h = index.hour.values
    if t.peak_start == t.peak_end:
        m = np.zeros(len(index), dtype=bool)
    elif t.peak_start < t.peak_end:
        m = (h >= t.peak_start) & (h < t.peak_end)
    else:  # window wraps midnight
        m = (h >= t.peak_start) | (h < t.peak_end)
    if t.weekdays_only:
        m &= index.day_of_week.values < 5
    return m


def rate_series(index: pd.DatetimeIndex, t: Tariff) -> np.ndarray:
    if t.mode == "flat":
        return np.full(len(index), t.flat_rate, dtype=float)
    return np.where(peak_mask(index, t), t.peak_rate, t.offpeak_rate).astype(float)


def attach_costs(df: pd.DataFrame, buildings: pd.DataFrame, settings: dict,
                 override: dict[str, Tariff] | None = None) -> pd.DataFrame:
    """Add ``rate`` and ``cost`` columns to an hourly multi-building frame."""
    out = df.copy()
    out["rate"] = np.nan
    lookup = {r["name"]: r for r in buildings.to_dict("records")} if len(buildings) else {}
    for name in out["building"].unique():
        t = (override or {}).get(name) or tariff_from_row(lookup.get(name), settings)
        mask = (out["building"] == name).values
        out.loc[mask, "rate"] = rate_series(out.index[mask], t)
    out["cost"] = out["energy_kwh"] * out["rate"]
    return out


# ------------------------------------------------------------- summaries
def cost_summary(dfc: pd.DataFrame, area_m2: float | None = None, occupancy: float | None = None) -> dict:
    """KPIs for a (filtered) frame that already has ``cost``."""
    obs = dfc.dropna(subset=["energy_kwh"])
    hours = int(len(obs))
    n_days = max(hours / 24.0, 1e-9)
    kwh = float(obs["energy_kwh"].sum())
    cost = float(obs["cost"].sum())
    annual_factor = 365.0 / n_days
    return {
        "kwh": kwh, "cost": cost, "hours": hours, "days": n_days,
        "avg_daily_kwh": kwh / n_days, "avg_daily_cost": cost / n_days,
        "effective_rate": cost / kwh if kwh else np.nan,
        "annualised_cost": cost * annual_factor, "annualised_kwh": kwh * annual_factor,
        "annual_basis": "measured" if n_days >= 360 else "estimated",
        "cost_per_m2_period": cost / area_m2 if area_m2 else np.nan,
        "cost_per_m2_year": cost * annual_factor / area_m2 if area_m2 else np.nan,
        "cost_per_occupant_period": cost / occupancy if occupancy else np.nan,
        "cost_per_occupant_year": cost * annual_factor / occupancy if occupancy else np.nan,
    }


def monthly_table(dfc: pd.DataFrame) -> pd.DataFrame:
    obs = dfc.dropna(subset=["energy_kwh"])
    if obs.empty:
        return pd.DataFrame(columns=["month", "kwh", "cost", "hours", "days_in_month", "complete"])
    g = obs.groupby(obs.index.to_period("M")).agg(kwh=("energy_kwh", "sum"), cost=("cost", "sum"), hours=("energy_kwh", "size"))
    g["days_in_month"] = [calendar.monthrange(p.year, p.month)[1] for p in g.index]
    g["complete"] = g["hours"] >= 0.95 * 24 * g["days_in_month"]
    g = g.reset_index().rename(columns={"timestamp": "month", "index": "month"})
    g.columns = ["month", "kwh", "cost", "hours", "days_in_month", "complete"]
    return g


def peak_offpeak_split(dfc: pd.DataFrame, buildings: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Energy and cost inside vs outside each building's peak window (informational for flat tariffs too)."""
    lookup = {r["name"]: r for r in buildings.to_dict("records")} if len(buildings) else {}
    parts = []
    for name, g in dfc.dropna(subset=["energy_kwh"]).groupby("building"):
        t = tariff_from_row(lookup.get(name), settings)
        # for flat tariffs use the default peak window as a reporting convention
        t_win = replace(t, mode="tou") if t.mode == "flat" else t
        m = peak_mask(g.index, t_win)
        parts.append(pd.DataFrame({"period": np.where(m, "Peak window", "Off-peak"), "kwh": g["energy_kwh"].values,
                                   "cost": g["cost"].values}))
    if not parts:
        return pd.DataFrame(columns=["period", "kwh", "cost"])
    return pd.concat(parts).groupby("period", as_index=False)[["kwh", "cost"]].sum()


def blended_rate_by_hour_of_week(dfc: pd.DataFrame, recent_days: int = 56) -> pd.Series:
    """Energy-weighted average rate for each hour-of-week (0..167) over recent history."""
    obs = dfc.dropna(subset=["energy_kwh"])
    if obs.empty:
        return pd.Series(np.nan, index=range(168))
    cutoff = obs.index.max() - pd.Timedelta(days=recent_days)
    rec = obs[obs.index > cutoff]
    how = rec.index.day_of_week * 24 + rec.index.hour
    num = rec["cost"].groupby(how).sum()
    den = rec["energy_kwh"].groupby(how).sum()
    rate = (num / den.replace(0, np.nan)).reindex(range(168))
    return rate.fillna(float((rec["cost"].sum() / rec["energy_kwh"].sum()) if rec["energy_kwh"].sum() else 0.0))


def projected_cost(forecast: pd.Series, how_rate: pd.Series) -> pd.DataFrame:
    """ESTIMATED cost of a forecast: forecast kWh x blended tariff for that hour-of-week."""
    how = forecast.index.day_of_week * 24 + forecast.index.hour
    rates = how_rate.reindex(how).values
    out = pd.DataFrame({"kwh": forecast.values, "cost": forecast.values * rates}, index=forecast.index)
    return out


def budget_status(monthly: pd.DataFrame, budget: float | None) -> dict:
    """Compare the latest month to its budget; extrapolate if the month is incomplete."""
    if monthly.empty or not budget:
        return {"has_budget": False}
    last = monthly.iloc[-1]
    spent = float(last["cost"])
    if last["complete"]:
        projected, basis = spent, "measured"
    else:
        elapsed = last["hours"] / 24.0
        projected = spent / max(elapsed, 1e-9) * last["days_in_month"]
        basis = "estimated"
    return {
        "has_budget": True, "month": str(last["month"]), "spent": spent, "budget": float(budget),
        "projected": projected, "basis": basis, "used_pct": spent / budget * 100,
        "projected_pct": projected / budget * 100, "over": projected > budget,
    }


def scenario_compare(df: pd.DataFrame, buildings: pd.DataFrame, settings: dict, scenario: Tariff,
                     building: str | None = None) -> dict:
    """Recalculate cost with a what-if tariff applied to the selected building(s)."""
    sub = df if building is None else df[df["building"] == building]
    base = attach_costs(sub, buildings, settings)
    names = sub["building"].unique()
    scen = attach_costs(sub, buildings, settings, override={n: scenario for n in names})
    b, s = float(base["cost"].sum()), float(scen["cost"].sum())
    return {"current_cost": b, "scenario_cost": s, "difference": s - b,
            "difference_pct": (s - b) / b * 100 if b else np.nan}
