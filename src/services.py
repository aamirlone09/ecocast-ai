"""UI-independent application services shared by the pages and the report generator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from config import settings as cfg
from src import anomaly_detection as ad
from src import financial_engine as fin
from src import recommendation_engine as rec
from src import sustainability as sus

ALL = "All buildings"


@dataclass
class ScopeInfo:
    name: str
    buildings: list[str]
    category: str
    area_m2: float | None
    occupancy: float | None
    floors: int | None
    monthly_budget: float | None
    rows: list[dict] = field(default_factory=list)

    @property
    def is_portfolio(self) -> bool:
        return self.name == ALL


def _sum_or_none(values) -> float | None:
    vals = [v for v in values if v is not None and not pd.isna(v)]
    return float(sum(vals)) if vals else None


def scope_info(scope: str, buildings: pd.DataFrame, present: list[str]) -> ScopeInfo:
    """Metadata for a scope. For the portfolio, areas/occupancy are summed over buildings that have data."""
    lookup = {r["name"]: r for r in buildings.to_dict("records")}
    names = list(present) if scope == ALL else [scope]
    rows = [lookup[n] for n in names if n in lookup]
    if scope == ALL:
        cats = {r["category"] for r in rows}
        # only claim a total when EVERY building has the value, otherwise per-m2 figures would be misleading
        area = _sum_or_none(r["area_m2"] for r in rows) if rows and all(pd.notna(r["area_m2"]) for r in rows) else None
        occ = _sum_or_none(r["occupancy"] for r in rows) if rows and all(pd.notna(r["occupancy"]) for r in rows) else None
        floors = None
        bud = _sum_or_none(r["monthly_budget"] for r in rows) if rows and all(pd.notna(r["monthly_budget"]) for r in rows) else None
        return ScopeInfo(scope, names, cats.pop() if len(cats) == 1 else "Mixed", area, occ, floors, bud, rows)
    r = rows[0] if rows else {}
    nz = lambda v: None if v is None or pd.isna(v) else v
    return ScopeInfo(scope, names, r.get("category", "Commercial"), nz(r.get("area_m2")), nz(r.get("occupancy")),
                     nz(r.get("floors")), nz(r.get("monthly_budget")), rows)


def costed_frame(df: pd.DataFrame, buildings: pd.DataFrame, settings: dict) -> pd.DataFrame:
    return fin.attach_costs(df, buildings, settings)


def scope_frame(dfc: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Hourly frame (energy_kwh, cost, rate) for one building or the whole portfolio.

    The portfolio total exists only for hours where EVERY building has a reading, so that totals are never
    understated by a missing meter.
    """
    if scope != ALL:
        return dfc.loc[dfc["building"] == scope, ["energy_kwh", "cost", "rate"]].copy()
    names = dfc["building"].unique()
    if len(names) == 1:
        return dfc[["energy_kwh", "cost", "rate"]].copy()
    flat = dfc.reset_index()
    pe = flat.pivot(index="timestamp", columns="building", values="energy_kwh")
    pc = flat.pivot(index="timestamp", columns="building", values="cost")
    n = pe.shape[1]
    out = pd.DataFrame({"energy_kwh": pe.sum(axis=1, min_count=n), "cost": pc.sum(axis=1, min_count=n)})
    out["rate"] = out["cost"] / out["energy_kwh"].replace(0, np.nan)
    return out


def energy_series(dfc: pd.DataFrame, scope: str) -> pd.Series:
    return scope_frame(dfc, scope)["energy_kwh"].rename("energy_kwh")


def filter_range(obj, start, end):
    """Inclusive date filter on a DatetimeIndex-ed object."""
    if start is None and end is None:
        return obj
    lo = pd.Timestamp(start) if start is not None else obj.index.min()
    hi = (pd.Timestamp(end) + pd.Timedelta(days=1)) if end is not None else obj.index.max() + pd.Timedelta(hours=1)
    return obj[(obj.index >= lo) & (obj.index < hi)]


def detect_for_scope(dfc: pd.DataFrame, scope: str, contamination: float, z_threshold: float,
                     night: tuple[int, int]) -> pd.DataFrame:
    """Anomalies per building (portfolio = all buildings), with a ``building`` column."""
    names = list(dfc["building"].unique()) if scope == ALL else [scope]
    parts = []
    for n in names:
        s = dfc.loc[dfc["building"] == n, "energy_kwh"]
        ev = ad.detect_anomalies(s, contamination=contamination, z_threshold=z_threshold, night_hours=night)
        if len(ev):
            ev.insert(0, "building", n)
            parts.append(ev)
    if not parts:
        return pd.DataFrame(columns=["building", *ad.detect_anomalies(pd.Series(dtype=float)).columns])
    return pd.concat(parts, ignore_index=True).sort_values("start", ascending=False).reset_index(drop=True)


def recommendations_for(dfc_range: pd.DataFrame, scope: str, buildings: pd.DataFrame, settings: dict,
                        anomalies: pd.DataFrame | None) -> list[rec.Recommendation]:
    names = list(dfc_range["building"].unique()) if scope == ALL else [scope]
    lookup = {r["name"]: r for r in buildings.to_dict("records")}
    per: dict[str, list[rec.Recommendation]] = {}
    for n in names:
        g = dfc_range[dfc_range["building"] == n]
        if g.empty:
            continue
        meta = lookup.get(n, {"category": "Commercial"})
        tariff = fin.tariff_from_row(lookup.get(n), settings)
        a = anomalies[anomalies["building"] == n] if anomalies is not None and len(anomalies) else None
        if a is not None and len(a):
            a = filter_range(a.set_index("start", drop=False), g.index.min(), g.index.max()).reset_index(drop=True)
        per[n] = rec.analyse_building(n, g, meta, settings, tariff, a)
    return rec.analyse_portfolio(per)


def building_comparison(dfc: pd.DataFrame, buildings: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """One row per building: use, cost, intensity and emissions (measured over the dataframe supplied)."""
    lookup = {r["name"]: r for r in buildings.to_dict("records")}
    factor = settings["emission_factor"]
    rows = []
    for n, g in dfc.dropna(subset=["energy_kwh"]).groupby("building"):
        meta = lookup.get(n, {})
        days = len(g) / 24
        kwh, cost = float(g["energy_kwh"].sum()), float(g["cost"].sum())
        ann = 365 / days if days else np.nan
        area = meta.get("area_m2")
        occ = meta.get("occupancy")
        area = None if area is None or pd.isna(area) else float(area)
        occ = None if occ is None or pd.isna(occ) else float(occ)
        rows.append({
            "Building": n, "Category": meta.get("category", "-"), "Area (m²)": area, "Occupancy": occ,
            "Days of data": round(days, 1), "Energy (kWh)": kwh, "Cost": cost,
            "Avg daily (kWh)": kwh / days if days else np.nan,
            "Annualised (kWh/yr)": kwh * ann,
            "kWh/m²/yr": kwh * ann / area if area else np.nan,
            "Cost/m²/yr": cost * ann / area if area else np.nan,
            "kWh/occupant/yr": kwh * ann / occ if occ else np.nan,
            "CO₂ (t)": kwh * factor / 1000,
        })
    return pd.DataFrame(rows)


def kpis(frame: pd.DataFrame, settings: dict) -> dict:
    """Headline KPIs for a scope frame already filtered to the chosen range."""
    obs = frame.dropna(subset=["energy_kwh"])
    if obs.empty:
        return {}
    daily = obs["energy_kwh"].resample("D").agg(["sum", "count"])
    full = daily[daily["count"] >= 23]
    avg_daily = float(full["sum"].mean()) if len(full) else float(obs["energy_kwh"].sum() / max(len(obs) / 24, 1e-9))
    monthly = fin.monthly_table(obs)
    last_complete = monthly[monthly["complete"]]
    month_row = last_complete.iloc[-1] if len(last_complete) else (monthly.iloc[-1] if len(monthly) else None)
    return {
        "total_kwh": float(obs["energy_kwh"].sum()),
        "avg_daily_kwh": avg_daily,
        "total_cost": float(obs["cost"].sum()),
        "monthly_cost": float(month_row["cost"]) if month_row is not None else np.nan,
        "monthly_label": str(month_row["month"]) if month_row is not None else "",
        "monthly_complete": bool(month_row["complete"]) if month_row is not None else False,
        "co2_kg": float(obs["energy_kwh"].sum() * settings["emission_factor"]),
        "days": len(obs) / 24,
        "peak_kwh": float(obs["energy_kwh"].max()),
        "peak_ts": obs["energy_kwh"].idxmax(),
    }


def hourly_profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Average kWh by hour of day, split weekday / weekend."""
    obs = frame.dropna(subset=["energy_kwh"])
    t = pd.DataFrame({"kwh": obs["energy_kwh"].values, "hour": obs.index.hour,
                      "type": np.where(obs.index.day_of_week >= 5, "Weekend", "Weekday")})
    return t.groupby(["type", "hour"], as_index=False)["kwh"].mean()


def weekly_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Total kWh per ISO week (complete weeks only)."""
    obs = frame["energy_kwh"].dropna()
    cnt = obs.resample("W-SUN", label="left", closed="left").count()
    tot = obs.resample("W-SUN", label="left", closed="left").sum()
    out = tot[cnt >= 160].to_frame("kwh")
    out["week_start"] = out.index
    return out.reset_index(drop=True)


def day_of_week_profile(frame: pd.DataFrame) -> pd.DataFrame:
    obs = frame["energy_kwh"].dropna()
    daily = obs.resample("D").agg(["sum", "count"])
    daily = daily[daily["count"] >= 23]
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    g = daily["sum"].groupby(daily.index.day_of_week).mean().reindex(range(7))
    return pd.DataFrame({"day": names, "kwh": g.values})


# ====================================================================== report context
def build_report_context(
    *, title: str, ds: dict, dfc: pd.DataFrame, buildings: pd.DataFrame, settings: dict, scope: str,
    start, end, period_label: str, sections: tuple[str, ...], bundle=None, model_name: str | None = None,
    horizon_hours: int = 168, anomalies: pd.DataFrame | None = None,
):
    """Assemble a ``ReportContext`` from the same computations the pages use."""
    from src import forecasting as fcm
    from src.report_generator import ReportContext

    present = list(dfc["building"].unique())
    info = scope_info(scope, buildings, present)
    full = scope_frame(dfc, scope)
    frame = filter_range(full, start, end)
    dfc_range = filter_range(dfc, start, end)
    K = kpis(frame, settings) if frame["energy_kwh"].notna().any() else None
    if K is None:
        raise ValueError("There is no data in the selected period.")
    cs = fin.cost_summary(frame, info.area_m2, info.occupancy)
    monthly = fin.monthly_table(frame)
    budget = fin.budget_status(monthly, info.monthly_budget)
    lookup = {r["name"]: r for r in buildings.to_dict("records")}
    if scope == ALL and len(present) > 1:
        tariff_text = "per-building tariffs (see Building Management)"
    else:
        tariff_text = fin.tariff_from_row(lookup.get(present[0] if scope == ALL else scope), settings).describe(settings["currency"])

    fc = fdaily = peaks = model_table = None
    note = ""
    if bundle is not None and "forecast" in sections:
        name = model_name or bundle.best_model
        series = energy_series(dfc, scope)
        fc = fcm.forecast_future(bundle, series, name, horizon_hours)
        fdaily = fcm.daily_forecast(fc, bundle, name)
        peaks = fcm.peak_summary(fc)
        model_table = fcm.metrics_table(bundle.results)
        iv = (bundle.results.get("intervals") or {}).get(name)
        cov = iv["coverage_test"]["hourly"] if iv else None
        note = (f"Intervals are empirical {int(bundle.results['intervals'][name]['level'] * 100)} % residual ranges from "
                f"validation back-tests; observed coverage on the test period: {cov:.0%}." if cov is not None else
                "Prediction intervals are not shown: too few validation windows to justify them statistically.")

    recs = []
    rec_totals = None
    if "recommendations" in sections or "sustainability" in sections:
        recs = recommendations_for(dfc_range, scope, buildings, settings, anomalies)
        rec_totals = rec.totals(recs)
    an = None
    if anomalies is not None:
        an = filter_range(anomalies.set_index("start", drop=False), frame.index.min(), frame.index.max()) if len(anomalies) else anomalies
        if scope != ALL and len(an):
            an = an[an["building"] == scope]
        an = an.reset_index(drop=True)

    factor = settings["emission_factor"]
    ann = sus.annual_footprint(frame["energy_kwh"], factor)
    eff = sus.efficiency_indicators(frame["energy_kwh"], factor, info.area_m2, info.occupancy)
    s = {"annual_co2_kg": ann["co2_kg"], "annual_basis": ann["basis"],
         "potential_kg": rec_totals["co2_year_kg"] if rec_totals else np.nan, **eff}
    comp = building_comparison(dfc_range, buildings, settings) if "comparison" in sections else None

    return ReportContext(
        title=title, scope=scope, period_label=period_label, dataset_name=ds["name"],
        is_synthetic=bool(ds["meta"].get("is_synthetic")), currency=settings["currency"], emission_factor=factor,
        emission_source=settings["emission_factor_source"], tariff_text=tariff_text, kpis=K, frame=frame,
        monthly=monthly, cost_summary=cs, budget=budget, forecast=fc, forecast_model=model_name or (bundle.best_model if bundle else None),
        forecast_daily=fdaily, forecast_peaks=peaks, model_table=model_table, interval_note=note, anomalies=an,
        recommendations=recs, rec_totals=rec_totals, sustainability=s, comparison=comp, area_m2=info.area_m2,
        occupancy=info.occupancy, sections=sections)
