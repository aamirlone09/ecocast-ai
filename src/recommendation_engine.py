"""Rule-based recommendation engine with transparent, data-derived savings.

Every recommendation is computed from the building's own measured data and a
small set of editable assumptions (Settings -> Recommendation assumptions).

    estimated saving = (measured energy/cost of the targeted load) x (assumed reduction share)
                       x (annualisation factor = 8760 h / observed hours)

Nothing here is a guarantee: the assumed reduction shares are planning figures
and are shown next to every result.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from config import settings as cfg
from src.financial_engine import Tariff, peak_mask

HOURS_PER_YEAR = 8760.0
MIN_DAYS = 28
NONOP_CATEGORIES = {"Office", "University", "Commercial", "Industrial"}


@dataclass
class Recommendation:
    id: str
    building: str
    title: str
    topic: str
    problem: str
    evidence: list[str]
    action: str
    kwh_year: float
    cost_year: float
    co2_year_kg: float
    priority: str
    basis: str
    include_in_total: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _priority(cost_year: float, annual_cost: float, kwh_year: float, annual_kwh: float) -> str:
    share = cost_year / annual_cost if annual_cost > 0 else (kwh_year / annual_kwh if annual_kwh > 0 else 0)
    if share >= 0.05:
        return "High"
    if share >= 0.02:
        return "Medium"
    return "Low"


def _op_masks(index: pd.DatetimeIndex, profile: dict) -> tuple[np.ndarray, np.ndarray]:
    """(operating mask, shoulder mask) - shoulder = 2 h before opening / after closing on operating days."""
    h, d = index.hour.values, index.day_of_week.values
    op_day = np.isin(d, profile["op_days"])
    op = op_day & (h >= profile["op_start"]) & (h < profile["op_end"])
    shoulder = op_day & (
        ((h >= profile["op_start"] - 2) & (h < profile["op_start"]))
        | ((h >= profile["op_end"]) & (h < profile["op_end"] + 2))
    )
    return op, shoulder


def analyse_building(
    name: str,
    df: pd.DataFrame,
    meta: dict[str, Any],
    settings: dict,
    tariff: Tariff,
    anomalies: pd.DataFrame | None = None,
) -> list[Recommendation]:
    """``df`` needs hourly index + energy_kwh + cost columns for ONE building."""
    d = df.dropna(subset=["energy_kwh"])
    if len(d) < MIN_DAYS * 24:
        return []
    A = settings["assumptions"]
    factor = settings["emission_factor"]
    cur = settings["currency"]
    category = meta.get("category") or "Commercial"
    prof = cfg.CATEGORY_PROFILES.get(category, cfg.CATEGORY_PROFILES["Commercial"])
    ann = HOURS_PER_YEAR / len(d)
    total_kwh = float(d["energy_kwh"].sum())
    total_cost = float(d["cost"].sum())
    annual_kwh, annual_cost = total_kwh * ann, total_cost * ann
    mean_kwh = float(d["energy_kwh"].mean())
    avg_rate = total_cost / total_kwh if total_kwh else 0.0
    obs_days = len(d) / 24
    recs: list[Recommendation] = []
    window = f"{obs_days:.0f} days of data, annualised x{ann:.2f}"
    op, shoulder = _op_masks(d.index, prof)
    nonop_deep = ~op & ~shoulder

    def add(rid, title, topic, problem, evidence, action, kwh, cost, basis, include=True):
        recs.append(Recommendation(
            id=f"{name}:{rid}", building=name, title=title, topic=topic, problem=problem, evidence=evidence,
            action=action, kwh_year=float(kwh), cost_year=float(cost), co2_year_kg=float(kwh * factor),
            priority=_priority(cost, annual_cost, kwh, annual_kwh), basis=basis, include_in_total=include))

    # ---- 1. energy outside operating hours (scheduled buildings only)
    if category in NONOP_CATEGORIES and not prof["always_on"] and op.any() and nonop_deep.any():
        nk = float(d.loc[nonop_deep, "energy_kwh"].sum())
        nc = float(d.loc[nonop_deep, "cost"].sum())
        mean_op = float(d.loc[op, "energy_kwh"].mean())
        mean_non = float(d.loc[nonop_deep, "energy_kwh"].mean())
        ratio = mean_non / mean_op if mean_op else np.nan
        if ratio >= 0.35:
            days = "Mon-Fri" if prof["op_days"] == [0, 1, 2, 3, 4] else "daily"
            red = A["nonop_reduction"]
            add("nonop",
                "Reduce electricity use outside operating hours", "Schedule",
                f"The {category.lower()} still draws {ratio:.0%} of its operating-hours load when it should be mostly idle.",
                [f"Operating window assumed: {days} {prof['op_start']:02d}:00-{prof['op_end']:02d}:00 (category default).",
                 f"Average load outside operating hours: {mean_non:,.1f} kWh/h vs {mean_op:,.1f} kWh/h during operation.",
                 f"Off-hours energy: {nk / obs_days:,.0f} kWh/day = {nk / total_kwh:.0%} of total use."],
                "Audit lighting, HVAC set-backs, IT/office equipment and process loads outside operating hours; "
                "introduce automatic shut-down schedules and occupancy sensors.",
                nk * ann * red, nc * ann * red,
                f"{red:.0%} of measured off-hours energy ({nk * ann:,.0f} kWh/yr) - {window}.")

    # ---- 2. always-on baseload (buildings where rule 1 does not apply, or very flat profiles)
    base = float(d["energy_kwh"].quantile(0.10))
    base_ratio = base / mean_kwh if mean_kwh else 0
    rule1_applies = category in NONOP_CATEGORIES and not prof["always_on"]
    if (not rule1_applies and base_ratio >= 0.45) or base_ratio >= 0.70:
        red = A["baseload_reduction"]
        base_kwh = float(np.minimum(d["energy_kwh"], base).sum())
        base_cost = float((np.minimum(d["energy_kwh"], base) * d["rate"]).sum()) if "rate" in d else base_kwh * avg_rate
        night = d[(d.index.hour >= settings["night_start"]) & (d.index.hour < settings["night_end"])]["energy_kwh"].mean()
        add("baseload",
            "Investigate high always-on (baseload) consumption", "Baseload",
            f"A large share of consumption never switches off: the 10th-percentile load is {base_ratio:.0%} of the average.",
            [f"Always-on load ≈ {base:,.1f} kWh/h ({base * 24:,.0f} kWh/day).",
             f"Average night-time load ({settings['night_start']:02d}:00-{settings['night_end']:02d}:00): {night:,.1f} kWh/h.",
             f"Baseload energy: {base_kwh * ann:,.0f} kWh/yr ({base_kwh / total_kwh:.0%} of use)."],
            "Walk the building at night with a meter/thermal camera, switch off idle equipment, check standby loads, "
            "pumps/fans running continuously, and refrigeration or server rooms that can be optimised.",
            base_kwh * ann * red, base_cost * ann * red,
            f"{red:.0%} of the always-on load ({base_kwh * ann:,.0f} kWh/yr) - {window}.")

    # ---- 3. peak-period demand
    peak_win = tariff if tariff.mode == "tou" else Tariff("tou", peak_start=settings["default_peak_start"],
                                                         peak_end=settings["default_peak_end"])
    pm = peak_mask(d.index, peak_win)
    if pm.any():
        pk = float(d.loc[pm, "energy_kwh"].sum())
        pc = float(d.loc[pm, "cost"].sum())
        peak_ratio = float(d["energy_kwh"].max()) / mean_kwh if mean_kwh else 0
        share = float(np.mean(pm))
        if tariff.mode == "tou" and tariff.peak_rate > tariff.offpeak_rate and pk / total_kwh >= 0.10:
            shift = A["peak_shift_share"]
            saving = pk * ann * shift * (tariff.peak_rate - tariff.offpeak_rate)
            add("peak", "Shift flexible load out of peak-tariff hours", "Peak demand",
                f"{pk / total_kwh:.0%} of energy is used in the peak-tariff window "
                f"({tariff.peak_start:02d}:00-{tariff.peak_end:02d}:00), which costs {tariff.peak_rate / tariff.offpeak_rate:.1f}x the off-peak rate.",
                [f"Peak-window energy: {pk / obs_days:,.0f} kWh/day; cost {cur}{pc / obs_days:,.1f}/day.",
                 f"Maximum hourly demand is {peak_ratio:.1f}x the average hour."],
                "Pre-cool/pre-heat before the peak window, delay batch loads (laundry, EV charging, pumping), "
                "and stagger equipment start-up.",
                0.0, saving,
                f"{shift:.0%} of peak-window energy shifted to off-peak; saving = shifted kWh x (peak − off-peak rate). "
                "Energy use is unchanged, so no kWh or CO₂ saving is claimed.")
        elif tariff.mode == "flat" and peak_ratio >= 2.2:
            add("peak", "Reduce peak demand (demand-management opportunity)", "Peak demand",
                f"The maximum hourly demand is {peak_ratio:.1f}x the average hour.",
                [f"Maximum hourly demand: {d['energy_kwh'].max():,.1f} kWh; average {mean_kwh:,.1f} kWh.",
                 f"Typical peak window ({peak_win.peak_start:02d}:00-{peak_win.peak_end:02d}:00) holds {pk / total_kwh:.0%} of energy."],
                "Stagger large loads and consider load control. Benefits mainly appear if your utility bills a "
                "capacity/demand charge or offers time-of-use pricing.",
                0.0, 0.0,
                "No saving claimed: a flat energy tariff gives no direct benefit from shifting load, and demand "
                "charges are not modelled. Switch the tariff to time-of-use in Building Management to quantify it.",
                include=False)

    # ---- 4a. HVAC / schedule: shoulder hours
    if rule1_applies and shoulder.any() and op.any():
        mean_op = float(d.loc[op, "energy_kwh"].mean())
        mean_sh = float(d.loc[shoulder, "energy_kwh"].mean())
        r = mean_sh / mean_op if mean_op else 0
        if r >= 0.80:
            sk = float(d.loc[shoulder, "energy_kwh"].sum())
            sc = float(d.loc[shoulder, "cost"].sum())
            red = A["seasonal_hvac_reduction"]
            add("hvac_schedule", "Optimise HVAC start-up and shut-down schedules", "HVAC",
                f"Load two hours before opening and after closing is already {r:.0%} of normal operating load.",
                [f"Shoulder-hour load: {mean_sh:,.1f} kWh/h vs {mean_op:,.1f} kWh/h in operation.",
                 f"Shoulder-hour energy: {sk * ann:,.0f} kWh/yr."],
                "Use optimum-start control, trim pre-conditioning times and shut HVAC down earlier at the end of the day.",
                sk * ann * red, sc * ann * red,
                f"{red:.0%} of measured shoulder-hour energy ({sk * ann:,.0f} kWh/yr) - {window}.")

    # ---- 4b. weather-sensitive (seasonal) load during operating hours
    scope_mask = op if (rule1_applies and op.any()) else np.ones(len(d), dtype=bool)
    sel = d.loc[scope_mask]
    monthly = sel.groupby(sel.index.to_period("M"))["energy_kwh"].agg(["mean", "size"])
    monthly = monthly[monthly["size"] >= 100]
    if len(monthly) >= 6:
        lo = float(monthly["mean"].min())
        hi = float(monthly["mean"].max())
        if lo > 0 and hi / lo >= 1.25:
            excess_per_hour = (monthly["mean"] - lo)
            seasonal_kwh = float((excess_per_hour * monthly["size"]).sum())
            seasonal_cost = seasonal_kwh * avg_rate
            red = A["seasonal_hvac_reduction"]
            worst = monthly["mean"].idxmax()
            add("hvac_seasonal", "Tune HVAC to reduce weather-driven demand", "HVAC",
                f"Average load varies {hi / lo:.1f}x between the lowest and highest month, pointing to weather-sensitive "
                "heating/cooling load.",
                [f"Peak month: {worst} ({hi:,.1f} kWh/h) vs lowest month {lo:,.1f} kWh/h.",
                 f"Weather-sensitive energy ≈ {seasonal_kwh * ann:,.0f} kWh/yr above the lowest-month level."],
                "Review set-points and deadbands, economiser/free-cooling operation, filter and coil maintenance, and "
                "envelope leaks. No temperature data is used, so this is a proxy for weather sensitivity.",
                seasonal_kwh * ann * red, seasonal_cost * ann * red,
                f"{red:.0%} of the seasonal excess load ({seasonal_kwh * ann:,.0f} kWh/yr) valued at the average rate "
                f"{cur}{avg_rate:.3f}/kWh - {window}.")

    # ---- 5. detected anomalies (hourly events during operating hours only, to avoid double counting)
    if anomalies is not None and len(anomalies):
        ev = anomalies[(anomalies["level"] == "Hourly event") &
                       anomalies["type"].isin(["Unexpected spike", "Unusual overnight consumption", "Sudden consumption increase"])]
        if len(ev):
            idx = pd.DatetimeIndex(ev["start"])
            pos = d.index.get_indexer(idx)
            in_scope = np.zeros(len(ev), dtype=bool)
            ok = pos >= 0
            in_scope[ok] = ~nonop_deep[pos[ok]] if (rule1_applies and nonop_deep.any()) else True
            ev_s = ev[in_scope]
            excess = float(ev_s["excess_kwh"].sum())
            if len(ev_s) >= 2 and excess / total_kwh >= 0.002:
                red = A["anomaly_recovery"]
                top = ev_s.sort_values("excess_kwh", ascending=False).iloc[0]
                add("anomalies", "Investigate recurring consumption spikes (possible inefficient equipment)", "Anomalies",
                    f"{len(ev_s)} unexplained consumption events were detected, adding {excess:,.0f} kWh above expected.",
                    [f"Largest event: {top['start']:%Y-%m-%d %H:%M}, {top['type'].lower()}, "
                     f"+{top['excess_kwh']:,.0f} kWh vs expected.",
                     "These are statistical anomalies, not confirmed faults."],
                    "Check the Anomaly Detection page, correlate event times with maintenance logs and equipment "
                    "schedules, and inspect the equipment involved.",
                    excess * ann * red, excess * avg_rate * ann * red,
                    f"{red:.0%} of anomalous excess energy ({excess * ann:,.0f} kWh/yr) judged avoidable - {window}.")

    # ---- 6. intensity vs benchmark (informational, overlaps with the others -> excluded from totals)
    area = meta.get("area_m2")
    if area and area > 0:
        bench = settings.get("benchmarks", {}).get(category, prof["benchmark"])
        eui = annual_kwh / area
        if eui > bench * 1.10:
            gap_kwh = (eui - bench) * area
            red = A["intensity_gap_closure"]
            occ = meta.get("occupancy")
            ev = [f"Energy-use intensity: {eui:,.0f} kWh/m²/yr vs indicative reference {bench:,.0f} kWh/m²/yr "
                  f"for {category.lower()} buildings (editable)."]
            if occ:
                ev.append(f"Per occupant: {annual_kwh / occ:,.0f} kWh/yr.")
            add("benchmark", "Energy intensity is above the reference benchmark", "Benchmark",
                f"Use per square metre is {eui / bench - 1:+.0%} versus the indicative benchmark.",
                ev,
                "Commission an energy audit to prioritise retrofits (controls, lighting, HVAC, envelope).",
                gap_kwh * red, gap_kwh * red * avg_rate,
                f"{red:.0%} of the gap to the benchmark. Shown for context only and NOT added to the total because it "
                "overlaps the other recommendations. Benchmarks are indicative, not an official standard.",
                include=False)

    order = {"High": 0, "Medium": 1, "Low": 2}
    recs.sort(key=lambda r: (order[r.priority], -r.cost_year))
    return recs


def analyse_portfolio(per_building: dict[str, list[Recommendation]]) -> list[Recommendation]:
    out = [r for recs in per_building.values() for r in recs]
    order = {"High": 0, "Medium": 1, "Low": 2}
    out.sort(key=lambda r: (order[r.priority], -r.cost_year))
    return out


def totals(recs: list[Recommendation]) -> dict:
    counted = [r for r in recs if r.include_in_total]
    return {
        "kwh_year": sum(r.kwh_year for r in counted),
        "cost_year": sum(r.cost_year for r in counted),
        "co2_year_kg": sum(r.co2_year_kg for r in counted),
        "count": len(recs),
        "high": sum(r.priority == "High" for r in recs),
    }


def to_frame(recs: list[Recommendation]) -> pd.DataFrame:
    if not recs:
        return pd.DataFrame(columns=["building", "priority", "title", "topic", "kwh_year", "cost_year", "co2_year_kg"])
    return pd.DataFrame([{**r.to_dict(), "evidence": " | ".join(r.evidence)} for r in recs])
