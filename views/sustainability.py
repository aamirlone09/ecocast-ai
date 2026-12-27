"""Sustainability & Carbon Footprint."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings as cfg
from config.settings import PALETTE as P
from src import recommendation_engine as rec
from src import services as sv
from src import sustainability as sus
from src import ui


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("Sustainability & Carbon Footprint", f"{ctx.scope} · {ctx.period_label}")
    ui.demo_banner(ctx.ds)
    if not ui.require_data(ctx):
        return
    s = ctx.settings
    factor = s["emission_factor"]
    e = ctx.frame["energy_kwh"]
    st.markdown(f'<div class="eco-note" style="margin-bottom:.8rem">Emission factor: <b>{factor} kg CO₂e per kWh</b> — {s["emission_factor_source"]}. '
                f'Emissions = measured kWh × factor. Change it in <b>Settings</b>.</div>', unsafe_allow_html=True)
    if "placeholder" in s["emission_factor_source"].lower():
        st.warning("The emission factor is still the illustrative placeholder. Replace it with your national or regional grid factor "
                   "in Settings for meaningful carbon figures.")

    period_kg = float(e.sum() * factor)
    ann = sus.annual_footprint(e, factor)
    recs = ui.get_recs(ctx)
    tot = rec.totals(recs)
    eff = sus.efficiency_indicators(e, factor, ctx.info.area_m2, ctx.info.occupancy,
                                    s["benchmarks"].get(ctx.info.category) if ctx.info.category in s["benchmarks"] else None)
    prog = sus.progress_to_target(ann["co2_kg"], s["sustainability_target_pct"], tot["co2_year_kg"])

    ui.kpi_row([
        ui.kpi_card("Emissions in period", ui.fmt(period_kg / 1000, 1), "t CO₂e", f"{e.notna().sum() / 24:.0f} days measured", "Estimated", "cloud"),
        ui.kpi_card("Annual carbon footprint", ui.fmt(ann["co2_kg"] / 1000, 1), "t CO₂e / yr", "last 12 months" if ann["basis"] == "measured" else "extrapolated from the period",
                    ann["basis"].capitalize(), "eco"),
        ui.kpi_card("Potential reduction", ui.fmt(tot["co2_year_kg"] / 1000, 1), "t CO₂e / yr", f"{prog['potential_pct_of_annual']:.1f}% of the annual footprint", "Estimated", "trending_down"),
    ], 3)
    st.write("")

    c1, c2 = st.columns([3, 2])
    with c1, ui.card("memis", "Monthly carbon footprint", "Dark = complete month · light = partial month"):
        m = sus.monthly_emissions(e, factor)
        fig = go.Figure(go.Bar(x=m["month"].dt.to_timestamp(), y=m["co2_kg"] / 1000, marker_color=[P["accent"] if c else P["secondary"] for c in m["complete"]],
                               hovertemplate="%{x|%b %Y}<br><b>%{y:,.2f}</b> t CO₂e<extra></extra>"))
        ui.show(fig, key="su_month", height=310, y_title="t CO₂e per month")
    with c2, ui.card("progress", "Sustainability progress", f"Target: cut emissions by {s['sustainability_target_pct']:.0f}%"):
        pct = prog["covered_pct"]
        fig = go.Figure(go.Indicator(mode="gauge+number", value=pct, number=dict(suffix="%", font=dict(size=34, color=P["text"])),
                                     gauge=dict(axis=dict(range=[0, 100], tickcolor=P["muted"]), bar=dict(color=P["accent"]),
                                                bgcolor=P["primary"], borderwidth=0,
                                                steps=[dict(range=[0, 100], color="#E6EEFB")])))
        ui.show(fig, key="su_gauge", height=200)
        st.caption(f"Identified savings cover **{pct:.0f}%** of the {s['sustainability_target_pct']:.0f}% reduction target "
                   f"({prog['target_kg'] / 1000:,.1f} t CO₂e / yr). Remaining gap: {prog['gap_kg'] / 1000:,.1f} t. "
                   "This is potential from recommendations (estimated), not achieved reductions.")

    c1, c2 = st.columns(2)
    with c1, ui.card("trend", "Emissions trend", "Rolling 30-day average of daily emissions"):
        d = (e.resample("D").sum(min_count=23) * factor)
        fig = go.Figure()
        fig.add_scatter(x=d.index, y=d.values, name="Daily", line=dict(color=P["secondary"], width=1.2))
        fig.add_scatter(x=d.index, y=d.rolling(30, min_periods=20).mean().values, name="30-day average", line=dict(color=P["deep"], width=2.6))
        ui.show(fig, key="su_trend", height=300, y_title="kg CO₂e per day")
    with c2, ui.card("yoy", "Year-over-year", "Needs about two years of data"):
        yoy = sus.year_over_year(e, factor)
        if yoy is None:
            st.markdown('<p class="eco-note">Not enough history: a year-over-year comparison needs at least ~24 months of data.</p>', unsafe_allow_html=True)
        else:
            fig = go.Figure(go.Bar(x=["Previous 12 months", "Latest 12 months"], y=[yoy["previous_co2"] / 1000, yoy["current_co2"] / 1000],
                                   marker_color=[P["secondary"], P["accent"]]))
            ui.show(fig, key="su_yoy", height=240, y_title="t CO₂e")
            st.caption(f"Change: **{yoy['change_pct']:+.1f}%** (annualised to equal-length windows).")

    # ------------------------------------------------ efficiency indicators
    with ui.card("eff", "Energy efficiency indicators", "Compare against the indicative reference for the building category (editable in Settings)"):
        rows = [
            ("Load factor (mean ÷ peak)", ui.fmt(eff.get("load_factor"), 2), "Closer to 1 = flatter, more efficient use of capacity"),
            ("Baseload share of average load", ui.fmt(eff.get("baseload_ratio", np.nan) * 100, 0, "", " %"), "Share of average load that never switches off"),
            ("Peak-to-average ratio", ui.fmt(eff.get("peak_to_average"), 1, "", "×"), "High values indicate short, expensive demand spikes"),
            ("Energy intensity", ui.fmt(eff.get("kwh_per_m2_year"), 0, "", " kWh/m²/yr") if ctx.info.area_m2 else "n/a (set floor area)",
             f"Reference for {ctx.info.category.lower()}: {s['benchmarks'].get(ctx.info.category, 'n/a')} kWh/m²/yr (indicative)"),
            ("Carbon intensity", ui.fmt(eff.get("co2_per_m2_year"), 1, "", " kg/m²/yr") if ctx.info.area_m2 else "n/a (set floor area)", "kg CO₂e per m² per year"),
            ("Energy per occupant", ui.fmt(eff.get("kwh_per_occupant_year"), 0, "", " kWh/yr") if ctx.info.occupancy else "n/a (set occupancy)", "Annualised"),
        ]
        st.dataframe(pd.DataFrame(rows, columns=["Indicator", "Value", "How to read it"]), hide_index=True, width="stretch")
        if "vs_benchmark_pct" in eff:
            v = eff["vs_benchmark_pct"]
            (st.success if v <= 0 else st.warning)(f"Energy intensity is {abs(v):.0f}% {'below' if v <= 0 else 'above'} the indicative reference.")

    c1, c2 = st.columns(2)
    with c1, ui.card("bybld", "Emissions by building" if ctx.scope == sv.ALL else "Emissions by weekday"):
        if ctx.scope == sv.ALL and len(ctx.present) > 1:
            g = ctx.dfc_range.groupby("building")["energy_kwh"].sum() * factor / 1000
            fig = go.Figure(go.Bar(x=g.index, y=g.values, marker_color=P["accent"]))
            ui.show(fig, key="su_bld", height=260, y_title="t CO₂e")
        else:
            dd = sv.day_of_week_profile(ctx.frame)
            fig = go.Figure(go.Bar(x=dd["day"], y=dd["kwh"] * factor, marker_color=P["accent"]))
            ui.show(fig, key="su_dow", height=260, y_title="kg CO₂e per day")
    with c2, ui.card("equiv", "What does this mean?", "Rough, illustrative equivalences for the annual footprint"):
        q = sus.equivalents(ann["co2_kg"])
        st.markdown(f"- ≈ **{q['car_km']:,.0f} km** driven by an average petrol car (0.21 kg CO₂/km)\n"
                    f"- ≈ **{q['tree_years']:,.0f} tree-years** of CO₂ absorption (~21 kg per tree per year)")
        q2 = sus.equivalents(tot["co2_year_kg"])
        st.markdown(f"Identified savings would avoid ≈ **{q2['car_km']:,.0f} km** of driving per year.")
        st.caption("Equivalences use rounded public factors and are for communication only, not for reporting.")
