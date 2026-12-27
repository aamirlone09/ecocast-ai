"""Cost & Financial Analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import PALETTE as P
from database import db
from src import charts, ui
from src import financial_engine as fin
from src import forecasting as fcm
from src import recommendation_engine as rec
from src import services as sv


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("Cost & Financial Analysis", f"{ctx.scope} · {ctx.period_label}")
    ui.demo_banner(ctx.ds)
    if not ui.require_data(ctx):
        return
    cur, s, B = ctx.currency, ctx.settings, ctx.buildings
    names = ctx.present if ctx.scope == sv.ALL else [ctx.scope]
    lookup = {r["name"]: r for r in B.to_dict("records")}
    base_t = fin.tariff_from_row(lookup.get(names[0]), s)

    # ------------------------------------------------ what-if tariff panel
    with ui.card("tariff", "Electricity tariff", "Change any value — every figure on this page recalculates instantly"):
        if ctx.scope == sv.ALL and len(names) > 1:
            st.caption("Portfolio view: the tariff below is applied to ALL buildings as a what-if. Buildings keep their own saved tariffs "
                       "unless you press “Apply to all buildings”.")
        k = ctx.scope
        c1, c2 = st.columns([1.2, 3])
        mode = c1.radio("Tariff type", ["flat", "tou"], index=0 if base_t.mode == "flat" else 1, key=f"fin_mode_{k}",
                        format_func=lambda x: "Flat rate" if x == "flat" else "Time-of-use")
        with c2:
            a, b, c, d, e = st.columns(5)
            flat = a.number_input(f"Flat ({cur}/kWh)", 0.0, 10.0, float(base_t.flat_rate), 0.01, format="%.3f", key=f"fin_flat_{k}", disabled=mode != "flat")
            peak = b.number_input(f"Peak ({cur}/kWh)", 0.0, 10.0, float(base_t.peak_rate), 0.01, format="%.3f", key=f"fin_peak_{k}", disabled=mode != "tou")
            off = c.number_input(f"Off-peak ({cur}/kWh)", 0.0, 10.0, float(base_t.offpeak_rate), 0.01, format="%.3f", key=f"fin_off_{k}", disabled=mode != "tou")
            ps = d.number_input("Peak from (h)", 0, 24, int(base_t.peak_start), key=f"fin_ps_{k}", disabled=mode != "tou")
            pe = e.number_input("Peak until (h)", 0, 24, int(base_t.peak_end), key=f"fin_pe_{k}", disabled=mode != "tou")
        scen = fin.Tariff(mode, flat, peak, off, int(ps), int(pe))
        b1, b2, _ = st.columns([1.2, 1.3, 3])
        if ctx.scope != sv.ALL:
            if b1.button("Save as this building's tariff", key="fin_save", type="primary", width="stretch"):
                row = lookup[ctx.scope]
                vals = {c_: row[c_] for c_ in db.BUILDING_FIELDS}
                vals.update(tariff_mode=mode, flat_rate=flat, peak_rate=peak, offpeak_rate=off, peak_start=int(ps), peak_end=int(pe))
                try:
                    db.update_building(int(row["id"]), **vals)
                    ui.notify("Tariff saved")
                    st.rerun()
                except db.ValidationError as exc:
                    st.error(str(exc))
        if b2.button("Apply to all buildings", key="fin_all", width="stretch"):
            for r_ in B.to_dict("records"):
                vals = {c_: r_[c_] for c_ in db.BUILDING_FIELDS}
                vals.update(tariff_mode=mode, flat_rate=flat, peak_rate=peak, offpeak_rate=off, peak_start=int(ps), peak_end=int(pe))
                db.update_building(int(r_["id"]), **vals)
            ui.notify("Tariff applied to every building")
            st.rerun()
        st.caption(f"Scenario: {scen.describe(cur)}")

    # ------------------------------------------------ recompute under scenario
    override = {n: scen for n in ctx.present}
    dfc_sc = fin.attach_costs(ctx.dfc, B, s, override=override)
    full_sc = sv.scope_frame(dfc_sc, ctx.scope)
    frame = sv.filter_range(full_sc, ctx.start, ctx.end)
    cs = fin.cost_summary(frame, ctx.info.area_m2, ctx.info.occupancy)
    cur_cost = float(ctx.frame["cost"].sum())
    delta = cs["cost"] - cur_cost
    changed = abs(delta) > 0.005
    basis = cs["annual_basis"].capitalize()

    ui.kpi_row([
        ui.kpi_card("Energy cost (period)", ui.fmt(cs["cost"], 0, cur), "", f"{cs['kwh']:,.0f} kWh × tariff"
                    + (f" · {delta:+,.0f} vs saved tariff" if changed else ""), "Measured" if not changed else "Estimated", "payments"),
        ui.kpi_card("Daily energy cost", ui.fmt(cs["avg_daily_cost"], 2, cur), "", f"effective {ui.fmt(cs['effective_rate'], 3, cur)}/kWh", "Measured" if not changed else "Estimated", "today"),
        ui.kpi_card("Annual expenditure", ui.fmt(cs["annualised_cost"], 0, cur), "/ year",
                    "last 12 months" if basis == "Measured" else "extrapolated from the period", basis if not changed else "Estimated", "event_repeat"),
        ui.kpi_card("Cost per m²", ui.fmt(cs["cost_per_m2_year"], 2, cur), "/ m² / yr", "set floor area in Building Management" if not ctx.info.area_m2 else "annualised", basis, "square_foot"),
        ui.kpi_card("Cost per occupant", ui.fmt(cs["cost_per_occupant_year"], 0, cur), "/ person / yr", "set occupancy in Building Management" if not ctx.info.occupancy else "annualised", basis, "groups"),
        ui.kpi_card("Monthly average", ui.fmt(cs["annualised_cost"] / 12, 0, cur), "/ month", "annual expenditure ÷ 12", basis, "calendar_month"),
    ], 3)
    st.caption("**Measured** = metered kWh × tariff (a tariff calculation, not a utility invoice: demand charges, taxes and fixed fees "
               "are not modelled). **Estimated** = extrapolated, forecast-based or a what-if tariff.")

    # ------------------------------------------------ charts
    c1, c2 = st.columns(2)
    with c1, ui.card("dcost", "Daily energy cost"):
        d = frame["cost"].resample("D").agg(["sum", "count"]) if "cost" in frame else None
        d = d[d["count"] >= 23]["sum"]
        fig = go.Figure(go.Bar(x=d.index, y=d.values, name="Daily cost", marker_color=P["secondary"], hovertemplate="%{x|%d %b %Y}<br><b>" + cur + "%{y:,.0f}</b><extra></extra>"))
        if len(d) > 7:
            ma = d.rolling(7).mean()
            fig.add_scatter(x=ma.index, y=ma.values, name="7-day average", line=dict(color=P["deep"], width=2.4))
        ui.show(fig, key="fin_daily", height=300, y_title=f"{cur} per day")
    with c2, ui.card("mcost", "Monthly energy expenditure", "Dark = complete month"):
        mt_ = fin.monthly_table(frame)
        fig = go.Figure(go.Bar(x=mt_["month"].dt.to_timestamp(), y=mt_["cost"], marker_color=[P["accent"] if c else P["secondary"] for c in mt_["complete"]],
                               hovertemplate="%{x|%b %Y}<br><b>" + cur + "%{y:,.0f}</b><extra></extra>"))
        ui.show(fig, key="fin_month", height=300, y_title=f"{cur} per month")

    c1, c2 = st.columns(2)
    with c1, ui.card("split", "Peak window vs off-peak", "Energy and cost inside vs outside the tariff's peak hours"):
        scope_df = dfc_sc[dfc_sc["building"].isin(names)]
        scope_df = sv.filter_range(scope_df, ctx.start, ctx.end)
        sp = fin.peak_offpeak_split(scope_df, B, s) if not changed else fin.peak_offpeak_split(scope_df, pd.DataFrame([{**r_, **dict(
            tariff_mode=mode, flat_rate=flat, peak_rate=peak, offpeak_rate=off, peak_start=int(ps), peak_end=int(pe))} for r_ in B.to_dict("records")]), s)
        if sp.empty:
            st.info("No data.")
        else:
            fig = go.Figure(go.Pie(labels=sp["period"], values=sp["cost"], hole=0.6, marker=dict(colors=[P["deep"], P["secondary"]], line=dict(color="white", width=2)),
                                   customdata=sp["kwh"], hovertemplate="%{label}<br>cost %{value:,.0f}<br>%{customdata:,.0f} kWh<extra></extra>"))
            ui.show(fig, key="fin_split", height=290)
    with c2, ui.card("bycost", "Cost by building" if ctx.scope == sv.ALL else "Cost per hour of the day", ""):
        if ctx.scope == sv.ALL and len(names) > 1:
            g = sv.filter_range(dfc_sc, ctx.start, ctx.end).groupby("building")["cost"].sum()
            fig = go.Figure(go.Bar(x=g.index, y=g.values, marker_color=P["accent"]))
            ui.show(fig, key="fin_bybuild", height=290, y_title=cur)
        else:
            fh = frame.dropna(subset=["cost"]).groupby(frame.dropna(subset=["cost"]).index.hour)["cost"].sum()
            fig = go.Figure(go.Bar(x=[f"{h:02d}" for h in fh.index], y=fh.values, marker_color=P["accent"]))
            ui.show(fig, key="fin_byhour", height=290, y_title=cur, x_title="Hour")

    # ------------------------------------------------ budget + projection
    c1, c2 = st.columns(2)
    with c1, ui.card("budget", "Energy budget monitoring"):
        monthly = fin.monthly_table(frame)
        bud = fin.budget_status(monthly, ctx.info.monthly_budget)
        if not bud["has_budget"]:
            st.markdown('<p class="eco-note">No monthly budget is set for this selection.</p>', unsafe_allow_html=True)
            if ctx.scope != sv.ALL:
                nb = st.number_input(f"Monthly budget ({cur})", 0.0, value=0.0, step=500.0, key=f"fin_bud_{ctx.scope}")
                if st.button("Save budget", key="fin_bud_save") and nb > 0:
                    row = lookup[ctx.scope]
                    vals = {c_: row[c_] for c_ in db.BUILDING_FIELDS}
                    vals["monthly_budget"] = nb
                    db.update_building(int(row["id"]), **vals)
                    ui.notify("Budget saved")
                    st.rerun()
            else:
                st.caption("Set a budget for each building in Building Management to monitor the portfolio.")
        else:
            pct = min(bud["used_pct"], 100)
            st.markdown(f"**{bud['month']}**: spent {cur}{bud['spent']:,.0f} of {cur}{bud['budget']:,.0f} "
                        f"({bud['used_pct']:.0f} %) " + ui.badge(bud["basis"].capitalize(), "measured" if bud["basis"] == "measured" else "estimated"),
                        unsafe_allow_html=True)
            st.progress(pct / 100)
            if bud["over"]:
                st.warning(f"Projected month-end cost {cur}{bud['projected']:,.0f} is {bud['projected_pct']:.0f} % of budget — "
                           f"{cur}{bud['projected'] - bud['budget']:,.0f} over.")
            else:
                st.success(f"Projected month-end cost {cur}{bud['projected']:,.0f} ({bud['projected_pct']:.0f} % of budget) is within budget.")
    with c2, ui.card("proj", "Projected electricity bill", "Next 30 days after the last data point"):
        bundle = ui.get_bundle(ctx)
        how = fin.blended_rate_by_hour_of_week(full_sc)
        proj_label = None
        if bundle is not None:
            fc = fcm.forecast_future(bundle, sv.energy_series(ctx.dfc, ctx.scope), None, 720)
            pc = fin.projected_cost(fc["forecast"], how)
            proj_label = f"ML forecast ({bundle.best_model}) × tariff"
            val, kwh = pc["cost"].sum(), pc["kwh"].sum()
        else:
            recent = full_sc.dropna(subset=["energy_kwh"]).tail(24 * 28)
            val = recent["cost"].sum() / max(len(recent) / 24, 1) * 30
            kwh = recent["energy_kwh"].sum() / max(len(recent) / 24, 1) * 30
            proj_label = "recent 4-week average × 30 days (train models for an ML forecast)"
        st.markdown(f'<div class="eco-kpi" style="box-shadow:none"><div class="lab">Next 30 days</div><div class="val">{cur}{val:,.0f}</div>'
                    f'<div class="sub">≈ {kwh:,.0f} kWh · {proj_label} {ui.badge("Estimated", "estimated")}</div></div>', unsafe_allow_html=True)
        st.caption("Projections assume the current tariff, no schedule changes, and no weather information.")

    # ------------------------------------------------ savings
    with ui.card("sav", "Potential savings", "From the recommendation engine — estimated, based on stated assumptions"):
        tot = rec.totals(ui.get_recs(ctx))
        share = tot["cost_year"] / cs["annualised_cost"] * 100 if cs["annualised_cost"] else np.nan
        ui.kpi_row([
            ui.kpi_card("Identified saving", ui.fmt(tot["cost_year"], 0, cur), "/ year", f"{tot['count']} recommendations", "Estimated", "savings"),
            ui.kpi_card("Share of annual cost", ui.fmt(share, 1), "%", "estimated saving ÷ annual expenditure", "Estimated", "percent"),
            ui.kpi_card("Energy avoided", ui.fmt(tot["kwh_year"]), "kWh / yr", "non-overlapping items only", "Estimated", "bolt"),
        ], 3)
