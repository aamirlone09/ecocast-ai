"""AI Recommendations."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import PALETTE as P
from src import recommendation_engine as rec
from src import ui


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("AI Recommendations", f"{ctx.scope} · actionable savings from your own consumption patterns")
    ui.demo_banner(ctx.ds)
    if not ui.require_data(ctx):
        return
    cur, s = ctx.currency, ctx.settings
    recs = ui.get_recs(ctx)
    if (ctx.frame["energy_kwh"].notna().sum() / 24) < rec.MIN_DAYS:
        ui.empty_state("More data needed", f"Recommendations need at least {rec.MIN_DAYS} days of data in the selected range. "
                       "Widen the date range in the sidebar.")
        return
    if not recs:
        ui.empty_state("No clear savings pattern found",
                       "None of the rules were triggered for this selection: baseload, off-hours use, peak demand and seasonal "
                       "load all look reasonable relative to the thresholds. That is a good sign — try another building or period.")
        return

    tot = rec.totals(recs)
    annual = float(ctx.frame["cost"].sum()) * 365 * 24 / max(ctx.frame["energy_kwh"].notna().sum(), 1)
    ui.kpi_row([
        ui.kpi_card("Recommendations", str(tot["count"]), "", f"{tot['high']} high priority", None, "lightbulb"),
        ui.kpi_card("Estimated annual saving", ui.fmt(tot["cost_year"], 0, cur), "/ year", f"{tot['cost_year'] / annual * 100:.1f}% of annual cost" if annual else "", "Estimated", "savings"),
        ui.kpi_card("Energy avoided", ui.fmt(tot["kwh_year"]), "kWh / yr", "non-overlapping items only", "Estimated", "bolt"),
        ui.kpi_card("Carbon avoided", ui.fmt(tot["co2_year_kg"] / 1000, 1), "t CO₂e / yr", f"{s['emission_factor']} kg/kWh", "Estimated", "eco"),
    ], 4)
    st.caption("Savings are **estimates** = measured energy of the targeted load × an assumed reduction share (see “Assumptions”), "
               "annualised. They are planning figures, not guarantees. Items marked *informational* overlap with others and are not "
               "added to totals.")

    f1, f2, f3 = st.columns([1.3, 1.3, 2])
    prios = f1.multiselect("Priority", ["High", "Medium", "Low"], default=["High", "Medium", "Low"], key="rc_prio")
    topics = sorted({r.topic for r in recs})
    tsel = f2.multiselect("Topic", topics, default=topics, key="rc_topic")
    shown = [r for r in recs if r.priority in prios and r.topic in tsel]

    c1, c2 = st.columns([2, 1])
    with c2, ui.card("rcchart", "Estimated annual saving", "By recommendation"):
        if shown:
            q = [r for r in shown if r.include_in_total]
            multi = len({r.building for r in q}) > 1
            labels = [f"{r.topic} · {r.building[:14]}" if multi else r.topic for r in q]
            fig = go.Figure(go.Bar(y=labels[::-1], x=[r.cost_year for r in q][::-1], orientation="h",
                                   marker_color=[{"High": P["high"], "Medium": P["medium"], "Low": P["accent"]}[r.priority] for r in q][::-1],
                                   hovertemplate="%{y}<br><b>" + cur + "%{x:,.0f}</b> / yr<extra></extra>"))
            ui.show(fig, key="rc_chart", height=max(220, 60 * len(q)), x_title=f"{cur} per year")
    with c1:
        if not shown:
            st.info("No recommendations match the filters.")
        for r in shown:
            ev = "".join(f"<li>{html.escape(e)}</li>" for e in r.evidence)
            note = "" if r.include_in_total else " " + ui.badge("informational", "info")
            pr = r.priority.lower()
            body = (
                f'<div class="eco-rec {pr}"><h4>{html.escape(r.title)} {ui.badge(r.priority + " priority", pr)}{note}</h4>'
                f'<div class="eco-note">{html.escape(r.building)} · {html.escape(r.topic)}</div>'
                f'<p style="margin:.5rem 0 .2rem"><b>Problem.</b> {html.escape(r.problem)}</p>'
                f'<p style="margin:0"><b>Supporting data.</b></p><ul>{ev}</ul>'
                f'<p style="margin:0 0 .3rem"><b>Suggested action.</b> {html.escape(r.action)}</p>'
                f'<div class="eco-metrics">'
                f'<div>Energy saving<b>{r.kwh_year:,.0f} kWh/yr</b></div>'
                f'<div>Financial saving<b>{cur}{r.cost_year:,.0f}/yr</b></div>'
                f'<div>Carbon reduction<b>{r.co2_year_kg / 1000:,.2f} t CO₂e/yr</b></div></div>'
                f'<p class="eco-note" style="margin:.6rem 0 0">Basis: {html.escape(r.basis)}</p></div>')
            with ui.card(f"rec-{abs(hash(r.id))}"):
                st.markdown(body, unsafe_allow_html=True)
            st.write("")

    with st.expander("Assumptions behind the savings estimates"):
        A = s["assumptions"]
        st.dataframe(pd.DataFrame([
            ["Off-hours energy cut by schedule control", A["nonop_reduction"]], ["Always-on baseload trimmed", A["baseload_reduction"]],
            ["Peak-window energy shifted to off-peak", A["peak_shift_share"]], ["HVAC / seasonal load reduction", A["seasonal_hvac_reduction"]],
            ["Anomalous excess judged avoidable", A["anomaly_recovery"]], ["Gap to benchmark closed", A["intensity_gap_closure"]]],
            columns=["Assumption", "Share"]), hide_index=True, width="stretch",
            column_config={"Share": st.column_config.NumberColumn(format="percent")})
        st.caption("Change these under Settings → Recommendation assumptions. Operating hours come from the building category defaults; "
                   "benchmarks are indicative values, not an official standard.")
    df = rec.to_frame(shown)
    st.download_button("Download recommendations (CSV)", df.to_csv(index=False).encode(), "recommendations.csv", "text/csv", key="rc_dl")
