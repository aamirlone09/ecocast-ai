"""Anomaly Detection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import PALETTE as P
from src import anomaly_detection as ad
from src import services as sv
from src import ui


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("Anomaly Detection", f"{ctx.scope} · unusual consumption detected with Isolation Forest + robust statistics")
    ui.demo_banner(ctx.ds)
    if not ui.require_data(ctx):
        return
    s = ctx.settings
    st.markdown('<div class="eco-banner" style="background:#E6EEFB;border-color:#C5D6F3;color:#1A4B9C"><b>Statistical anomalies, not confirmed faults.</b> '
                'The detector flags consumption that is unusual compared with the same weekday and hour in the weeks around it. '
                'The “possible explanation” is a hypothesis to check on site — it is never a diagnosis.</div>', unsafe_allow_html=True)

    with st.expander("Detection sensitivity", expanded=False):
        c1, c2 = st.columns(2)
        cont = c1.slider("Isolation Forest contamination (share of hours that may be flagged)", 0.001, 0.05, float(s["anomaly_contamination"]), 0.001,
                         format="%.3f", key="an_cont", help="Lower = only the most isolated points are candidates.")
        z = c2.slider("Minimum robust z-score", 2.0, 6.0, float(s["anomaly_z_threshold"]), 0.5, key="an_z",
                      help="How many robust standard deviations from the expected value a point must be.")
        st.caption("An hourly point is reported only if BOTH the Isolation Forest flags it AND its z-score and deviation exceed the thresholds. "
                   "Whole days and weekly level shifts are checked separately.")
    ev_all = ui.get_anomalies(ctx, cont, z)
    if ev_all.empty:
        ui.empty_state("No anomalies detected", "Nothing stood out at this sensitivity — or the dataset has less than 3 weeks of data. "
                       "Try lowering the minimum z-score.")
        return
    ev = ev_all.set_index("start", drop=False)
    ev = sv.filter_range(ev, ctx.start, ctx.end).reset_index(drop=True)
    if ctx.scope != sv.ALL:
        ev = ev[ev["building"] == ctx.scope]

    f1, f2, f3 = st.columns([1.2, 1.6, 1.6])
    sev = f1.multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium", "Low"], key="an_sev")
    types = sorted(ev["type"].unique())
    tsel = f2.multiselect("Type", types, default=types, key="an_types")
    lvls = sorted(ev["level"].unique())
    lsel = f3.multiselect("Level", lvls, default=lvls, key="an_levels")
    ev = ev[ev["severity"].isin(sev) & ev["type"].isin(tsel) & ev["level"].isin(lsel)].reset_index(drop=True)
    if ev.empty:
        ui.empty_state("Nothing matches the filters", "Adjust severity, type or level above, or widen the date range.")
        return

    hourly = ev[ev["level"] == "Hourly event"]
    ui.kpi_row([
        ui.kpi_card("Anomalies found", str(len(ev)), "", f"{(ev['severity'] == 'High').sum()} high · {(ev['severity'] == 'Medium').sum()} medium · {(ev['severity'] == 'Low').sum()} low", None, "crisis_alert"),
        ui.kpi_card("Excess energy (hourly events)", ui.fmt(hourly["excess_kwh"].sum()), "kWh", "above expected, in this range", "Estimated", "bolt"),
        ui.kpi_card("Most recent", f"{ev['start'].max():%d %b %Y}", "", ev.sort_values("start").iloc[-1]["type"], None, "schedule"),
    ], 3)
    st.write("")

    # ---------------------------------------------------- overview chart
    names = ctx.present if ctx.scope == sv.ALL else [ctx.scope]
    with ui.card("overview", "Daily consumption with anomalies", "Markers show days containing a flagged event"):
        view_b = names[0] if len(names) == 1 else st.selectbox("Building", names, key="an_view_b")
        ser = ctx.dfc_range.loc[ctx.dfc_range["building"] == view_b, "energy_kwh"] if len(names) > 1 or ctx.scope == sv.ALL else ctx.frame["energy_kwh"]
        daily = ser.resample("D").sum(min_count=23)
        fig = go.Figure()
        fig.add_scatter(x=daily.index, y=daily.values, name="Daily total", line=dict(color=P["secondary"], width=1.6))
        eb = ev[ev["building"] == view_b] if "building" in ev else ev
        for sv_name, col in ui.SEVERITY_COLORS.items():
            g = eb[eb["severity"] == sv_name]
            if g.empty:
                continue
            days = g["start"].dt.normalize()
            y = daily.reindex(days).values
            fig.add_scatter(x=days, y=y, mode="markers", name=f"{sv_name} severity", marker=dict(color=col, size=10, line=dict(color="white", width=1.5)),
                            customdata=np.stack([g["type"], g["deviation_pct"].round(0)], axis=-1),
                            hovertemplate="%{x|%d %b %Y}<br>%{customdata[0]}<br>deviation %{customdata[1]}%<extra></extra>")
        fig.update_layout(hovermode="closest")
        ui.show(fig, key="an_over", height=330, y_title="kWh per day")

    # ---------------------------------------------------- inspect event
    with ui.card("inspect", "Inspect an event", "Hourly consumption around the event versus the expected range"):
        labels = [f"{r.start:%Y-%m-%d %H:%M} · {r.building} · {r.type} ({r.severity})" for r in ev.itertuples()]
        pick = st.selectbox("Event", range(len(ev)), format_func=lambda i: labels[i], key="an_pick")
        row = ev.iloc[pick]
        b = row["building"]
        series = ctx.dfc.loc[ctx.dfc["building"] == b, "energy_kwh"]
        band = ad.hourly_expected_band(series, z)
        span = pd.Timedelta(days=3 if row["level"] != "Weekly" else 14)
        w = band[(band.index >= row["start"] - span) & (band.index <= row["end"] + span)]
        fig = go.Figure()
        fig.add_scatter(x=w.index, y=w["high"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=w.index, y=w["low"], fill="tonexty", fillcolor="rgba(169,191,139,.30)", line=dict(width=0), name="Expected range", hoverinfo="skip")
        fig.add_scatter(x=w.index, y=w["expected"], name="Expected", line=dict(color=P["secondary"], dash="dot", width=1.6))
        fig.add_scatter(x=w.index, y=w["value"], name="Actual", line=dict(color=P["text"], width=1.8))
        fig.add_vrect(x0=row["start"], x1=row["end"], fillcolor=ui.SEVERITY_COLORS[row["severity"]], opacity=0.18, line_width=0)
        ui.show(fig, key="an_inspect", height=330, y_title="kWh per hour")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Consumption", f"{row['value_kwh']:,.1f} kWh")
        c2.metric("Expected range", f"{row['expected_low']:,.0f}–{row['expected_high']:,.0f}")
        c3.metric("Deviation", f"{row['deviation_pct']:+.0f}%")
        c4.metric("Severity", row["severity"])
        st.markdown(f"**Possible explanation (hypothesis):** {row['explanation']}")

    # ---------------------------------------------------- table
    with ui.card("table", "All detected anomalies"):
        tbl = ev[["start", "building", "level", "type", "value_kwh", "expected_low", "expected_mid", "expected_high", "deviation_pct", "severity", "explanation"]].copy()
        tbl.columns = ["Date / time", "Building", "Level", "Type", "Consumption (kWh)", "Expected low", "Expected", "Expected high", "Deviation %", "Severity", "Possible explanation"]
        st.dataframe(tbl, hide_index=True, width="stretch", height=380, column_config={
            "Date / time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
            "Consumption (kWh)": st.column_config.NumberColumn(format="%.1f"), "Expected low": st.column_config.NumberColumn(format="%.1f"),
            "Expected": st.column_config.NumberColumn(format="%.1f"), "Expected high": st.column_config.NumberColumn(format="%.1f"),
            "Deviation %": st.column_config.NumberColumn(format="%+.0f%%")})
        st.caption(ad.DISCLAIMER)
        st.download_button("Download anomalies (CSV)", tbl.to_csv(index=False).encode(), "anomalies.csv", "text/csv", key="an_dl")
