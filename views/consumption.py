"""Consumption Analysis: where and when the energy goes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings as cfg
from config.settings import PALETTE as P
from src import charts, ui
from src import recommendation_engine as rec
from src import services as sv


def _donut(labels, values, colors=None, hole=0.62):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=hole, sort=False, marker=dict(colors=colors or ui.SERIES_COLORS,
                           line=dict(color="white", width=2)), textinfo="percent", textfont=dict(size=12),
                           hovertemplate="%{label}<br><b>%{value:,.0f}</b> kWh (%{percent})<extra></extra>"))
    fig.update_layout(showlegend=True, legend=dict(orientation="v", x=1.02, y=0.5))
    return fig


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("Consumption Analysis", f"{ctx.scope} · where and when the energy is used")
    ui.demo_banner(ctx.ds)
    if not ui.require_data(ctx):
        return
    f = ctx.frame.dropna(subset=["energy_kwh"])
    e = f["energy_kwh"]
    total = float(e.sum())

    # ------------------------------------------------ operating vs off hours
    cat = ctx.info.category
    prof = cfg.CATEGORY_PROFILES.get(cat) if cat in cfg.CATEGORY_PROFILES else None
    c1, c2 = st.columns(2)
    with c1, ui.card("opoff", "Operating vs non-operating hours",
                     f"Typical schedule for a {cat.lower()} building (editable defaults in config)" if prof else "Select one building to see its schedule split"):
        if prof and not prof["always_on"]:
            op, shoulder = rec._op_masks(f.index, prof)
            deep = ~op & ~shoulder
            vals = [float(e[op].sum()), float(e[shoulder].sum()), float(e[deep].sum())]
            ui.show(_donut(["Operating hours", "Shoulder (±2 h)", "Non-operating"], vals,
                           [P["accent"], P["secondary"], P["deep"]]), key="co_op", height=300)
            days = "Mon–Fri" if prof["op_days"] == [0, 1, 2, 3, 4] else "daily"
            st.caption(f"Assumed operating window: {days} {prof['op_start']:02d}:00–{prof['op_end']:02d}:00. "
                       f"Non-operating hours use {vals[2] / total:.0%} of energy.")
        elif prof and prof["always_on"]:
            st.info("This building category runs around the clock (e.g. a hospital), so there are no non-operating hours.")
        else:
            st.info("Pick a single building in the sidebar to analyse its operating schedule.")
    with c2, ui.card("base", "Baseload vs variable load", "Baseload = 10th-percentile hourly load (always on)"):
        base = float(e.quantile(0.10))
        base_e = float(np.minimum(e, base).sum())
        ui.show(_donut(["Baseload (always on)", "Variable load"], [base_e, total - base_e], [P["deep"], P["secondary"]]),
                key="co_base", height=300)
        st.caption(f"Baseload ≈ {base:,.1f} kWh/h — {base_e / total:.0%} of all energy never switches off.")

    # ------------------------------------------------ time structure
    c1, c2 = st.columns(2)
    with c1, ui.card("dow", "Average by day of week"):
        ui.show(charts.dow_bars(ctx.frame), key="co_dow", height=300)
    with c2, ui.card("season", "Seasonal pattern", "Average hourly load by calendar month"):
        m = e.groupby(e.index.month).mean().reindex(range(1, 13))
        fig = go.Figure(go.Bar(x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], y=m.values,
                               marker_color=P["accent"], hovertemplate="%{x}<br><b>%{y:,.1f}</b> kWh/h<extra></extra>"))
        ui.show(fig, key="co_season", height=300, y_title="Average kWh per hour")

    c1, c2 = st.columns(2)
    with c1, ui.card("peakhr", "When does the daily peak happen?", "Share of days whose highest hour falls in each hour"):
        ui.show(charts.peak_hours_bar(ctx.frame), key="co_peak", height=300)
    with c2, ui.card("ldc", "Load-duration curve", "Hours sorted from highest to lowest load"):
        ui.show(charts.load_duration(ctx.frame), key="co_ldc", height=300)

    # ------------------------------------------------ sub-meters / building share
    extra = [c for c in ("sub1_kwh", "sub2_kwh", "sub3_kwh") if c in ctx.df.columns]
    c1, c2 = st.columns(2)
    with c1, ui.card("sub", "Sub-metered end uses", "Only available when the dataset has sub-meters (e.g. the UCI household data)"):
        if extra and ctx.scope != sv.ALL or (extra and len(ctx.present) == 1):
            sub = sv.filter_range(ctx.df[ctx.df["building"] == (ctx.present[0] if ctx.scope == sv.ALL else ctx.scope)], ctx.start, ctx.end)
            names = {"sub1_kwh": "Kitchen", "sub2_kwh": "Laundry", "sub3_kwh": "Water heater & A/C"}
            vals = [float(sub[c].sum()) for c in extra]
            other = max(float(sub["energy_kwh"].sum()) - sum(vals), 0.0)
            ui.show(_donut([names[c] for c in extra] + ["Other (not sub-metered)"], vals + [other]), key="co_sub", height=300)
        else:
            st.markdown('<p class="eco-note">This dataset has no sub-meter columns. Load the UCI household dataset on '
                        'Dataset Management to see an end-use breakdown.</p>', unsafe_allow_html=True)
    with c2, ui.card("share", "Share by building", "Portfolio view"):
        if ctx.scope == sv.ALL and len(ctx.present) > 1:
            tot = ctx.dfc_range.groupby("building")["energy_kwh"].sum()
            ui.show(_donut(tot.index.tolist(), tot.values.tolist()), key="co_share", height=300)
        else:
            st.markdown('<p class="eco-note">Select “All buildings” in the sidebar (needs at least two buildings).</p>', unsafe_allow_html=True)

    # ------------------------------------------------ statistics table
    with ui.card("stats", "Descriptive statistics (hourly kWh)"):
        d = e.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        out = pd.DataFrame({"Statistic": ["Hours observed", "Mean", "Std. deviation", "Minimum", "5th percentile", "25th percentile",
                                          "Median", "75th percentile", "95th percentile", "Maximum"],
                            "kWh per hour": [d["count"], d["mean"], d["std"], d["min"], d["5%"], d["25%"], d["50%"], d["75%"],
                                             d["95%"], d["max"]]})
        st.dataframe(out, hide_index=True, width="stretch", column_config={"kWh per hour": st.column_config.NumberColumn(format="%.2f")})
