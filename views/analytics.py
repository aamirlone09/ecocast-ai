"""Energy Analytics: explore trends, patterns and period comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import PALETTE as P
from src import charts, ui
from src import services as sv


def _resample(frame: pd.DataFrame, level: str) -> pd.Series:
    e = frame["energy_kwh"]
    if level == "Hourly":
        return e
    rule = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "MS"}[level]
    cnt = e.resample(rule).count()
    tot = e.resample(rule).sum()
    need = {"D": 23, "W-SUN": 160, "MS": 24 * 27}[rule]
    return tot.where(cnt >= need)


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("Energy Analytics", f"{ctx.scope} · {ctx.period_label}")
    ui.demo_banner(ctx.ds)
    if not ui.require_data(ctx):
        return

    tab_trend, tab_pat, tab_cmp, tab_bld = st.tabs(["Trends", "Patterns & heatmaps", "Period comparison", "Building overlay"])

    # ---------------------------------------------------------------- trends
    with tab_trend:
        c1, c2, c3 = st.columns([2, 1, 1])
        level = c1.segmented_control("Resolution", ["Hourly", "Daily", "Weekly", "Monthly"], default="Daily", key="an_level",
                                     help="Daily/weekly/monthly points are shown only for complete periods.") or "Daily"
        smooth = c2.toggle("Rolling average", value=True, key="an_smooth")
        window = c3.number_input("Window (points)", 2, 60, 7 if level == "Daily" else 4, key="an_win", disabled=not smooth)
        series = _resample(ctx.frame, level)
        if level == "Hourly" and len(series) > 24 * 120:
            st.info("Showing hourly data for a long range can be slow; the chart shows the last 120 days. "
                    "Narrow the date range in the sidebar to see another window.")
            series = series.iloc[-24 * 120:]
        fig = go.Figure()
        fig.add_scatter(x=series.index, y=series.values, name=level, line=dict(color=P["secondary"], width=1.5),
                        hovertemplate="%{x|%d %b %Y %H:%M}<br><b>%{y:,.1f}</b> kWh<extra></extra>")
        if smooth and len(series) > window:
            fig.add_scatter(x=series.index, y=series.rolling(int(window), min_periods=int(window)).mean().values,
                            name=f"Rolling mean ({int(window)})", line=dict(color=P["deep"], width=2.6))
        fig.update_layout(hovermode="x unified")
        with ui.card("trend", f"{level} electricity consumption"):
            ui.show(fig, key="an_trend", height=380, y_title="kWh")
        s = series.dropna()
        if len(s):
            cards = [
                ui.kpi_card("Average", ui.fmt(s.mean(), 1), "kWh", f"per {level.lower().rstrip('ly') if level != 'Daily' else 'day'}"),
                ui.kpi_card("Maximum", ui.fmt(s.max(), 1), "kWh", f"{s.idxmax():%d %b %Y %H:%M}"),
                ui.kpi_card("Minimum", ui.fmt(s.min(), 1), "kWh", f"{s.idxmin():%d %b %Y %H:%M}"),
            ]
            ui.kpi_row(cards, 3)

    # -------------------------------------------------------------- patterns
    with tab_pat:
        c1, c2 = st.columns(2)
        with c1, ui.card("p_heat", "Weekday × hour heatmap", "Average kWh per hour"):
            ui.show(charts.heatmap_how(ctx.frame), key="an_heat", height=320)
        with c2, ui.card("p_prof", "Weekday vs weekend profile"):
            ui.show(charts.hourly_profile(ctx.frame), key="an_prof", height=320)
        with ui.card("p_cal", "Calendar heatmap", "Each cell = one hour; shows when load starts, ends and where it changes"):
            obs = ctx.frame["energy_kwh"]
            if len(obs) > 24 * 400:
                obs = obs.iloc[-24 * 400:]
                st.caption("Showing the last 400 days.")
            pv = obs.groupby([obs.index.normalize(), obs.index.hour]).mean().unstack()
            fig = go.Figure(go.Heatmap(z=pv.T.values, x=pv.index, y=[f"{h:02d}:00" for h in pv.columns],
                                       colorscale=[[0, "#FFF5E4"], [0.5, P["secondary"]], [1, P["deep"]]],
                                       hovertemplate="%{x|%a %d %b %Y} %{y}<br><b>%{z:,.1f}</b> kWh<extra></extra>",
                                       colorbar=dict(title="kWh", thickness=10)))
            fig.update_layout(yaxis=dict(autorange="reversed"))
            ui.show(fig, key="an_cal", height=340)
        with ui.card("p_box", "Load spread by hour", "Box = middle 50 % of days · whiskers = typical range"):
            obs = ctx.frame["energy_kwh"].dropna()
            fig = go.Figure()
            for h in range(24):
                fig.add_box(y=obs[obs.index.hour == h], name=f"{h:02d}", marker_color=P["accent"], line_width=1,
                            boxpoints=False, showlegend=False)
            ui.show(fig, key="an_box", height=300, y_title="kWh per hour", x_title="Hour of day")

    # ------------------------------------------------------------ comparison
    with tab_cmp:
        mode = st.radio("Compare the selected period with", ["The previous period of equal length", "The same dates one year earlier"],
                        horizontal=True, key="an_cmp_mode")
        days = (ctx.end - ctx.start).days + 1
        if mode.startswith("The previous"):
            p_start, p_end = ctx.start - pd.Timedelta(days=days), ctx.start - pd.Timedelta(days=1)
        else:
            p_start, p_end = ctx.start - pd.DateOffset(years=1), ctx.end - pd.DateOffset(years=1)
        prev = sv.filter_range(ctx.full, p_start, p_end)
        cur = ctx.frame
        if prev["energy_kwh"].notna().sum() < 24 * 3:
            ui.empty_state("No comparison data", "The comparison period contains too little data. Choose a later date "
                           "range in the sidebar or pick the other comparison mode.")
        else:
            cur_d = cur["energy_kwh"].resample("D").sum(min_count=23)
            prev_d = prev["energy_kwh"].resample("D").sum(min_count=23)
            n = min(len(cur_d), len(prev_d))
            fig = go.Figure()
            fig.add_scatter(x=list(range(1, n + 1)), y=cur_d.values[:n], name=f"Selected ({ctx.start:%d %b %y}…)",
                            line=dict(color=P["accent"], width=2.4))
            fig.add_scatter(x=list(range(1, n + 1)), y=prev_d.values[:n], name=f"Comparison ({p_start:%d %b %y}…)",
                            line=dict(color=P["secondary"], width=2, dash="dash"))
            fig.update_layout(hovermode="x unified")
            ck, pk = float(cur["energy_kwh"].sum()), float(prev["energy_kwh"].sum())
            ratio = (cur["energy_kwh"].notna().sum() / max(prev["energy_kwh"].notna().sum(), 1))
            adj = ck / ratio  # scale to the same number of valid hours
            diff = (adj / pk - 1) * 100 if pk else np.nan
            ui.kpi_row([
                ui.kpi_card("Selected period", *ui.short_energy(ck), f"{cur['energy_kwh'].notna().sum() / 24:.0f} days with data", "Measured"),
                ui.kpi_card("Comparison period", *ui.short_energy(pk), f"{prev['energy_kwh'].notna().sum() / 24:.0f} days with data", "Measured"),
                ui.kpi_card("Change", f"{diff:+.1f}", "%", "adjusted for the number of valid hours"),
            ], 3)
            st.write("")
            with ui.card("cmp", "Daily consumption, aligned by day number"):
                ui.show(fig, key="an_cmp", height=340, y_title="kWh per day", x_title="Day of period")
            st.caption("Differences can come from weather, occupancy or schedules — this view shows *what* changed, not *why*.")

    # -------------------------------------------------------------- building
    with tab_bld:
        names = ctx.present
        if len(names) < 2:
            ui.empty_state("One building in this dataset", "Building comparisons need data from at least two buildings. "
                           "Upload a CSV with a building column on Dataset Management.")
        else:
            chosen = st.multiselect("Buildings", names, default=names, key="an_bld_sel")
            if chosen:
                sub = ctx.dfc_range if ctx.scope == sv.ALL else sv.filter_range(ctx.dfc, ctx.start, ctx.end)
                sub = sub[sub["building"].isin(chosen)]
                daily = (sub.reset_index().groupby(["building", pd.Grouper(key="timestamp", freq="D")])["energy_kwh"]
                         .agg(["sum", "count"]).reset_index())
                daily = daily[daily["count"] >= 23]
                fig = go.Figure()
                for i, b in enumerate(chosen):
                    g = daily[daily["building"] == b]
                    fig.add_scatter(x=g["timestamp"], y=g["sum"], name=b, line=dict(color=ui.SERIES_COLORS[i % 6], width=2))
                fig.update_layout(hovermode="x unified")
                with ui.card("bld_daily", "Daily consumption by building"):
                    ui.show(fig, key="an_bld", height=360, y_title="kWh per day")
                mon = (sub.reset_index().groupby([pd.Grouper(key="timestamp", freq="MS"), "building"])["energy_kwh"].sum().reset_index())
                fig2 = go.Figure()
                for i, b in enumerate(chosen):
                    g = mon[mon["building"] == b]
                    fig2.add_bar(x=g["timestamp"], y=g["energy_kwh"], name=b, marker_color=ui.SERIES_COLORS[i % 6])
                fig2.update_layout(barmode="stack")
                with ui.card("bld_month", "Monthly energy by building (stacked)"):
                    ui.show(fig2, key="an_bld_m", height=320, y_title="kWh per month")
