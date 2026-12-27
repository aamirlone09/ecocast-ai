"""Plotly figure builders shared by several pages (no Streamlit calls in here)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config.settings import PALETTE as P
from src import services as sv

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _hover(unit: str = "kWh") -> str:
    return "%{x|%d %b %Y %H:%M}<br><b>%{y:,.1f}</b> " + unit + "<extra></extra>"


def daily_line(frame: pd.DataFrame, ma_days: int = 7, y: str = "energy_kwh", unit: str = "kWh") -> go.Figure:
    d = frame[y].dropna().resample("D").agg(["sum", "count"])
    d = d[d["count"] >= 23]["sum"]
    fig = go.Figure()
    fig.add_bar(x=d.index, y=d.values, name="Daily total", marker_color=P["primary"],
                hovertemplate="%{x|%a %d %b %Y}<br><b>%{y:,.0f}</b> " + unit + "<extra></extra>")
    if len(d) > ma_days:
        ma = d.rolling(ma_days, min_periods=ma_days).mean()
        fig.add_scatter(x=ma.index, y=ma.values, name=f"{ma_days}-day average", line=dict(color=P["accent"], width=2.5),
                        hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f} " + unit + "<extra></extra>")
    fig.update_layout(bargap=0.15, yaxis_title=unit + " per day", hovermode="x unified")
    return fig


def hourly_profile(frame: pd.DataFrame) -> go.Figure:
    prof = sv.hourly_profile(frame)
    fig = go.Figure()
    styles = {"Weekday": (P["accent"], "solid"), "Weekend": (P["secondary"], "dash")}
    for t, (col, dash) in styles.items():
        g = prof[prof["type"] == t]
        if len(g):
            fig.add_scatter(x=g["hour"], y=g["kwh"], name=t, mode="lines+markers",
                            line=dict(color=col, width=3, dash=dash), marker=dict(size=5),
                            hovertemplate="%{x}:00<br><b>%{y:,.1f}</b> kWh<extra>" + t + "</extra>")
    fig.update_layout(xaxis=dict(title="Hour of day", dtick=3), yaxis_title="Average kWh per hour", hovermode="x unified")
    return fig


def monthly_bars(frame: pd.DataFrame, y: str = "energy_kwh", unit: str = "kWh") -> go.Figure:
    obs = frame[y].dropna()
    m = obs.groupby(obs.index.to_period("M")).agg(["sum", "size"])
    m["days"] = [p.days_in_month for p in m.index]
    m["complete"] = m["size"] >= 0.95 * 24 * m["days"]
    fig = go.Figure(go.Bar(
        x=m.index.to_timestamp(), y=m["sum"], marker_color=[P["accent"] if c else P["secondary"] for c in m["complete"]],
        customdata=np.where(m["complete"], "complete month", "partial month"),
        hovertemplate="%{x|%b %Y}<br><b>%{y:,.0f}</b> " + unit + "<br>%{customdata}<extra></extra>"))
    fig.update_layout(yaxis_title=unit + " per month", bargap=0.25)
    return fig


def weekly_bars(frame: pd.DataFrame) -> go.Figure:
    w = sv.weekly_comparison(frame)
    fig = go.Figure()
    if len(w):
        mean = w["kwh"].mean()
        fig.add_bar(x=w["week_start"], y=w["kwh"], marker_color=[P["deep"] if v > mean * 1.1 else P["accent"] if v >= mean * 0.9 else P["secondary"] for v in w["kwh"]],
                    hovertemplate="Week of %{x|%d %b %Y}<br><b>%{y:,.0f}</b> kWh<extra></extra>", name="Week")
        fig.add_hline(y=mean, line_dash="dot", line_color=P["muted"], annotation_text="average week", annotation_position="top left")
    fig.update_layout(yaxis_title="kWh per week", showlegend=False, bargap=0.2)
    return fig


def heatmap_how(frame: pd.DataFrame, title_unit: str = "kWh") -> go.Figure:
    """Average consumption by weekday (rows) and hour (columns)."""
    obs = frame["energy_kwh"].dropna()
    pv = obs.groupby([obs.index.day_of_week, obs.index.hour]).mean().unstack().reindex(index=range(7), columns=range(24))
    fig = go.Figure(go.Heatmap(
        z=pv.values, x=[f"{h:02d}" for h in range(24)], y=DOW, colorscale=[[0, "#FFF5E4"], [0.5, P["secondary"]], [1, P["deep"]]],
        hovertemplate="%{y} %{x}:00<br><b>%{z:,.1f}</b> " + title_unit + "<extra></extra>", colorbar=dict(title=title_unit, thickness=10)))
    fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="Hour of day")
    return fig


def distribution(frame: pd.DataFrame) -> go.Figure:
    v = frame["energy_kwh"].dropna()
    fig = go.Figure(go.Histogram(x=v, nbinsx=50, marker_color=P["secondary"], marker_line_color="white", marker_line_width=1,
                                 hovertemplate="%{x:,.0f} kWh/h<br>%{y} hours<extra></extra>"))
    if len(v):
        for q, lab in ((0.5, "median"), (0.95, "95th pct")):
            fig.add_vline(x=float(v.quantile(q)), line_dash="dot", line_color=P["deep"], annotation_text=lab, annotation_position="top")
    fig.update_layout(xaxis_title="kWh per hour", yaxis_title="Number of hours", bargap=0.03, showlegend=False)
    return fig


def load_duration(frame: pd.DataFrame) -> go.Figure:
    v = np.sort(frame["energy_kwh"].dropna().values)[::-1]
    pct = np.linspace(0, 100, len(v))
    fig = go.Figure(go.Scatter(x=pct, y=v, fill="tozeroy", line=dict(color=P["accent"], width=2), fillcolor="rgba(169,191,139,.35)",
                               hovertemplate="%{x:.0f}% of hours ≥ <b>%{y:,.1f}</b> kWh<extra></extra>"))
    fig.update_layout(xaxis_title="Share of hours (%)", yaxis_title="kWh per hour", showlegend=False)
    return fig


def dow_bars(frame: pd.DataFrame) -> go.Figure:
    d = sv.day_of_week_profile(frame)
    fig = go.Figure(go.Bar(x=d["day"], y=d["kwh"], marker_color=[P["secondary"] if x in ("Sat", "Sun") else P["accent"] for x in d["day"]],
                           hovertemplate="%{x}<br><b>%{y:,.0f}</b> kWh/day<extra></extra>"))
    fig.update_layout(yaxis_title="Average kWh per day", showlegend=False)
    return fig


def peak_hours_bar(frame: pd.DataFrame, top: int = 24) -> go.Figure:
    """How often each hour of the day contains the daily maximum."""
    obs = frame["energy_kwh"].dropna()
    day = obs.groupby(obs.index.date)
    idx = day.idxmax()
    cnt = pd.Series(pd.DatetimeIndex(idx.values).hour).value_counts().reindex(range(24), fill_value=0)
    share = cnt / cnt.sum() * 100 if cnt.sum() else cnt
    fig = go.Figure(go.Bar(x=[f"{h:02d}:00" for h in share.index], y=share.values,
                           marker_color=[P["deep"] if v == share.max() else P["secondary"] for v in share.values],
                           hovertemplate="%{x}<br><b>%{y:.0f}%</b> of days peak here<extra></extra>"))
    fig.update_layout(yaxis_title="% of days with peak in this hour", showlegend=False)
    return fig


def actual_vs_pred(backtest: pd.DataFrame, model: str, start=None, end=None) -> go.Figure:
    b = backtest
    if start is not None:
        b = b[(b.index >= start) & (b.index < end + pd.Timedelta(days=1))]
    fig = go.Figure()
    fig.add_scatter(x=b.index, y=b["actual"], name="Actual", line=dict(color=P["text"], width=1.6),
                    hovertemplate=_hover())
    if model in b.columns:
        fig.add_scatter(x=b.index, y=b[model], name=f"Predicted ({model})", line=dict(color=P["accent"], width=1.8),
                        hovertemplate=_hover())
    fig.update_layout(yaxis_title="kWh per hour", hovermode="x unified")
    return fig


def forecast_chart(history: pd.Series, fc: pd.DataFrame, y_label: str = "kWh per hour", resample: str | None = None) -> go.Figure:
    fig = go.Figure()
    h = history
    f = fc
    if resample:
        h = history.resample(resample).sum(min_count=1)
        f = fc.resample(resample).sum(min_count=1)
        f.loc[:, "lower"] = fc["lower"].resample(resample).sum(min_count=24 if resample == "D" else 1)
        f.loc[:, "upper"] = fc["upper"].resample(resample).sum(min_count=24 if resample == "D" else 1)
    fig.add_scatter(x=h.index, y=h.values, name="Recent actual", line=dict(color=P["muted"], width=1.6),
                    hovertemplate=_hover())
    if f["lower"].notna().any():
        fig.add_scatter(x=f.index, y=f["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=f.index, y=f["lower"], fill="tonexty", fillcolor="rgba(169,191,139,.35)", line=dict(width=0),
                        name="90 % prediction interval", hoverinfo="skip")
    fig.add_scatter(x=f.index, y=f["forecast"], name="Forecast", line=dict(color=P["accent"], width=2.4),
                    hovertemplate=_hover())
    fig.add_vline(x=fc.index[0], line_dash="dot", line_color=P["muted"])
    fig.update_layout(yaxis_title=y_label, hovermode="x unified")
    return fig
