"""PDF (ReportLab) and CSV report generation.

``ReportContext`` is assembled by the page code from already-computed analysis
objects, so reports always agree with what the dashboard shows.
"""
from __future__ import annotations

import io
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from xml.sax.saxutils import escape

from config.settings import PALETTE as P
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# DejaVu Sans ships with matplotlib (a project dependency) and covers ₂ ² ≈ × etc.
_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
try:
    pdfmetrics.registerFont(TTFont("Eco", str(_FONT_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("Eco-Bold", str(_FONT_DIR / "DejaVuSans-Bold.ttf")))
    FONT, FONT_B = "Eco", "Eco-Bold"
except Exception:  # pragma: no cover - fall back to built-in font
    FONT, FONT_B = FONT, FONT_B

C_PRIMARY = colors.HexColor(P["primary"])
C_SECOND = colors.HexColor(P["secondary"])
C_ACCENT = colors.HexColor(P["accent"])
C_TEXT = colors.HexColor(P["text"])
C_MUTED = colors.HexColor(P["muted"])
C_BORDER = colors.HexColor(P["border"])
C_BG = colors.HexColor(P["background"])


@dataclass
class ReportContext:
    title: str
    scope: str
    period_label: str
    dataset_name: str
    is_synthetic: bool
    currency: str
    emission_factor: float
    emission_source: str
    tariff_text: str
    kpis: dict
    frame: pd.DataFrame  # hourly energy_kwh / cost for the period
    monthly: pd.DataFrame | None = None
    cost_summary: dict | None = None
    budget: dict | None = None
    forecast: pd.DataFrame | None = None
    forecast_model: str | None = None
    forecast_daily: pd.DataFrame | None = None
    forecast_peaks: dict | None = None
    model_table: pd.DataFrame | None = None
    interval_note: str = ""
    anomalies: pd.DataFrame | None = None
    recommendations: list = field(default_factory=list)
    rec_totals: dict | None = None
    sustainability: dict | None = None
    comparison: pd.DataFrame | None = None
    area_m2: float | None = None
    occupancy: float | None = None
    sections: tuple[str, ...] = ("summary", "consumption", "forecast", "financial", "anomalies",
                                 "recommendations", "sustainability")


# ------------------------------------------------------------------ charts
def _fig_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(P["border"])
    ax.tick_params(colors=P["muted"], labelsize=8)
    ax.yaxis.label.set_color(P["muted"])
    ax.xaxis.label.set_color(P["muted"])
    ax.grid(axis="y", color=P["border"], lw=0.7)
    ax.set_axisbelow(True)


def chart_daily(frame: pd.DataFrame) -> bytes | None:
    d = frame["energy_kwh"].resample("D").agg(["sum", "count"])
    d = d[d["count"] >= 23]["sum"]
    if len(d) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.fill_between(d.index, d.values, color=P["primary"], alpha=0.8)
    ax.plot(d.index, d.values, color=P["accent"], lw=1.2)
    ax.set_ylabel("kWh per day")
    _style_ax(ax)
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    return _fig_bytes(fig)


def chart_hourly_profile(frame: pd.DataFrame) -> bytes | None:
    obs = frame.dropna(subset=["energy_kwh"])
    if obs.empty:
        return None
    wk = obs[obs.index.day_of_week < 5].groupby(obs[obs.index.day_of_week < 5].index.hour)["energy_kwh"].mean()
    we = obs[obs.index.day_of_week >= 5].groupby(obs[obs.index.day_of_week >= 5].index.hour)["energy_kwh"].mean()
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.plot(wk.index, wk.values, color=P["accent"], lw=2, label="Weekday")
    if len(we):
        ax.plot(we.index, we.values, color=P["secondary"], lw=2, ls="--", label="Weekend")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average kWh")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(frameon=False, fontsize=8)
    _style_ax(ax)
    return _fig_bytes(fig)


def chart_monthly(monthly: pd.DataFrame, currency: str) -> bytes | None:
    if monthly is None or len(monthly) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    cols = [P["accent"] if c else P["primary"] for c in monthly["complete"]]
    ax.bar(monthly["month"].astype(str), monthly["cost"], color=cols)
    ax.set_ylabel(f"Cost ({currency})")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    _style_ax(ax)
    return _fig_bytes(fig)


def chart_forecast(frame: pd.DataFrame, fc: pd.DataFrame, days_back: int = 7) -> bytes | None:
    if fc is None or fc.empty:
        return None
    hist = frame["energy_kwh"].dropna()
    hist = hist[hist.index >= hist.index.max() - pd.Timedelta(days=days_back)] if len(hist) else hist
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.plot(hist.index, hist.values, color=P["muted"], lw=1.2, label="Recent actual")
    if fc["lower"].notna().any():
        ax.fill_between(fc.index, fc["lower"], fc["upper"], color=P["primary"], alpha=0.9, label="Prediction interval")
    ax.plot(fc.index, fc["forecast"], color=P["accent"], lw=1.6, label="Forecast")
    ax.set_ylabel("kWh per hour")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _style_ax(ax)
    fig.autofmt_xdate()
    return _fig_bytes(fig)


def chart_emissions(frame: pd.DataFrame, factor: float) -> bytes | None:
    e = frame["energy_kwh"].dropna()
    if e.empty:
        return None
    m = (e.resample("MS").sum() * factor / 1000.0)
    if len(m) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.plot(m.index, m.values, color=P["accent"], lw=2, marker="o", ms=3)
    ax.set_ylabel("t CO₂e per month")
    _style_ax(ax)
    return _fig_bytes(fig)


def chart_comparison(comp: pd.DataFrame) -> bytes | None:
    if comp is None or len(comp) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.bar(comp["Building"], comp["Energy (kWh)"] / 1000, color=P["accent"])
    ax.set_ylabel("MWh in period")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _style_ax(ax)
    return _fig_bytes(fig)


# ------------------------------------------------------------------ styles
def _styles():
    ss = getSampleStyleSheet()
    base = ParagraphStyle("base", parent=ss["Normal"], fontName=FONT, fontSize=9.5, leading=14,
                          textColor=C_TEXT, alignment=TA_LEFT)
    return {
        "base": base,
        "small": ParagraphStyle("small", parent=base, fontSize=8, leading=11, textColor=C_MUTED),
        "h1": ParagraphStyle("h1", parent=base, fontName=FONT_B, fontSize=20, leading=24, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=base, fontName=FONT_B, fontSize=13, leading=17, spaceBefore=12,
                             spaceAfter=6, textColor=colors.HexColor(P["accent"])),
        "h3": ParagraphStyle("h3", parent=base, fontName=FONT_B, fontSize=10, leading=13, spaceBefore=6),
        "note": ParagraphStyle("note", parent=base, fontSize=8, leading=11, textColor=C_MUTED, leftIndent=6),
        "cell": ParagraphStyle("cell", parent=base, fontSize=8, leading=10),
        "cellb": ParagraphStyle("cellb", parent=base, fontSize=8, leading=10, fontName=FONT_B),
    }


def _p(text, style):
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def _table(data, col_widths=None, header=True, zebra=True):
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    cmds = [
        ("FONT", (0, 0), (-1, -1), FONT, 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), C_TEXT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), C_PRIMARY), ("FONT", (0, 0), (-1, 0), FONT_B, 8)]
    if zebra:
        for r in range(1 if header else 0, len(data)):
            if r % 2 == 0:
                cmds.append(("BACKGROUND", (0, r), (-1, r), C_BG))
    t.setStyle(TableStyle(cmds))
    return t


def _kpi_grid(items: list[tuple[str, str, str]], st):
    """items: (label, value, sublabel) laid out 3 per row."""
    cells = []
    for lab, val, sub in items:
        cells.append([_p(lab.upper(), st["small"]), Paragraph(f"<b>{escape(val)}</b>", ParagraphStyle(
            "kv", parent=st["base"], fontSize=15, leading=19)), _p(sub, st["small"])])
    rows = [cells[i:i + 3] for i in range(0, len(cells), 3)]
    for r in rows:
        while len(r) < 3:
            r.append("")
    tbl = Table(rows, colWidths=[57 * mm] * 3)
    tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER), ("INNERGRID", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


def _img(png: bytes | None, width_mm=174):
    if not png:
        return None
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(io.BytesIO(png)).getSize()
    w = width_mm * mm
    return Image(io.BytesIO(png), width=w, height=w * ih / iw)


def _fmt(v, nd=0, prefix="", suffix=""):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "n/a"
    return f"{prefix}{v:,.{nd}f}{suffix}"


# ------------------------------------------------------------------ sections
def _section_summary(ctx: ReportContext, st, out):
    k = ctx.kpis
    cur = ctx.currency
    out.append(_p("Executive summary", st["h2"]))
    bits = [
        f"During {ctx.period_label}, {ctx.scope} consumed {_fmt(k['total_kwh'])} kWh "
        f"({_fmt(k['avg_daily_kwh'])} kWh per day on average).",
        f"Measured electricity cost, calculated from the configured tariff, was {_fmt(k['total_cost'], 0, cur)}.",
        f"Estimated emissions are {_fmt(k['co2_kg'] / 1000, 1)} t CO₂e using a factor of {ctx.emission_factor} kg/kWh.",
    ]
    if ctx.forecast is not None and len(ctx.forecast):
        nxt = ctx.forecast["forecast"].iloc[:24].sum()
        bits.append(f"The {ctx.forecast_model} model predicts {_fmt(nxt)} kWh for the next 24 hours.")
    if ctx.rec_totals and ctx.rec_totals["count"]:
        n = ctx.rec_totals["count"]
        bits.append(f"{n} recommendation{'s' if n != 1 else ''} generated. Quantified annual saving opportunity: "
                    f"{_fmt(ctx.rec_totals['kwh_year'])} kWh and {_fmt(ctx.rec_totals['cost_year'], 0, cur)} "
                    "(estimates based on stated assumptions; some items are informational only).")
    if ctx.anomalies is not None:
        n_high = int((ctx.anomalies["severity"] == "High").sum()) if len(ctx.anomalies) else 0
        bits.append(f"{len(ctx.anomalies)} statistical anomalies were detected, {n_high} of high severity "
                    "(not confirmed faults).")
    for b in bits:
        out.append(_p("• " + b, st["base"]))
    out.append(Spacer(1, 6))
    items = [
        ("Total energy", f"{_fmt(k['total_kwh'] / 1000, 1)} MWh", ctx.period_label),
        ("Average daily", f"{_fmt(k['avg_daily_kwh'])} kWh", "complete days"),
        ("Measured cost", _fmt(k["total_cost"], 0, cur), "tariff × measured kWh"),
        ("Peak hour", f"{_fmt(k['peak_kwh'], 1)} kWh", f"{k['peak_ts']:%Y-%m-%d %H:%M}"),
        ("CO₂e estimate", f"{_fmt(k['co2_kg'] / 1000, 1)} t", f"{ctx.emission_factor} kg/kWh"),
        ("Data span", f"{_fmt(k['days'], 0)} days", "with valid readings"),
    ]
    out.append(_kpi_grid(items, st))


def _section_consumption(ctx, st, out):
    out.append(_p("Energy consumption statistics", st["h2"]))
    e = ctx.frame["energy_kwh"].dropna()
    daily = e.resample("D").agg(["sum", "count"])
    daily = daily[daily["count"] >= 23]["sum"]
    rows = [["Statistic", "Value"],
            ["Total energy (kWh)", _fmt(e.sum())], ["Mean hourly load (kWh)", _fmt(e.mean(), 2)],
            ["Median hourly load (kWh)", _fmt(e.median(), 2)], ["Maximum hourly load (kWh)", _fmt(e.max(), 2)],
            ["10th percentile (baseload proxy, kWh/h)", _fmt(e.quantile(0.1), 2)]]
    if len(daily):
        rows += [["Highest daily total (kWh)", f"{_fmt(daily.max())} on {daily.idxmax():%Y-%m-%d}"],
                 ["Lowest daily total (kWh)", f"{_fmt(daily.min())} on {daily.idxmin():%Y-%m-%d}"]]
    rows.append(["Load factor (mean / peak)", _fmt(e.mean() / e.max(), 2)])
    out.append(_table(rows, [100 * mm, 74 * mm]))
    out.append(Spacer(1, 8))
    for png, cap in ((chart_daily(ctx.frame), "Daily electricity consumption"),
                     (chart_hourly_profile(ctx.frame), "Average hourly profile: weekday vs weekend")):
        im = _img(png)
        if im:
            out.append(KeepTogether([_p(cap, st["h3"]), im, Spacer(1, 4)]))


def _section_forecast(ctx, st, out):
    out.append(_p("Forecast analysis", st["h2"]))
    if ctx.forecast is None or ctx.forecast.empty:
        out.append(_p("No forecast is included: forecasting models have not been trained for this selection.", st["base"]))
        return
    fc = ctx.forecast
    out.append(_p(f"Model used: {ctx.forecast_model}. The forecast starts {fc.index[0]:%Y-%m-%d %H:%M} and covers "
                  f"{len(fc)} hours; it is generated recursively from the most recent measured data.", st["base"]))
    pk = ctx.forecast_peaks or {}
    items = [
        ("Forecast energy", f"{_fmt(fc['forecast'].sum())} kWh", f"{len(fc) / 24:.0f} days"),
        ("Peak hour", f"{_fmt(pk.get('peak_hour_kwh'), 1)} kWh", f"{pk['peak_hour_ts']:%a %d %b %H:%M}" if pk else ""),
        ("Peak day", f"{_fmt(pk.get('peak_day_kwh'))} kWh", f"{pk['peak_day']:%a %d %b}" if pk else ""),
    ]
    out.append(_kpi_grid(items, st))
    out.append(Spacer(1, 6))
    im = _img(chart_forecast(ctx.frame, fc))
    if im:
        out.append(im)
    if ctx.interval_note:
        out.append(_p(ctx.interval_note, st["note"]))
    if ctx.model_table is not None and len(ctx.model_table):
        out.append(_p("Model comparison (untouched test period, 24 h ahead, rolling-origin)", st["h3"]))
        hdr = ["Model", "MAE", "RMSE", "R²", "MAPE %", "Selected"]
        rows = [hdr] + [[r["Model"], f"{r['MAE (kWh)']:.2f}", f"{r['RMSE (kWh)']:.2f}", f"{r['R²']:.3f}",
                         _fmt(r["MAPE (%)"], 1), "yes" if r["Selected"] else ""] for _, r in ctx.model_table.iterrows()]
        out.append(_table(rows, [58 * mm, 24 * mm, 24 * mm, 24 * mm, 24 * mm, 20 * mm]))
        out.append(_p("Models were trained chronologically (70 % train / 15 % validation / 15 % test); the model was "
                      "selected on validation RMSE only. MAPE excludes hours below 5 % of the mean actual load.", st["note"]))
    if ctx.forecast_daily is not None and len(ctx.forecast_daily):
        out.append(_p("Daily forecast", st["h3"]))
        rows = [["Date", "Forecast (kWh)", "Lower", "Upper"]]
        for ts, r in ctx.forecast_daily.head(14).iterrows():
            rows.append([f"{ts:%a %Y-%m-%d}", _fmt(r["forecast"]), _fmt(r["lower"]), _fmt(r["upper"])])
        out.append(_table(rows, [50 * mm, 40 * mm, 40 * mm, 40 * mm]))


def _section_financial(ctx, st, out):
    cur = ctx.currency
    out.append(_p("Financial analysis", st["h2"]))
    out.append(_p(f"Tariff: {ctx.tariff_text}. Measured cost = measured kWh × tariff; it excludes demand charges, "
                  "taxes and fixed fees. Anything labelled 'estimated' is extrapolated or forecast-based.", st["base"]))
    cs = ctx.cost_summary or {}
    items = [
        ("Measured cost (period)", _fmt(cs.get("cost"), 0, cur), "measured"),
        ("Avg daily cost", _fmt(cs.get("avg_daily_cost"), 2, cur), "measured"),
        ("Annualised cost", _fmt(cs.get("annualised_cost"), 0, cur), cs.get("annual_basis", "estimated")),
        ("Effective rate", _fmt(cs.get("effective_rate"), 3, cur, "/kWh"), "cost ÷ kWh"),
        ("Cost per m² / year", _fmt(cs.get("cost_per_m2_year"), 2, cur), cs.get("annual_basis", "estimated")),
        ("Cost per occupant / year", _fmt(cs.get("cost_per_occupant_year"), 0, cur), cs.get("annual_basis", "estimated")),
    ]
    out.append(_kpi_grid(items, st))
    out.append(Spacer(1, 6))
    if ctx.budget and ctx.budget.get("has_budget"):
        b = ctx.budget
        out.append(_p(f"Budget check ({b['month']}): spent {_fmt(b['spent'], 0, cur)} of {_fmt(b['budget'], 0, cur)} "
                      f"({b['used_pct']:.0f} %). Projected month-end: {_fmt(b['projected'], 0, cur)} "
                      f"({b['basis']}).", st["base"]))
    im = _img(chart_monthly(ctx.monthly, cur))
    if im:
        out.append(KeepTogether([_p("Monthly electricity cost (dark = complete month)", st["h3"]), im]))
    if ctx.monthly is not None and len(ctx.monthly):
        rows = [["Month", "kWh", f"Cost ({cur})", "Complete"]] + [
            [str(r["month"]), _fmt(r["kwh"]), _fmt(r["cost"], 0), "yes" if r["complete"] else "partial"]
            for _, r in ctx.monthly.tail(13).iterrows()]
        out.append(_table(rows, [40 * mm, 45 * mm, 45 * mm, 30 * mm]))


def _section_anomalies(ctx, st, out):
    out.append(_p("Anomaly findings", st["h2"]))
    out.append(_p("Detected with a robust seasonal baseline plus Isolation Forest. These are statistical anomalies, "
                  "not confirmed equipment faults.", st["base"]))
    a = ctx.anomalies
    if a is None or a.empty:
        out.append(_p("No anomalies were detected in this period.", st["base"]))
        return
    sev = a["severity"].value_counts()
    out.append(_p(f"{len(a)} findings — High: {sev.get('High', 0)}, Medium: {sev.get('Medium', 0)}, "
                  f"Low: {sev.get('Low', 0)}.", st["base"]))
    order = {"High": 0, "Medium": 1, "Low": 2}
    top = a.assign(_o=a["severity"].map(order)).sort_values(["_o", "start"], ascending=[True, False]).head(12)
    rows = [["When", "Type", "Actual kWh", "Expected range", "Dev %", "Severity"]]
    for _, r in top.iterrows():
        rows.append([f"{r['start']:%Y-%m-%d %H:%M}", Paragraph(escape(r["type"]), st["cell"]), _fmt(r["value_kwh"], 1),
                     f"{r['expected_low']:.0f}–{r['expected_high']:.0f}", _fmt(r["deviation_pct"], 0), r["severity"]])
    out.append(_table(rows, [34 * mm, 48 * mm, 22 * mm, 30 * mm, 16 * mm, 24 * mm]))


def _section_recs(ctx, st, out):
    cur = ctx.currency
    out.append(_p("Recommendations", st["h2"]))
    if not ctx.recommendations:
        out.append(_p("No recommendations were triggered: the data shows no clear savings pattern, or there is "
                      "less than 28 days of data.", st["base"]))
        return
    t = ctx.rec_totals or {}
    out.append(_p(f"Estimated annual opportunity (non-overlapping items): {_fmt(t.get('kwh_year'))} kWh, "
                  f"{_fmt(t.get('cost_year'), 0, cur)}, {_fmt(t.get('co2_year_kg', 0) / 1000, 1)} t CO₂e. "
                  "Figures are estimates derived from measured data and editable assumptions — not guarantees.", st["base"]))
    for r in ctx.recommendations:
        block = [
            _p(f"[{r.priority}] {r.title}  ({r.building})", st["h3"]),
            _p("Problem: " + r.problem, st["base"]),
            _p("Supporting data: " + " ".join(r.evidence), st["small"]),
            _p("Action: " + r.action, st["base"]),
            _p(f"Estimated saving: {_fmt(r.kwh_year)} kWh/yr · {_fmt(r.cost_year, 0, cur)}/yr · "
               f"{_fmt(r.co2_year_kg / 1000, 2)} t CO₂e/yr", st["cellb"]),
            _p("Basis: " + r.basis, st["note"]), Spacer(1, 4)]
        out.append(KeepTogether(block))


def _section_sustainability(ctx, st, out):
    out.append(_p("Sustainability indicators", st["h2"]))
    s = ctx.sustainability or {}
    out.append(_p(f"Emission factor: {ctx.emission_factor} kg CO₂e/kWh ({ctx.emission_source}). "
                  "CO₂e = measured kWh × factor.", st["base"]))
    items = [
        ("Period emissions", f"{_fmt(ctx.kpis['co2_kg'] / 1000, 1)} t", "measured kWh × factor"),
        ("Annual footprint", f"{_fmt(s.get('annual_co2_kg', np.nan) / 1000, 1)} t", s.get("annual_basis", "")),
        ("Potential reduction", f"{_fmt(s.get('potential_kg', np.nan) / 1000, 1)} t/yr", "from recommendations"),
        ("Load factor", _fmt(s.get("load_factor"), 2), "mean ÷ peak"),
        ("kWh per m² / year", _fmt(s.get("kwh_per_m2_year"), 0), "if area is set"),
        ("kg CO₂e per m² / year", _fmt(s.get("co2_per_m2_year"), 1), "if area is set"),
    ]
    out.append(_kpi_grid(items, st))
    out.append(Spacer(1, 6))
    im = _img(chart_emissions(ctx.frame, ctx.emission_factor))
    if im:
        out.append(KeepTogether([_p("Monthly emissions", st["h3"]), im]))


def _section_comparison(ctx, st, out):
    out.append(_p("Building comparison", st["h2"]))
    c = ctx.comparison
    if c is None or c.empty:
        out.append(_p("No comparison available.", st["base"]))
        return
    im = _img(chart_comparison(c))
    if im:
        out.append(im)
    cols = ["Building", "Category", "Energy (kWh)", "Cost", "kWh/m²/yr", "Cost/m²/yr", "CO₂ (t)"]
    rows = [cols] + [[r["Building"], r["Category"], _fmt(r["Energy (kWh)"]), _fmt(r["Cost"], 0),
                      _fmt(r["kWh/m²/yr"], 0), _fmt(r["Cost/m²/yr"], 1), _fmt(r["CO₂ (t)"], 1)] for _, r in c.iterrows()]
    out.append(_table(rows, [38 * mm, 24 * mm, 26 * mm, 22 * mm, 22 * mm, 22 * mm, 20 * mm]))


SECTION_FUNCS = {
    "summary": _section_summary, "consumption": _section_consumption, "forecast": _section_forecast,
    "financial": _section_financial, "anomalies": _section_anomalies, "recommendations": _section_recs,
    "sustainability": _section_sustainability, "comparison": _section_comparison,
}


def build_pdf(ctx: ReportContext) -> bytes:
    """Render the report to PDF bytes."""
    st = _styles()
    buf = io.BytesIO()

    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(C_ACCENT)
        canvas.rect(0, A4[1] - 8 * mm, A4[0], 8 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont(FONT_B, 8)
        canvas.drawString(18 * mm, A4[1] - 5.4 * mm, "ECOCAST AI")
        canvas.setFont(FONT, 8)
        canvas.drawRightString(A4[0] - 18 * mm, A4[1] - 5.4 * mm, ctx.title)
        canvas.setFillColor(C_MUTED)
        canvas.drawString(18 * mm, 10 * mm, f"Generated {datetime.now():%Y-%m-%d %H:%M} · {ctx.dataset_name}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm,
                            bottomMargin=18 * mm, title=ctx.title, author="ECOCAST AI")
    out: list[Any] = [_p(ctx.title, st["h1"]),
                      _p(f"{ctx.scope} · {ctx.period_label}", st["base"])]
    if ctx.is_synthetic:
        warn = Table([[_p("DEMO DATA: this report was generated from synthetic sample data, not real measurements.",
                          st["cellb"])]], colWidths=[174 * mm])
        warn.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFE9B8")),
                                  ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(P["medium"])),
                                  ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        out += [Spacer(1, 6), warn]
    for key in ctx.sections:
        fn = SECTION_FUNCS.get(key)
        if fn:
            fn(ctx, st, out)
    out += [Spacer(1, 12), _p("Method notes: forecasts and savings are model estimates; measured values come from the "
                              "loaded meter data; costs apply the configured tariff only. See the project README for "
                              "limitations.", st["note"])]
    doc.build(out, onFirstPage=decorate, onLaterPages=decorate)
    return buf.getvalue()


# ------------------------------------------------------------------ CSV
def analytics_csv(frame: pd.DataFrame, level: str = "daily") -> bytes:
    f = frame.dropna(subset=["energy_kwh"])
    if level == "hourly":
        out = f[["energy_kwh", "cost"]].reset_index()
    else:
        rule = {"daily": "D", "weekly": "W-SUN", "monthly": "MS"}[level]
        out = f[["energy_kwh", "cost"]].resample(rule).sum().reset_index()
    out.columns = ["period_start", "energy_kwh", "cost_measured"]
    return out.round({"energy_kwh": 4, "cost_measured": 4}).to_csv(index=False).encode("utf-8")


def forecast_csv(fc: pd.DataFrame) -> bytes:
    out = fc.reset_index().rename(columns={"timestamp": "timestamp", "forecast": "forecast_kwh",
                                           "lower": "lower_kwh", "upper": "upper_kwh"})
    return out.round({"forecast_kwh": 4, "lower_kwh": 4, "upper_kwh": 4}).to_csv(index=False).encode("utf-8")


def comparison_csv(comp: pd.DataFrame) -> bytes:
    return comp.round(4).to_csv(index=False).encode("utf-8")
