"""Reports & Export."""
from __future__ import annotations

import calendar

import pandas as pd
import streamlit as st

from src import forecasting as fcm
from src import report_generator as rg
from src import services as sv
from src import ui

ALL_SECTIONS = {
    "summary": "Executive summary", "consumption": "Energy consumption statistics", "forecast": "Forecast analysis",
    "financial": "Financial analysis", "anomalies": "Anomaly findings", "recommendations": "Recommendations",
    "sustainability": "Sustainability indicators", "comparison": "Building comparison",
}
KINDS = ["Monthly energy report (PDF)", "Annual report (PDF)", "Forecast report (PDF)", "Building comparison (PDF + CSV)", "Data exports (CSV)"]


def _store(key: str, data: bytes, filename: str, mime: str) -> None:
    st.session_state.setdefault("_reports", {})[key] = (data, filename, mime)


def _download(key: str, label: str = "Download") -> None:
    item = st.session_state.get("_reports", {}).get(key)
    if item:
        data, fn, mime = item
        st.success(f"Report ready: **{fn}** ({len(data) / 1024:,.0f} KB)")
        st.download_button(f"{label} — {fn}", data, fn, mime, key=f"dl_{key}", type="primary")


def _month_options(frame: pd.DataFrame) -> list[pd.Period]:
    e = frame["energy_kwh"].dropna()
    if e.empty:
        return []
    g = e.groupby(e.index.to_period("M")).size()
    ok = [p for p, n in g.items() if n >= 0.5 * 24 * p.days_in_month]
    return sorted(ok, reverse=True)


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("Reports & Export", f"{ctx.scope} · professional PDF reports and CSV exports")
    ui.demo_banner(ctx.ds)
    full = ctx.full
    if full["energy_kwh"].notna().sum() == 0:
        ui.empty_state("No data", "Load a dataset first.")
        return

    kind = st.radio("Report type", KINDS, horizontal=True, key="rp_kind", label_visibility="collapsed")
    st.write("")
    slug = ctx.scope.replace(" ", "_")
    A = None

    def make(title, start, end, label, sections, **kw):
        anomalies = ui.get_anomalies(ctx) if "anomalies" in sections or "recommendations" in sections else None
        return sv.build_report_context(title=title, ds=ctx.ds, dfc=ctx.dfc, buildings=ctx.buildings, settings=ctx.settings, scope=ctx.scope,
                                       start=start, end=end, period_label=label, sections=tuple(sections), anomalies=anomalies, **kw)

    # ----------------------------------------------------------- monthly
    if kind.startswith("Monthly"):
        months = _month_options(full)
        with ui.card("rp_m", "Monthly energy report", "Executive summary, consumption, forecast, cost, anomalies, recommendations, carbon"):
            if not months:
                st.info("No month with enough data.")
            else:
                c1, c2 = st.columns([1, 3])
                m = c1.selectbox("Month", months, format_func=lambda p: f"{calendar.month_name[p.month]} {p.year}", key="rp_month")
                default = [k for k in ALL_SECTIONS if k not in ("comparison",)]
                secs = c2.multiselect("Sections", list(ALL_SECTIONS), default=default, format_func=ALL_SECTIONS.get, key="rp_m_secs")
                bundle = ui.get_bundle(ctx) if "forecast" in secs else None
                if "forecast" in secs and bundle is None:
                    st.caption("⚠ Forecast section will be skipped: no trained models for this selection (train them on the AI Energy Forecast page).")
                if st.button("Generate monthly report", type="primary", key="rp_m_go"):
                    with st.spinner("Building PDF…"):
                        try:
                            ctx_r = make(f"Monthly Energy Report — {calendar.month_name[m.month]} {m.year}", m.start_time, m.end_time,
                                         f"{calendar.month_name[m.month]} {m.year}", secs, bundle=bundle, horizon_hours=168)
                            _store("monthly", rg.build_pdf(ctx_r), f"ecocast_monthly_{slug}_{m}.pdf", "application/pdf")
                        except Exception as exc:
                            st.error(f"Could not build the report: {exc}")
                _download("monthly")

    # ------------------------------------------------------------ annual
    elif kind.startswith("Annual"):
        e = full["energy_kwh"].dropna()
        years = sorted({d.year for d in e.index}, reverse=True)
        with ui.card("rp_a", "Annual report", "Full year, or the latest 12 months of data"):
            c1, c2 = st.columns([1, 3])
            opts = ["Latest 12 months"] + [str(y) for y in years]
            choice = c1.selectbox("Period", opts, key="rp_year")
            default = [k for k in ALL_SECTIONS if k != "comparison"]
            secs = c2.multiselect("Sections", list(ALL_SECTIONS), default=default, format_func=ALL_SECTIONS.get, key="rp_a_secs")
            if choice == "Latest 12 months":
                end = pd.Timestamp(e.index.max().date()); start = max(end - pd.Timedelta(days=364), pd.Timestamp(e.index.min().date()))
                label = f"{start:%d %b %Y} – {end:%d %b %Y}"
            else:
                y = int(choice); start, end = pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31); label = f"Calendar year {y}"
            days = (sv.filter_range(full, start, end)["energy_kwh"].notna().sum()) / 24
            if days < 300:
                st.warning(f"This period contains {days:.0f} days of data, so annual figures are labelled as estimated extrapolations.")
            bundle = ui.get_bundle(ctx) if "forecast" in secs else None
            if st.button("Generate annual report", type="primary", key="rp_a_go"):
                with st.spinner("Building PDF…"):
                    try:
                        ctx_r = make(f"Annual Energy Report — {label}", start, end, label, secs, bundle=bundle, horizon_hours=168)
                        _store("annual", rg.build_pdf(ctx_r), f"ecocast_annual_{slug}_{choice.replace(' ', '_')}.pdf", "application/pdf")
                    except Exception as exc:
                        st.error(f"Could not build the report: {exc}")
            _download("annual")

    # ---------------------------------------------------------- forecast
    elif kind.startswith("Forecast"):
        bundle = ui.get_bundle(ctx)
        with ui.card("rp_f", "Forecast report", "Predicted demand, peaks, intervals, model comparison and projected cost"):
            if bundle is None:
                ui.train_cta(ctx, "rp", "A forecast report needs trained models.")
            else:
                c1, c2, c3 = st.columns(3)
                hz = c1.selectbox("Horizon", list(fcm.HORIZON_OPTIONS), index=1, key="rp_f_hz")
                mdl = c2.selectbox("Model", ["Best model"] + bundle.model_names, key="rp_f_model")
                if st.button("Generate forecast report", type="primary", key="rp_f_go"):
                    with st.spinner("Building PDF…"):
                        try:
                            secs = ["summary", "forecast", "financial", "sustainability"]
                            ctx_r = sv.build_report_context(
                                title="Forecast Report", ds=ctx.ds, dfc=ctx.dfc, buildings=ctx.buildings, settings=ctx.settings, scope=ctx.scope,
                                start=ctx.full.index.max() - pd.Timedelta(days=90), end=ctx.full.index.max(),
                                period_label=f"Last 90 days of data + {hz.lower()}", sections=tuple(secs), bundle=bundle,
                                model_name=None if mdl == "Best model" else mdl, horizon_hours=fcm.HORIZON_OPTIONS[hz], anomalies=None)
                            _store("forecast", rg.build_pdf(ctx_r), f"ecocast_forecast_{slug}.pdf", "application/pdf")
                        except Exception as exc:
                            st.error(f"Could not build the report: {exc}")
                _download("forecast")

    # --------------------------------------------------------- comparison
    elif kind.startswith("Building"):
        with ui.card("rp_c", "Building comparison", f"Uses the sidebar date range: {ctx.period_label}"):
            comp = sv.building_comparison(sv.filter_range(ctx.dfc, ctx.start, ctx.end), ctx.buildings, ctx.settings)
            if len(comp) < 2:
                ui.empty_state("Needs at least two buildings with data", "The active dataset has fewer than two buildings in this range.")
            else:
                st.dataframe(comp, hide_index=True, width="stretch")
                c1, c2, _ = st.columns([1, 1, 2])
                c1.download_button("Download CSV", rg.comparison_csv(comp), "building_comparison.csv", "text/csv", key="rp_c_csv", width="stretch")
                if c2.button("Generate PDF", type="primary", key="rp_c_go", width="stretch"):
                    with st.spinner("Building PDF…"):
                        try:
                            ctx_r = sv.build_report_context(title="Building Comparison Report", ds=ctx.ds, dfc=ctx.dfc, buildings=ctx.buildings,
                                                            settings=ctx.settings, scope=sv.ALL, start=ctx.start, end=ctx.end, period_label=ctx.period_label,
                                                            sections=("summary", "comparison", "sustainability"), anomalies=None)
                            _store("compare", rg.build_pdf(ctx_r), "ecocast_building_comparison.pdf", "application/pdf")
                        except Exception as exc:
                            st.error(f"Could not build the report: {exc}")
                _download("compare")

    # ------------------------------------------------------------- exports
    else:
        with ui.card("rp_x", "Data exports", f"{ctx.scope} · {ctx.period_label}"):
            level = st.radio("Resolution", ["hourly", "daily", "weekly", "monthly"], index=1, horizontal=True, key="rp_x_level")
            data = rg.analytics_csv(ctx.frame, level)
            st.download_button(f"Download {level} analytics (CSV)", data, f"analytics_{slug}_{level}.csv", "text/csv", key="rp_x_dl", type="primary")
            st.caption("Columns: period start, energy (kWh), measured cost (tariff × kWh).")
            st.divider()
            an = ui.get_anomalies(ctx)
            if len(an):
                st.download_button("Download anomalies (CSV)", an.to_csv(index=False).encode(), "anomalies.csv", "text/csv", key="rp_x_an")
            bundle = ui.get_bundle(ctx)
            if bundle is not None:
                fc = fcm.forecast_future(bundle, sv.energy_series(ctx.dfc, ctx.scope), None, 168)
                st.download_button("Download 7-day forecast (CSV)", rg.forecast_csv(fc), f"forecast_{slug}.csv", "text/csv", key="rp_x_fc")
