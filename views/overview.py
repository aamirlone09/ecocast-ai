"""Overview dashboard."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import charts, ui
from src import forecasting as fcm
from src import recommendation_engine as rec
from src import services as sv


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("Overview", f"{ctx.scope} · {ctx.period_label}")
    ui.demo_banner(ctx.ds)
    if not ui.require_data(ctx):
        return
    s = ctx.settings
    k = sv.kpis(ctx.frame, s)
    bundle = ui.get_bundle(ctx)

    # ------------------------------------------------------------- KPI cards
    val, unit = ui.short_energy(k["total_kwh"])
    cards = [
        ui.kpi_card("Total energy", val, unit, f"{k['days']:,.0f} days of data", "Measured", "bolt"),
        ui.kpi_card("Avg daily consumption", ui.fmt(k["avg_daily_kwh"]), "kWh", "complete days only", "Measured", "calendar_month"),
    ]
    if bundle is not None:
        try:
            nxt = fcm.forecast_future(bundle, sv.energy_series(ctx.dfc, ctx.scope), None, 24)
            cards.append(ui.kpi_card("Predicted next-day", ui.fmt(nxt["forecast"].sum()), "kWh",
                                     f"{nxt.index[0]:%a %d %b %Y} · {bundle.best_model}", "Estimated", "auto_awesome"))
        except Exception as exc:  # pragma: no cover
            cards.append(ui.kpi_card("Predicted next-day", "n/a", "", str(exc)[:60]))
    else:
        cards.append(ui.kpi_card("Predicted next-day", "—", "", "Train models to enable (see below)", None, "auto_awesome"))
    mc = k["monthly_cost"]
    cards.append(ui.kpi_card("Monthly electricity cost", ui.fmt(mc, 0, ctx.currency), "",
                             f"{k['monthly_label']}" + ("" if k["monthly_complete"] else " (partial)"),
                             "Measured" if k["monthly_complete"] else "Estimated", "payments"))
    recs = ui.get_recs(ctx)
    tot = rec.totals(recs)
    cards.append(ui.kpi_card("Savings opportunity", ui.fmt(tot["cost_year"], 0, ctx.currency), "/ year",
                             f"≈ {ui.fmt(tot['kwh_year'])} kWh · {tot['count']} recommendations", "Estimated", "lightbulb"))
    cards.append(ui.kpi_card("Carbon emissions", ui.fmt(k["co2_kg"] / 1000, 1), "t CO₂e",
                             f"{s['emission_factor']} kg/kWh factor", "Estimated", "eco"))
    ui.kpi_row(cards, 3)
    st.write("")

    # ------------------------------------------------------------- charts
    c1, c2 = st.columns([2, 1])
    with c1, ui.card("daily", "Daily electricity consumption", "Bars = daily total · line = 7-day average"):
        ui.show(charts.daily_line(ctx.frame), key="ov_daily", height=300)
    with c2, ui.card("dist", "Consumption distribution", "How many hours at each load level"):
        ui.show(charts.distribution(ctx.frame), key="ov_dist", height=300)

    c1, c2 = st.columns(2)
    with c1, ui.card("hourly", "Hourly consumption pattern", "Average load by hour of day"):
        ui.show(charts.hourly_profile(ctx.frame), key="ov_hourly", height=300)
    with c2, ui.card("monthly", "Monthly energy trend", "Dark = complete month · light = partial month"):
        ui.show(charts.monthly_bars(ctx.frame), key="ov_month", height=300)

    c1, c2 = st.columns(2)
    with c1, ui.card("weekly", "Weekly consumption comparison", "Darker = above the average week, lighter = below"):
        ui.show(charts.weekly_bars(ctx.frame), key="ov_week", height=300)
    with c2, ui.card("peak", "Peak demand periods", "Average kWh by weekday and hour"):
        ui.show(charts.heatmap_how(ctx.frame), key="ov_heat", height=300)

    with ui.card("avp", "Actual vs predicted demand",
                 "Out-of-sample back-test: 24-hour-ahead forecasts on the untouched test period"):
        if bundle is None:
            st.markdown('<p class="eco-note">Forecasting models are not trained yet for this selection.</p>', unsafe_allow_html=True)
            if st.button("Train forecasting models", type="primary", key="ov_train"):
                if ui.train_models(ctx) is not None:
                    st.rerun()
        else:
            bt = bundle.backtest[bundle.backtest["split"] == "test"]
            if bt.empty:
                st.info("No test-period back-test is available for this selection.")
            else:
                days = st.slider("Days to display (latest test days)", 3, 30, 10, key="ov_days")
                last = bt.index.max()
                view = bt[bt.index > last - pd.Timedelta(days=days)]
                ui.show(charts.actual_vs_pred(view, bundle.best_model), key="ov_avp", height=320)
                m = bundle.results["metrics"][bundle.best_model]["test"]["day_ahead"]
                st.caption(f"{bundle.best_model} on the test period: MAE {m['mae']:.2f} kWh · RMSE {m['rmse']:.2f} kWh · "
                           f"R² {m['r2']:.3f} · MAPE {ui.fmt(m['mape'], 1)} %")
