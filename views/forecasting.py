"""AI Energy Forecast: future demand, back-tests and model comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import PALETTE as P
from src import charts, ui
from src import feature_engineering as fe
from src import financial_engine as fin
from src import forecasting as fcm
from src import model_training as mt
from src import report_generator as rg
from src import services as sv

BEST = "Best model (auto-selected)"


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("AI Energy Forecast", f"{ctx.scope} · machine-learning demand prediction")
    ui.demo_banner(ctx.ds)
    series = sv.energy_series(ctx.dfc, ctx.scope)
    bundle = ui.get_bundle(ctx)

    if bundle is None:
        ui.train_cta(ctx, "fc", "Train five models (baseline, linear regression, decision tree, random forest, "
                     "gradient boosting) on this selection's history.")
        with st.expander("What happens when I click train?"):
            st.markdown(
                "- The hourly history is split **chronologically**: 70 % training, 15 % validation, 15 % test.\n"
                "- Features use only *past* information (lags, rolling means, calendar) — no leakage.\n"
                "- Each model is scored with rolling 7-day-ahead forecasts on validation and test data.\n"
                "- The best model is chosen on **validation** error only; test scores stay untouched.\n"
                "- Models are saved with Joblib in the `models/` folder.")
        return

    names = bundle.model_names
    r = bundle.results

    top = st.columns([2, 2, 1.4])
    model_choice = top[0].selectbox("Model", [BEST] + names, key="fc_model",
                                    help="'Best' is the model with the lowest validation RMSE.")
    horizon_label = top[1].segmented_control("Forecast horizon", list(fcm.HORIZON_OPTIONS), default="Next 7 days",
                                             key="fc_horizon") or "Next 7 days"
    with top[2]:
        st.write("")
        if st.button("Retrain models", key="fc_retrain", width="stretch", help="Re-fit all models on the current data."):
            if ui.train_models(ctx) is not None:
                st.rerun()
    model = bundle.best_model if model_choice == BEST else model_choice
    H = fcm.HORIZON_OPTIONS[horizon_label]
    fc = fcm.forecast_future(bundle, series, model, H)

    tab_fc, tab_avp, tab_cmp, tab_method = st.tabs(["Forecast", "Actual vs predicted", "Model comparison", "Method & limits"])

    # =============================================================== forecast
    with tab_fc:
        gran_opts = {24: ["Hourly"], 168: ["Hourly", "Daily"], 720: ["Daily", "Weekly"]}[H]
        gran = st.segmented_control("View", gran_opts, default=gran_opts[0], key=f"fc_gran_{H}") or gran_opts[0]
        peaks = fcm.peak_summary(fc)
        how = fin.blended_rate_by_hour_of_week(ctx.full)
        est = fin.projected_cost(fc["forecast"], how)
        cards = [
            ui.kpi_card("Predicted consumption", *ui.short_energy(peaks["total_kwh"]), f"{horizon_label.lower()} · {model}", "Estimated", "bolt"),
            ui.kpi_card("Projected electricity cost", ui.fmt(est["cost"].sum(), 0, ctx.currency), "", "forecast kWh × recent blended tariff", "Estimated", "payments"),
            ui.kpi_card("Peak hour", ui.fmt(peaks["peak_hour_kwh"], 1), "kWh", f"{peaks['peak_hour_ts']:%a %d %b, %H:%M}", "Estimated", "trending_up"),
            ui.kpi_card("Peak day", ui.fmt(peaks["peak_day_kwh"]), "kWh", f"{peaks['peak_day']:%A %d %b}", "Estimated", "calendar_month"),
        ]
        ui.kpi_row(cards, 4 if st.session_state.get("_wide", True) else 2)
        st.write("")

        hist_days = {24: 4, 168: 10, 720: 30}[H]
        hist = series.dropna()
        hist = hist[hist.index > fc.index[0] - pd.Timedelta(days=hist_days)]
        resample = {"Hourly": None, "Daily": "D", "Weekly": "W-MON"}[gran]
        if gran == "Weekly":
            blocks = fcm.weekly_forecast(fc)
            fig = go.Figure(go.Bar(x=blocks["week_start"], y=blocks["forecast"], marker_color=P["accent"],
                                   hovertemplate="Week from %{x|%d %b}<br><b>%{y:,.0f}</b> kWh<extra></extra>"))
            fig.update_layout(yaxis_title="Forecast kWh per 7-day block")
            title = "Weekly demand forecast (7-day blocks)"
        else:
            fig = charts.forecast_chart(hist, fc, y_label="kWh per hour" if gran == "Hourly" else "kWh per day", resample=resample)
            title = f"{gran} demand forecast"
        with ui.card("fcchart", title, "Grey = recent measured data · green = forecast · band = 90 % prediction interval"):
            ui.show(fig, key="fc_main", height=380)
        iv = (r.get("intervals") or {}).get(model)
        if iv:
            cov = iv["coverage_test"]["hourly"]
            st.caption(f"Prediction intervals are empirical residual ranges from {iv['n_origins_validation']} validation back-tests "
                       f"(observed coverage on the test period: {cov:.0%} against a {iv['level']:.0%} target). "
                       "They are shown for the first 7 days only — the horizon the models were validated on — and do not "
                       "include uncertainty from weather or unusual events." if cov is not None else "")
        else:
            st.caption("Prediction intervals are not shown: too few validation windows to justify them statistically.")
        if H > 168:
            st.warning("Beyond 7 days the forecast is recursive (each hour uses earlier predictions), so errors accumulate "
                       "and no accuracy was validated at this range. Treat 30-day values as indicative trends.")

        c1, c2 = st.columns(2)
        with c1, ui.card("fcdaily", "Daily forecast"):
            dd = fcm.daily_forecast(fc, bundle, model)
            tbl = dd.reset_index().rename(columns={"timestamp": "Date", "forecast": "Forecast (kWh)", "lower": "Lower (kWh)", "upper": "Upper (kWh)"})
            tbl["Date"] = tbl["Date"].dt.strftime("%a %d %b %Y")
            st.dataframe(tbl.drop(columns="lead_day"), hide_index=True, width="stretch", height=300,
                         column_config={c: st.column_config.NumberColumn(format="%.0f") for c in ["Forecast (kWh)", "Lower (kWh)", "Upper (kWh)"]})
        with c2, ui.card("fcpeaks", "Peak demand identification", f"Typical daily peak around {peaks['typical_peak_hour']:02d}:00"):
            top5 = peaks["top_hours"].reset_index()
            top5.columns = ["When", "kWh"]
            top5["When"] = top5["When"].dt.strftime("%a %d %b, %H:%M")
            st.markdown("**Five highest forecast hours**")
            st.dataframe(top5, hide_index=True, width="stretch", column_config={"kWh": st.column_config.NumberColumn(format="%.1f")})
            wk = fc["forecast"].groupby(fc.index.day_of_week).mean()
            if len(wk) > 1:
                names_d = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
                fig = go.Figure(go.Bar(x=[names_d[i] for i in wk.index], y=wk.values, marker_color=P["secondary"]))
                ui.show(fig, key="fc_wk", height=170, y_title="avg kWh/h")
        dl_cols = st.columns([1, 1, 3])
        dl_cols[0].download_button("Download forecast CSV", rg.forecast_csv(fc), f"forecast_{ctx.scope.replace(' ', '_')}_{horizon_label.replace(' ', '_')}.csv",
                                   "text/csv", key="fc_dl", width="stretch")

    # ======================================================== actual vs predicted
    with tab_avp:
        bt = bundle.backtest
        c1, c2, c3 = st.columns([1, 2, 2])
        split = c1.radio("Period", ["test", "validation"], horizontal=False, key="fc_split",
                         format_func=lambda x: {"test": "Test (untouched)", "validation": "Validation"}[x])
        compare = c2.multiselect("Models to show", names, default=[model], key="fc_avp_models")
        sub = bt[bt["split"] == split]
        if sub.empty:
            st.info("No back-test data for this period.")
        else:
            lo, hi = sub.index.min().date(), sub.index.max().date()
            days = c3.slider("Window (days)", 3, 30, 10, key="fc_avp_days")
            start_d = st.slider("Start date", lo, hi, lo, key="fc_avp_start") if (hi - lo).days > days else lo
            w_start = pd.Timestamp(start_d)
            w = sub[(sub.index >= w_start) & (sub.index < w_start + pd.Timedelta(days=days))]
            fig = go.Figure()
            fig.add_scatter(x=w.index, y=w["actual"], name="Actual", line=dict(color=P["text"], width=1.8))
            for i, m in enumerate(compare):
                fig.add_scatter(x=w.index, y=w[m], name=m, line=dict(color=ui.SERIES_COLORS[(i + 1) % 6], width=1.8, dash="solid" if i == 0 else "dot"))
            fig.update_layout(hovermode="x unified")
            with ui.card("avp", "Actual vs predicted (24-hour-ahead, rolling origin)",
                         "Every midnight the model forecasts the next day using only earlier data"):
                ui.show(fig, key="fc_avp_chart", height=360, y_title="kWh per hour")
            c1, c2 = st.columns(2)
            with c1, ui.card("scatter", "Prediction accuracy scatter", f"{model} · whole {split} period"):
                s2 = sub.dropna(subset=["actual", model])
                s2 = s2.sample(min(len(s2), 3000), random_state=1)
                lim = [0, float(max(s2["actual"].max(), s2[model].max()))]
                fig = go.Figure()
                fig.add_scatter(x=s2["actual"], y=s2[model], mode="markers", marker=dict(color=P["accent"], size=4, opacity=0.45), name="Hours")
                fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=P["muted"], dash="dash"), name="Perfect")
                ui.show(fig, key="fc_scatter", height=300, x_title="Actual kWh", y_title="Predicted kWh")
            with c2, ui.card("resid", "Error by hour of day", "Mean absolute error"):
                err = (sub["actual"] - sub[model]).abs().groupby(sub.index.hour).mean()
                fig = go.Figure(go.Bar(x=[f"{h:02d}" for h in err.index], y=err.values, marker_color=P["secondary"]))
                ui.show(fig, key="fc_err", height=300, y_title="MAE (kWh)", x_title="Hour")

    # ============================================================ comparison
    with tab_cmp:
        c1, c2 = st.columns(2)
        hz = c1.selectbox("Forecast horizon scored", list(mt.HORIZON_LABELS), index=1, format_func=lambda x: mt.HORIZON_LABELS[x], key="fc_cmp_hz")
        sp = c2.radio("Evaluated on", ["test", "validation"], horizontal=True, key="fc_cmp_split",
                      format_func=lambda x: {"test": "Test set (untouched)", "validation": "Validation set"}[x])
        tbl = fcm.metrics_table(r, sp, hz)
        best_rmse = tbl.loc[tbl["Model"] == r["best_model"], "RMSE (kWh)"].iloc[0]
        base_row = tbl[tbl["Model"] == mt.BASELINE].iloc[0]
        ui.kpi_row([
            ui.kpi_card("Selected model", r["best_model"], "", "lowest validation RMSE (24 h ahead)", None, "military_tech"),
            ui.kpi_card("RMSE", ui.fmt(best_rmse, 2), "kWh", f"{sp} · {mt.HORIZON_LABELS[hz]}", "Measured", "target"),
            ui.kpi_card("Improvement vs baseline", f"{(1 - best_rmse / base_row['RMSE (kWh)']) * 100:+.1f}", "%",
                        "RMSE vs 'same hour last week'", "Measured", "trending_down"),
        ], 3)
        st.write("")
        with ui.card("mtable", "Model comparison table", "★ marks the model selected on the validation set"):
            st.dataframe(tbl, hide_index=True, width="stretch", column_config={
                "MAE (kWh)": st.column_config.NumberColumn(format="%.2f"), "RMSE (kWh)": st.column_config.NumberColumn(format="%.2f"),
                "R²": st.column_config.NumberColumn(format="%.3f"), "MAPE (%)": st.column_config.NumberColumn(format="%.1f"),
                "MAPE coverage": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100,
                                                                 help="Share of hours with non-trivial actual load used for MAPE (near-zero actuals are excluded)."),
                "RMSE vs baseline": st.column_config.NumberColumn(format="%+.1f%%", help="Positive = better than the baseline")})
        c1, c2 = st.columns(2)
        with c1, ui.card("rmsebar", "Error by model", "Lower is better"):
            fig = go.Figure()
            fig.add_bar(x=tbl["Model"], y=tbl["MAE (kWh)"], name="MAE", marker_color=P["secondary"])
            fig.add_bar(x=tbl["Model"], y=tbl["RMSE (kWh)"], name="RMSE", marker_color=P["accent"])
            fig.update_layout(barmode="group")
            ui.show(fig, key="fc_cmp_bar", height=320, y_title="kWh")
        with c2, ui.card("r2bar", "Validation vs test RMSE", "A large gap would signal over-fitting to the validation period"):
            v = fcm.metrics_table(r, "validation", hz)
            fig = go.Figure()
            fig.add_bar(x=v["Model"], y=v["RMSE (kWh)"], name="Validation", marker_color=P["secondary"])
            t = fcm.metrics_table(r, "test", hz)
            fig.add_bar(x=t["Model"], y=t["RMSE (kWh)"], name="Test", marker_color=P["deep"])
            fig.update_layout(barmode="group")
            ui.show(fig, key="fc_cmp_vt", height=320, y_title="RMSE (kWh)")
        imp_models = [m for m in names if m != mt.BASELINE and r["feature_importance"].get(m)]
        with ui.card("imp", "What drives the predictions?", "Feature importance (tree models) or |standardised coefficient| (linear)"):
            pick = st.selectbox("Model", imp_models, index=imp_models.index(model) if model in imp_models else 0, key="fc_imp_model")
            imp = pd.Series(r["feature_importance"][pick]).sort_values().tail(12)
            fig = go.Figure(go.Bar(x=imp.values, y=[fe.FEATURE_LABELS.get(i, i) for i in imp.index], orientation="h", marker_color=P["accent"]))
            ui.show(fig, key="fc_imp", height=360, x_title="Relative importance")
        sp_info = r["split"]
        st.caption(f"Data {sp_info['start'][:10]} → {sp_info['end'][:10]} · training until {sp_info['train_end'][:10]} · validation until "
                   f"{sp_info['val_end'][:10]} · test afterwards · {sp_info['n_origins_validation']} validation and "
                   f"{sp_info['n_origins_test']} test forecast origins · {r['n_training_rows']:,} training rows"
                   + (" · trained in fast mode (fewer trees)" if r.get("fast") else ""))

    # =============================================================== method
    with tab_method:
        st.markdown("""
**Features (all known at forecast time):** hour, weekday, month, weekend flag, sine/cosine encodings of hour/weekday/month,
consumption 1, 2, 3, 24, 48 and 168 hours earlier, and rolling means / standard deviation over the previous 24 h and 7 days.

**No leakage:** features for hour *t* use only values before *t*. The data is split by time (70/15/15) — never shuffled —
and each forecast origin only sees earlier data.

**Evaluation:** every midnight in the validation/test period the model forecasts the next 168 hours recursively. Scores
for 1 h, 24 h and 7 days ahead come from those forecasts. After evaluation the models are re-fitted on all data to forecast the future.

**Selection:** the model with the lowest *validation* RMSE for next-day forecasts. Test results are reported but never used to choose.

**Metrics:** MAE and RMSE (kWh per hour), R², and MAPE which ignores hours whose actual load is below 5 % of the mean
(percentage errors explode near zero) — the share of hours used is shown as “MAPE coverage”.

**Baseline:** “same hour last week”. A model that cannot beat it adds no value.

**Limits:** no weather, occupancy or holiday information is used; unusual events cannot be predicted; long horizons accumulate error.
""")
