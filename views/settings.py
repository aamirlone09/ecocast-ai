"""Settings."""
from __future__ import annotations

import shutil

import pandas as pd
import streamlit as st

from config import settings as cfg
from database import db
from src import ui


def render() -> None:
    ui.page_header("Settings", "Profile, tariff defaults, emissions factor, detection thresholds and assumptions")
    s = db.get_all_settings()
    tabs = st.tabs(["Profile & defaults", "Carbon", "Data & models", "Recommendation assumptions", "About & data"])

    with tabs[0]:
        with st.form("st_profile"):
            c1, c2, c3 = st.columns(3)
            name = c1.text_input("Your name", s["user_name"])
            role = c2.text_input("Role", s["user_role"])
            currency = c3.text_input("Currency symbol", s["currency"], max_chars=4)
            st.markdown("**Default tariff for new buildings**")
            c1, c2, c3 = st.columns(3)
            mode = c1.selectbox("Tariff type", ["flat", "tou"], index=0 if s["default_tariff_mode"] == "flat" else 1,
                                format_func=lambda x: "Flat rate" if x == "flat" else "Time-of-use")
            flat = c2.number_input("Flat rate per kWh", 0.0, 10.0, float(s["default_flat_rate"]), 0.01, format="%.4f",
                                   help="Default: EDF Tarif Bleu base price (France, 1 Aug 2026). Enter your own tariff.")
            peak = c3.number_input("Peak rate per kWh", 0.0, 10.0, float(s["default_peak_rate"]), 0.01, format="%.3f")
            c1, c2, c3 = st.columns(3)
            off = c1.number_input("Off-peak rate per kWh", 0.0, 10.0, float(s["default_offpeak_rate"]), 0.01, format="%.3f")
            ps = c2.number_input("Peak starts (hour)", 0, 24, int(s["default_peak_start"]))
            pe = c3.number_input("Peak ends (hour)", 0, 24, int(s["default_peak_end"]))
            if st.form_submit_button("Save", type="primary"):
                db.set_settings(dict(user_name=name or "User", user_role=role, currency=currency or "$", default_tariff_mode=mode, default_flat_rate=flat,
                                     default_peak_rate=peak, default_offpeak_rate=off, default_peak_start=int(ps), default_peak_end=int(pe)))
                ui.notify("Settings saved")
                st.rerun()
        st.caption("Defaults apply to buildings created from now on; existing buildings keep their own tariff (edit them in Building Management).")

    with tabs[1]:
        with st.form("st_carbon"):
            c1, c2 = st.columns([1, 2])
            ef = c1.number_input("Emission factor (kg CO₂e per kWh)", 0.0, 2.0, float(s["emission_factor"]), 0.001, format="%.4f")
            src = c2.text_input("Source of the factor", s["emission_factor_source"],
                                help="Document where the number comes from, e.g. 'National grid average 2023, ministry report'.")
            tgt = st.slider("Annual emissions-reduction target (%)", 1.0, 60.0, float(s["sustainability_target_pct"]), 1.0)
            if st.form_submit_button("Save", type="primary"):
                db.set_settings(dict(emission_factor=ef, emission_factor_source=src, sustainability_target_pct=tgt))
                ui.notify("Carbon settings saved")
                st.rerun()
        st.caption("The default is 0.0519 kg CO₂e/kWh (French average electricity mix, 2024, ADEME Base Empreinte). If your buildings are "
                   "elsewhere, use the official grid factor for your country or region (for example from your national statistics office or the IEA).")

    with tabs[2]:
        with st.form("st_data"):
            st.markdown("**Cleaning (applies to datasets imported from now on)**")
            c1, c2, c3 = st.columns(3)
            gap = c1.number_input("Interpolate gaps up to (hours)", 0, 24, int(s["min_gap_interpolation_h"]))
            om = c2.selectbox("Outlier handling", ["cap", "remove", "keep"], index=["cap", "remove", "keep"].index(s["outlier_mode"]))
            mult = c3.number_input("Outlier threshold (IQR multiples)", 1.0, 20.0, float(s["outlier_iqr_multiplier"]), 0.5)
            st.markdown("**Anomaly detection**")
            c1, c2, c3, c4 = st.columns(4)
            cont = c1.number_input("Contamination", 0.001, 0.05, float(s["anomaly_contamination"]), 0.001, format="%.3f")
            z = c2.number_input("Min. z-score", 2.0, 6.0, float(s["anomaly_z_threshold"]), 0.5)
            ns = c3.number_input("Night starts (h)", 0, 23, int(s["night_start"]))
            ne = c4.number_input("Night ends (h)", 1, 24, int(s["night_end"]))
            st.markdown("**Forecasting**")
            fast = st.toggle("Fast training (fewer trees — quicker, slightly less accurate)", value=bool(s["fast_training"]))
            if st.form_submit_button("Save", type="primary"):
                db.set_settings(dict(min_gap_interpolation_h=int(gap), outlier_mode=om, outlier_iqr_multiplier=mult, anomaly_contamination=cont,
                                     anomaly_z_threshold=z, night_start=int(ns), night_end=int(ne), fast_training=fast))
                ui.notify("Settings saved")
                st.rerun()
        c1, c2 = st.columns(2)
        if c1.button("Delete all trained models", key="st_clear_models", width="stretch"):
            shutil.rmtree(cfg.paths.models, ignore_errors=True)
            cfg.paths.ensure()
            for k in [k for k in st.session_state if isinstance(k, tuple) and k and k[0] == "bundle"]:
                del st.session_state[k]
            ui.notify("Trained models deleted")
        if c2.button("Reset all settings to defaults", key="st_reset", width="stretch"):
            db.reset_settings()
            ui.notify("Settings reset")
            st.rerun()

    with tabs[3]:
        A = s["assumptions"]
        st.caption("Each value is the share of a measured load that an action is assumed to save. Savings = measured energy × share, annualised.")
        with st.form("st_assump"):
            labels = {"nonop_reduction": "Off-hours energy cut by schedule control", "baseload_reduction": "Always-on baseload trimmed",
                      "peak_shift_share": "Peak-window energy shifted to off-peak", "weekend_reduction": "Weekend / holiday setback",
                      "seasonal_hvac_reduction": "HVAC / seasonal load reduction", "anomaly_recovery": "Anomalous excess judged avoidable",
                      "intensity_gap_closure": "Gap to benchmark closed"}
            vals = {k: st.slider(lab, 0.0, 0.6 if k != "anomaly_recovery" else 1.0, float(A[k]), 0.01, format="%.2f", key=f"as_{k}") for k, lab in labels.items()}
            st.markdown("**Reference energy intensity (kWh/m²/year) by category — indicative, not an official standard**")
            bench = {}
            cols = st.columns(3)
            for i, c in enumerate(cfg.BUILDING_CATEGORIES):
                bench[c] = cols[i % 3].number_input(c, 10, 1000, int(s["benchmarks"].get(c, cfg.CATEGORY_PROFILES[c]["benchmark"])), 5, key=f"bm_{c}")
            if st.form_submit_button("Save assumptions", type="primary"):
                db.set_settings(dict(assumptions=vals, benchmarks=bench))
                ui.notify("Assumptions saved")
                st.rerun()

    with tabs[4]:
        u = cfg.UCI_DATASET
        st.markdown(f"**ECOCAST AI** — Intelligent Building Energy Prediction & Management Platform.\n\n"
                    f"Reference dataset: *{u['name']}* ({u['licence']}), DOI {u['doi']}. Machine-learning models: scikit-learn. "
                    "Financial figures apply the configured tariff to metered kWh; recommendations and savings are estimates from stated assumptions; "
                    "anomalies are statistical findings, not confirmed faults.")
        st.markdown(f"Data folder: `{cfg.paths.data}` · Models: `{cfg.paths.models}` · Database: `{cfg.paths.db}`")
