"""ECOCAST AI - entry point.  Run with:  streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from config import settings as cfg
from accounts import auth
from database import db
from src import data_loader as dl
from src import services as sv
from src import ui

st.set_page_config(page_title="ECOCAST AI", page_icon=str(ROOT / "assets" / "logo_mark.svg"), layout="wide",
                   initial_sidebar_state="auto")
ui.inject_css()
cfg.paths.ensure()
db.init_db()
auth.init_db()

try:
    dl.ensure_dataset()
except Exception as exc:  # pragma: no cover - defensive
    st.error(f"Could not prepare the dataset: {exc}")
    st.stop()


# ------------------------------------------------------------------ login gate
user = None
if "user" in st.session_state:
    user = auth.get_session_user(st.session_state["user"]["id"])   # re-check: account may be disabled or deleted
    if user is None:
        st.session_state.clear()
    else:
        st.session_state["user"] = user

if user is None:
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl']{display:none}</style>",
                unsafe_allow_html=True)
    st.navigation([st.Page(str(ROOT / "views" / "login.py"), title="Log in", icon=":material/login:")],
                  position="hidden").run()
    st.stop()

from views import (analytics, anomaly_detection, buildings, consumption, dataset_management, financial_analysis,  # noqa: E402
                   forecasting, overview, recommendations, reports, settings, sustainability)

PAGES = [
    ("Overview", ":material/dashboard:", overview.render, "overview", True),
    ("Energy Analytics", ":material/monitoring:", analytics.render, "analytics", False),
    ("AI Energy Forecast", ":material/auto_awesome:", forecasting.render, "forecast", False),
    ("Consumption Analysis", ":material/donut_small:", consumption.render, "consumption", False),
    ("Building Management", ":material/apartment:", buildings.render, "buildings", False),
    ("Cost & Financial", ":material/payments:", financial_analysis.render, "financial", False),
    ("AI Recommendations", ":material/lightbulb:", recommendations.render, "recommendations", False),
    ("Sustainability", ":material/eco:", sustainability.render, "sustainability", False),
    ("Anomaly Detection", ":material/crisis_alert:", anomaly_detection.render, "anomalies", False),
    ("Reports & Export", ":material/description:", reports.render, "reports", False),
    ("Dataset Management", ":material/database:", dataset_management.render, "datasets", False),
    ("Settings", ":material/settings:", settings.render, "settings", False),
]
st_pages = [st.Page(fn, title=title, icon=icon, url_path=path, default=default) for title, icon, fn, path, default in PAGES]
account_page = st.Page(str(ROOT / "views" / "account.py"), title="My account", icon=":material/account_circle:", url_path="account")
extra_pages = [account_page]
if user["role"] == "admin":
    admin_page = st.Page(str(ROOT / "views" / "admin_panel.py"), title="Admin Panel",
                         icon=":material/admin_panel_settings:", url_path="admin")
    extra_pages.append(admin_page)
nav = st.navigation(st_pages + extra_pages, position="hidden")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown((ROOT / "assets" / "logo.svg").read_text().replace("<svg ", '<svg style="width:100%;max-width:210px;height:auto" ', 1)
                .join(['<div class="eco-logo">', "</div>"]), unsafe_allow_html=True)
    st.markdown('<div class="eco-section">Workspace</div>', unsafe_allow_html=True)
    for page in st_pages[:10]:
        st.page_link(page, width="stretch")
    st.markdown('<div class="eco-section">Data & system</div>', unsafe_allow_html=True)
    for page in st_pages[10:] + extra_pages:
        st.page_link(page, width="stretch")

    # ---- global filters
    st.markdown('<div class="eco-section">Filters</div>', unsafe_allow_html=True)
    ds = db.get_active_dataset()
    if ds:
        df_idx = pd.read_parquet(ds["path"], columns=["building"])
        names = sorted(df_idx["building"].unique().tolist())
        options = [sv.ALL] + names if len(names) > 1 else names
        if st.session_state.get("scope") not in options:
            st.session_state["scope"] = options[0]
        st.selectbox("Building", options, key="scope", help="Choose one building or the whole portfolio.")
        presets = ["All data", "Last 12 months", "Last 90 days", "Last 30 days", "Custom"]
        st.selectbox("Date range", presets, key="range_preset", help="Applies to every analytics page.")
        if st.session_state.get("range_preset") == "Custom":
            lo, hi = df_idx.index.min().date(), df_idx.index.max().date()
            val = st.date_input("From – to", value=(lo, hi), min_value=lo, max_value=hi, key="range_custom_widget")
            st.session_state["range_custom"] = val if isinstance(val, tuple) and len(val) == 2 else None
            if st.session_state["range_custom"] is None:
                st.caption("Pick an end date to apply the range.")
        label = ds["name"] if len(ds["name"]) < 34 else ds["name"][:31] + "…"
        st.markdown(f'<div class="eco-note" style="margin:.5rem .2rem">Dataset: <b>{label}</b></div>', unsafe_allow_html=True)

    initials = user["username"][:2].upper()
    role_label = "Administrator" if user["role"] == "admin" else "User"
    st.markdown(f'<div class="eco-profile"><div class="eco-avatar">{initials}</div>'
                f'<div><b>{user["username"]}</b><span>{role_label}</span></div></div>', unsafe_allow_html=True)
    if st.button("Log out", icon=":material/logout:", width="stretch"):
        st.session_state.clear()
        st.rerun()

nav.run()
