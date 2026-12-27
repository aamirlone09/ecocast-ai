"""Shared Streamlit UI helpers: theme CSS, cards, charts styling, cached data access, filters."""
from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from config import settings as cfg
from config.settings import PALETTE as P
from database import db
from src import data_loader as dl
from src import forecasting as fcm
from src import feature_engineering as fe
from src import model_training as mt
from src import services as sv
from src.preprocessing import DatasetError

SERIES_COLORS = [P["accent"], P["deep"], P["secondary"], "#111111", "#F2A900", "#8FB3F0"]
SEVERITY_COLORS = {"High": P["high"], "Medium": P["medium"], "Low": P["low"]}

# ---------------------------------------------------------------------------- CSS
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
:root {{
  --pri:{P['primary']}; --sec:{P['secondary']}; --bg:{P['background']}; --surf:{P['surface']};
  --txt:{P['text']}; --mut:{P['muted']}; --acc:{P['accent']}; --bdr:{P['border']}; --deep:{P['deep']};
}}
html, body, [class*="css"], .stApp, button, input, textarea, select {{
  font-family: 'Poppins', system-ui, sans-serif !important;
}}
.stApp {{ background: var(--bg); color: var(--txt); }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1280px; }}
h1,h2,h3,h4 {{ color: var(--txt); letter-spacing: -0.01em; }}
/* ---------- sidebar */
[data-testid="stSidebar"] {{ background: var(--surf); border-right: 1px solid var(--bdr); }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
[data-testid="stSidebarContent"] {{ padding: 0.4rem 0.6rem 1rem; }}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
  border-radius: 12px; padding: .42rem .7rem; margin: 1px 0; color: var(--txt); position: relative;
  transition: background .18s ease, transform .18s ease;
}}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {{ background: var(--bg); transform: translateX(2px); }}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {{
  background: var(--pri); font-weight: 700; color: var(--deep);
}}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"]::before {{
  content: ""; position: absolute; left: -6px; top: 20%; height: 60%; width: 4px; border-radius: 4px; background: var(--acc);
}}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p {{ font-size: .88rem; }}
.eco-logo {{ padding: .2rem .3rem 1rem; }}
.eco-section {{ font-size: .68rem; font-weight: 700; letter-spacing: .12em; color: var(--mut); text-transform: uppercase;
  margin: 1rem .4rem 0; padding-bottom: .55rem; }}
.eco-profile {{ display:flex; gap:.7rem; align-items:center; padding:.7rem; border:1px solid var(--bdr); border-radius:14px;
  background: var(--bg); margin-top: .8rem; }}
.eco-avatar {{ width:36px; height:36px; border-radius:50%; background: var(--acc); color:#fff; display:flex;
  align-items:center; justify-content:center; font-weight:800; font-size:.9rem; flex:none; }}
.eco-profile b {{ font-size:.84rem; display:block; line-height:1.2; }}
.eco-profile span {{ font-size:.72rem; color: var(--mut); }}
/* ---------- page header */
.eco-header {{ margin: 0 0 1.1rem; }}
.eco-header h1 {{ font-size: 1.75rem; font-weight: 800; margin: 0; padding: 0; line-height: 1.2; }}
.eco-header p {{ color: var(--mut); margin: .25rem 0 0; font-size: .95rem; }}
/* ---------- cards */
div[class*="st-key-card"] {{
  background: var(--surf); border: 1px solid var(--bdr); border-radius: 18px; padding: 1.05rem 1.2rem;
  box-shadow: 0 1px 2px rgba(38,56,43,.04), 0 6px 18px rgba(38,56,43,.04);
}}
[data-testid="stMarkdownContainer"] p.eco-card-title {{ font-weight: 700; font-size: 1rem; margin: 0; }}
[data-testid="stMarkdownContainer"] p.eco-card-sub {{ color: var(--mut); font-size: .78rem; margin: .1rem 0 .4rem; }}
.eco-ico {{ font-family: 'Material Symbols Rounded'; font-feature-settings: 'liga'; font-size: 1.15rem; line-height: 1; font-weight: 400; }}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: .15rem; }}
.eco-kpi {{ background: var(--surf); border: 1px solid var(--bdr); border-radius: 18px; padding: 1rem 1.1rem; height: 100%;
  box-shadow: 0 1px 2px rgba(38,56,43,.04), 0 6px 18px rgba(38,56,43,.04); transition: transform .2s ease, box-shadow .2s ease; }}
.eco-kpi:hover {{ transform: translateY(-2px); box-shadow: 0 10px 24px rgba(38,56,43,.08); }}
.eco-kpi .lab {{ font-size: .72rem; font-weight: 700; color: var(--mut); text-transform: uppercase; letter-spacing: .08em; }}
.eco-kpi .val {{ font-size: 1.6rem; font-weight: 800; margin: .25rem 0 .1rem; line-height: 1.15; color: var(--txt); }}
.eco-kpi .val small {{ font-size: .85rem; font-weight: 600; color: var(--mut); }}
.eco-kpi .sub {{ font-size: .76rem; color: var(--mut); }}
.eco-kpi .ico {{ float: right; width: 30px; height: 30px; border-radius: 9px; background: var(--pri); color: var(--deep);
  display:flex; align-items:center; justify-content:center; font-size: .95rem; }}
.eco-badge {{ display:inline-block; padding: .08rem .55rem; border-radius: 999px; font-size: .68rem; font-weight: 700;
  letter-spacing: .03em; vertical-align: middle; }}
.eco-badge.measured {{ background: var(--pri); color: var(--deep); }}
.eco-badge.estimated {{ background: #FFE9B8; color: #7A5200; }}
.eco-badge.high {{ background: #FBD9D9; color: #8E1B1B; }}
.eco-badge.medium {{ background: #FFE9B8; color: #7A5200; }}
.eco-badge.low {{ background: var(--pri); color: var(--deep); }}
.eco-badge.info {{ background: #E6EEFB; color: #1A4B9C; }}
.eco-banner {{ border: 1px solid #F5C99B; background: #FFEBD6; color: #7A3A0A; border-radius: 14px; padding: .65rem .95rem;
  font-size: .86rem; margin-bottom: 1rem; }}
.eco-empty {{ text-align:center; padding: 2.2rem 1rem; border: 1.5px dashed var(--sec); border-radius: 18px; background: rgba(255,255,255,.6); }}
.eco-empty h4 {{ margin: 0 0 .3rem; }}
.eco-empty p {{ color: var(--mut); margin: 0 auto; max-width: 520px; font-size: .9rem; }}
.eco-note {{ color: var(--mut); font-size: .8rem; }}
.eco-rec {{ border-left: 4px solid var(--acc); padding-left: 1rem; }}
.eco-rec p {{ font-size: .9rem; line-height: 1.5; }}
.eco-rec.high {{ border-left-color: {P['high']}; }} .eco-rec.medium {{ border-left-color: {P['medium']}; }}
.eco-rec h4 {{ margin: 0 0 .35rem; font-size: 1.02rem; }}
.eco-rec ul {{ margin: .2rem 0 .5rem 1rem; padding: 0; font-size: .85rem; color: var(--mut); }}
.eco-metrics {{ display:flex; gap:1.4rem; flex-wrap:wrap; margin-top:.4rem; }}
.eco-metrics div {{ font-size:.72rem; color: var(--mut); text-transform: uppercase; letter-spacing:.06em; }}
.eco-metrics b {{ display:block; font-size:1.1rem; color: var(--txt); text-transform:none; letter-spacing:0; }}
/* ---------- widgets */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 12px; border: 1px solid var(--bdr); font-weight: 600; transition: all .18s ease; }}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {{
  background: var(--acc); border-color: var(--acc); color: #fff; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: var(--acc); color: var(--deep); transform: translateY(-1px); }}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{ background: var(--deep); color: #fff; }}
[data-baseweb="tab-list"] {{ gap: .3rem; }}
[data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; font-weight: 600; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--bdr); border-radius: 14px; overflow: hidden; }}
[data-testid="stExpander"] {{ border: 1px solid var(--bdr); border-radius: 14px; background: var(--surf); }}
hr {{ border-color: var(--bdr); }}
@media (max-width: 768px) {{
  .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
  .eco-header h1 {{ font-size: 1.4rem; }} .eco-kpi .val {{ font-size: 1.3rem; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------- plotly theme
def _register_template() -> None:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="Poppins, sans-serif", color=P["text"], size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=SERIES_COLORS,
        xaxis=dict(gridcolor=P["border"], linecolor=P["border"], zeroline=False, automargin=True,
                   tickfont=dict(color=P["muted"], size=11), title=dict(font=dict(size=12, color=P["muted"]))),
        yaxis=dict(gridcolor=P["border"], linecolor=P["border"], zeroline=False, automargin=True,
                   tickfont=dict(color=P["muted"], size=11), title=dict(font=dict(size=12, color=P["muted"]))),
        hoverlabel=dict(bgcolor="white", bordercolor=P["border"], font=dict(color=P["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=8, r=8, t=36, b=8),
    )
    pio.templates["ecocast"] = t
    pio.templates.default = "ecocast"


_register_template()


def style_fig(fig: go.Figure, height: int = 340, title: str | None = None, y_title: str | None = None,
              x_title: str | None = None) -> go.Figure:
    fig.update_layout(template="ecocast", height=height, title=dict(text=title, x=0, font=dict(size=14)) if title else None)
    if y_title:
        fig.update_yaxes(title_text=y_title)
    if x_title:
        fig.update_xaxes(title_text=x_title)
    return fig


def show(fig: go.Figure, key: str | None = None, height: int = 340, **kw) -> None:
    style_fig(fig, height, **kw)
    st.plotly_chart(fig, width="stretch", key=key, theme=None, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


# --------------------------------------------------------------------- components
def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="eco-header"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="eco-badge {kind}">{html.escape(text)}</span>'


def kpi_card(label: str, value: str, unit: str = "", sub: str = "", tag: str | None = None, icon: str = "") -> str:
    tag_html = (" " + badge(tag, "measured" if tag.lower().startswith("meas") else "estimated")) if tag else ""
    unit_html = f" <small>{html.escape(unit)}</small>" if unit else ""
    ico = f'<div class="ico"><span class="eco-ico">{icon}</span></div>' if icon else ""
    return (f'<div class="eco-kpi">{ico}<div class="lab">{html.escape(label)}</div>'
            f'<div class="val">{html.escape(value)}{unit_html}</div>'
            f'<div class="sub">{html.escape(sub)}{tag_html}</div></div>')


def kpi_row(cards: list[str], per_row: int = 3) -> None:
    for i in range(0, len(cards), per_row):
        cols = st.columns(per_row)
        for c, card in zip(cols, cards[i:i + per_row]):
            c.markdown(card, unsafe_allow_html=True)
        if i + per_row < len(cards):
            st.write("")


def card(key: str, title: str = "", subtitle: str = ""):
    """A white rounded card container. Usage: ``with ui.card('x', 'Title'):``"""
    c = st.container(key=f"card-{key}")
    if title:
        c.markdown(f'<p class="eco-card-title">{html.escape(title)}</p>'
                   + (f'<p class="eco-card-sub">{html.escape(subtitle)}</p>' if subtitle else ""), unsafe_allow_html=True)
    return c


def empty_state(title: str, text: str) -> None:
    st.markdown(f'<div class="eco-empty"><h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>', unsafe_allow_html=True)


def notify(msg: str, kind: str = "success") -> None:
    icons = {"success": "✅", "error": "⚠️", "info": "ℹ️"}
    st.toast(msg, icon=icons.get(kind, "ℹ️"))


def demo_banner(ds: dict) -> None:
    if ds["meta"].get("is_synthetic"):
        st.markdown('<div class="eco-banner"><b>Demo data.</b> You are looking at clearly-labelled synthetic sample data, '
                    'not real measurements. Load the real UCI dataset or upload your own CSV on the '
                    '<b>Dataset Management</b> page.</div>', unsafe_allow_html=True)


def fmt(v: float | None, nd: int = 0, prefix: str = "", suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "n/a"
    return f"{prefix}{v:,.{nd}f}{suffix}"


def short_energy(kwh: float) -> tuple[str, str]:
    """(value, unit) with sensible scaling."""
    if kwh is None or np.isnan(kwh):
        return "n/a", ""
    a = abs(kwh)
    if a >= 1e6:
        return f"{kwh / 1e6:,.2f}", "GWh"
    if a >= 1e4:
        return f"{kwh / 1e3:,.1f}", "MWh"
    return f"{kwh:,.0f}", "kWh"


# --------------------------------------------------------------------- cached data access
@st.cache_data(show_spinner=False, max_entries=4)
def _read_dataset(path: str, mtime: float) -> pd.DataFrame:
    return dl.load_dataset(path)


@dataclass
class Ctx:
    ds: dict
    df: pd.DataFrame  # raw hourly (all buildings)
    dfc: pd.DataFrame  # with rate / cost
    buildings: pd.DataFrame
    settings: dict
    scope: str
    info: sv.ScopeInfo
    start: pd.Timestamp
    end: pd.Timestamp
    full: pd.DataFrame  # scope frame, full history
    frame: pd.DataFrame  # scope frame, filtered
    dfc_range: pd.DataFrame  # costed multi-building frame, filtered

    @property
    def currency(self) -> str:
        return self.settings["currency"]

    @property
    def present(self) -> list[str]:
        return list(self.dfc["building"].unique())

    @property
    def period_label(self) -> str:
        return f"{self.start:%d %b %Y} – {self.end:%d %b %Y}"

    @property
    def has_data(self) -> bool:
        return bool(self.frame["energy_kwh"].notna().any())


def resolve_range(preset: str, lo: pd.Timestamp, hi: pd.Timestamp, custom: tuple | None) -> tuple[pd.Timestamp, pd.Timestamp]:
    hi_day = pd.Timestamp(hi.date())
    if preset == "Last 30 days":
        start = hi_day - pd.Timedelta(days=29)
    elif preset == "Last 90 days":
        start = hi_day - pd.Timedelta(days=89)
    elif preset == "Last 12 months":
        start = hi_day - pd.Timedelta(days=364)
    elif preset == "Custom" and custom and len(custom) == 2:
        return pd.Timestamp(custom[0]), pd.Timestamp(custom[1])
    else:
        start = pd.Timestamp(lo.date())
    return max(start, pd.Timestamp(lo.date())), hi_day


def get_ctx() -> Ctx:
    """Load everything a page needs, honouring the sidebar filters."""
    ds = dl.ensure_dataset()
    df = _read_dataset(ds["path"], Path(ds["path"]).stat().st_mtime)
    buildings = db.list_buildings()
    settings = db.get_all_settings()
    dfc = sv.costed_frame(df, buildings, settings)
    present = list(dfc["building"].unique())
    scope = st.session_state.get("scope", sv.ALL)
    if scope != sv.ALL and scope not in present:
        scope = sv.ALL
        st.session_state["scope"] = scope
    info = sv.scope_info(scope, buildings, present)
    lo, hi = df.index.min(), df.index.max()
    start, end = resolve_range(st.session_state.get("range_preset", "All data"), lo, hi,
                               st.session_state.get("range_custom"))
    full = sv.scope_frame(dfc, scope)
    frame = sv.filter_range(full, start, end)
    dfc_range = sv.filter_range(dfc, start, end)
    if scope != sv.ALL:
        dfc_range = dfc_range[dfc_range["building"] == scope]
    return Ctx(ds, df, dfc, buildings, settings, scope, info, start, end, full, frame, dfc_range)


def require_data(ctx: Ctx) -> bool:
    """Show an empty state and return False when the filter leaves no data."""
    if not ctx.has_data:
        empty_state("No data in the selected range",
                    "Choose a wider date range or another building in the sidebar, or load data on Dataset Management.")
        return False
    return True


# --------------------------------------------------------------------- models
def get_bundle(ctx: Ctx) -> fcm.Bundle | None:
    """Trained models for the current scope, or None (never trains implicitly)."""
    key = ("bundle", ctx.ds["id"], ctx.scope)
    series = sv.energy_series(ctx.dfc, ctx.scope)
    fp = mt.series_fingerprint(fe.prepare_series(series))
    cached = st.session_state.get(key)
    if cached is not None and cached.fingerprint == fp:
        return cached
    b = fcm.load_bundle(ctx.ds["id"], ctx.scope, series)
    st.session_state[key] = b
    return b


def train_models(ctx: Ctx, label: str = "Training forecasting models") -> fcm.Bundle | None:
    """Train with a visible progress bar. Returns the bundle or None on a handled error."""
    series = sv.energy_series(ctx.dfc, ctx.scope)
    bar = st.progress(0.0, text=f"{label}…")

    def cb(frac: float, msg: str) -> None:
        bar.progress(min(max(frac, 0.0), 1.0), text=msg)

    try:
        b = fcm.train_bundle(ctx.ds["id"], ctx.scope, series, fast=bool(ctx.settings["fast_training"]), progress=cb)
    except DatasetError as exc:
        bar.empty()
        st.error(str(exc))
        return None
    bar.empty()
    st.session_state[("bundle", ctx.ds["id"], ctx.scope)] = b
    notify(f"Models trained. Best model: {b.best_model}")
    return b


def train_cta(ctx: Ctx, key: str, text: str = "Forecasting models are not trained for this selection yet.") -> fcm.Bundle | None:
    """Empty-state call to action with a train button. Returns a bundle if training just completed."""
    empty_state("Models not trained yet", text + " Training takes roughly "
                + ("10–20 seconds (fast mode)." if ctx.settings["fast_training"] else "30–60 seconds."))
    c1, c2, c3 = st.columns([1, 1, 1])
    if c2.button("Train models now", type="primary", key=f"train_{key}", width="stretch"):
        b = train_models(ctx)
        if b is not None:
            st.rerun()
    return None


# --------------------------------------------------------------------- anomalies (cached)
@st.cache_data(show_spinner="Scanning consumption for anomalies…", max_entries=12)
def _anomalies_cached(ds_id: int, scope: str, contamination: float, z: float, night: tuple, sig: tuple,
                      _dfc: pd.DataFrame) -> pd.DataFrame:
    return sv.detect_for_scope(_dfc, scope, contamination, z, night)


def get_anomalies(ctx: Ctx, contamination: float | None = None, z: float | None = None) -> pd.DataFrame:
    s = ctx.settings
    contamination = s["anomaly_contamination"] if contamination is None else contamination
    z = s["anomaly_z_threshold"] if z is None else z
    sig = (len(ctx.dfc), round(float(ctx.dfc["energy_kwh"].sum()), 2))
    return _anomalies_cached(ctx.ds["id"], ctx.scope, float(contamination), float(z),
                             (int(s["night_start"]), int(s["night_end"])), sig, ctx.dfc)


# --------------------------------------------------------------------- recommendations (cached)
@st.cache_data(show_spinner=False, max_entries=16)
def _recs_cached(ds_id: int, scope: str, start: str, end: str, sig: str, _ctx_parts: tuple):
    dfc_range, buildings, settings, anomalies = _ctx_parts
    return sv.recommendations_for(dfc_range, scope, buildings, settings, anomalies)


def get_recs(ctx: Ctx) -> list:
    import json
    anomalies = get_anomalies(ctx)
    sig = json.dumps([ctx.settings, ctx.buildings.drop(columns=["created_at"]).astype(str).values.tolist(),
                      len(anomalies)], default=str, sort_keys=True)
    return _recs_cached(ctx.ds["id"], ctx.scope, str(ctx.start), str(ctx.end), sig,
                        (ctx.dfc_range, ctx.buildings, ctx.settings, anomalies))
