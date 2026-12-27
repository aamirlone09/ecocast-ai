"""Building Management: CRUD, tariffs and per-building consumption tracking."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings as cfg
from config.settings import PALETTE as P
from database import db
from src import charts, ui
from src import data_loader as dl
from src import report_generator as rg
from src import services as sv


def _form_fields(prefix: str, row: dict | None, settings: dict) -> dict:
    """Render the building form widgets and return their values."""
    g = (lambda k, d=None: (row or {}).get(k, d))
    nz = lambda v, d: d if v is None or (isinstance(v, float) and pd.isna(v)) else v
    c1, c2 = st.columns(2)
    name = c1.text_input("Building name *", value=g("name", ""), key=f"{prefix}_name", placeholder="e.g. Main Campus Library")
    cats = cfg.BUILDING_CATEGORIES
    category = c2.selectbox("Category *", cats, index=cats.index(g("category", "Office")) if g("category", "Office") in cats else 0, key=f"{prefix}_cat")
    c1, c2, c3 = st.columns(3)
    area = c1.number_input("Floor area (m²) *", min_value=0.0, value=float(nz(g("area_m2"), 1000.0)), step=100.0, key=f"{prefix}_area",
                           help="Used for cost per m² and energy-intensity benchmarks.")
    floors = c2.number_input("Number of floors", min_value=1, value=int(nz(g("floors"), 1)), step=1, key=f"{prefix}_floors")
    occ = c3.number_input("Typical occupancy (people)", min_value=0, value=int(nz(g("occupancy"), 0)), step=10, key=f"{prefix}_occ")
    st.markdown("**Electricity tariff**")
    mode = st.radio("Tariff type", ["flat", "tou"], horizontal=True, key=f"{prefix}_mode", index=0 if g("tariff_mode", "flat") == "flat" else 1,
                    format_func=lambda x: "Flat rate" if x == "flat" else "Time-of-use (peak / off-peak)")
    cur = settings["currency"]
    c1, c2, c3 = st.columns(3)
    flat = c1.number_input(f"Flat rate ({cur}/kWh)", min_value=0.0, value=float(nz(g("flat_rate"), settings["default_flat_rate"])), step=0.01,
                           format="%.3f", key=f"{prefix}_flat", disabled=mode != "flat")
    peak = c2.number_input(f"Peak rate ({cur}/kWh)", min_value=0.0, value=float(nz(g("peak_rate"), settings["default_peak_rate"])), step=0.01,
                           format="%.3f", key=f"{prefix}_peak", disabled=mode != "tou")
    off = c3.number_input(f"Off-peak rate ({cur}/kWh)", min_value=0.0, value=float(nz(g("offpeak_rate"), settings["default_offpeak_rate"])), step=0.01,
                          format="%.3f", key=f"{prefix}_off", disabled=mode != "tou")
    c1, c2, c3 = st.columns(3)
    ps = c1.number_input("Peak starts (hour)", 0, 24, int(nz(g("peak_start"), settings["default_peak_start"])), key=f"{prefix}_ps", disabled=mode != "tou")
    pe = c2.number_input("Peak ends (hour)", 0, 24, int(nz(g("peak_end"), settings["default_peak_end"])), key=f"{prefix}_pe", disabled=mode != "tou")
    budget = c3.number_input(f"Monthly energy budget ({cur})", min_value=0.0, value=float(nz(g("monthly_budget"), 0.0)), step=100.0, key=f"{prefix}_bud",
                             help="Leave at 0 for no budget.")
    notes = st.text_area("Notes", value=g("notes", "") or "", key=f"{prefix}_notes", height=70)
    return dict(name=name, category=category, area_m2=area if area > 0 else None, floors=floors, occupancy=occ, tariff_mode=mode,
                flat_rate=flat, peak_rate=peak, offpeak_rate=off, peak_start=ps, peak_end=pe,
                monthly_budget=budget if budget > 0 else None, notes=notes)


@st.dialog("Delete building?")
def _confirm_delete(row: dict, has_data: bool) -> None:
    st.write(f"This permanently removes **{row['name']}** and its tariff settings.")
    if has_data:
        st.warning("Meter data for this building stays in the loaded dataset (use Dataset Management to replace the "
                   "dataset). The building will be listed as unregistered until you register it again.")
    c1, c2 = st.columns(2)
    if c1.button("Yes, delete", type="primary", width="stretch"):
        db.delete_building(int(row["id"]))
        ui.notify(f"Deleted {row['name']}")
        st.rerun()
    if c2.button("Cancel", width="stretch"):
        st.rerun()


def render() -> None:
    ctx = ui.get_ctx()
    ui.page_header("Building Management", "Add buildings, set tariffs and track each building's consumption")
    ui.demo_banner(ctx.ds)
    B = db.list_buildings()
    present = ctx.present
    unregistered = [n for n in present if n not in set(B["name"])]
    if unregistered:
        st.info(f"{len(unregistered)} building(s) in the loaded data have no record: {', '.join(unregistered)}.")
        if st.button("Register them with default settings", key="bm_reg"):
            for n in unregistered:
                db.ensure_building(n)
            ui.notify("Buildings registered")
            st.rerun()

    ui.kpi_row([
        ui.kpi_card("Buildings", str(len(B)), "", f"{len([n for n in B['name'] if n in present])} with meter data", None, "apartment"),
        ui.kpi_card("Total floor area", ui.fmt(B["area_m2"].sum(skipna=True)), "m²", "registered buildings", None, "square_foot"),
        ui.kpi_card("Total occupancy", ui.fmt(B["occupancy"].sum(skipna=True)), "people", "registered buildings", None, "groups"),
    ], 3)
    st.write("")

    tab_list, tab_add, tab_edit, tab_cmp = st.tabs(["Buildings & tracking", "Add building", "Edit / delete", "Comparison"])

    # ---------------------------------------------------------------- list
    with tab_list:
        if B.empty:
            ui.empty_state("No buildings yet", "Use the “Add building” tab to create your first building.")
        else:
            comp = sv.building_comparison(ctx.dfc_range if ctx.scope == sv.ALL else sv.filter_range(ctx.dfc, ctx.start, ctx.end), B, ctx.settings)
            show = B[["name", "category", "area_m2", "floors", "occupancy", "tariff_mode", "flat_rate", "peak_rate", "offpeak_rate", "monthly_budget"]].copy()
            show["tariff_mode"] = show["tariff_mode"].map({"flat": "Flat", "tou": "Time-of-use"})
            show = show.merge(comp[["Building", "Energy (kWh)", "Cost"]], left_on="name", right_on="Building", how="left").drop(columns="Building")
            show.columns = ["Building", "Category", "Area (m²)", "Floors", "Occupancy", "Tariff", "Flat rate", "Peak rate", "Off-peak rate",
                            "Monthly budget", "Energy in range (kWh)", "Measured cost in range"]
            with ui.card("bl", "Registered buildings", f"Consumption figures cover {ctx.period_label}"):
                st.dataframe(show, hide_index=True, width="stretch", column_config={
                    "Area (m²)": st.column_config.NumberColumn(format="%.0f"), "Energy in range (kWh)": st.column_config.NumberColumn(format="%.0f"),
                    "Measured cost in range": st.column_config.NumberColumn(format=f"{ctx.currency}%.0f"),
                    "Flat rate": st.column_config.NumberColumn(format="%.3f"), "Peak rate": st.column_config.NumberColumn(format="%.3f"),
                    "Off-peak rate": st.column_config.NumberColumn(format="%.3f"),
                    "Monthly budget": st.column_config.NumberColumn(format=f"{ctx.currency}%.0f")})
            st.write("")
            sel = st.selectbox("Track a building", B["name"].tolist(), key="bm_track",
                               index=B["name"].tolist().index(ctx.scope) if ctx.scope in B["name"].tolist() else 0)
            if sel not in present:
                ui.empty_state("No meter data for this building",
                               "This building has no consumption data in the active dataset. Upload a CSV on Dataset Management "
                               "and give it this building's name (or map a building column).")
            else:
                g = sv.filter_range(ctx.dfc[ctx.dfc["building"] == sel], ctx.start, ctx.end)
                if g["energy_kwh"].notna().sum() == 0:
                    ui.empty_state("No data in the selected date range", "Widen the date range in the sidebar.")
                else:
                    meta = B[B["name"] == sel].iloc[0].to_dict()
                    k = sv.kpis(g, ctx.settings)
                    area = meta["area_m2"] if pd.notna(meta["area_m2"]) else None
                    ann = 365 * 24 / g["energy_kwh"].notna().sum()
                    ui.kpi_row([
                        ui.kpi_card("Energy", *ui.short_energy(k["total_kwh"]), f"{k['days']:.0f} days", "Measured", "bolt"),
                        ui.kpi_card("Measured cost", ui.fmt(k["total_cost"], 0, ctx.currency), "", "tariff × kWh", "Measured", "payments"),
                        ui.kpi_card("Energy intensity", ui.fmt(k["total_kwh"] * ann / area if area else None), "kWh/m²/yr",
                                    "annualised from the period" if area else "set the floor area", "Estimated", "square_foot"),
                    ], 3)
                    st.write("")
                    with ui.card("track", f"{sel}: daily consumption"):
                        ui.show(charts.daily_line(g), key="bm_track_chart", height=300)

    # ----------------------------------------------------------------- add
    with tab_add:
        with st.form("bm_add_form", clear_on_submit=False):
            vals = _form_fields("add", None, ctx.settings)
            submitted = st.form_submit_button("Add building", type="primary")
        if submitted:
            try:
                db.add_building(**vals)
                ui.notify(f"Added {vals['name']}")
                st.rerun()
            except db.ValidationError as exc:
                st.error(str(exc))

    # ---------------------------------------------------------------- edit
    with tab_edit:
        if B.empty:
            ui.empty_state("Nothing to edit", "Add a building first.")
        else:
            pick = st.selectbox("Building", B["name"].tolist(), key="bm_edit_pick")
            row = B[B["name"] == pick].iloc[0].to_dict()
            with st.form(f"bm_edit_form_{row['id']}"):
                vals = _form_fields(f"edit{row['id']}", row, ctx.settings)
                c1, c2 = st.columns([1, 1])
                save = c1.form_submit_button("Save changes", type="primary", width="stretch")
                delete = c2.form_submit_button("Delete building…", width="stretch")
            if save:
                try:
                    new_name = vals["name"].strip()
                    db.update_building(int(row["id"]), **vals)
                    if new_name != row["name"]:
                        n = dl.rename_building_in_datasets(row["name"], new_name)
                        if n:
                            st.session_state["scope"] = sv.ALL
                            ui.notify(f"Renamed in {n} dataset(s); forecasting models for it need retraining.", "info")
                    ui.notify(f"Saved {new_name}")
                    st.rerun()
                except db.ValidationError as exc:
                    st.error(str(exc))
            if delete:
                _confirm_delete(row, row["name"] in present)

    # ---------------------------------------------------------- comparison
    with tab_cmp:
        both = sv.filter_range(ctx.dfc, ctx.start, ctx.end)
        comp = sv.building_comparison(both, B, ctx.settings)
        if len(comp) < 2:
            ui.empty_state("Comparison needs two buildings with data",
                           "Load a dataset with at least two buildings (the demo data has three) to compare consumption.")
        else:
            c1, c2 = st.columns(2)
            with c1, ui.card("cmp1", "Total energy by building", ctx.period_label):
                fig = go.Figure(go.Bar(x=comp["Building"], y=comp["Energy (kWh)"], marker_color=P["accent"],
                                       hovertemplate="%{x}<br><b>%{y:,.0f}</b> kWh<extra></extra>"))
                ui.show(fig, key="bm_cmp1", height=300, y_title="kWh")
            with c2, ui.card("cmp2", "Energy intensity", "Annualised kWh per m² — fairer than total use when sizes differ"):
                c = comp.dropna(subset=["kWh/m²/yr"])
                if c.empty:
                    st.markdown('<p class="eco-note">Enter floor areas to see intensity.</p>', unsafe_allow_html=True)
                else:
                    fig = go.Figure(go.Bar(x=c["Building"], y=c["kWh/m²/yr"], marker_color=P["deep"],
                                           hovertemplate="%{x}<br><b>%{y:,.0f}</b> kWh/m²/yr<extra></extra>"))
                    ui.show(fig, key="bm_cmp2", height=300, y_title="kWh/m²/yr")
            with ui.card("cmp3", "Comparison table"):
                st.dataframe(comp, hide_index=True, width="stretch", column_config={
                    c: st.column_config.NumberColumn(format="%.0f") for c in ["Area (m²)", "Occupancy", "Energy (kWh)", "Cost", "Avg daily (kWh)", "Annualised (kWh/yr)", "kWh/m²/yr", "kWh/occupant/yr"]}
                    | {"Cost/m²/yr": st.column_config.NumberColumn(format="%.2f"), "CO₂ (t)": st.column_config.NumberColumn(format="%.1f")})
            st.download_button("Export building comparison (CSV)", rg.comparison_csv(comp), "building_comparison.csv", "text/csv", key="bm_dl")
