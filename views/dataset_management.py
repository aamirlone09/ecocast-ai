"""Dataset Management: real data download, CSV upload wizard, quality report, dataset library."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings as cfg
from config.settings import PALETTE as P
from database import db
from src import data_loader as dl
from src import preprocessing as prep
from src import ui
from src.preprocessing import CleaningOptions, DatasetError


def _quality_cards(rep: dict) -> None:
    ui.kpi_row([
        ui.kpi_card("Completeness", f"{rep['completeness_pct']:.1f}", "%", f"{rep['hours_missing_final']:,} hours still missing", None, "task_alt"),
        ui.kpi_card("Duplicates removed", f"{rep['duplicate_rows'] + rep['duplicate_timestamps']:,}", "", f"{rep['duplicate_rows']:,} identical rows · {rep['duplicate_timestamps']:,} repeated timestamps", None, "content_copy"),
        ui.kpi_card("Gaps interpolated", f"{rep['hours_interpolated']:,}", "hours", f"only gaps ≤ {ctx_gap()} h are filled", None, "healing"),
        ui.kpi_card("Outliers handled", f"{rep['outliers_handled']:,}", "hours", f"mode: {rep['outlier_mode']}", None, "vital_signs"),
        ui.kpi_card("Invalid timestamps", f"{rep['invalid_timestamps']:,}", "", "rows dropped", None, "event_busy"),
        ui.kpi_card("Negative / non-numeric", f"{rep['negative_values']:,} / {rep['non_numeric_values']:,}", "", "treated as missing", None, "block"),
    ], 3)


def ctx_gap() -> int:
    return int(db.get_setting("min_gap_interpolation_h"))


def _progress_cb():
    bar = st.progress(0.0, text="Starting…")
    return bar, (lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m))


def render() -> None:
    ui.page_header("Dataset Management", "Load real data, upload your own CSV, inspect quality and manage datasets")
    ds = dl.ensure_dataset()
    ui.demo_banner(ds)
    tabs = st.tabs(["Active dataset", "Real dataset (UCI)", "Upload CSV", "Dataset library"])

    # ================================================================ active
    with tabs[0]:
        df = dl.load_dataset(ds["path"])
        prof = prep.dataset_profile(df)
        meta = ds["meta"]
        rep = meta.get("quality", {})
        ui.kpi_row([
            ui.kpi_card("Hourly rows", f"{prof['rows']:,}", "", f"{prof['buildings']} building(s)", None, "table_rows"),
            ui.kpi_card("Period", f"{prof['start']:%b %Y} – {prof['end']:%b %Y}", "", f"{(prof['end'] - prof['start']).days:,} days", None, "date_range"),
            ui.kpi_card("Missing hours", f"{prof['missing_hours']:,}", "", f"{prof['imputed_hours']:,} filled by interpolation", None, "report"),
        ], 3)
        st.write("")
        with ui.card("prov", "Source & licence"):
            st.markdown(f"**{ds['name']}** — {meta.get('description', '')}")
            st.markdown(f"- **Source:** {meta.get('source', 'n/a')}\n- **Licence:** {meta.get('licence', 'n/a')}"
                        + (f"\n- **DOI:** {meta['doi']}" if meta.get("doi") else "") + (f"\n- **Authors:** {meta['authors']}" if meta.get("authors") else ""))
            if meta.get("is_synthetic"):
                st.warning("Synthetic demo data — not real measurements. Use the *Real dataset (UCI)* tab to download genuine data.")
            if meta.get("citation"):
                st.caption("Citation: " + meta["citation"])
        if rep:
            with ui.card("qual", "Data-quality report", "What the cleaning pipeline did to the raw file"):
                _quality_cards(rep)
                for n in rep.get("notes", []):
                    st.caption("• " + n)
        c1, c2 = st.columns(2)
        with c1, ui.card("stats", "Consumption statistics (kWh per hour)"):
            stt = pd.Series(prof["stats"]).rename({"count": "Hours", "mean": "Mean", "std": "Std", "min": "Min", "5%": "5th pct", "25%": "25th pct",
                                                   "50%": "Median", "75%": "75th pct", "95%": "95th pct", "max": "Max"})
            st.dataframe(stt.to_frame("kWh/h"), width="stretch", column_config={"kWh/h": st.column_config.NumberColumn(format="%.2f")})
        with c2, ui.card("miss", "Missing data by month", "% of hours without a value after cleaning"):
            mm = prep.missing_by_month(df)
            fig = go.Figure()
            for i, b in enumerate(sorted(mm["building"].unique())):
                g = mm[mm["building"] == b]
                fig.add_bar(x=g["month"], y=g["missing_pct"], name=b, marker_color=ui.SERIES_COLORS[i % 6])
            fig.update_layout(barmode="group")
            ui.show(fig, key="dm_miss", height=260, y_title="% missing")
        with ui.card("prev", "Preview & column information"):
            st.markdown("**Columns and data types**")
            info = dl.describe_columns(df.reset_index())
            st.dataframe(info, hide_index=True, width="stretch")
            st.markdown("**First rows**")
            n = st.slider("Rows to preview", 5, 200, 20, key="dm_prev_n")
            st.dataframe(df.reset_index().head(n), hide_index=True, width="stretch")
            st.download_button("Download cleaned dataset (CSV)", dl.dataset_to_csv_bytes(df), f"ecocast_{Path(ds['path']).stem}.csv", "text/csv", key="dm_dl_active")

    # ================================================================== UCI
    with tabs[1]:
        u = cfg.UCI_DATASET
        with ui.card("uci", u["name"], "A genuine, public dataset — no values are invented"):
            st.markdown(f"{u['description']}\n\n- **Source:** [{u['page']}]({u['page']})\n- **Licence:** {u['licence']}\n- **Authors:** {u['authors']}\n"
                        f"- **DOI:** {u['doi']}\n- **Size:** ~20 MB download, ~130 MB unpacked, 2,075,259 one-minute readings\n"
                        "- **Processing:** active power (kW, 1-min) → kWh, aggregated to hourly; `?` marks missing values; sub-meters (Wh) kept as extra columns.")
            raw = cfg.paths.raw / u["member_name"]
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Download from UCI and import", type="primary", key="dm_uci_dl", width="stretch"):
                    bar, cb = _progress_cb()
                    try:
                        path = dl.download_uci(cb)
                        dl.import_uci_file(path, cb, activate=True)
                        bar.empty()
                        ui.notify("UCI dataset imported and activated")
                        st.rerun()
                    except DatasetError as exc:
                        bar.empty()
                        st.error(str(exc))
            with c2:
                if raw.exists():
                    if st.button("Re-import the file already downloaded", key="dm_uci_re", width="stretch"):
                        bar, cb = _progress_cb()
                        try:
                            dl.import_uci_file(raw, cb)
                            bar.empty(); ui.notify("Imported"); st.rerun()
                        except DatasetError as exc:
                            bar.empty(); st.error(str(exc))
            st.markdown("**No internet in this environment?** Download the ZIP in your browser from the link above, unzip it, and upload "
                        "`household_power_consumption.txt` here:")
            up = st.file_uploader("household_power_consumption.txt", type=["txt", "csv"], key="dm_uci_up")
            if up is not None and st.button("Import uploaded UCI file", key="dm_uci_import"):
                bar, cb = _progress_cb()
                try:
                    cfg.paths.ensure()
                    dest = cfg.paths.raw / u["member_name"]
                    dest.write_bytes(up.getbuffer())
                    dl.import_uci_file(dest, cb)
                    bar.empty(); ui.notify("UCI dataset imported"); st.rerun()
                except DatasetError as exc:
                    bar.empty(); st.error(str(exc))

    # ================================================================ upload
    with tabs[2]:
        with ui.card("up", "Upload your own CSV", "Needs a date/time column and a consumption column, readings at least hourly"):
            st.markdown("**Expected format:** one row per reading, e.g. `timestamp,building,energy_kwh`. Separators `, ; tab |` are detected automatically. "
                        "Readings can be hourly, 30-min, 15-min or 1-min. Power (kW/W) or energy (kWh/Wh/MWh) are both supported.")
            f = st.file_uploader("CSV file", type=["csv", "txt"], key="dm_up_file")
        if f is not None:
            try:
                raw_df = dl.read_table(f)
            except DatasetError as exc:
                st.error(str(exc))
                return
            guess = dl.guess_columns(raw_df)
            cols = list(raw_df.columns)
            with ui.card("up2", "1 · Preview and raw-data checks"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows", f"{len(raw_df):,}")
                c2.metric("Fully duplicated rows", f"{int(raw_df.duplicated().sum()):,}")
                c3.metric("Cells missing", f"{int(raw_df.isna().sum().sum()):,}")
                st.dataframe(raw_df.head(15), hide_index=True, width="stretch")
                st.dataframe(dl.describe_columns(raw_df), hide_index=True, width="stretch")
            with ui.card("up3", "2 · Choose columns"):
                c1, c2 = st.columns(2)
                dt_col = c1.selectbox("Date/time column", cols, index=cols.index(guess["datetime"]) if guess["datetime"] in cols else 0, key="dm_dt")
                time_opts = ["(none)"] + [c for c in cols if c != dt_col]
                t_def = time_opts.index(guess["time"]) if guess["time"] in time_opts else 0
                time_col = c2.selectbox("Separate time column (optional)", time_opts, index=t_def, key="dm_time",
                                        help="Use when date and time are in different columns, like the UCI file.")
                num = [c for c in cols if c != dt_col]
                c1, c2 = st.columns(2)
                v_col = c1.selectbox("Consumption column", num, index=num.index(guess["value"]) if guess["value"] in num else 0, key="dm_val")
                unit_labels = list(prep.UNIT_CHOICES)
                unit_default = [k for k, v in prep.UNIT_CHOICES.items() if v == guess["unit"]]
                unit_label = c2.selectbox("Unit of the consumption column", unit_labels, index=unit_labels.index(unit_default[0]) if unit_default else 0, key="dm_unit",
                                          help="Energy per reading (kWh) or average power (kW) — power is converted to energy using the reading interval.")
                b_opts = ["(single building)"] + [c for c in cols if c not in (dt_col, v_col)]
                b_def = b_opts.index(guess["building"]) if guess["building"] in b_opts else 0
                b_col = st.selectbox("Building / meter column (optional)", b_opts, index=b_def, key="dm_bcol")
                c1, c2, c3 = st.columns(3)
                name = c1.text_input("Dataset name", value=Path(f.name).stem, key="dm_name")
                bname = c2.text_input("Building name (if single building)", value="Uploaded building", key="dm_bname", disabled=b_col != "(single building)")
                category = c3.selectbox("Building category", cfg.BUILDING_CATEGORIES, index=4, key="dm_cat")
            with ui.card("up4", "3 · Cleaning options"):
                s = db.get_all_settings()
                c1, c2, c3 = st.columns(3)
                gap = c1.number_input("Interpolate gaps up to (hours)", 0, 24, int(s["min_gap_interpolation_h"]), key="dm_gap")
                om = c2.selectbox("Outliers", ["cap", "remove", "keep"], index=["cap", "remove", "keep"].index(s["outlier_mode"]), key="dm_om",
                                  help="cap = limit extreme spikes to the threshold; remove = set to missing; keep = leave untouched")
                mult = c3.number_input("Outlier threshold (IQR multiples)", 1.0, 20.0, float(s["outlier_iqr_multiplier"]), 0.5, key="dm_mult")
                dropd = st.checkbox("Remove duplicate rows", value=True, key="dm_dd")
                replace = st.radio("After import", ["Make it the active dataset", "Keep current dataset active"], horizontal=True, key="dm_act")
            problems = dl.validate_mapping(raw_df, dt_col, v_col, None if time_col == "(none)" else time_col, prep.UNIT_CHOICES[unit_label])
            for p in problems:
                st.error(p)
            if st.button("Validate, clean and import", type="primary", key="dm_import", disabled=bool(problems) or not name.strip()):
                with st.spinner("Cleaning and aggregating to hourly kWh…"):
                    try:
                        opts = CleaningOptions(max_gap_interpolation_h=int(gap), outlier_mode=om, outlier_iqr_multiplier=float(mult), drop_duplicates=dropd)
                        _, rep = dl.import_uploaded_table(
                            raw_df, name.strip(), dt_col, v_col, prep.UNIT_CHOICES[unit_label],
                            time_col=None if time_col == "(none)" else time_col, building_col=None if b_col == "(single building)" else b_col,
                            building_name=bname.strip() or "Uploaded building", category=category, options=opts,
                            activate=replace.startswith("Make"))
                        st.session_state["dm_last_report"] = rep.to_dict()
                        ui.notify(f"Imported “{name}”: {rep.hours_total:,} hourly rows")
                        st.rerun()
                    except DatasetError as exc:
                        st.error(str(exc))
        if st.session_state.get("dm_last_report"):
            with ui.card("up5", "Last import — quality report"):
                _quality_cards(st.session_state["dm_last_report"])

    # ================================================================= library
    with tabs[3]:
        items = db.list_datasets()
        with ui.card("lib", "Stored datasets", "Switching or replacing the active dataset changes every page"):
            if not items:
                ui.empty_state("No datasets", "Create the demo dataset or import one.")
            for d in items:
                c1, c2, c3, c4 = st.columns([4, 1.5, 1.4, 1.2])
                tag = ui.badge("active", "measured") if d["is_active"] else ""
                c1.markdown(f"**{d['name']}** {tag}<br><span class='eco-note'>{d['source_type']} · {d['rows']:,} rows · {d['start_ts'][:10]} → {d['end_ts'][:10]}</span>", unsafe_allow_html=True)
                if not d["is_active"] and c2.button("Activate", key=f"dm_act_{d['id']}", width="stretch"):
                    db.set_active_dataset(d["id"]); ui.notify(f"Activated {d['name']}"); st.rerun()
                if Path(d["path"]).exists():
                    c3.download_button("CSV", dl.dataset_to_csv_bytes(dl.load_dataset(d["path"])), f"{Path(d['path']).stem}.csv", "text/csv", key=f"dm_dlx_{d['id']}", width="stretch")
                if c4.button("Delete", key=f"dm_del_{d['id']}", width="stretch", disabled=len(items) == 1 and d["is_active"] and False):
                    dl.delete_dataset(d["id"]); ui.notify("Dataset deleted"); st.rerun()
        c1, c2 = st.columns(2)
        if c1.button("Create / refresh synthetic demo dataset", key="dm_demo", width="stretch"):
            dl.create_demo_dataset(activate=True); ui.notify("Demo dataset created"); st.rerun()
        c2.caption("The demo set is clearly labelled synthetic. It makes the app usable offline and demonstrates the anomaly detector.")
