"""Loading, validating, registering and storing datasets."""
from __future__ import annotations

import io
import re
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from config import settings as cfg
from database import db
from src import preprocessing as prep
from src.preprocessing import CleaningOptions, DatasetError
from src.sample_data import DEMO_BUILDINGS, INJECTED_EVENTS, generate_demo_raw

NA_VALUES = ["?", "", "NA", "N/A", "n/a", "null", "NULL", "nan", "NaN", "-"]
REQUIRED_MIN_ROWS = 48


# ============================================================ reading tables
def _sniff_separator(sample: str) -> str:
    first_lines = "\n".join(sample.splitlines()[:5])
    counts = {sep: first_lines.count(sep) for sep in [",", ";", "\t", "|"]}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def read_table(source: Any, nrows: int | None = None) -> pd.DataFrame:
    """Read a CSV/TXT file (path or uploaded file object) with a friendly error."""
    try:
        if hasattr(source, "read"):
            head = source.read(8192)
            source.seek(0)
        else:
            with open(source, "rb") as fh:
                head = fh.read(8192)
        if not head.strip():
            raise DatasetError("The file is empty.")
        text = head.decode("utf-8", errors="replace")
        if "\x00" in text:
            raise DatasetError("This looks like a binary file, not a CSV. Please upload a .csv or .txt file.")
        sep = _sniff_separator(text)
        kwargs = dict(sep=sep, na_values=NA_VALUES, keep_default_na=True, nrows=nrows, low_memory=False)
        try:
            df = pd.read_csv(source, encoding="utf-8", **kwargs)
        except UnicodeDecodeError:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, encoding="latin-1", **kwargs)
    except DatasetError:
        raise
    except pd.errors.EmptyDataError:
        raise DatasetError("The file is empty or has no header row.")
    except pd.errors.ParserError as exc:
        raise DatasetError(f"The file could not be parsed as a CSV table: {exc}")
    except FileNotFoundError:
        raise DatasetError("File not found.")
    except Exception as exc:  # pragma: no cover - defensive
        raise DatasetError(f"Could not read the file: {exc}")
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] < 2:
        raise DatasetError("Only one column was found. A dataset needs at least a date/time column and a "
                           "consumption column (check the separator: comma, semicolon or tab).")
    if len(df) < REQUIRED_MIN_ROWS and nrows is None:
        raise DatasetError(f"The file only has {len(df)} rows. At least {REQUIRED_MIN_ROWS} readings are needed.")
    return df


def describe_columns(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        rows.append({
            "column": c,
            "data type": str(s.dtype),
            "non-null": int(s.notna().sum()),
            "missing": int(s.isna().sum()),
            "missing %": round(100 * s.isna().mean(), 2),
            "unique": int(s.nunique(dropna=True)),
            "example": "" if s.dropna().empty else str(s.dropna().iloc[0])[:30],
        })
    return pd.DataFrame(rows)


def guess_columns(df: pd.DataFrame) -> dict[str, Any]:
    """Heuristic suggestions for the column-mapping widgets."""
    cols = list(df.columns)
    low = {c: c.lower() for c in cols}
    date_col = next((c for c in cols if low[c] in ("date",)), None)
    time_col = next((c for c in cols if low[c] in ("time",)), None)
    dt_col = next((c for c in cols if any(k in low[c] for k in ("datetime", "timestamp", "date_time"))), None)
    if dt_col is None:
        dt_col = date_col or next((c for c in cols if "date" in low[c] or "time" in low[c]), cols[0])
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    value_col = None
    for key in ("global_active_power", "energy", "kwh", "consumption", "usage", "load", "power", "meter_reading", "reading", "demand"):
        value_col = next((c for c in numeric if key in low[c]), None)
        if value_col:
            break
    if value_col is None and numeric:
        value_col = numeric[0]
    unit = "kwh"
    if value_col:
        v = low[value_col]
        if "kwh" in v:
            unit = "kwh"
        elif re.search(r"(^|_)wh($|_)", v):
            unit = "wh"
        elif "mwh" in v:
            unit = "mwh"
        elif "power" in v or re.search(r"(^|_)kw($|_)", v):
            unit = "kw"
    building_col = next((c for c in cols if any(k in low[c] for k in ("building", "site", "meter_id", "facility"))), None)
    return {
        "datetime": dt_col,
        "time": time_col if (date_col and dt_col == date_col and time_col) else None,
        "value": value_col,
        "unit": unit,
        "building": building_col,
        "numeric_columns": numeric,
    }


def build_standard_frame(
    df: pd.DataFrame,
    datetime_col: str,
    value_col: str,
    time_col: str | None = None,
    building_col: str | None = None,
    extra_cols: dict[str, str] | None = None,
    date_format: str | None = None,
) -> pd.DataFrame:
    """Map user-selected columns to the standard names (timestamp, value, building, extras)."""
    for c in [datetime_col, value_col, time_col, building_col, *(extra_cols or {}).values()]:
        if c and c not in df.columns:
            raise DatasetError(f"Column '{c}' was not found in the file.")
    if datetime_col == value_col:
        raise DatasetError("The date/time column and the consumption column must be different columns.")
    ts_raw = df[datetime_col].astype("string")
    if time_col:
        ts_raw = ts_raw.str.strip() + " " + df[time_col].astype("string").str.strip()
    std = pd.DataFrame({"timestamp": ts_raw, "value": df[value_col]})
    if building_col:
        std["building"] = df[building_col]
    for new, old in (extra_cols or {}).items():
        std[new] = df[old]
    if date_format:
        std["timestamp"], _ = prep.parse_datetime_series(std["timestamp"], fmt=date_format)
    return std


# ============================================================ UCI dataset
def parse_uci_file(path: Path | str) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read ``household_power_consumption.txt`` into a standard frame.

    Values: Global_active_power in kW (1-minute average); Sub_metering_* in Wh.
    Missing values appear as '?' or as empty fields.
    """
    cols = ["Date", "Time", "Global_active_power", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
    try:
        df = pd.read_csv(path, sep=";", usecols=cols, na_values=NA_VALUES, low_memory=False,
                         dtype={"Date": "string", "Time": "string"})
    except ValueError as exc:
        raise DatasetError(f"This does not look like the UCI household power file (missing columns): {exc}")
    ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    std = pd.DataFrame({
        "timestamp": ts,
        "value": df["Global_active_power"],
        "sub1_kwh": df["Sub_metering_1"],
        "sub2_kwh": df["Sub_metering_2"],
        "sub3_kwh": df["Sub_metering_3"],
    })
    return std, {"sub1_kwh": "wh", "sub2_kwh": "wh", "sub3_kwh": "wh"}


def download_uci(progress: Callable[[float, str], None] | None = None, timeout: int = 60) -> Path:
    """Download and extract the real UCI dataset (needs internet access).

    Returns the path of the extracted text file inside ``data/raw``.
    """
    cfg.paths.ensure()
    dest_zip = cfg.paths.raw / "uci_household_power_consumption.zip"
    target = cfg.paths.raw / cfg.UCI_DATASET["member_name"]
    errors: list[str] = []
    for url in cfg.UCI_DATASET["urls"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ECOCAST-AI/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest_zip, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if progress and total:
                        progress(min(done / total, 1.0) * 0.8, f"Downloading... {done / 1e6:.1f} MB")
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url} -> {exc}")
    else:
        raise DatasetError(
            "Could not download the dataset. Check your internet connection, or download it manually from "
            f"{cfg.UCI_DATASET['page']} , unzip it, and upload 'household_power_consumption.txt' on this page.\n"
            + "\n".join(errors)
        )
    try:
        with zipfile.ZipFile(dest_zip) as zf:
            member = next((n for n in zf.namelist() if n.endswith(cfg.UCI_DATASET["member_name"])), None)
            if member is None:
                raise DatasetError("The downloaded archive does not contain household_power_consumption.txt.")
            if progress:
                progress(0.85, "Extracting...")
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile:
        raise DatasetError("The downloaded file is not a valid ZIP archive. Please try again.")
    return target


# ============================================================ storing / loading
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "dataset"


def save_dataset(
    hourly: pd.DataFrame,
    name: str,
    source_type: str,
    report: prep.QualityReport,
    meta: dict[str, Any] | None = None,
    activate: bool = True,
    building_defaults: dict[str, dict[str, Any]] | None = None,
    default_category: str = "Commercial",
) -> int:
    """Persist the hourly table, register the dataset and make sure its buildings exist."""
    cfg.paths.ensure()
    db.init_db()
    meta = dict(meta or {})
    meta["quality"] = report.to_dict()
    meta["extra_columns"] = [c for c in hourly.columns if c.endswith("_kwh") and c != "energy_kwh"]
    ds_id = db.register_dataset(
        name=name, source_type=source_type, path="", rows=len(hourly),
        start_ts=hourly.index.min(), end_ts=hourly.index.max(), meta=meta, activate=False,
    )
    path = cfg.paths.processed / f"ds{ds_id}_{_slug(name)[:40]}.parquet"
    hourly.to_parquet(path)
    with db.connect() as c:
        c.execute("UPDATE datasets SET path = ? WHERE id = ?", (str(path), ds_id))
    for b in hourly["building"].unique():
        extra = (building_defaults or {}).get(b, {})
        db.ensure_building(b, category=extra.pop("category", default_category) if extra else default_category, **extra)
    if activate:
        db.set_active_dataset(ds_id)
    return ds_id


def load_dataset(path: str | Path) -> pd.DataFrame:
    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        raise DatasetError(f"Could not read the stored dataset: {exc}")
    df.index.name = "timestamp"
    return df


def delete_dataset(dataset_id: int) -> None:
    ds = db.get_dataset(dataset_id)
    if not ds:
        return
    try:
        Path(ds["path"]).unlink(missing_ok=True)
    except OSError:
        pass
    shutil.rmtree(cfg.paths.models / f"ds{dataset_id}", ignore_errors=True)
    was_active = bool(ds["is_active"])
    db.delete_dataset(dataset_id)
    if was_active:
        remaining = db.list_datasets()
        if remaining:
            db.set_active_dataset(remaining[0]["id"])


def create_demo_dataset(activate: bool = True) -> int:
    raw = generate_demo_raw()
    options = CleaningOptions()
    hourly, report = prep.to_hourly(raw.rename(columns={"energy_kwh": "value"}), unit="kwh", options=options)
    meta = {
        "is_synthetic": True,
        "source": "Synthetic data generated by src/sample_data.py (seeded, reproducible)",
        "licence": "Project-generated; no third-party licence. NOT real measurements.",
        "description": ("Three simulated buildings (office, university, apartments), two years of hourly data. "
                        "Includes a few deliberately injected events (spike, overnight load, step change, outage) "
                        "so the anomaly detector can be demonstrated."),
        "injected_events": INJECTED_EVENTS,
    }
    defaults = {n: dict(m) for n, m in DEMO_BUILDINGS.items()}
    return save_dataset(hourly, cfg.DEMO_DATASET_NAME, "demo", report, meta, activate, defaults)


def import_uci_file(path: Path | str, progress: Callable[[float, str], None] | None = None, activate: bool = True) -> int:
    if progress:
        progress(0.88, "Reading 2 million readings...")
    std, extra_units = parse_uci_file(path)
    if progress:
        progress(0.93, "Cleaning and aggregating to hourly kWh...")
    options = _options_from_settings()
    hourly, report = prep.to_hourly(std, unit="kw", options=options, extra_units=extra_units,
                                    default_building="Household (UCI, Sceaux)")
    u = cfg.UCI_DATASET
    meta = {
        "is_synthetic": False,
        "source": u["page"],
        "licence": u["licence"],
        "doi": u["doi"],
        "authors": u["authors"],
        "description": u["description"],
        "submeters": u["submeters"],
        "citation": f"{u['authors']}. {u['name']}. UCI Machine Learning Repository. DOI: {u['doi']}. {u['licence']}.",
    }
    defaults = {"Household (UCI, Sceaux)": {"category": "Residential", "occupancy": None}}
    ds_id = save_dataset(hourly, u["name"], "uci", report, meta, activate, defaults, "Residential")
    if progress:
        progress(1.0, "Done")
    return ds_id


def _options_from_settings() -> CleaningOptions:
    s = db.get_all_settings()
    return CleaningOptions(
        max_gap_interpolation_h=int(s["min_gap_interpolation_h"]),
        outlier_mode=s["outlier_mode"],
        outlier_iqr_multiplier=float(s["outlier_iqr_multiplier"]),
    )


def import_uploaded_table(
    df: pd.DataFrame,
    name: str,
    datetime_col: str,
    value_col: str,
    unit: str,
    time_col: str | None = None,
    building_col: str | None = None,
    building_name: str = "Uploaded building",
    category: str = "Commercial",
    options: CleaningOptions | None = None,
    activate: bool = True,
    date_format: str | None = None,
) -> tuple[int, prep.QualityReport]:
    std = build_standard_frame(df, datetime_col, value_col, time_col, building_col, date_format=date_format)
    hourly, report = prep.to_hourly(std, unit=unit, options=options or _options_from_settings(),
                                    default_building=building_name)
    meta = {"is_synthetic": False, "source": "User upload", "licence": "User-provided data (not verified by ECOCAST AI)",
            "description": f"Uploaded file; columns used: {datetime_col}"
                           + (f" + {time_col}" if time_col else "") + f", {value_col} ({unit})."}
    ds_id = save_dataset(hourly, name, "upload", report, meta, activate, default_category=category)
    return ds_id, report


def validate_mapping(df: pd.DataFrame, datetime_col: str, value_col: str, time_col: str | None, unit: str) -> list[str]:
    """Return a list of human-readable problems (empty = OK) before processing."""
    problems = []
    if datetime_col == value_col:
        problems.append("Date/time and consumption cannot be the same column.")
    sample = df.head(2000)
    ts_raw = sample[datetime_col].astype("string")
    if time_col:
        ts_raw = ts_raw.str.strip() + " " + sample[time_col].astype("string").str.strip()
    ts, _ = prep.parse_datetime_series(ts_raw)
    ok = ts.notna().mean()
    if ok < 0.5:
        problems.append(f"Only {ok:.0%} of the sampled date/time values could be read as dates. Pick another column "
                        "(or select the separate time column).")
    vals = pd.to_numeric(sample[value_col], errors="coerce")
    if vals.notna().mean() < 0.5:
        problems.append(f"The consumption column '{value_col}' is mostly non-numeric.")
    elif (vals.dropna() < 0).mean() > 0.2:
        problems.append("More than 20 % of consumption values are negative; check the column and units.")
    if ok >= 0.5:
        s = pd.Series(ts.dropna().sort_values().unique())
        if len(s) > 2:
            med_h = s.diff().dropna().dt.total_seconds().median() / 3600
            if med_h > 1.0001:
                problems.append(f"Readings are about {med_h:.1f} h apart - hourly or finer data is required.")
    return problems


# ============================================================ bootstrap + access
def ensure_dataset() -> dict[str, Any]:
    """Make sure a dataset is active; create the labelled demo set on first run."""
    cfg.paths.ensure()
    db.init_db()
    active = db.get_active_dataset()
    if active and Path(active["path"]).exists():
        return active
    # stale registry entry (file removed): clean up and regenerate
    if active:
        db.delete_dataset(active["id"])
    existing = db.list_datasets()
    for ds in existing:
        if Path(ds["path"]).exists():
            db.set_active_dataset(ds["id"])
            return db.get_active_dataset()
    create_demo_dataset(activate=True)
    return db.get_active_dataset()


def dataset_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.reset_index().to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def rename_building_in_datasets(old: str, new: str) -> int:
    """Rename a building in every stored dataset and drop its trained models. Returns datasets changed."""
    changed = 0
    for ds in db.list_datasets():
        p = Path(ds["path"])
        if not p.exists():
            continue
        df = load_dataset(p)
        if old in set(df["building"].unique()):
            df["building"] = df["building"].replace({old: new})
            df.to_parquet(p)
            shutil.rmtree(cfg.paths.models / f"ds{ds['id']}", ignore_errors=True)
            changed += 1
    return changed
