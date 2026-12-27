"""Cleaning and standardisation of raw meter data into a tidy HOURLY kWh table.

Output schema (index = hourly ``timestamp``)::

    building        str      building name
    energy_kwh      float    energy used in that hour (NaN = unknown)
    imputed         bool     True if a short gap was filled by interpolation
    outlier_flag    bool     True if an extreme outlier was capped/removed
    <extra cols>    float    optional sub-meters in kWh (e.g. sub1_kwh)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


class DatasetError(ValueError):
    """A dataset problem that should be shown to the user in plain language."""


UNIT_CHOICES = {
    "kWh per reading (energy)": "kwh",
    "Wh per reading (energy)": "wh",
    "MWh per reading (energy)": "mwh",
    "kW average power": "kw",
    "W average power": "w",
}


@dataclass
class CleaningOptions:
    max_gap_interpolation_h: int = 3
    outlier_mode: str = "cap"  # cap | remove | keep
    outlier_iqr_multiplier: float = 6.0
    min_hour_coverage: float = 0.5
    drop_duplicates: bool = True


@dataclass
class QualityReport:
    rows_raw: int = 0
    invalid_timestamps: int = 0
    non_numeric_values: int = 0
    duplicate_rows: int = 0
    duplicate_timestamps: int = 0
    negative_values: int = 0
    outliers_handled: int = 0
    outlier_mode: str = "cap"
    hours_total: int = 0
    hours_missing_before_fill: int = 0
    hours_interpolated: int = 0
    hours_missing_final: int = 0
    completeness_pct: float = 100.0
    start: str = ""
    end: str = ""
    interval_minutes: float = 60.0
    buildings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ helpers
def convert_to_kwh(values: pd.Series, unit: str, interval_hours: float) -> pd.Series:
    """Convert readings to kWh *per reading interval*."""
    unit = unit.lower()
    if unit == "kwh":
        return values
    if unit == "wh":
        return values / 1000.0
    if unit == "mwh":
        return values * 1000.0
    if unit == "kw":
        return values * interval_hours
    if unit == "w":
        return values * interval_hours / 1000.0
    raise DatasetError(f"Unsupported unit '{unit}'.")


def _descending_steps(ts: pd.Series) -> int:
    v = ts.dropna()
    return int((v.diff().dropna() < pd.Timedelta(0)).sum())


def parse_datetime_series(raw: pd.Series, fmt: str | None = None) -> tuple[pd.Series, list[str]]:
    """Parse timestamps using ONE convention for the whole column.

    Day-first vs month-first is decided by (1) which reading parses more values, then
    (2) which reading keeps a time series closest to chronological order. If still
    ambiguous, month-first is used and the user is told.
    """
    import warnings

    notes: list[str] = []
    if pd.api.types.is_datetime64_any_dtype(raw):
        ts = raw
    elif fmt:
        ts = pd.to_datetime(raw, format=fmt, errors="coerce")
    else:
        text = raw.astype("string").str.strip()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = pd.to_datetime(text, errors="coerce", dayfirst=False)
            b = pd.to_datetime(text, errors="coerce", dayfirst=True)
        na, nb = int(a.notna().sum()), int(b.notna().sum())
        if nb > na:
            ts = b
            notes.append("Dates were read as day-first (DD/MM/YYYY).")
        elif na > nb:
            ts = a
        elif na and not a.equals(b):  # both readings valid: genuinely ambiguous
            da, db_ = _descending_steps(a), _descending_steps(b)
            if db_ < da:
                ts = b
                notes.append("Dates were read as day-first (DD/MM/YYYY) because that keeps the readings in time order.")
            else:
                ts = a
                notes.append("Ambiguous date format (e.g. 03/04/2024) was read as month-first (MM/DD/YYYY). "
                             "If your file uses day-first dates, convert the column to ISO format (YYYY-MM-DD) first.")
        else:
            ts = a
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    return ts, notes


def _nan_runs_fillable(series: pd.Series, max_gap: int) -> pd.Series:
    isna = series.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    return isna & (run_len <= max_gap)


def _hourly_energy(kwh: pd.Series, expected: int, min_cov: float) -> pd.Series:
    agg = kwh.resample("1h").agg(["sum", "count"])
    cov_ok = agg["count"] >= max(1, min_cov * expected)
    hourly = (agg["sum"] / agg["count"].where(agg["count"] > 0) * expected).where(cov_ok)
    return hourly.astype(float)


# --------------------------------------------------------------- main entry
def to_hourly(
    std: pd.DataFrame,
    unit: str,
    options: CleaningOptions | None = None,
    extra_units: dict[str, str] | None = None,
    default_building: str = "Building 1",
) -> tuple[pd.DataFrame, QualityReport]:
    """Turn a standardised raw frame into the hourly table described above.

    ``std`` needs columns ``timestamp`` and ``value`` and may have ``building``
    plus any extra numeric columns listed in ``extra_units`` (name -> unit).
    """
    options = options or CleaningOptions()
    extra_units = extra_units or {}
    if not {"timestamp", "value"}.issubset(std.columns):
        raise DatasetError("Internal error: standardised data must contain 'timestamp' and 'value'.")
    rep = QualityReport(rows_raw=len(std), outlier_mode=options.outlier_mode)
    if len(std) == 0:
        raise DatasetError("The dataset has no rows.")

    df = std.copy()
    df["timestamp"], notes = parse_datetime_series(df["timestamp"])
    rep.notes += notes
    bad_ts = df["timestamp"].isna()
    rep.invalid_timestamps = int(bad_ts.sum())
    df = df.loc[~bad_ts]
    if df.empty:
        raise DatasetError("None of the values in the date/time column could be read as dates. "
                           "Check that you selected the right column.")
    if rep.invalid_timestamps > 0.5 * rep.rows_raw:
        raise DatasetError(f"More than half of the date/time values ({rep.invalid_timestamps:,} of "
                           f"{rep.rows_raw:,}) could not be parsed. Check the selected date/time column.")
    if "building" not in df.columns:
        df["building"] = default_building
    df["building"] = df["building"].astype(str).str.strip().replace({"": default_building, "nan": default_building})

    if options.drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        rep.duplicate_rows = before - len(df)

    frames = []
    intervals = []
    for name, g in df.groupby("building", sort=True):
        g = g.sort_values("timestamp", kind="stable")
        before = len(g)
        g = g.drop_duplicates("timestamp", keep="first")
        rep.duplicate_timestamps += before - len(g)
        if len(g) < 2:
            raise DatasetError(f"Building '{name}' has fewer than 2 readings.")
        steps = g["timestamp"].diff().dropna().dt.total_seconds() / 3600.0
        steps = steps[steps > 0]
        dt_h = float(steps.median())
        if dt_h > 1.0 + 1e-6:
            raise DatasetError(
                f"The readings for '{name}' are about {dt_h:.1f} hours apart. ECOCAST AI needs readings at least "
                "every hour (hourly, 30-minute, 15-minute or 1-minute data). Daily or monthly data is not supported yet."
            )
        intervals.append(dt_h * 60)
        expected = max(1, int(round(1.0 / dt_h)))

        raw_val = g["value"]
        val = pd.to_numeric(raw_val, errors="coerce")
        rep.non_numeric_values += int((val.isna() & raw_val.notna() & (raw_val.astype("string").str.strip() != "")).sum())
        kwh = convert_to_kwh(val, unit, dt_h)
        neg = kwh < 0
        rep.negative_values += int(neg.sum())
        kwh = kwh.mask(neg)
        kwh.index = pd.DatetimeIndex(g["timestamp"])
        hourly = _hourly_energy(kwh, expected, options.min_hour_coverage)

        rep.hours_missing_before_fill += int(hourly.isna().sum())

        outlier = pd.Series(False, index=hourly.index)
        if options.outlier_mode != "keep" and hourly.notna().sum() > 10:
            q1, q3 = hourly.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                upper = q3 + options.outlier_iqr_multiplier * iqr
                outlier = hourly > upper
                rep.outliers_handled += int(outlier.sum())
                if options.outlier_mode == "cap":
                    hourly = hourly.mask(outlier, upper)
                elif options.outlier_mode == "remove":
                    hourly = hourly.mask(outlier)

        fillable = _nan_runs_fillable(hourly, options.max_gap_interpolation_h)
        interp = hourly.interpolate(method="time", limit_area="inside")
        imputed = fillable & interp.notna()
        hourly = hourly.where(~imputed, interp)
        rep.hours_interpolated += int(imputed.sum())

        first, last = hourly.first_valid_index(), hourly.last_valid_index()
        if first is None:
            raise DatasetError(f"Building '{name}' has no usable numeric readings.")
        hourly = hourly.loc[first:last]
        out = pd.DataFrame({
            "building": name,
            "energy_kwh": hourly,
            "imputed": imputed.reindex(hourly.index, fill_value=False),
            "outlier_flag": outlier.reindex(hourly.index, fill_value=False),
        })
        for col, col_unit in extra_units.items():
            if col not in g.columns:
                continue
            ev = pd.to_numeric(g[col], errors="coerce")
            ev = convert_to_kwh(ev, col_unit, dt_h).clip(lower=0)
            ev.index = pd.DatetimeIndex(g["timestamp"])
            out[col] = _hourly_energy(ev, expected, options.min_hour_coverage).reindex(out.index)
        out.index.name = "timestamp"
        frames.append(out)

    result = pd.concat(frames).sort_index()
    result.index.name = "timestamp"
    rep.hours_total = int(len(result))
    rep.hours_missing_final = int(result["energy_kwh"].isna().sum())
    rep.completeness_pct = round(100.0 * (1 - rep.hours_missing_final / max(rep.hours_total, 1)), 2)
    rep.start = str(result.index.min())
    rep.end = str(result.index.max())
    rep.interval_minutes = round(float(np.median(intervals)), 2)
    rep.buildings = sorted(result["building"].unique().tolist())
    return result, rep


# --------------------------------------------------------------- profiling
def dataset_profile(hourly: pd.DataFrame) -> dict:
    """Statistics and data-quality information about a processed hourly dataset."""
    e = hourly["energy_kwh"]
    per_building = (
        hourly.groupby("building")["energy_kwh"]
        .agg(hours="size", missing=lambda s: int(s.isna().sum()), total_kwh="sum", mean_kwh="mean", max_kwh="max")
        .reset_index()
    )
    return {
        "rows": int(len(hourly)),
        "start": hourly.index.min(),
        "end": hourly.index.max(),
        "buildings": int(hourly["building"].nunique()),
        "missing_hours": int(e.isna().sum()),
        "imputed_hours": int(hourly["imputed"].sum()) if "imputed" in hourly else 0,
        "outlier_hours": int(hourly["outlier_flag"].sum()) if "outlier_flag" in hourly else 0,
        "stats": e.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_dict(),
        "per_building": per_building,
    }


def missing_by_month(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly[["building", "energy_kwh"]].copy()
    df["month"] = df.index.to_period("M").astype(str)
    out = df.groupby(["building", "month"])["energy_kwh"].apply(lambda s: 100 * s.isna().mean()).reset_index()
    out.columns = ["building", "month", "missing_pct"]
    return out
