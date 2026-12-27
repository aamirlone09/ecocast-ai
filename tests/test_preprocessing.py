import numpy as np
import pandas as pd
import pytest

from src import preprocessing as prep
from src.preprocessing import CleaningOptions, DatasetError


def _std(n=96, step="h", start="2024-03-01", val=2.0):
    idx = pd.date_range(start, periods=n, freq=step)
    return pd.DataFrame({"timestamp": idx.astype(str), "value": val})


def test_hourly_kwh_passthrough():
    out, rep = prep.to_hourly(_std(), "kwh")
    assert len(out) == 96 and out["energy_kwh"].eq(2.0).all()
    assert rep.completeness_pct == 100 and rep.interval_minutes == 60


def test_power_kw_one_minute_converts_to_kwh():
    std = _std(n=60 * 48, step="min", val=3.0)  # constant 3 kW for 48 h
    out, rep = prep.to_hourly(std, "kw")
    assert np.allclose(out["energy_kwh"], 3.0)  # 3 kW for one hour = 3 kWh
    assert rep.interval_minutes == pytest.approx(1.0)


def test_wh_and_mwh_units():
    assert prep.convert_to_kwh(pd.Series([1000.0]), "wh", 1).iloc[0] == 1.0
    assert prep.convert_to_kwh(pd.Series([2.0]), "mwh", 1).iloc[0] == 2000.0


def test_duplicates_removed_and_counted():
    std = _std()
    dup = pd.concat([std, std.iloc[:5]])
    out, rep = prep.to_hourly(dup, "kwh")
    assert rep.duplicate_rows == 5 and len(out) == 96


def test_repeated_timestamp_with_different_value_keeps_first():
    std = _std()
    extra = std.iloc[[3]].copy(); extra["value"] = 99.0
    out, rep = prep.to_hourly(pd.concat([std, extra]), "kwh", CleaningOptions(outlier_mode="keep"))
    assert rep.duplicate_timestamps == 1 and out["energy_kwh"].max() == 2.0


def test_short_gap_interpolated_long_gap_left_missing():
    std = _std(n=100)
    std.loc[10:11, "value"] = np.nan   # 2 h gap -> filled
    std.loc[40:49, "value"] = np.nan   # 10 h gap -> stays missing
    out, rep = prep.to_hourly(std, "kwh", CleaningOptions(max_gap_interpolation_h=3))
    assert rep.hours_interpolated == 2
    assert out["energy_kwh"].isna().sum() == 10 and out["imputed"].sum() == 2


def test_missing_rows_become_nan_hours():
    std = _std(n=100).drop(index=range(30, 40))  # rows absent altogether
    out, _ = prep.to_hourly(std, "kwh", CleaningOptions(max_gap_interpolation_h=3))
    assert out["energy_kwh"].isna().sum() == 10


def test_outlier_capped_not_deleted():
    std = _std(n=200); std.loc[50, "value"] = 5000.0
    std["value"] += np.random.default_rng(1).normal(0, 0.1, 200)
    out, rep = prep.to_hourly(std, "kwh", CleaningOptions(outlier_mode="cap"))
    assert rep.outliers_handled == 1 and out["energy_kwh"].max() < 100 and out["outlier_flag"].sum() == 1


def test_outlier_remove_mode_marks_missing():
    std = _std(n=200); std.loc[50, "value"] = 5000.0
    std["value"] += np.random.default_rng(1).normal(0, 0.1, 200)
    out, _ = prep.to_hourly(std, "kwh", CleaningOptions(outlier_mode="remove", max_gap_interpolation_h=0))
    assert out["energy_kwh"].isna().sum() == 1


def test_negative_and_text_values_become_missing():
    std = _std(n=100).astype({"value": object})
    std.loc[5, "value"] = -3.0; std.loc[6, "value"] = "abc"
    out, rep = prep.to_hourly(std, "kwh", CleaningOptions(max_gap_interpolation_h=0))
    assert rep.negative_values == 1 and rep.non_numeric_values == 1 and out["energy_kwh"].isna().sum() == 2


def test_day_first_dates_detected():
    std = pd.DataFrame({"timestamp": [f"{d:02d}/03/2024 {h:02d}:00" for d in range(13, 17) for h in range(24)], "value": 1.0})
    out, rep = prep.to_hourly(std, "kwh")
    assert out.index.min() == pd.Timestamp("2024-03-13") and out.index.max() == pd.Timestamp("2024-03-16 23:00")


def test_ambiguous_dates_warn_user():
    std = pd.DataFrame({"timestamp": [f"{d:02d}/03/2024 {h:02d}:00" for d in range(1, 5) for h in range(24)], "value": 1.0})
    _, rep = prep.to_hourly(std, "kwh")
    assert any("Ambiguous" in n for n in rep.notes)


def test_mixed_formats_not_silently_mixed():
    ts, _ = prep.parse_datetime_series(pd.Series(["13/03/2024 10:00", "05/03/2024 10:00"]))
    assert ts.iloc[1].month == 3  # same convention applied to both rows (day-first)


def test_invalid_timestamps_raise_clear_error():
    std = pd.DataFrame({"timestamp": ["foo"] * 50, "value": 1.0})
    with pytest.raises(DatasetError, match="date/time"):
        prep.to_hourly(std, "kwh")


def test_daily_data_rejected_with_explanation():
    with pytest.raises(DatasetError, match="hours apart"):
        prep.to_hourly(_std(n=40, step="D"), "kwh")


def test_empty_raises():
    with pytest.raises(DatasetError):
        prep.to_hourly(pd.DataFrame({"timestamp": [], "value": []}), "kwh")


def test_multiple_buildings_kept_separate():
    a, b = _std(), _std(val=5.0); a["building"], b["building"] = "A", "B"
    out, rep = prep.to_hourly(pd.concat([a, b]), "kwh")
    assert rep.buildings == ["A", "B"] and out.groupby("building")["energy_kwh"].mean().to_dict() == {"A": 2.0, "B": 5.0}


def test_profile_and_missing_by_month():
    out, _ = prep.to_hourly(_std(n=100), "kwh")
    p = prep.dataset_profile(out)
    assert p["rows"] == 100 and p["buildings"] == 1
    assert not prep.missing_by_month(out).empty
