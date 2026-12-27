import io

import numpy as np
import pandas as pd
import pytest

from database import db
from src import data_loader as dl
from src.preprocessing import DatasetError


def _uci_fixture(path, minutes=60 * 24 * 3):
    """A tiny file in the EXACT layout of the UCI household file (semicolons, '?' for missing, dd/mm/yyyy).
    Test fixture only - it is not real UCI data."""
    idx = pd.date_range("2007-01-01 00:00", periods=minutes, freq="min")
    header = "Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;Sub_metering_1;Sub_metering_2;Sub_metering_3"
    lines = [header]
    for i, t in enumerate(idx):
        values = ";".join(["?"] * 7) if 500 <= i < 520 else "1.200;0.100;240.0;5.0;1.0;2.0;3.0"
        lines.append(f"{t:%d/%m/%Y};{t:%H:%M:%S};{values}")
    path.write_text("\n".join(lines))


def test_read_table_ok_and_sniffs_separator(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("timestamp;energy_kwh\n" + "\n".join(f"2024-01-0{1 + h // 24} {h % 24:02d}:00;{h}" for h in range(72)))
    df = dl.read_table(p)
    assert list(df.columns) == ["timestamp", "energy_kwh"] and len(df) == 72


@pytest.mark.parametrize("content,msg", [("", "empty"), ("a\n1\n2\n", "one column"), ("a,b\n1,2\n", "rows")])
def test_read_table_friendly_errors(tmp_path, content, msg):
    p = tmp_path / "x.csv"; p.write_text(content)
    with pytest.raises(DatasetError, match=msg):
        dl.read_table(p)


def test_binary_file_rejected(tmp_path):
    p = tmp_path / "x.csv"; p.write_bytes(b"\x00\x01\x02" * 100)
    with pytest.raises(DatasetError, match="binary"):
        dl.read_table(p)


def test_guess_columns():
    df = pd.DataFrame({"Date": ["x"], "Time": ["y"], "Global_active_power": [1.0], "Sub": [2.0]})
    g = dl.guess_columns(df)
    assert g["datetime"] == "Date" and g["time"] == "Time" and g["value"] == "Global_active_power" and g["unit"] == "kw"


def test_uci_file_parse_and_import(tmp_path):
    f = tmp_path / "household_power_consumption.txt"; _uci_fixture(f)
    std, extra = dl.parse_uci_file(f)
    assert extra == {"sub1_kwh": "wh", "sub2_kwh": "wh", "sub3_kwh": "wh"} and std["value"].isna().sum() == 20
    ds_id = dl.import_uci_file(f)
    ds = db.get_dataset(ds_id)
    assert ds["meta"]["licence"].startswith("Creative Commons") and not ds["meta"]["is_synthetic"]
    df = dl.load_dataset(ds["path"])
    # 1.2 kW for an hour = 1.2 kWh ; sub-meters 1 Wh/min * 60 = 0.06 kWh per hour
    assert df["energy_kwh"].dropna().iloc[5] == pytest.approx(1.2)
    assert df["sub1_kwh"].dropna().iloc[5] == pytest.approx(0.06)


def test_demo_dataset_created_and_labelled():
    ds = dl.ensure_dataset()
    assert ds["meta"]["is_synthetic"] and "DEMO" in ds["name"]
    assert len(db.list_buildings()) == 3
    df = dl.load_dataset(ds["path"])
    assert df.index.is_monotonic_increasing and df["building"].nunique() == 3


def test_ensure_dataset_recovers_when_file_deleted():
    ds = dl.ensure_dataset()
    import pathlib; pathlib.Path(ds["path"]).unlink()
    ds2 = dl.ensure_dataset()
    assert pathlib.Path(ds2["path"]).exists()


def test_upload_import_with_time_column_and_building():
    n = 24 * 5
    idx = pd.date_range("2024-05-01", periods=n, freq="h")
    raw = pd.DataFrame({"d": idx.strftime("%Y-%m-%d"), "t": idx.strftime("%H:%M:%S"), "kwh": np.arange(n) % 7 + 1.0, "site": "Library"})
    ds_id, rep = dl.import_uploaded_table(raw, "mine", "d", "kwh", "kwh", time_col="t", building_col="site")
    assert rep.hours_total == n and db.get_building("Library") is not None
    assert db.get_active_dataset()["id"] == ds_id


def test_validate_mapping_flags_bad_choices():
    raw = pd.DataFrame({"a": ["foo"] * 100, "b": ["bar"] * 100})
    problems = dl.validate_mapping(raw, "a", "b", None, "kwh")
    assert any("date" in p.lower() for p in problems) and any("non-numeric" in p for p in problems)
    assert dl.validate_mapping(raw, "a", "a", None, "kwh")


def test_rename_building_in_dataset():
    ds = dl.ensure_dataset()
    assert dl.rename_building_in_datasets("Demo Office Tower", "HQ") == 1
    assert "HQ" in set(dl.load_dataset(ds["path"])["building"])


def test_delete_dataset_activates_remaining():
    a = dl.ensure_dataset()["id"]
    b = dl.create_demo_dataset(activate=True)
    dl.delete_dataset(b)
    assert db.get_active_dataset()["id"] == a
