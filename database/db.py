"""SQLite persistence for buildings, application settings and dataset registry."""
from __future__ import annotations

import copy
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import pandas as pd

from config import settings as cfg


class ValidationError(ValueError):
    """Raised when user-supplied building/setting values are invalid."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS buildings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL,
    area_m2 REAL,
    floors INTEGER,
    occupancy INTEGER,
    tariff_mode TEXT NOT NULL DEFAULT 'flat',
    flat_rate REAL NOT NULL,
    peak_rate REAL NOT NULL,
    offpeak_rate REAL NOT NULL,
    peak_start INTEGER NOT NULL DEFAULT 17,
    peak_end INTEGER NOT NULL DEFAULT 21,
    monthly_budget REAL,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    path TEXT NOT NULL,
    rows INTEGER,
    start_ts TEXT,
    end_ts TEXT,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}'
);
"""


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    cfg.paths.ensure()
    conn = sqlite3.connect(cfg.paths.db)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as c:
        c.executescript(SCHEMA)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ settings
def get_all_settings() -> dict[str, Any]:
    init_db()
    out = copy.deepcopy(cfg.DEFAULT_SETTINGS)
    with connect() as c:
        for row in c.execute("SELECT key, value FROM settings"):
            try:
                val = json.loads(row["value"])
            except json.JSONDecodeError:
                continue
            if isinstance(out.get(row["key"]), dict) and isinstance(val, dict):
                out[row["key"]].update(val)
            else:
                out[row["key"]] = val
    return out


def get_setting(key: str) -> Any:
    return get_all_settings().get(key)


def set_setting(key: str, value: Any) -> None:
    if key not in cfg.DEFAULT_SETTINGS:
        raise ValidationError(f"Unknown setting '{key}'.")
    init_db()
    with connect() as c:
        c.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )


def set_settings(values: dict[str, Any]) -> None:
    for k, v in values.items():
        set_setting(k, v)


def reset_settings() -> None:
    init_db()
    with connect() as c:
        c.execute("DELETE FROM settings")


# ----------------------------------------------------------------- buildings
BUILDING_FIELDS = [
    "name", "category", "area_m2", "floors", "occupancy", "tariff_mode", "flat_rate",
    "peak_rate", "offpeak_rate", "peak_start", "peak_end", "monthly_budget", "notes",
]


def _clean_building(values: dict[str, Any]) -> dict[str, Any]:
    v = dict(values)
    name = str(v.get("name", "")).strip()
    if not name:
        raise ValidationError("Building name is required.")
    if v.get("category") not in cfg.BUILDING_CATEGORIES:
        raise ValidationError(f"Category must be one of: {', '.join(cfg.BUILDING_CATEGORIES)}.")

    def _num(key, kind=float, minimum=0.0, allow_none=True, strict_positive=False):
        raw = v.get(key)
        if raw in (None, "") or (isinstance(raw, float) and pd.isna(raw)):
            if allow_none:
                return None
            raise ValidationError(f"{key} is required.")
        try:
            val = kind(raw)
        except (TypeError, ValueError):
            raise ValidationError(f"{key} must be a number.")
        if (strict_positive and val <= 0) or val < minimum:
            raise ValidationError(f"{key} must be {'greater than' if strict_positive else 'at least'} {minimum}.")
        return val

    s = cfg.DEFAULT_SETTINGS
    mode = v.get("tariff_mode", s["default_tariff_mode"])
    if mode not in ("flat", "tou"):
        raise ValidationError("Tariff mode must be 'flat' or 'tou'.")
    out = {
        "name": name,
        "category": v["category"],
        "area_m2": _num("area_m2", strict_positive=True),
        "floors": _num("floors", int, 1),
        "occupancy": _num("occupancy", int, 0),
        "tariff_mode": mode,
        "flat_rate": _num("flat_rate", float, 0.0, allow_none=False) if v.get("flat_rate") not in (None, "") else s["default_flat_rate"],
        "peak_rate": _num("peak_rate", float, 0.0, allow_none=False) if v.get("peak_rate") not in (None, "") else s["default_peak_rate"],
        "offpeak_rate": _num("offpeak_rate", float, 0.0, allow_none=False) if v.get("offpeak_rate") not in (None, "") else s["default_offpeak_rate"],
        "peak_start": int(v.get("peak_start", s["default_peak_start"])),
        "peak_end": int(v.get("peak_end", s["default_peak_end"])),
        "monthly_budget": _num("monthly_budget", float, 0.0),
        "notes": str(v.get("notes", "") or ""),
    }
    for k in ("peak_start", "peak_end"):
        if not 0 <= out[k] <= 24:
            raise ValidationError("Peak hours must be between 0 and 24.")
    return out


def list_buildings() -> pd.DataFrame:
    init_db()
    with connect() as c:
        rows = c.execute("SELECT * FROM buildings ORDER BY name COLLATE NOCASE").fetchall()
    cols = ["id"] + BUILDING_FIELDS + ["created_at"]
    return pd.DataFrame([dict(r) for r in rows], columns=cols)


def get_building(name: str) -> dict[str, Any] | None:
    init_db()
    with connect() as c:
        row = c.execute("SELECT * FROM buildings WHERE name = ?", (name,)).fetchone()
    return dict(row) if row else None


def add_building(**values: Any) -> int:
    init_db()
    clean = _clean_building(values)
    with connect() as c:
        if c.execute("SELECT 1 FROM buildings WHERE name = ? COLLATE NOCASE", (clean["name"],)).fetchone():
            raise ValidationError(f"A building named '{clean['name']}' already exists.")
        cols = ", ".join(clean) + ", created_at"
        marks = ", ".join("?" for _ in clean) + ", ?"
        cur = c.execute(f"INSERT INTO buildings ({cols}) VALUES ({marks})", [*clean.values(), _now()])
        return int(cur.lastrowid)


def update_building(building_id: int, **values: Any) -> None:
    init_db()
    clean = _clean_building(values)
    with connect() as c:
        clash = c.execute(
            "SELECT id FROM buildings WHERE name = ? COLLATE NOCASE AND id != ?", (clean["name"], building_id)
        ).fetchone()
        if clash:
            raise ValidationError(f"A building named '{clean['name']}' already exists.")
        sets = ", ".join(f"{k} = ?" for k in clean)
        cur = c.execute(f"UPDATE buildings SET {sets} WHERE id = ?", [*clean.values(), building_id])
        if cur.rowcount == 0:
            raise ValidationError("Building not found.")


def delete_building(building_id: int) -> None:
    init_db()
    with connect() as c:
        c.execute("DELETE FROM buildings WHERE id = ?", (building_id,))


def ensure_building(name: str, category: str = "Commercial", **extra: Any) -> None:
    """Register a building that appears in a dataset but not yet in the DB."""
    if get_building(name) is None:
        s = get_all_settings()
        add_building(
            name=name,
            category=category,
            tariff_mode=s["default_tariff_mode"],
            flat_rate=s["default_flat_rate"],
            peak_rate=s["default_peak_rate"],
            offpeak_rate=s["default_offpeak_rate"],
            peak_start=s["default_peak_start"],
            peak_end=s["default_peak_end"],
            **extra,
        )


# ------------------------------------------------------------------ datasets
def register_dataset(name: str, source_type: str, path: str, rows: int, start_ts, end_ts,
                     meta: dict[str, Any] | None = None, activate: bool = True) -> int:
    init_db()
    with connect() as c:
        cur = c.execute(
            "INSERT INTO datasets(name, source_type, path, rows, start_ts, end_ts, is_active, created_at, meta_json) "
            "VALUES(?,?,?,?,?,?,0,?,?)",
            (name, source_type, str(path), int(rows), str(start_ts), str(end_ts), _now(), json.dumps(meta or {}, default=str)),
        )
        ds_id = int(cur.lastrowid)
    if activate:
        set_active_dataset(ds_id)
    return ds_id


def set_active_dataset(dataset_id: int) -> None:
    with connect() as c:
        c.execute("UPDATE datasets SET is_active = 0")
        c.execute("UPDATE datasets SET is_active = 1 WHERE id = ?", (dataset_id,))


def _dataset_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["meta"] = json.loads(d.pop("meta_json") or "{}")
    return d


def get_active_dataset() -> dict[str, Any] | None:
    init_db()
    with connect() as c:
        row = c.execute("SELECT * FROM datasets WHERE is_active = 1 ORDER BY id DESC LIMIT 1").fetchone()
    return _dataset_row(row) if row else None


def list_datasets() -> list[dict[str, Any]]:
    init_db()
    with connect() as c:
        rows = c.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
    return [_dataset_row(r) for r in rows]


def get_dataset(dataset_id: int) -> dict[str, Any] | None:
    init_db()
    with connect() as c:
        row = c.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    return _dataset_row(row) if row else None


def delete_dataset(dataset_id: int) -> None:
    init_db()
    with connect() as c:
        c.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
