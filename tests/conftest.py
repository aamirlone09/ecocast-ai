import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings as cfg  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_root(tmp_path):
    """Every test gets its own data/model/database folders."""
    old = cfg.paths.root
    cfg.set_root(tmp_path)
    yield tmp_path
    cfg.paths.root = old


def make_series(days=150, seed=0, start="2024-01-01"):
    """Clean synthetic hourly load with daily + weekly pattern (test fixture, not app data)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq="h")
    h, d = idx.hour.values, idx.dayofweek.values
    base = 40 + 60 * ((h >= 8) & (h < 18)) * (d < 5) + 5 * np.sin(2 * np.pi * idx.dayofyear.values / 365)
    return pd.Series(base * np.exp(rng.normal(0, 0.03, len(idx))), index=idx, name="energy_kwh")


@pytest.fixture
def series():
    return make_series()


@pytest.fixture
def frame(series):
    df = pd.DataFrame({"energy_kwh": series})
    df["building"] = "B1"
    df["rate"] = 0.2
    df["cost"] = df["energy_kwh"] * df["rate"]
    return df
