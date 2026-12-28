"""Central configuration for ECOCAST AI.

Everything that is a "magic number" lives here so it can be documented in one
place (and edited from the Settings page where it makes sense).
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (root can be re-pointed in tests with ``set_root``)
# --------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _Paths:
    def __init__(self, root: Path):
        self.root = Path(root)

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def db(self) -> Path:
        return self.root / "database" / "ecocast.db"

    @property
    def assets(self) -> Path:
        return _PROJECT_ROOT / "assets"

    def ensure(self) -> None:
        for p in (self.raw, self.processed, self.models, self.db.parent):
            p.mkdir(parents=True, exist_ok=True)


# ECOCAST_HOME lets you keep data/models/database in another folder (used for safe end-to-end testing).
paths = _Paths(Path(os.environ.get("ECOCAST_HOME") or _PROJECT_ROOT))


def set_root(root: Path | str) -> None:
    """Point all data/model/database paths at another folder (used by tests)."""
    paths.root = Path(root)
    paths.ensure()


# --------------------------------------------------------------------------
# Brand palette (cream, orange, blue, black)
# --------------------------------------------------------------------------
PALETTE = {
    "primary": "#FFE3CC",
    "secondary": "#2F6FDB",
    "background": "#FFF5E4",
    "surface": "#FFFFFF",
    "text": "#111111",
    "muted": "#5E5A52",
    "accent": "#F26A1B",
    "border": "#EBDDC3",
    # Semantic colours used sparingly for severity / warnings only
    "high": "#D62828",
    "medium": "#F2A900",
    "low": "#2F6FDB",
    "deep": "#1A4B9C",  # dark blue for contrast in charts
}

# --------------------------------------------------------------------------
# Building categories and category profiles
# --------------------------------------------------------------------------
BUILDING_CATEGORIES = ["University", "Hospital", "Office", "Residential", "Commercial", "Industrial"]

# ``op_days``: Monday=0 .. Sunday=6.  ``op_start``/``op_end``: operating window
# [start, end) in hours. ``always_on`` buildings (hospitals) have no
# "non-operating hours".  ``benchmark``: *indicative* annual energy-use
# intensity in kWh/m2/year - NOT an official standard; editable in Settings.
CATEGORY_PROFILES = {
    "University": {"op_days": [0, 1, 2, 3, 4], "op_start": 8, "op_end": 20, "always_on": False, "benchmark": 150},
    "Hospital": {"op_days": list(range(7)), "op_start": 0, "op_end": 24, "always_on": True, "benchmark": 350},
    "Office": {"op_days": [0, 1, 2, 3, 4], "op_start": 8, "op_end": 18, "always_on": False, "benchmark": 130},
    "Residential": {"op_days": list(range(7)), "op_start": 6, "op_end": 24, "always_on": False, "benchmark": 100},
    "Commercial": {"op_days": list(range(7)), "op_start": 9, "op_end": 21, "always_on": False, "benchmark": 200},
    "Industrial": {"op_days": [0, 1, 2, 3, 4], "op_start": 6, "op_end": 22, "always_on": False, "benchmark": 250},
}

# --------------------------------------------------------------------------
# Default application settings (stored in SQLite, editable on Settings page)
# --------------------------------------------------------------------------
DEFAULT_SETTINGS = {
    "user_name": "Energy Manager",
    "user_role": "Facilities & Sustainability",
    "currency": "€",
    "default_tariff_mode": "flat",  # flat | tou
    # EDF Tarif Bleu base price, 3-6 kVA, EUR/kWh incl. taxes, from 1 Aug 2026
    # (CRE deliberation of 15 July 2026, as reported by Selectra). Change it
    # in Settings to match your own tariff.
    "default_flat_rate": 0.2001,  # currency per kWh
    "default_peak_rate": 0.22,
    "default_offpeak_rate": 0.10,
    "default_peak_start": 17,
    "default_peak_end": 21,
    # Emission factor in kg CO2e per kWh: French average electricity mix, 2024
    # (ADEME Base Empreinte / Base Carbone V23.6). Use your own grid factor
    # if your buildings are elsewhere.
    "emission_factor": 0.0519,
    "emission_factor_source": "ADEME Base Empreinte, French average electricity mix 2024 (Base Carbone V23.6, element 43642)",
    "sustainability_target_pct": 15.0,
    "night_start": 0,
    "night_end": 5,
    "anomaly_contamination": 0.01,
    "anomaly_z_threshold": 3.0,
    "forecast_model": "auto",
    "fast_training": False,
    "min_gap_interpolation_h": 3,
    "outlier_mode": "cap",  # cap | remove | keep
    "outlier_iqr_multiplier": 6.0,
    "benchmarks": {k: v["benchmark"] for k, v in CATEGORY_PROFILES.items()},
    # Transparent assumptions used by the recommendation engine. Each is the
    # fraction of the *measured* targeted energy that an action could save.
    "assumptions": {
        "nonop_reduction": 0.20,  # shut down/idle equipment outside operating hours
        "baseload_reduction": 0.15,  # trim always-on night baseload
        "peak_shift_share": 0.10,  # share of peak-period energy that can be shifted
        "weekend_reduction": 0.15,  # weekend/holiday schedule setback
        "seasonal_hvac_reduction": 0.08,  # HVAC optimisation on weather-sensitive load
        "anomaly_recovery": 0.50,  # share of anomalous excess that is avoidable
        "intensity_gap_closure": 0.25,  # share of the gap to the benchmark closed
    },
}

# --------------------------------------------------------------------------
# Machine-learning configuration
# --------------------------------------------------------------------------
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15  # the remaining 15 % is the untouched test set
MIN_HOURS_FOR_TRAINING = 24 * 90
EVAL_HORIZON_HOURS = 168  # rolling-origin evaluation horizon
EVAL_ORIGIN_STEP_HOURS = 24
INTERVAL_LEVEL = 0.90  # nominal coverage of prediction intervals
MIN_ORIGINS_FOR_INTERVALS = 20
MAPE_FLOOR_FRACTION = 0.05  # actuals below 5 % of the mean are excluded from MAPE
RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Dataset provenance
# --------------------------------------------------------------------------
UCI_DATASET = {
    "name": "UCI Individual Household Electric Power Consumption",
    "authors": "Georges Hebrail, Alice Berard (EDF R&D, Clamart, France)",
    "licence": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "doi": "10.24432/C58K54",
    "page": "https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption",
    "urls": [
        "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip",
        "https://cdn.uci-ics-mlr-prod.aws.uci.edu/235/individual%2Bhousehold%2Belectric%2Bpower%2Bconsumption.zip",
    ],
    "member_name": "household_power_consumption.txt",
    "description": (
        "One household in Sceaux (near Paris, France), measured every minute from "
        "December 2006 to November 2010 (about 2.07 million readings, ~1.25 % missing)."
    ),
    "submeters": {
        "sub1_kwh": "Kitchen",
        "sub2_kwh": "Laundry",
        "sub3_kwh": "Water heater & A/C",
    },
}

DEMO_DATASET_NAME = "DEMO - Synthetic sample (not real measurements)"
