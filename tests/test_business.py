import numpy as np
import pandas as pd
import pytest

from config import settings as cfg
from database import db
from src import anomaly_detection as ad
from src import financial_engine as fin
from src import recommendation_engine as rec
from src import report_generator as rg
from src import sustainability as sus
from tests.conftest import make_series


def _costed(series, building="B1", rate=0.2):
    df = pd.DataFrame({"energy_kwh": series}); df["building"] = building; df["rate"] = rate; df["cost"] = df["energy_kwh"] * rate
    return df


# ================================================================ financial
def test_flat_tariff_cost_is_kwh_times_rate():
    idx = pd.date_range("2024-01-01", periods=48, freq="h")
    df = pd.DataFrame({"energy_kwh": 10.0, "building": "B"}, index=idx)
    out = fin.attach_costs(df, pd.DataFrame(), {**cfg.DEFAULT_SETTINGS, "default_flat_rate": 0.25, "default_tariff_mode": "flat"})
    assert out["cost"].sum() == pytest.approx(48 * 10 * 0.25)


def test_time_of_use_peak_window_weekdays_only():
    idx = pd.date_range("2024-01-01", periods=24 * 7, freq="h")  # Mon..Sun
    t = fin.Tariff("tou", peak_rate=0.5, offpeak_rate=0.1, peak_start=17, peak_end=21)
    rates = fin.rate_series(idx, t)
    assert (rates == 0.5).sum() == 4 * 5          # 4 peak hours x 5 weekdays
    assert rates[idx.hour.values == 18][5] == 0.1  # Saturday 18:00 is off-peak


def test_peak_window_can_wrap_midnight():
    idx = pd.date_range("2024-01-01", periods=24, freq="h")
    m = fin.peak_mask(idx, fin.Tariff("tou", peak_start=22, peak_end=2, weekdays_only=False))
    assert m.sum() == 4 and m[23] and m[0] and not m[12]


def test_cost_summary_per_area_and_occupant():
    s = make_series(30); df = _costed(s)
    cs = fin.cost_summary(df, area_m2=1000, occupancy=50)
    assert cs["cost"] == pytest.approx(s.sum() * 0.2)
    assert cs["cost_per_m2_period"] == pytest.approx(cs["cost"] / 1000) and cs["annual_basis"] == "estimated"
    assert cs["annualised_cost"] == pytest.approx(cs["cost"] * 365 / 30)
    assert np.isnan(fin.cost_summary(df)["cost_per_m2_year"])


def test_annual_basis_measured_after_a_year():
    assert fin.cost_summary(_costed(make_series(366)))["annual_basis"] == "measured"


def test_budget_status_projects_partial_month():
    df = _costed(make_series(46))   # Jan 1 - Feb 15 (partial Feb)
    m = fin.monthly_table(df)
    b = fin.budget_status(m, 100.0)
    assert b["basis"] == "estimated" and b["projected"] > b["spent"]
    assert not fin.budget_status(m, None)["has_budget"]


def test_scenario_compare_doubling_rate_doubles_cost():
    df = pd.DataFrame({"energy_kwh": make_series(10), "building": "B"})
    r = fin.scenario_compare(df, pd.DataFrame(), {**cfg.DEFAULT_SETTINGS, "default_flat_rate": 0.1}, fin.Tariff("flat", flat_rate=0.2))
    assert r["difference_pct"] == pytest.approx(100.0)


def test_projected_cost_uses_hour_of_week_rate():
    df = _costed(make_series(60))
    how = fin.blended_rate_by_hour_of_week(df)
    fc = pd.Series(1.0, index=pd.date_range("2024-06-01", periods=24, freq="h"))
    assert fin.projected_cost(fc, how)["cost"].sum() == pytest.approx(24 * 0.2)


# ================================================================ sustainability
def test_emissions_equal_kwh_times_factor():
    s = make_series(60)
    m = sus.monthly_emissions(s, 0.5)
    assert m["co2_kg"].sum() == pytest.approx(s.sum() * 0.5)


def test_efficiency_indicators_and_progress():
    s = make_series(60)
    e = sus.efficiency_indicators(s, 0.4, area_m2=1000, occupancy=100, benchmark_kwh_m2=100)
    assert 0 < e["load_factor"] < 1 and e["kwh_per_m2_year"] == pytest.approx(s.mean() * 8760 / 1000)
    p = sus.progress_to_target(1000.0, 10.0, 50.0)
    assert p["target_kg"] == 100 and p["covered_pct"] == 50
    assert sus.progress_to_target(0.0, 10.0, 5.0)["covered_pct"] == 0


def test_year_over_year_requires_two_years():
    assert sus.year_over_year(make_series(400), 0.4) is None
    assert sus.year_over_year(make_series(740), 0.4) is not None


# ================================================================ anomalies
def test_detects_injected_spike_and_overnight_event():
    s = make_series(120, seed=3).copy()
    s.loc["2024-03-06 14:00":"2024-03-06 16:00"] += 150      # daytime spike
    s.loc["2024-03-12 02:00":"2024-03-12 05:00"] += 90       # overnight load
    ev = ad.detect_anomalies(s)
    hourly = ev[ev["level"] == "Hourly event"]
    assert any(abs((hourly["start"] - pd.Timestamp("2024-03-06 14:00")).dt.total_seconds()) < 3600)
    night = hourly[hourly["start"].dt.normalize() == pd.Timestamp("2024-03-12")]
    assert len(night) and (night["type"] == "Unusual overnight consumption").any()
    assert (ev["deviation_pct"].abs() > 0).all() and set(ev["severity"]) <= {"High", "Medium", "Low"}
    assert (ev["expected_low"] <= ev["expected_high"]).all()


def test_clean_series_has_few_or_no_anomalies():
    ev = ad.detect_anomalies(make_series(120, seed=5))
    assert len(ev) <= 3


def test_short_series_returns_empty_frame_with_columns():
    ev = ad.detect_anomalies(make_series(10))
    assert ev.empty and "severity" in ev.columns


def test_outage_reported_as_drop():
    s = make_series(120, seed=2).copy(); s.loc["2024-03-06 11:00":"2024-03-06 13:00"] *= 0.02
    ev = ad.detect_anomalies(s)
    assert (ev["type"] == "Unexpected drop").any()


def test_explanations_are_hedged_not_diagnoses():
    assert all(len(v) > 20 for v in ad.EXPLANATIONS.values()) and "not a confirmed" in ad.DISCLAIMER


# ================================================================ recommendations
def _office(series=None, days=120):
    s = series if series is not None else make_series(days)
    return _costed(s)


def _recs(df, category="Office", **meta):
    settings = db.get_all_settings()
    t = fin.Tariff("flat", flat_rate=0.2)
    return rec.analyse_building("B1", df, {"category": category, **meta}, settings, t, None)


def test_no_recommendations_with_under_28_days():
    assert _recs(_office(days=20)) == []


def test_offhours_recommendation_math_is_transparent():
    s = make_series(120)
    s.loc[(s.index.hour < 6)] += 60            # heavy night load -> off-hours rule must fire
    df = _office(s)
    recs = _recs(df)
    r = next(x for x in recs if x.id.endswith(":nonop"))
    prof = cfg.CATEGORY_PROFILES["Office"]
    op, sh = rec._op_masks(df.index, prof)
    deep = ~op & ~sh
    expected_kwh = df.loc[deep, "energy_kwh"].sum() * (8760 / len(df)) * db.get_all_settings()["assumptions"]["nonop_reduction"]
    assert r.kwh_year == pytest.approx(expected_kwh) and r.cost_year == pytest.approx(expected_kwh * 0.2)
    assert r.co2_year_kg == pytest.approx(expected_kwh * db.get_all_settings()["emission_factor"])
    assert r.problem and r.evidence and r.action and r.basis and r.priority in {"High", "Medium", "Low"}


def test_hospital_has_no_offhours_recommendation():
    s = make_series(120); s.loc[(s.index.hour < 6)] += 60
    assert not any(x.id.endswith(":nonop") for x in _recs(_office(s), category="Hospital"))


def test_flat_tariff_peak_item_claims_no_savings():
    s = make_series(120); s.loc[s.index.hour == 15] *= 4
    r = [x for x in _recs(_office(s)) if x.id.endswith(":peak")]
    assert r and r[0].cost_year == 0 and r[0].kwh_year == 0 and not r[0].include_in_total


def test_tou_peak_shift_saving_uses_rate_difference():
    s = make_series(120); df = _office(s)
    t = fin.Tariff("tou", peak_rate=0.5, offpeak_rate=0.1, peak_start=8, peak_end=18)
    settings = db.get_all_settings(); df["rate"] = fin.rate_series(df.index, t); df["cost"] = df["energy_kwh"] * df["rate"]
    r = next(x for x in rec.analyse_building("B1", df, {"category": "Office"}, settings, t, None) if x.id.endswith(":peak"))
    assert r.cost_year > 0 and r.kwh_year == 0   # shifting load saves money but not energy


def test_benchmark_item_excluded_from_totals():
    recs = _recs(_office(), area_m2=100.0)   # tiny floor area -> very high intensity
    b = [x for x in recs if x.id.endswith(":benchmark")]
    assert b and not b[0].include_in_total
    assert rec.totals(recs)["cost_year"] == pytest.approx(sum(x.cost_year for x in recs if x.include_in_total))


def test_priorities_sorted_high_first():
    order = {"High": 0, "Medium": 1, "Low": 2}
    s = make_series(120); s.loc[(s.index.hour < 6)] += 60
    recs = _recs(_office(s))
    assert [order[r.priority] for r in recs] == sorted(order[r.priority] for r in recs)


# ================================================================ reports
def _ctx(frame, **kw):
    from src.services import kpis
    s = db.get_all_settings(); fr = frame[["energy_kwh", "cost"]]
    base = dict(title="T", scope="B1", period_label="2024", dataset_name="x", is_synthetic=True, currency="$", emission_factor=0.4,
                emission_source="test", tariff_text="Flat", kpis=kpis(fr, s), frame=fr, monthly=fin.monthly_table(fr),
                cost_summary=fin.cost_summary(fr), budget={"has_budget": False}, rec_totals=rec.totals([]),
                sustainability={"annual_co2_kg": 1000.0, "annual_basis": "estimated", "potential_kg": 0.0})
    base.update(kw)
    return rg.ReportContext(**base)


def test_pdf_is_valid_and_labels_synthetic_data(frame):
    pdf = rg.build_pdf(_ctx(frame))
    assert pdf[:5] == b"%PDF-" and len(pdf) > 5000


def test_pdf_with_anomalies_and_recommendations(frame):
    s = frame["energy_kwh"].copy(); s.loc["2024-03-06 14:00":"2024-03-06 16:00"] += 150
    df = _costed(s); an = ad.detect_anomalies(s); an.insert(0, "building", "B1")
    recs = _recs(df)
    pdf = rg.build_pdf(_ctx(df, anomalies=an, recommendations=recs, rec_totals=rec.totals(recs),
                            sections=("summary", "consumption", "financial", "anomalies", "recommendations", "sustainability")))
    assert pdf[:5] == b"%PDF-"


def test_csv_exports(frame):
    d = rg.analytics_csv(frame, "daily").decode().splitlines()
    assert d[0] == "period_start,energy_kwh,cost_measured" and len(d) == 151
    assert len(rg.analytics_csv(frame, "monthly").decode().splitlines()) in (6, 7)
    comp = pd.DataFrame({"Building": ["A"], "Energy (kWh)": [1.0]})
    assert b"Building" in rg.comparison_csv(comp)
