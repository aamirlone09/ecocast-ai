import numpy as np
import pandas as pd
import pytest

from src import feature_engineering as fe
from src import forecasting as fcm
from src import model_training as mt
from src.preprocessing import DatasetError
from tests.conftest import make_series


# ------------------------------------------------------------- metrics
def test_metrics_perfect_and_known_values():
    y = np.array([10.0, 20.0, 30.0])
    m = mt.regression_metrics(y, y)
    assert m["mae"] == 0 and m["rmse"] == 0 and m["r2"] == 1 and m["mape"] == 0
    m = mt.regression_metrics(y, y + 2)
    assert m["mae"] == 2 and m["rmse"] == 2
    assert m["mape"] == pytest.approx(np.mean([2 / 10, 2 / 20, 2 / 30]) * 100)


def test_mape_ignores_near_zero_actuals_instead_of_exploding():
    y = np.array([0.0, 0.0, 100.0, 100.0]); p = np.array([5.0, 5.0, 110.0, 90.0])
    m = mt.regression_metrics(y, p)
    assert np.isfinite(m["mape"]) and m["mape"] == pytest.approx(10.0) and m["mape_coverage"] == 0.5


def test_metrics_all_zero_actuals_returns_nan_mape():
    m = mt.regression_metrics(np.zeros(5), np.ones(5))
    assert np.isnan(m["mape"]) and m["mae"] == 1


def test_metrics_handle_nan_and_empty():
    m = mt.regression_metrics([1, np.nan, 3], [1, 2, 3])
    assert m["n"] == 2 and mt.regression_metrics([], [])["n"] == 0


# ------------------------------------------------------------- features / leakage
def test_features_use_only_past_values(series):
    """Changing the target hour must not change its own features."""
    s = fe.prepare_series(series)
    X1, y1, _ = fe.build_training_frame(s)
    t = X1.index[500]
    s2 = s.copy(); s2.loc[t] += 1000.0
    X2, _, _ = fe.build_training_frame(s2)
    pd.testing.assert_series_equal(X1.loc[t], X2.loc[t])          # own value never leaks into its features
    assert not X1.loc[t + pd.Timedelta(hours=1), "lag_1"] == X2.loc[t + pd.Timedelta(hours=1), "lag_1"]  # but the next hour sees it


def test_vectorised_and_recursive_features_agree(series):
    s = fe.prepare_series(series)
    X, y, pos = fe.build_training_frame(s)
    i = 600
    p = pos[i]
    buf = s.values[None, p - 168:p + 1].copy()
    got = fe.step_features(buf, 168, s.index[[p]])
    np.testing.assert_allclose(got[0], X.iloc[i].values, rtol=1e-9)


def test_prepare_series_trims_to_whole_days():
    s = make_series(10).iloc[5:-7]
    p = fe.prepare_series(s)
    assert p.index[0].hour == 0 and p.index[-1].hour == 23


# ------------------------------------------------------------- split
def test_split_is_chronological_and_midnight_aligned(series):
    idx = fe.prepare_series(series).index
    sp = mt.make_split(idx)
    assert 0 < sp.train_end < sp.val_end < sp.n
    assert idx[sp.train_end].hour == 0 and idx[sp.val_end].hour == 0
    assert sp.train_end / sp.n == pytest.approx(0.70, abs=0.02)


# ------------------------------------------------------------- training (fast mode)
@pytest.fixture(scope="module")
def trained():
    s = make_series(160)
    fitted, result, backtest = mt.train_and_evaluate(s, fast=True)
    return s, fitted, result, backtest


def test_all_five_models_trained_and_compared(trained):
    _, fitted, result, _ = trained
    assert set(fitted) == set(mt.MODEL_ORDER) and set(result.metrics) == set(mt.MODEL_ORDER)
    for m in result.metrics.values():
        for split in ("validation", "test"):
            for hz in mt.HORIZONS:
                assert np.isfinite(m[split][hz]["rmse"])


def test_selection_uses_validation_only(trained):
    _, _, result, _ = trained
    best_val = min(result.metrics, key=lambda n: result.metrics[n]["validation"]["day_ahead"]["rmse"])
    assert result.best_model == best_val


def test_ml_beats_baseline_on_learnable_signal(trained):
    _, _, result, _ = trained
    test = {n: result.metrics[n]["test"]["day_ahead"]["rmse"] for n in result.metrics}
    assert test[result.best_model] <= test[mt.BASELINE] * 1.05
    assert result.metrics[result.best_model]["test"]["day_ahead"]["r2"] > 0.8


def test_backtest_frame_only_contains_out_of_sample_periods(trained):
    s, _, result, bt = trained
    assert set(bt["split"]) == {"validation", "test"}
    assert bt.index.min() >= pd.Timestamp(result.split["train_end"])


def test_intervals_withheld_when_too_few_origins(trained):
    _, _, result, _ = trained
    assert result.intervals[result.best_model] is None   # 160 days -> fewer than 20 validation origins


def test_too_little_data_raises_clear_error():
    with pytest.raises(DatasetError, match="Not enough hourly data"):
        mt.train_and_evaluate(make_series(30), fast=True)


def test_save_and_load_roundtrip_and_stale_detection(trained, tmp_path):
    s, fitted, result, bt = trained
    prepared = fe.prepare_series(s)
    fp = mt.series_fingerprint(prepared)
    mt.save_training(tmp_path / "m", fitted, result, bt, fp)
    loaded = mt.load_training(tmp_path / "m", fingerprint=fp)
    assert loaded is not None and set(loaded[0]) == set(fitted)
    assert mt.load_training(tmp_path / "m", fingerprint="different") is None
    assert mt.load_training(tmp_path / "missing") is None


# ------------------------------------------------------------- forecasting
def test_forecast_shape_nonnegative_and_starts_after_data(trained):
    s, fitted, result, bt = trained
    bundle = fcm.Bundle(fitted, result.to_json(), bt, "x")
    ps = fe.prepare_series(s)
    fc = fcm.forecast_future(bundle, s, None, 24 * 7)
    assert len(fc) == 168 and (fc["forecast"] >= 0).all()
    assert fc.index[0] == ps.index[-1] + pd.Timedelta(hours=1)
    assert fc["lower"].isna().all()   # no intervals for this short fixture


def test_forecast_follows_weekly_pattern(trained):
    s, fitted, result, bt = trained
    bundle = fcm.Bundle(fitted, result.to_json(), bt, "x")
    fc = fcm.forecast_future(bundle, s, "Random Forest", 24 * 7)["forecast"]
    wk = fc[fc.index.dayofweek < 5].between_time("10:00", "16:00").mean()
    night = fc[fc.index.dayofweek < 5].between_time("01:00", "04:00").mean()
    assert wk > night * 1.5


def test_forecast_unknown_model_and_short_history(trained):
    s, fitted, result, bt = trained
    bundle = fcm.Bundle(fitted, result.to_json(), bt, "x")
    with pytest.raises(DatasetError):
        fcm.forecast_future(bundle, s, "Nope", 24)
    with pytest.raises(DatasetError):
        fcm.forecast_future(bundle, s.iloc[:100], None, 24)


def test_daily_weekly_and_peak_summaries(trained):
    s, fitted, result, bt = trained
    bundle = fcm.Bundle(fitted, result.to_json(), bt, "x")
    fc = fcm.forecast_future(bundle, s, None, 24 * 14)
    assert len(fcm.daily_forecast(fc, bundle)) == 14 and len(fcm.weekly_forecast(fc)) == 2
    pk = fcm.peak_summary(fc)
    assert pk["peak_hour_kwh"] == fc["forecast"].max() and pk["total_kwh"] == pytest.approx(fc["forecast"].sum())


def test_metrics_table_marks_selected_model(trained):
    _, _, result, _ = trained
    t = fcm.metrics_table(result.to_json())
    assert t.loc[t["Selected"] == "★", "Model"].tolist() == [result.best_model]
