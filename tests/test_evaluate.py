"""Metrics and naive forecasts on small examples that can be checked by hand."""
import numpy as np
import pytest

from netload import evaluate
from netload.windows import make_windows

ACTUAL = np.array([[1.0, 2.0, 3.0, 6.0], [0.0, 0.0, 4.0, 0.0]])
FORECAST = np.array([[1.0, 1.0, 3.0, 3.0], [0.0, 2.0, 2.0, 0.0]])
# errors 0 1 0 3 / 0 2 2 0 -> sum 8, squares 1 + 9 + 4 + 4 = 18, 8 values


def test_metrics_by_hand():
    assert evaluate.mae(ACTUAL, FORECAST) == 1.0                                 # 8 / 8
    assert evaluate.rmse(ACTUAL, FORECAST) == 1.5                                # root of 18 / 8
    assert evaluate.r2(ACTUAL, FORECAST) == pytest.approx(1 - 18 / 34)           # mean 2, spread 34
    assert evaluate.peak_error(ACTUAL, FORECAST) == 2.5                          # (|6-3| + |4-2|) / 2
    assert evaluate.score(ACTUAL, FORECAST, divisor=0.5)["mase"] == 2.0          # 1.0 / 0.5


def test_the_days_that_give_the_score_never_choose_the_round():
    def days(test_metrics):
        return evaluate.choose_and_score({"test-metrics": test_metrics, "test-period-open": True})

    assert days(False) == ("choose", "report") and days(True) == ("validation", "test")


def test_r2_of_a_flat_series_is_undefined():
    assert np.isnan(evaluate.r2(np.ones((1, 4)), np.zeros((1, 4))))


def test_mase_divisor_uses_the_training_days_only():
    days = np.arange("2024-01-01", "2025-01-01", dtype="datetime64[D]")
    table = np.repeat(np.arange(366.0)[:, None], 96, axis=1)          # every day is 1 kW higher than the day before
    table[days > np.datetime64("2024-09-30")] *= 900                  # later days must not count
    assert evaluate.seasonal_error(days, table) == 1.0


def test_yesterday_has_mase_1_on_the_training_days(tables):
    for days, table in tables:
        rows = evaluate.naive_table(1, "any", days, table, "train")
        assert [row["mase"] for row in rows if row["forecast"] == "yesterday"] == [1.0]


def test_naive_forecasts_by_hand():
    week = np.repeat([7.0, 1.0, 2.0, 3.0, 4.0, 5.0, 20.0], 96).reshape(1, 672)   # oldest day first
    values = {name: set(f.ravel().tolist()) for name, f in evaluate.naive_forecasts(week).items()}
    assert values == {"same weekday last week": {7.0}, "yesterday": {20.0},
                      "7-day mean": {6.0}, "7-day median": {4.0}, "smoothed median": {4.0}}


def test_the_smoothed_median_also_looks_at_the_quarter_hour_before_and_after():
    week = np.zeros((1, 672))
    week[0, [day * 96 + 40 for day in range(6)]] = 1.0          # a peak of one quarter-hour, on 6 of the 7 days
    forecasts = evaluate.naive_forecasts(week)
    assert forecasts["7-day median"][0, 40] == 1.0 and forecasts["smoothed median"][0, 40] == 0.0     # 6 of 21 values


def test_naive_forecasts_work_per_quarter_hour():
    week = np.tile(np.arange(96.0), 7).reshape(1, 672)
    for forecast in evaluate.naive_forecasts(week).values():
        assert np.array_equal(forecast[0], np.arange(96.0))


def test_the_test_period_is_closed():
    days = np.arange("2024-01-01", "2025-01-01", dtype="datetime64[D]")          # invented: no real score can leak
    with pytest.raises(PermissionError):
        evaluate.naive_table(1, "geen_ZP", days, np.ones((366, 96)), split="test")
    with pytest.raises(PermissionError):
        make_windows(days, np.ones((366, 96)), "test")


def test_peak_error_compares_the_two_highest_values_of_a_day():
    actual = np.array([[1.0, 5.0, -8.0], [0.0, 2.0, -1.0]])          # 8 kW of solar export is not the peak
    forecast = np.array([[3.0, 1.0, 0.0], [6.0, 2.0, 0.0]])          # one peak 2 kW too low, one 4 kW too high
    assert evaluate.peak_error(actual, forecast) == 3.0              # (|5 - 3| + |2 - 6|) / 2


def test_no_metric_is_rounded():
    small = evaluate.score(ACTUAL / 3000, FORECAST / 3000, divisor=0.3 / 3000)     # the example at the top, but small
    assert small == pytest.approx({"mae": 1 / 3000, "rmse": 1.5 / 3000, "mase": 1 / 0.3, "r2": 1 - 18 / 34,
                                   "peak_error": 2.5 / 3000})
