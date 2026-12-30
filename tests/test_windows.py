"""Windows: counts per split, order of the values, scale, calendar and no leakage."""
from datetime import date, timedelta

import numpy as np

from netload.windows import HOLIDAYS, calendar_features, make_windows, target_rows, window_scale


def test_343_targets_split_259_37_47(tables):
    for days, table in tables:
        assert [len(target_rows(days, table, s)) for s in ("train", "validation", "test")] == [259, 37, 47]


def test_split_sizes_without_real_data():
    days = np.arange("2024-01-01", "2025-01-01", dtype="datetime64[D]")
    table = np.ones((366, 96))
    table[[90, 300], 0] = np.nan                         # 31 March and 27 October, the clock changes
    assert [len(target_rows(days, table, split)) for split in ("train", "validation", "test")] == [259, 37, 47]


def test_the_days_that_choose_never_give_a_score(tables):
    days, table = tables[0]
    choose, report, validation = (target_rows(days, table, s) for s in ("choose", "report", "validation"))
    assert (len(choose), len(report)) == (22, 15) and choose + report == validation


def test_skipped_targets_touch_a_clock_change(tables):
    days, table = tables[0]
    used = {day for s in ("train", "validation", "test") for day in days[target_rows(days, table, s)]}
    skipped = [str(day) for day in days[7:] if day not in used]
    assert skipped == ["2024-03-31"] + [f"2024-04-0{n}" for n in range(1, 8)] + \
        [f"2024-10-{n}" for n in range(27, 32)] + [f"2024-11-0{n}" for n in range(1, 4)]


def test_window_is_the_7_days_before_the_target(homes, tables):
    days, table = tables[0]
    data = make_windows(days, table, "validation")
    assert data["x"].shape == (37, 672) and data["y"].shape == (37, 96)
    home = homes[0]
    for x, y, date in zip(data["x"], data["y"], data["dates"]):
        before = (home["day"] >= date - np.timedelta64(7, "D")) & (home["day"] < date)
        assert np.array_equal(x, home["net_kw"][before])
        assert np.array_equal(y, home["net_kw"][home["day"] == date])


def test_no_later_day_reaches_a_training_window(tables):
    for days, table in tables:
        marked = table.copy()
        marked[days > np.datetime64("2024-09-30")] = 1e6      # validation and test days
        data = make_windows(days, marked, "train")
        assert data["x"].max() < 1e6 and data["y"].max() < 1e6 and data["scale"].max() < 1e6


def test_scale_floor():
    x = np.array([[1.0, -3.0], [0.0, 0.0], [0.001, 0.003]])
    assert window_scale(x).tolist() == [[2.0], [0.01], [0.01]]


def test_calendar_features():
    dates = np.array(["2024-01-01", "2024-07-21", "2024-11-14"], dtype="datetime64[D]")
    monday_holiday, sunday_holiday, thursday = calendar_features(dates).tolist()
    assert monday_holiday == [1, 0, 0, 0, 0, 0, 0, 1]
    assert sunday_holiday == [0, 0, 0, 0, 0, 0, 1, 1]
    assert thursday == [0, 0, 0, 1, 0, 0, 0, 0]


def test_scale_comes_from_the_input_days_only(tables):
    data = make_windows(*tables[0], "validation")
    assert np.allclose(data["scale"][:, 0], np.maximum(np.abs(data["x"]).mean(axis=1), 0.01))


def test_calendar_belongs_to_the_target_day(tables):
    data = make_windows(*tables[0], "validation")
    assert np.array_equal(data["calendar"], calendar_features(data["dates"]))


def test_belgian_holidays_of_2024():
    easter = date(2024, 3, 31)
    moving = [easter + timedelta(days=n) for n in (1, 39, 50)]          # Easter Monday, Ascension, Whit Monday
    fixed = [date(2024, m, d) for m, d in ((1, 1), (5, 1), (7, 21), (8, 15), (11, 1), (11, 11), (12, 25))]
    assert sorted(HOLIDAYS.tolist()) == sorted(moving + fixed)
