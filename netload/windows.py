"""From a long series to samples: 7 days in, calendar features, 96 values out (numpy only)."""
import numpy as np

from netload.config import CLOCK_CHANGE_DAYS, INPUT_DAYS, QUARTERS, SCALE_FLOOR_KW, SPLIT

HOLIDAYS = np.array(["2024-01-01", "2024-04-01", "2024-05-01", "2024-05-09", "2024-05-20",
                     "2024-07-21", "2024-08-15", "2024-11-01", "2024-11-11", "2024-12-25"],
                    dtype="datetime64[D]")


def day_table(day, quarter, net_kw):
    """Put each reading in the row of its own date; the two clock-change days stay empty (NaN)."""
    days = np.arange(day[0], day[-1] + np.timedelta64(1, "D"))
    table = np.full((len(days), QUARTERS), np.nan, dtype=np.float32)
    table[(day - days[0]).astype(int), quarter] = net_kw
    table[np.isin(days, np.array(CLOCK_CHANGE_DAYS, dtype="datetime64[D]"))] = np.nan
    return days, table


def target_rows(days, table, split):
    """Return the rows of one split whose target day and 7 input days are all complete."""
    first, last = np.array(SPLIT[split], dtype="datetime64[D]")
    complete = np.isfinite(table).all(axis=1)
    return [row for row in range(INPUT_DAYS, len(days))
            if first <= days[row] <= last and complete[row - INPUT_DAYS: row + 1].all()]


def calendar_features(dates):
    """Return 8 columns per target day: weekday (Monday first, one-hot) and public holiday."""
    weekday = (dates.astype("datetime64[D]").astype(int) + 3) % 7     # 1 Jan 1970 was a Thursday
    holiday = np.isin(dates, HOLIDAYS)
    return np.column_stack([np.eye(7)[weekday], holiday]).astype(np.float32)


def make_windows(days, table, split, open_test=False):
    """Return the samples of one split: x (n, 672), y (n, 96), calendar (n, 8), scale (n, 1), dates."""
    if split == "test" and not open_test:
        raise PermissionError("the test period is closed until the tag config-v1")
    rows = target_rows(days, table, split)
    x = np.stack([table[row - INPUT_DAYS: row].reshape(-1) for row in rows])
    return {"x": x, "y": table[rows], "calendar": calendar_features(days[rows]),
            "scale": window_scale(x), "dates": days[rows]}


def window_scale(x):
    """Mean absolute load of the 7 input days in kW, never below the floor."""
    return np.maximum(np.abs(x).mean(axis=1, keepdims=True), SCALE_FLOOR_KW)
