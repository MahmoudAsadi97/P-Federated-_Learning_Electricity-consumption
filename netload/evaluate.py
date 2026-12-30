"""Metrics, the naive forecasts and the per-household results (numpy only)."""
import numpy as np

from netload.config import INPUT_DAYS, QUARTERS
from netload.windows import make_windows


def mae(actual, forecast):
    """Mean absolute error in kW."""
    return float(np.abs(actual - forecast).mean())


def rmse(actual, forecast):
    """Root mean squared error in kW."""
    return float(np.sqrt(((actual - forecast) ** 2).mean()))


def r2(actual, forecast):
    """1 - squared error / squared error of the mean of the evaluated values; NaN for a flat series."""
    around_mean = ((actual - actual.mean()) ** 2).sum()
    return float(1 - ((actual - forecast) ** 2).sum() / around_mean) if around_mean > 0 else float("nan")


def peak_error(actual, forecast):
    """Mean distance in kW between the highest forecast value and the highest actual value of a day."""
    return float(np.abs(actual.max(axis=1) - forecast.max(axis=1)).mean())


def seasonal_error(days, table):
    """MAE of 'same quarter-hour yesterday' (period 96) on the 259 training days: the MASE divisor."""
    train = make_windows(days, table, "train")
    return mae(train["y"], train["x"][:, -QUARTERS:])


def naive_forecasts(x):
    """Return the four naive forecasts of the contract, and the smoothed median from which every model starts."""
    week = x.reshape(-1, INPUT_DAYS, QUARTERS)
    wide = np.pad(week, ((0, 0), (0, 0), (1, 1)), mode="edge")                  # 98 values per day
    near = np.concatenate([wide[:, :, :-2], week, wide[:, :, 2:]], axis=1)      # 21 values per quarter-hour
    return {"yesterday": week[:, -1], "same weekday last week": week[:, 0],
            "7-day mean": week.mean(axis=1), "7-day median": np.median(week, axis=1),
            "smoothed median": np.median(near, axis=1)}


def score(actual, forecast, divisor):
    """Return all five metrics of one household."""
    error = mae(actual, forecast)
    return {"mae": error, "rmse": rmse(actual, forecast), "mase": error / divisor,
            "r2": r2(actual, forecast), "peak_error": peak_error(actual, forecast)}


def choose_and_score(settings):
    """Return the split that chooses the round or epoch, and the split that gives the scores: never the same days.

    A score on the days that chose the epoch is too good, most of all for the models of one household. Test days are
    only scored if the run asks for them AND the lock in pyproject.toml is open.
    """
    if not settings["test-metrics"]:
        return "choose", "report"
    if not settings["test-period-open"]:
        raise PermissionError("test-metrics = true, but the test period is closed: set test-period-open = true "
                              "in pyproject.toml, only after the tag config-v1")
    return "validation", "test"


def naive_table(meter, group, days, table, split, open_test=False):
    """Return one row per naive forecast for one household."""
    data = make_windows(days, table, split, open_test)
    divisor = seasonal_error(days, table)
    return [{"meter": meter, "group": group, "split": split, "forecast": name,
             **score(data["y"], forecast, divisor)}
            for name, forecast in naive_forecasts(data["x"]).items()]
