"""Rank the naive forecasts on training and validation days; on test days only after the lock is opened.

Compare a model only with the row of the same households: the runs of Experiment 1 use the role "federation".
"""
import pandas as pd

from netload.config import HOUSEHOLD_LIST, PROCESSED, default_settings
from netload.evaluate import naive_table
from netload.store import load_household
from netload.windows import day_table

open_test, splits = default_settings()["test-period-open"], ["train", "validation"]
if open_test:
    splits.append("test")
households, rows = pd.read_csv(HOUSEHOLD_LIST), []
for meter in households.meter:
    home = load_household(PROCESSED / "households" / f"{meter}.npz")
    days, table = day_table(home["day"], home["quarter"], home["net_kw"])
    for split in splits:
        rows += naive_table(meter, home["group"], days, table, split, open_test)

result = pd.DataFrame(rows).merge(households[["meter", "role"]])
result.to_csv(PROCESSED / "naive_per_household.csv", index=False)
metrics = ["mae", "rmse", "mase", "r2", "peak_error"]
print(result.groupby(["split", "role", "forecast"])[metrics].mean().round(4).to_string())
