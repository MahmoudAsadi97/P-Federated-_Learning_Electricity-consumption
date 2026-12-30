"""Shared test data: the 216 exported households, and 8 invented ones that need no download."""
import csv

import numpy as np
import pytest

from netload import clock
from netload.config import FLAGGED_LIST, GROUPS, HOUSEHOLD_LIST, PROCESSED, default_settings
from netload.store import load_household, save_household
from netload.windows import day_table

FOLDER = PROCESSED / "households"


@pytest.fixture(scope="session")
def households():
    """The rows of data/households.csv."""
    with open(HOUSEHOLD_LIST, newline="") as file:
        return [{**row, "meter": int(row["meter"])} for row in csv.DictReader(file)]


@pytest.fixture(scope="session")
def flagged():
    """The meter numbers of data/flagged_meters.csv."""
    with open(FLAGGED_LIST, newline="") as file:
        return {int(row["meter"]) for row in csv.DictReader(file)}


@pytest.fixture(scope="session")
def homes(households):
    """All 216 household files; skipped where the data is absent, for example on GitHub."""
    if not FOLDER.exists():
        pytest.skip("run the ingest, households and export steps first")
    return [load_household(FOLDER / f"{row['meter']}.npz") for row in households]


@pytest.fixture(scope="session")
def tables(homes):
    """(days, table) of every household."""
    return [day_table(home["day"], home["quarter"], home["net_kw"]) for home in homes]


@pytest.fixture(scope="session")
def invented(tmp_path_factory):
    """A data folder with 8 invented households; each has 20 days less than the one before, so the weights differ."""
    data = tmp_path_factory.mktemp("data")
    (data / "processed/households").mkdir(parents=True)
    day, quarter = clock.day_and_quarter(clock.file_labels())
    lines = ["meter,group,role,demo"]
    for number, group in enumerate(GROUPS):
        meter, noise = 900 - number, np.random.default_rng(number).normal(0, 0.3, len(day))
        weekend = ~np.is_busday(day)                 # 1 kW more: a pattern that the 7-day median cannot follow
        net_kw = (1 + number + weekend + np.sin(quarter / 96 * 2 * np.pi) + noise).astype(np.float32)
        net_kw[day < day[0] + np.timedelta64(20 * number, "D")] = np.nan
        save_household(data / f"processed/households/{meter}.npz", meter, group, day, quarter, net_kw)
        lines.append(f"{meter},{group},federation,")
    (data / "households.csv").write_text("\n".join(lines) + "\n")
    return data


@pytest.fixture
def settings(invented, tmp_path):
    """A very small run on the invented households; it does not change when you change the defaults."""
    return {**default_settings(), "model": "mlp", "optimizer": "adam", "learning-rate": 0.001, "batch-size": 32,
            "local-epochs": 1, "participation": 1.0, "clients": 8, "num-server-rounds": 2, "max-epochs": 3,
            "test-metrics": False, "test-period-open": False,        # also after you have opened the test period
            "data-dir": str(invented), "results-dir": str(tmp_path / "run")}
