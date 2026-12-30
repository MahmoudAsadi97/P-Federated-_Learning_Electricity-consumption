"""Every number of the protocol that more than one module needs."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_ZIP = DATA / "raw/raw.zip"
PROCESSED = DATA / "processed"
HOUSEHOLD_LIST = DATA / "households.csv"
FLAGGED_LIST = DATA / "flagged_meters.csv"

# File name part -> (heat pump, electric vehicle, solar panels).
GROUPS = {
    "enkel_ZP": (0, 0, 1), "geen_ZP": (0, 0, 0),
    "WP_met_ZP": (1, 0, 1), "WP_geen_ZP": (1, 0, 0),
    "EV_met_ZP": (0, 1, 1), "EV_geen_ZP": (0, 1, 0),
    "WP_EV_met_ZP": (1, 1, 1), "WP_EV_geen_ZP": (1, 1, 0),
}

METERS = 2400
READINGS = 35136            # quarter-hours of 2024
QUARTERS = 96               # quarter-hours of an ordinary day
INPUT_DAYS = 7
CLOCK_CHANGE_DAYS = ("2024-03-31", "2024-10-27")
SPLIT = {                   # first and last target date, both included
    "train": ("2024-01-08", "2024-09-30"),
    "validation": ("2024-10-01", "2024-11-14"),
    "choose": ("2024-10-01", "2024-10-22"),      # the validation days in two parts: these choose the round or epoch,
    "report": ("2024-10-23", "2024-11-14"),      # and these give the score, as long as the test period is closed
    "test": ("2024-11-15", "2024-12-31"),
}
SCALE_FLOOR_KW = 0.01

SEED = 2024
PER_TYPE = {"federation": 20, "new": 5, "development": 2}
DEMO_NAMES = ["container-1", "container-2", "container-3", "container-4", "container-5", "pi-1", "pi-2"]


def default_settings():
    """Return the settings of [tool.flwr.app.config] in pyproject.toml, the one place for defaults."""
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["flwr"]["app"]["config"]
