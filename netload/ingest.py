"""Step 1: read raw.zip one meter at a time; keep net load in kW and the screening facts."""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from netload import clock
from netload.config import GROUPS, METERS, PROCESSED, RAW_ZIP, READINGS

COLUMNS = {"EAN_ID": "meter", "Datum_Startuur": "stamp",
           "Volume_Afname_KWh": "in_kwh", "Volume_Injectie_KWh": "out_kwh",
           "Warmtepomp_Indicator": "hp", "Elektrisch_Voertuig_Indicator": "ev",
           "PV_Installatie_Indicator": "pv"}


def read_meters(zip_path=RAW_ZIP):
    """Yield (group, table) for each meter; every meter is one block of 35,136 rows."""
    with zipfile.ZipFile(zip_path) as archive:
        paths = {Path(p).stem.removeprefix("P6269_Open_Data_"): p
                 for p in archive.namelist() if p.endswith(".csv")}
        for group in GROUPS:
            with archive.open(paths[group]) as stream:
                for block in pd.read_csv(stream, usecols=list(COLUMNS), chunksize=READINGS):
                    yield group, block.rename(columns=COLUMNS)


def net_load_kw(block):
    """Offtake minus injection, from kWh per quarter-hour to kW; negative values stay."""
    return ((block.in_kwh - block.out_kwh) * 4).to_numpy(dtype=np.float32)


def longest_run(flags):
    """Return the length of the longest run of True values."""
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def screen(group, block, day):
    """Apply the January-September review rules of notebooks 01 and 02 to one meter."""
    early = day < np.datetime64("2024-10-01")
    day = day[early]
    offtake, injection = block.in_kwh.to_numpy()[early], block.out_kwh.to_numpy()[early]
    active = pd.Series((offtake > 0) | (injection > 0)).groupby(day).any().to_numpy()       # one value per day
    exporting_months = len(np.unique(day[injection > 0].astype("datetime64[M]")))
    has_solar = GROUPS[group][2] == 1
    equipment = block[["hp", "ev", "pv"]].to_numpy()[early]
    facts = {"zero_run": longest_run(~active), "early_export_months": exporting_months}
    facts["inactivity"] = facts["zero_run"] >= 7
    facts["solar_pattern"] = exporting_months < 9 if has_solar else exporting_months > 0
    facts["equipment"] = bool((equipment != np.array(GROUPS[group])).any())
    facts["flagged"] = facts["inactivity"] or facts["solar_pattern"] or facts["equipment"]
    return facts


def main():
    """Write net_kw.npy (one row per meter) and screening.csv."""
    labels = clock.file_labels()
    text, (day, _) = clock.as_text(labels), clock.day_and_quarter(labels)
    net, facts = np.empty((METERS, READINGS), dtype=np.float32), []
    for row, (group, block) in enumerate(read_meters()):
        meter = int(block.meter.iloc[0])
        assert (block.meter == meter).all(), f"block of meter {meter} is mixed"
        assert np.array_equal(block.stamp.to_numpy(), text), f"meter {meter}: labels differ"
        net[row] = net_load_kw(block)
        facts.append({"meter": meter, "group": group, **screen(group, block, day)})
    PROCESSED.mkdir(parents=True, exist_ok=True)
    assert len(facts) == METERS
    np.save(PROCESSED / "net_kw.npy", net)
    table = pd.DataFrame(facts)
    table.to_csv(PROCESSED / "screening.csv", index=False)
    print(f"{len(table)} meters read, {table.flagged.sum()} flagged")


if __name__ == "__main__":
    main()
