"""Success criterion 1: complete series, correct labels, correct rows, clean lists."""
import csv
import hashlib
import io
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from brussels import AUTUMN, SPRING, count_labels, readings_per_day
from netload.config import RAW_ZIP
from netload.ingest import longest_run, net_load_kw
from netload.store import household_files
from netload.windows import day_table


def test_reference_calendar():
    per_day = readings_per_day()
    assert sum(per_day.values()) == 35136 and len(per_day) == 366
    assert {day: n for day, n in per_day.items() if n != 96} == {SPRING: 92, AUTUMN: 100}


def test_net_load_is_consumption_minus_injection_in_kw():
    quarter_hours = pd.DataFrame({"in_kwh": [1.0, 0.0], "out_kwh": [0.25, 0.5]})
    assert net_load_kw(quarter_hours).tolist() == [3.0, -2.0]


def test_longest_run_by_hand():
    silent_days = [False, False], [True, True, False, True], [False, True, True]
    assert [longest_run(days) for days in silent_days] == [0, 2, 2]


def test_every_household_has_35136_finite_values(homes):
    assert len(homes) == 216
    for home in homes:
        assert home["net_kw"].shape == (35136,) and np.isfinite(home["net_kw"]).all()


def test_label_counts_equal_the_reference_calendar(homes):
    reference = count_labels()
    first = homes[0]
    assert Counter(zip(first["day"].tolist(), first["quarter"].tolist())) == reference
    for home in homes[1:]:
        assert np.array_equal(home["day"], first["day"])
        assert np.array_equal(home["quarter"], first["quarter"])


def test_364_complete_rows_and_2_masked(tables):
    for days, table in tables:
        empty = np.isnan(table).all(axis=1)
        assert days[empty].tolist() == [SPRING, AUTUMN]
        assert np.isfinite(table[~empty]).all() and (~empty).sum() == 364


def test_every_value_is_in_the_row_of_its_own_date(homes, tables):
    for home, (days, table) in zip(homes, tables):
        for row, date in enumerate(days):
            if date not in (np.datetime64(SPRING), np.datetime64(AUTUMN)):
                assert np.array_equal(table[row], home["net_kw"][home["day"] == date])


def test_label_written_as_value_comes_back_in_its_own_cell(homes):
    day, quarter = homes[0]["day"], homes[0]["quarter"]
    number = (day - day[0]).astype(int)
    _, table = day_table(day, quarter, number * 100 + quarter)
    for row in np.flatnonzero(np.isfinite(table).all(axis=1)):
        assert np.array_equal(table[row], row * 100 + np.arange(96))


def first_household_of_each_type(households):
    """The household nearest to the top of each file, so that the raw check stays short."""
    best = {}
    for number, row in enumerate(households):
        if row["group"] not in best or row["meter"] < households[best[row["group"]]]["meter"]:
            best[row["group"]] = number
    return best


def raw_rows(group, meter):
    """Read one meter from raw.zip line by line with the csv module, without the ingest code."""
    with zipfile.ZipFile(RAW_ZIP) as archive:
        path = [p for p in archive.namelist() if p.endswith(f"Open_Data_{group}.csv")][0]
        with archive.open(path) as raw:
            start = f"{meter},"
            lines = (line for line in io.TextIOWrapper(raw) if line.startswith(start))
            rows = []
            for row in csv.reader(lines):
                rows.append(row)
                if len(rows) == 35136:
                    return rows


def test_day_table_equals_raw_zip(households, tables):
    if not RAW_ZIP.exists():
        pytest.skip("raw.zip is not here")
    for group, number in first_household_of_each_type(households).items():
        days, table = tables[number]
        for row in raw_rows(group, households[number]["meter"]):
            text, offtake, injection = row[2], float(row[3]), float(row[4])
            cell = table[(np.datetime64(text[:10]) - days[0]).astype(int),
                         int(text[11:13]) * 4 + int(text[14:16]) // 15]
            if text[:10] not in (str(SPRING), str(AUTUMN)):
                assert abs(cell - 4 * (offtake - injection)) < 1e-5


def test_lists_are_160_40_16_disjoint_and_unflagged(households, flagged):
    meters = [row["meter"] for row in households]
    assert Counter(row["role"] for row in households) == {"federation": 160, "new": 40, "development": 16}
    per_type = Counter((row["group"], row["role"]) for row in households)
    assert len(per_type) == 24
    assert all(per_type[key] == {"federation": 20, "new": 5, "development": 2}[key[1]] for key in per_type)
    assert len(set(meters)) == 216 and len(flagged) == 24 and not flagged & set(meters)
    demo = [row["demo"] for row in households if row["demo"]]
    assert sorted(demo) == [f"container-{n}" for n in range(1, 6)] + ["pi-1", "pi-2"]


def test_demo_devices_are_federation_households(households):
    assert {row["role"] for row in households if row["demo"]} == {"federation"}


def test_household_files_gives_one_role_and_mixes_the_types(households):
    for role, number in (("federation", 160), ("new", 40), ("development", 16)):
        group = {row["meter"]: row["group"] for row in households if row["role"] == role}
        meters = [int(Path(file).stem) for file in household_files(role)]
        assert len(meters) == number and sorted(meters) == sorted(group)
        assert all(len({group[meter] for meter in meters[n: n + 8]}) == 8 for n in range(0, number, 8))


def test_the_list_is_never_drawn_again(households):
    text = " ".join(f"{row['meter']} {row['group']} {row['role']} {row['demo']}" for row in households)
    assert hashlib.sha256(text.encode()).hexdigest()[:12] == "224077357db6"          # the draw of 29 December


def test_every_file_holds_the_meter_and_type_of_the_list(households, homes):
    assert [(home["meter"], home["group"]) for home in homes] == [(row["meter"], row["group"]) for row in households]
