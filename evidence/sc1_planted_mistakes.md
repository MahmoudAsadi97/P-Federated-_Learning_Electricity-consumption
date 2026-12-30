# Success criterion 1: do the tests notice a mistake?

[Return to project](../README.md) · [Log of the tests](sc1_pytest.txt)

## What the contract asks

| The contract measures | Test that covers it, on all 216 households unless another number is given |
|---|---|
| Values per household | `test_every_household_has_35136_finite_values` |
| Gaps and duplicates | `test_label_counts_equal_the_reference_calendar`: each date and quarter-hour occurs exactly as often as in the Belgian calendar. The hour from 2:00 to 3:00 occurs twice on 27 October and not at all on 31 March |
| Split dates | `test_343_targets_split_259_37_47`, and `test_the_days_that_choose_never_give_a_score` on one household |
| At least 80 + 40 households | `test_lists_are_160_40_16_disjoint_and_unflagged`: 160 + 40, plus 16 for development |
| Same values as the source | `test_day_table_equals_raw_zip`: one household of each type against `raw.zip`, without the two clock-change days |

## Mistakes planted on purpose

A green test only counts if it turns red when the code is wrong. On 30 December 2026 twenty mistakes were planted in the pipeline, one at a time, each in a fresh copy of commit `6cd3e31` with the real data. **All 20 were noticed**: 18 by at least one test, 2 because the pipeline itself refused to go on.

To repeat one: change the line, run the steps in the fourth column (`ingest` stands for `python -m netload.ingest`, and so on), run `pytest tests/test_households.py tests/test_windows.py`, and undo the change with `git restore netload data`. Afterwards run the same steps once more, so that the data files are correct again.

| # | Planted mistake | Changed line | Steps to run again | Noticed by |
|---|---|---|---|---|
| 1 | Add the injection instead of subtracting it | `netload/ingest.py` line 30: `(block.in_kwh - block.out_kwh)` becomes `(block.in_kwh + block.out_kwh)` | `ingest`, `households`, `export` | `test_net_load_is_consumption_minus_injection_in_kw`, `test_day_table_equals_raw_zip` |
| 2 | Forget the step from kWh per quarter-hour to kW | `netload/ingest.py` line 30: `block.out_kwh) * 4)` becomes `block.out_kwh) * 1)` | `ingest`, `households`, `export` | `test_net_load_is_consumption_minus_injection_in_kw`, `test_day_table_equals_raw_zip` |
| 3 | Swap offtake and injection | `netload/ingest.py` line 12: `"Volume_Afname_KWh": "in_kwh", "Volume_Injectie_KWh": "out_kwh"` becomes `"Volume_Afname_KWh": "out_kwh", "Volume_Injectie_KWh": "in_kwh"` | `ingest`, `households`, `export` | The pipeline stops in `netload.households`: with the two columns swapped, whole types are flagged and nothing is left to draw |
| 4 | Cut negative net load to zero | `netload/ingest.py` line 30: `* 4).to_numpy` becomes `* 4).clip(lower=0).to_numpy` | `ingest`, `households`, `export` | `test_net_load_is_consumption_minus_injection_in_kw`, `test_day_table_equals_raw_zip` |
| 5 | Flag from 8 silent days on instead of 7 | `netload/ingest.py` line 52: `facts["zero_run"] >= 7` becomes `facts["zero_run"] >= 8` | `ingest`, `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged` |
| 6 | Screen on the whole year, test period included | `netload/ingest.py` line 44: `np.datetime64("2024-10-01")` becomes `np.datetime64("2025-01-01")` | `ingest`, `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged` |
| 7 | Read the Z in the file as UTC | `netload/clock.py` line 9: `tz="Europe/Brussels"` becomes `tz="UTC"` | `ingest`, `households`, `export` | The pipeline stops in `netload.ingest`: “meter 1: labels differ” |
| 8 | Draw flagged meters too | `netload/households.py` line 15: `(screening.group == group) & ~screening.flagged` becomes `(screening.group == group)` | `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged` |
| 9 | Draw with replacement | `netload/households.py` line 16: `replace=False` becomes `replace=True` | `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged` |
| 10 | Take the row of the meter before | `netload/export.py` line 22: `net[row_of[meter]]` becomes `net[row_of[meter] - 1]` | `export` | `test_day_table_equals_raw_zip` |
| 11 | Shift the quarter-hours by one | `netload/clock.py` line 21: `(labels.hour * 4 + labels.minute // 15)` becomes `((labels.hour * 4 + labels.minute // 15 + 1) % 96)` | `export` | `test_label_counts_equal_the_reference_calendar`, `test_every_value_is_in_the_row_of_its_own_date`, `test_day_table_equals_raw_zip` and 1 more |
| 12 | Keep the two clock-change days | `netload/windows.py` line 16: `table[np.isin(days, np.array(CLOCK_CHANGE_DAYS, dtype="datetime64[D]"))] = np.nan` becomes `pass` | none | `test_364_complete_rows_and_2_masked`, `test_343_targets_split_259_37_47`, `test_the_days_that_choose_never_give_a_score` and 2 more |
| 13 | Allow windows that touch a clock change | `netload/windows.py` line 25: `complete[row - INPUT_DAYS: row + 1].all()` becomes `complete[row]` | none | `test_343_targets_split_259_37_47`, `test_split_sizes_without_real_data`, `test_the_days_that_choose_never_give_a_score` and 4 more |
| 14 | Put the target day into the input | `netload/windows.py` line 40: `table[row - INPUT_DAYS: row].reshape(-1)` becomes `table[row - INPUT_DAYS + 1: row + 1].reshape(-1)` | none | `test_window_is_the_7_days_before_the_target` |
| 15 | Use the target day in the scale | `netload/windows.py` line 42: `"scale": window_scale(x)` becomes `"scale": window_scale(np.hstack([x, table[rows]]))` | none | `test_scale_comes_from_the_input_days_only` |
| 16 | Train up to 15 October | `netload/config.py` line 26: `"train": ("2024-01-08", "2024-09-30")` becomes `"train": ("2024-01-08", "2024-10-15")` | none | `test_343_targets_split_259_37_47`, `test_split_sizes_without_real_data`, `test_no_later_day_reaches_a_training_window` |
| 17 | Choose and score on the same days | `netload/config.py` line 29: `"report": ("2024-10-23", "2024-11-14")` becomes `"report": ("2024-10-01", "2024-11-14")` | none | `test_the_days_that_choose_never_give_a_score` |
| 18 | Start the week on Sunday | `netload/windows.py` line 30: `.astype(int) + 3) % 7` becomes `.astype(int) + 4) % 7` | none | `test_calendar_features` |
| 19 | Forget Whit Monday | `netload/windows.py` line 6: `"2024-05-09", "2024-05-20",` becomes `"2024-05-09", "2024-05-21",` | none | `test_belgian_holidays_of_2024` |
| 20 | Take the calendar of the day before | `netload/windows.py` line 41: `calendar_features(days[rows])` becomes `calendar_features(days[rows] - 1)` | none | `test_calendar_belongs_to_the_target_day` |
