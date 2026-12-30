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

A green test only counts if it turns red when the code is wrong. So on 30 December 2026 an AI assistant planted mistakes in the code, one at a time, each in a fresh copy of the repository with the real data.

| Round | Mistakes | Noticed at first | Noticed now |
|---|---|---|---|
| 1. In the pipeline | 20 | 20 | 20 |
| 2. Also in the measures, the training, the federated methods and the tables. Chosen by separate agents of the same assistant | 57 | 34 | 57 |
| 3. In the training, the comparison and the tables. Chosen by one more agent, to find what the tests still missed | 15 | 1 | 15 |

Rounds 2 and 3 showed that the tests had gaps. Most of the 37 mistakes that no test noticed change a score or a table. For every one of them a test was added or made stricter.

“Noticed now” is the last run: all 92 were planted again, in copies of commit `2e2c020`. First the two files of criterion 1 ran, `test_households.py` and `test_windows.py`. The other test files ran only when these two noticed nothing. The tables below name the tests that failed, at most three per row. When you run all tests, more of them can fail.

To repeat one: change the line, run the steps in the fourth column (`ingest` stands for `python -m netload.ingest`, and so on), run `pytest`, and undo the change with `git restore .` (commit your own work first). Afterwards run the same steps once more, so that the data files are correct again.

### Every simple mistake, one by one

The mistakes in the three rounds were chosen. A small program also made every simple mistake that it knows, one at a time: `+` became `-`, `<` became `<=`, 1 became 2, `True` became `False`, or a line or an argument was left out. That gave 1,071 mistakes in 21 files (the 20 modules in `netload/`, and `scripts/tables.py`).

This found real gaps. In a first run over eight of the files, the tests noticed only 395 of 502 mistakes. One mistake that no test noticed was serious: with it, a new household of Experiment 3 trains on the days that give its score. The run also showed a weak point in the runner itself: it accepted an unknown word in an experiment file, such as `method: centralized`, and then trained something else. Now the runner refuses such a file, and tests were added or made stricter.

**At the end, 962 of the 1,071 are noticed.** The other 109 were read one by one, and they change no result. They write the same result in another way, or change only the order, an extra column, a printed line, the start line of a script, time or memory, or the numbers of the small trial (`--smoke`). Or they move a limit by almost nothing, need a case that is not in the data, stop with an error if a folder is missing, leave out a second check of the same thing, or give another valid model.

The program that made these mistakes is not in this repository.

### First round

| # | Planted mistake | Changed line | Steps to run again | Noticed by |
|---|---|---|---|---|
| 1 | Add the injection instead of subtracting it | `netload/ingest.py` line 30: `(block.in_kwh - block.out_kwh)` becomes `(block.in_kwh + block.out_kwh)` | `ingest`, `households`, `export` | `test_net_load_is_consumption_minus_injection_in_kw`, `test_day_table_equals_raw_zip` |
| 2 | Forget the step from kWh per quarter-hour to kW | `netload/ingest.py` line 30: `block.out_kwh) * 4)` becomes `block.out_kwh) * 1)` | `ingest`, `households`, `export` | `test_net_load_is_consumption_minus_injection_in_kw`, `test_day_table_equals_raw_zip` |
| 3 | Swap offtake and injection | `netload/ingest.py` line 12: `"Volume_Afname_KWh": "in_kwh", "Volume_Injectie_KWh": "out_kwh"` becomes `"Volume_Afname_KWh": "out_kwh", "Volume_Injectie_KWh": "in_kwh"` | `ingest`, `households`, `export` | The pipeline stops in `netload.households`: with the two columns swapped, whole types are flagged and nothing is left to draw |
| 4 | Cut negative net load to zero | `netload/ingest.py` line 30: `* 4).to_numpy` becomes `* 4).clip(lower=0).to_numpy` | `ingest`, `households`, `export` | `test_net_load_is_consumption_minus_injection_in_kw`, `test_day_table_equals_raw_zip` |
| 5 | Flag from 8 silent days on instead of 7 | `netload/ingest.py` line 52: `facts["zero_run"] >= 7` becomes `facts["zero_run"] >= 8` | `ingest`, `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_the_list_is_never_drawn_again` |
| 6 | Screen on the whole year, test period included | `netload/ingest.py` line 44: `np.datetime64("2024-10-01")` becomes `np.datetime64("2025-01-01")` | `ingest`, `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_the_list_is_never_drawn_again` |
| 7 | Read the Z in the file as UTC | `netload/clock.py` line 9: `tz="Europe/Brussels"` becomes `tz="UTC"` | `ingest`, `households`, `export` | The pipeline stops in `netload.ingest`: “meter 1: labels differ” |
| 8 | Draw flagged meters too | `netload/households.py` line 15: `(screening.group == group) & ~screening.flagged` becomes `(screening.group == group)` | `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_the_list_is_never_drawn_again` |
| 9 | Draw with replacement | `netload/households.py` line 16: `replace=False` becomes `replace=True` | `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_household_files_gives_one_role_and_mixes_the_types`, `test_the_list_is_never_drawn_again` |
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

### Second round

“New” in the last column means that no test noticed the mistake before. The named test was then added, or made stricter.

| # | Planted mistake | Changed line | Steps to run again | Noticed by | |
|---|---|---|---|---|---|
| 21 | MAE rounded to 2 decimals | `netload/evaluate.py` line 10: `float(np.abs(actual - forecast).mean())` becomes `round(float(np.abs(actual - forecast).mean()), 2)` | none | `test_no_metric_is_rounded` | New |
| 22 | Peak error: absolute value forgotten (lost sign) | `netload/evaluate.py` line 26: `float(np.abs(actual.max(axis=1) - forecast.max(axis=1)).mean())` becomes `float((actual.max(axis=1) - forecast.max(axis=1)).mean())` | none | `test_peak_error_compares_the_two_highest_values_of_a_day` | New |
| 23 | Peak error: largest error of the day instead of distance between the two peaks | `netload/evaluate.py` line 26: `float(np.abs(actual.max(axis=1) - forecast.max(axis=1)).mean())` becomes `float(np.abs(actual - forecast).max(axis=1).mean())` | none | `test_peak_error_compares_the_two_highest_values_of_a_day` | New |
| 24 | Peak error: highest absolute value, so a peak of solar export counts too | `netload/evaluate.py` line 26: `float(np.abs(actual.max(axis=1) - forecast.max(axis=1)).mean())` becomes `float(np.abs(np.abs(actual).max(axis=1) - np.abs(forecast).max(axis=1)).mean())` | none | `test_peak_error_compares_the_two_highest_values_of_a_day` | New |
| 25 | `household_files` forgets the role: every list starts with federation households | `netload/store.py` line 28: `for row in csv.DictReader(file) if row["role"] == role]` becomes `for row in csv.DictReader(file)]` | none | `test_household_files_gives_one_role_and_mixes_the_types` | New |
| 26 | `household_files` does not mix the types: the first 80 are 4 types instead of 8 | `netload/store.py` line 32: `mixed += meters[place::per_type]` becomes `mixed += meters[place * len(GROUPS): (place + 1) * len(GROUPS)]` | none | `test_household_files_gives_one_role_and_mixes_the_types` | New |
| 27 | Local/centralised: score on the days that chose the epoch | `netload/variants.py` line 89: `scores = score_model(model, load_samples(file, score, settings["test-period-open"]))` becomes `scores = score_model(model, load_samples(file, choose, settings["test-period-open"]))` | none | `test_a_run_loads_the_scored_days_once_and_last`, `test_the_recipe_is_scored_on_all_37_validation_days` | New |
| 28 | Local: choose the epoch on the days that give the score | `netload/variants.py` line 87: `model, losses = personal_model(file, settings, choose)` becomes `model, losses = personal_model(file, settings, score)` | none | `test_a_run_loads_the_scored_days_once_and_last` | New |
| 29 | Export writes the row number instead of the meter number into the file | `netload/export.py` line 22: `meter, group, day, quarter, net[row_of[meter]]` becomes `row_of[meter], group, day, quarter, net[row_of[meter]]` | `export` | `test_every_file_holds_the_meter_and_type_of_the_list` | New |
| 30 | Export writes the wrong type into the file (types sorted, meters not) | `netload/export.py` line 21: `zip(households.meter, households.group)` becomes `zip(households.meter, sorted(households.group))` | `export` | `test_every_file_holds_the_meter_and_type_of_the_list` | New |
| 31 | Roles in another order: development before new households | `netload/config.py` line 35: `{"federation": 20, "new": 5, "development": 2}` becomes `{"federation": 20, "development": 2, "new": 5}` | `households`, `export` | `test_the_list_is_never_drawn_again` | New |
| 32 | Centralised: choose the epoch on the days that give the score | `netload/variants.py` line 80: `centralised_model(files, settings, folder, choose)` becomes `centralised_model(files, settings, folder, score)` | none | `test_a_run_loads_the_scored_days_once_and_last` | New |
| 33 | Averages of a run: median instead of mean | `netload/results.py` line 42: `np.nanmean([row[metric] for row in rows])` becomes `np.nanmedian([row[metric] for row in rows])` | none | `test_the_average_of_a_run_is_the_mean_over_the_households` | New |
| 34 | Average over the seeds: median instead of mean | `netload/compare.py` line 65: `aggfunc="mean"` becomes `aggfunc="median"` | none | `test_the_average_over_the_seeds_is_taken_per_household` | New |
| 35 | Mean change %: mean of the percentages instead of percentage of the means | `netload/compare.py` line 79: `100 * (one.mean() / other.mean() - 1)` becomes `100 * (one / other - 1).mean()` | none | `test_better_equal_and_worse_by_hand`, `test_the_tables_of_experiment_1_by_hand` | New |
| 36 | Labels of electric vehicle and solar panels swapped in the tables per attribute | `netload/compare.py` line 101: `("heat pump", "electric vehicle", "solar panels")` becomes `("heat pump", "solar panels", "electric vehicle")` | none | `test_groups_cover_the_8_types_and_the_3_attributes` | New |
| 37 | Best naive forecast by the median household instead of the mean | `netload/compare.py` line 70: `mae[AGREED].mean().idxmin()` becomes `mae[AGREED].median().idxmin()` | none | `test_the_best_naive_forecast_is_the_one_of_the_four_with_the_lowest_mean` | New |
| 38 | Naive forecasts always scored on all 37 validation days, the models on 15 | `netload/compare.py` line 59: `days, table, split, default_settings()` becomes `days, table, "validation", default_settings()` | none | `test_the_naive_forecasts_are_scored_on_the_days_of_the_models` | New |
| 39 | Gossip: score on the days that chose the round | `netload/gossip.py` line 95: `data = load_samples(file, score, settings["test-period-open"])` becomes `data = load_samples(file, choose, settings["test-period-open"])` | none | `test_a_run_loads_the_scored_days_once_and_last` | New |
| 40 | FedAvg server: score on the days that chose the round | `netload/server_app.py` line 67: `best_arrays, ConfigRecord({"split": score}), grid)` becomes `best_arrays, ConfigRecord({"split": choose}), grid)` | none | `test_a_run_loads_the_scored_days_once_and_last` | New |
| 41 | Table 'overall': the two sides of the comparison swapped | `scripts/tables.py` line 30: `compare(mae[name], mae[other]) for name in mae}).T` becomes `compare(mae[other], mae[name]) for name in mae}).T` | none | `test_the_tables_of_experiment_1_by_hand` | New |
| 42 | Training on the squared error (MSE) instead of the absolute error (L1) | `netload/training.py` line 67: `loss = l1_loss(model(data["inputs"][batch]), data["targets"][batch])` becomes `loss = torch.nn.functional.mse_loss(model(data["inputs"][batch]), data["targets"][batch])` | none | `test_gossip_trains_every_household_on_its_own_model`, `test_training_minimises_the_absolute_error`, `test_three_steps_of_sgd_with_momentum_by_hand` | New |
| 43 | MAE rounded to 3 decimals | `netload/evaluate.py` line 10: `float(np.abs(actual - forecast).mean())` becomes `round(float(np.abs(actual - forecast).mean()), 3)` | none | `test_no_metric_is_rounded` | New |
| 44 | Scale: median instead of mean | `netload/windows.py` line 47: `np.abs(x).mean(axis=1, keepdims=True)` becomes `np.median(np.abs(x), axis=1, keepdims=True)` | none | `test_scale_comes_from_the_input_days_only` |  |
| 45 | Scale: absolute value after the mean instead of before (lost sign) | `netload/windows.py` line 47: `np.abs(x).mean(axis=1, keepdims=True)` becomes `np.abs(x.mean(axis=1, keepdims=True))` | none | `test_scale_floor`, `test_scale_comes_from_the_input_days_only` |  |
| 46 | Split starts one day later: < instead of <= | `netload/windows.py` line 25: `if first <= days[row] <= last` becomes `if first < days[row] <= last` | none | `test_343_targets_split_259_37_47`, `test_split_sizes_without_real_data`, `test_the_days_that_choose_never_give_a_score` and 2 more |  |
| 47 | Input flattened along the wrong axis | `netload/windows.py` line 40: `table[row - INPUT_DAYS: row].reshape(-1)` becomes `table[row - INPUT_DAYS: row].T.reshape(-1)` | none | `test_window_is_the_7_days_before_the_target` |  |
| 48 | Calendar columns shifted: holiday first, then the weekdays | `netload/windows.py` line 32: `np.column_stack([np.eye(7)[weekday], holiday])` becomes `np.column_stack([holiday, np.eye(7)[weekday]])` | none | `test_calendar_features` |  |
| 49 | The first of the 7 input days is not checked for gaps | `netload/windows.py` line 25: `complete[row - INPUT_DAYS: row + 1].all()` becomes `complete[row - INPUT_DAYS + 1: row + 1].all()` | none | `test_343_targets_split_259_37_47`, `test_split_sizes_without_real_data`, `test_the_days_that_choose_never_give_a_score` and 4 more |  |
| 50 | Wrong holiday: 11 July (Flemish) instead of 21 July (Belgian) | `netload/windows.py` line 7: `"2024-07-21"` becomes `"2024-07-11"` | none | `test_calendar_features`, `test_belgian_holidays_of_2024` |  |
| 51 | Order of the 7 input days turned round: yesterday first | `netload/windows.py` line 40: `table[row - INPUT_DAYS: row].reshape(-1)` becomes `table[row - INPUT_DAYS: row][::-1].reshape(-1)` | none | `test_window_is_the_7_days_before_the_target` |  |
| 52 | MAE: median instead of mean of the absolute errors | `netload/evaluate.py` line 10: `float(np.abs(actual - forecast).mean())` becomes `float(np.median(np.abs(actual - forecast)))` | none | `test_metrics_by_hand`, `test_no_metric_is_rounded` |  |
| 53 | RMSE: root per day, then the mean of the days | `netload/evaluate.py` line 15: `float(np.sqrt(((actual - forecast) ** 2).mean()))` becomes `float(np.sqrt(((actual - forecast) ** 2).mean(axis=1)).mean())` | none | `test_metrics_by_hand`, `test_no_metric_is_rounded` |  |
| 54 | R2: every day against its own mean | `netload/evaluate.py` line 20: `(actual - actual.mean()) ** 2` becomes `(actual - actual.mean(axis=1, keepdims=True)) ** 2` | none | `test_metrics_by_hand`, `test_no_metric_is_rounded` |  |
| 55 | MASE divisor: lag of 7 days instead of 1 day | `netload/evaluate.py` line 32: `train["x"][:, -QUARTERS:]` becomes `train["x"][:, :QUARTERS]` | none | `test_mase_divisor_uses_the_training_days_only`, `test_yesterday_has_mase_1_on_the_training_days` |  |
| 56 | MASE divisor from the validation days | `netload/evaluate.py` line 31: `train = make_windows(days, table, "train")` becomes `train = make_windows(days, table, "validation")` | none | `test_mase_divisor_uses_the_training_days_only`, `test_yesterday_has_mase_1_on_the_training_days` |  |
| 57 | Smoothed median: edges wrap round to the other end of the same day | `netload/evaluate.py` line 38: `mode="edge"` becomes `mode="wrap"` | none | `test_naive_forecasts_work_per_quarter_hour`, `test_every_model_starts_at_the_smoothed_median_and_learns`, `test_an_untrained_model_scores_in_kw_exactly_like_the_smoothed_median` |  |
| 58 | Smoothed median: twice the quarter-hour before, never the one after | `netload/evaluate.py` line 39: `np.concatenate([wide[:, :, :-2], week, wide[:, :, 2:]], axis=1)` becomes `np.concatenate([wide[:, :, :-2], week, wide[:, :, :-2]], axis=1)` | none | `test_naive_forecasts_work_per_quarter_hour`, `test_every_model_starts_at_the_smoothed_median_and_learns`, `test_an_untrained_model_scores_in_kw_exactly_like_the_smoothed_median` |  |
| 59 | Same weekday last week: 6 days ago instead of 7 | `netload/evaluate.py` line 40: `"same weekday last week": week[:, 0]` becomes `"same weekday last week": week[:, 1]` | none | `test_naive_forecasts_by_hand` |  |
| 60 | Boundary between choosing and scoring one day too early (21/22 October) | `netload/config.py` line 28: `"choose": ("2024-10-01", "2024-10-22")` becomes `"choose": ("2024-10-01", "2024-10-21")`; `netload/config.py` line 29: `"report": ("2024-10-23", "2024-11-14")` becomes `"report": ("2024-10-22", "2024-11-14")` | none | `test_the_days_that_choose_never_give_a_score` |  |
| 61 | Scale floor 0.1 kW instead of 0.01 kW | `netload/config.py` line 32: `SCALE_FLOOR_KW = 0.01` becomes `SCALE_FLOOR_KW = 0.1` | none | `test_scale_floor` |  |
| 62 | Export loses the sign (absolute values) | `netload/export.py` line 22: `net[row_of[meter]])` becomes `np.abs(net[row_of[meter]]))` | `export` | `test_day_table_equals_raw_zip` |  |
| 63 | Export rounds the readings to 0.1 kW | `netload/export.py` line 22: `net[row_of[meter]])` becomes `np.round(net[row_of[meter]], 1))` | `export` | `test_day_table_equals_raw_zip` |  |
| 64 | Another seed for the draw: 2025 instead of 2024 | `netload/config.py` line 34: `SEED = 2024` becomes `SEED = 2025` | `households`, `export` | `test_the_list_is_never_drawn_again` |  |
| 65 | Draw forgets the household type | `netload/households.py` line 15: `screening[(screening.group == group) & ~screening.flagged]` becomes `screening[~screening.flagged]` | `households`, `export` | `test_day_table_equals_raw_zip`, `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_household_files_gives_one_role_and_mixes_the_types` and 2 more |  |
| 66 | Solar rule for one type only (enkel_ZP) | `netload/ingest.py` line 49: `has_solar = GROUPS[group][2] == 1` becomes `has_solar = group == "enkel_ZP"` | `ingest`, `households`, `export` | The pipeline stops in `netload.households`: “a cannot be empty unless no samples are taken” |  |
| 67 | Solar rule: one month without injection is allowed (< 8 instead of < 9) | `netload/ingest.py` line 53: `exporting_months < 9 if has_solar` becomes `exporting_months < 8 if has_solar` | `ingest`, `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_the_list_is_never_drawn_again` |  |
| 68 | Homes without panels are not checked for injection | `netload/ingest.py` line 53: `else exporting_months > 0` becomes `else False` | `ingest`, `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_the_list_is_never_drawn_again` |  |
| 69 | All silent days counted, not days in a row | `netload/ingest.py` line 51: `longest_run(~active)` becomes `int((~active).sum())` | `ingest`, `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_the_list_is_never_drawn_again` |  |
| 70 | MASE divisor of the naive forecasts from the scored days, not from the training days | `netload/evaluate.py` line 69: `divisor = seasonal_error(days, table)` becomes `divisor = mae(data["y"], data["x"][:, -QUARTERS:])` | none | `test_an_untrained_model_scores_in_kw_exactly_like_the_smoothed_median` |  |
| 71 | Smoothed median inside the model: edges wrap round | `netload/models.py` line 13: `mode="replicate"` becomes `mode="circular"` | none | `test_every_model_starts_at_the_smoothed_median_and_learns`, `test_an_untrained_model_scores_in_kw_exactly_like_the_smoothed_median` |  |
| 72 | Model scores: actual and forecast swapped in the call of score | `netload/training.py` line 113: `score(actual_kw, forecast_kw, data["divisor"])` becomes `score(forecast_kw, actual_kw, data["divisor"])` | none | `test_an_untrained_model_scores_in_kw_exactly_like_the_smoothed_median` |  |
| 73 | Export counts the rows without the flagged meters, so later rows shift | `netload/export.py` line 13: `enumerate(screening.meter)` becomes `enumerate(screening[~screening.flagged].meter)` | `export` | `test_day_table_equals_raw_zip` |  |
| 74 | Solar rule counts days with injection instead of months | `netload/ingest.py` line 48: `day[injection > 0].astype("datetime64[M]")` becomes `day[injection > 0].astype("datetime64[D]")` | `ingest`, `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_the_list_is_never_drawn_again` |  |
| 75 | Screening includes 1 October: <= instead of < | `netload/ingest.py` line 44: `early = day < np.datetime64("2024-10-01")` becomes `early = day <= np.datetime64("2024-10-01")` | `ingest`, `households`, `export` | `test_lists_are_160_40_16_disjoint_and_unflagged`, `test_the_list_is_never_drawn_again` |  |
| 76 | Gossip: choose the round on the days that give the score | `netload/gossip.py` line 61: `validation = [load_samples(file, choose) for file in files]` becomes `validation = [load_samples(file, score) for file in files]` | none | `test_plain_fedavg_gives_the_same_losses_as_the_flower_app`, `test_a_run_loads_the_scored_days_once_and_last` |  |
| 77 | FedAvg server: choose the round on the days that give the score | `netload/server_app.py` line 48: `arrays, ConfigRecord({"split": choose}), grid)` becomes `arrays, ConfigRecord({"split": score}), grid)` | none | `test_plain_fedavg_gives_the_same_losses_as_the_flower_app`, `test_a_run_loads_the_scored_days_once_and_last` |  |

### Third round

“New” means the same as in the second round.

| # | Planted mistake | Changed line | Steps to run again | Noticed by | |
|---|---|---|---|---|---|
| 78 | The stored shared model is never loaded: fine-tuning starts from a new model | `netload/training.py` line 38: `model.load_state_dict(torch.load(settings["shared-model"], weights_only=True))` becomes `torch.load(settings["shared-model"], weights_only=True)` | none | `test_fine_tuning_of_the_output_layer_leaves_the_body_alone`, `test_a_new_household_trains_a_fixed_number_of_epochs_or_keeps_the_shared_model` | New |
| 79 | The best weights are kept as a reference and not as a copy, so later training changes them | `netload/training.py` line 96: `best = copy_weights(model)` becomes `best = model.state_dict()` | none | `test_early_stopping_keeps_the_weights_of_the_best_epoch` | New |
| 80 | Divide the calendar columns by the scale of the household too | `netload/training.py` line 23: `np.hstack([data["x"] / data["scale"], data["calendar"]])` becomes `np.hstack([data["x"], data["calendar"]]) / data["scale"]` | none | `test_the_calendar_is_not_divided_by_the_scale` | New |
| 81 | SGD without momentum | `netload/training.py` line 63: `torch.optim.SGD(model.parameters(), lr=settings["learning-rate"], momentum=0.9)` becomes `torch.optim.SGD(model.parameters(), lr=settings["learning-rate"])` | none | `test_three_steps_of_sgd_with_momentum_by_hand` | New |
| 82 | A new household trains one epoch too few | `netload/variants.py` line 65: `for epoch in range(1, settings["newcomer-epochs"] + 1):` becomes `for epoch in range(1, settings["newcomer-epochs"]):` | none | `test_a_new_household_trains_a_fixed_number_of_epochs_or_keeps_the_shared_model` | New |
| 83 | Score the recipe for new households on 15 days, and train it up to 22 October | `netload/variants.py` line 77: `if method == "newcomer" and score == "report": ⏎ score = "validation"                             # nothing is chosen in such a run: score all validation days ⏎ ` becomes `` | none | `test_the_recipe_is_scored_on_all_37_validation_days` | New |
| 84 | Wilcoxon test without Pratt's rule: households without a change are left out | `netload/compare.py` line 78: `wilcoxon(difference, zero_method="pratt")` becomes `wilcoxon(difference)` | none | `test_better_equal_and_worse_by_hand`, `test_households_without_a_change_stay_in_the_wilcoxon_test` | New |
| 85 | Success criteria 4 and 6 compare with each other's model | `scripts/tables.py` line 58: `for other in (best, START, "local", "fedavg"))` becomes `for other in (best, START, "fedavg", "local"))` | none | `test_the_success_criteria_by_hand` | New |
| 86 | The columns “against naive” and “against start” are exchanged | `scripts/tables.py` line 29: `(("naive", best_naive(mae)), ("start", START)):` becomes `(("naive", START), ("start", best_naive(mae))):` | none | `test_the_tables_of_experiment_1_by_hand` | New |
| 87 | Only the MASE is rounded | `netload/evaluate.py` line 48: `"mase": error / divisor,` becomes `"mase": round(error / divisor, 2),` | none | `test_no_metric_is_rounded` | New |
| 88 | The server stores the model of the last round, not of the best one | `netload/server_app.py` line 70: `results.finish(folder, settings, rows, best_arrays.to_torch_state_dict()` becomes `results.finish(folder, settings, rows, arrays.to_torch_state_dict()` | none | `test_the_best_round_is_kept_and_not_the_last_one` | New |
| 89 | Gossip stores the average model of the last round, not of the best one | `netload/gossip.py` line 101: `results.finish(folder, settings, rows, best_shared,` becomes `results.finish(folder, settings, rows, shared,` | none | `test_the_best_round_is_kept_and_not_the_last_one` | New |
| 90 | In gossip all nodes share the weights of the household that trained last | `netload/gossip.py` line 78: `models[node] = copy_weights(model)` becomes `models[node] = model.state_dict()` | none | `test_gossip_trains_every_household_on_its_own_model` | New |
| 91 | The client ignores the setting local-epochs | `netload/client_app.py` line 39: `loss = train(model, data, settings, order, settings["local-epochs"])` becomes `loss = train(model, data, settings, order)` | none | `test_one_round_is_the_weighted_average_computed_by_hand` | New |
| 92 | Forget to set the gradients to zero | `netload/training.py` line 68: `optimizer.zero_grad() ⏎ ` becomes `` | none | `test_plain_fedavg_gives_the_same_losses_as_the_flower_app`, `test_gossip_trains_every_household_on_its_own_model`, `test_every_model_starts_at_the_smoothed_median_and_learns` and 1 more |  |
