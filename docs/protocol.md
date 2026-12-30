# Protocol

[Return to project](../README.md) · [Deviations from the contract](deviations.md) · [Manual of the code](starter.md)

**Status: proposal of 30 December 2026, not yet approved by the author.** An AI assistant wrote it from the project plan. Read every line, change what you do not agree with, and replace this paragraph by the date of your approval.

The rules are fixed before the first experiment, so that no choice can follow from a test result. Until the tag `config-v1` a rule can still change, with a commit that gives the reason. After the tag, every change goes into [deviations.md](deviations.md).

## 1. Households

| Topic | Rule | In the code |
|---|---|---|
| Source | Fluvius Open Data: offtake and injection per quarter-hour in 2024 for 2,400 meters, 300 of each household type. The code reads the release `dataset-v1.0` of this repository | `ingest.py` |
| Net load | 4 × (offtake − injection), from kWh per quarter-hour to kW. Negative values stay | `ingest.net_load_kw` |
| Meters left out | 24 of 2,400, flagged on January to September only. 16 have at least 7 days in a row without offtake and injection. For 8 the injection does not fit the type: solar panels without injection in at least one of the nine months, or injection without solar panels | `ingest.screen`, `data/flagged_meters.csv` |
| Draw | One draw with a fixed seed: 27 meters of each type, 20 for the federation, 5 new households, 2 for development. That makes 160 + 40 + 16. The list is never drawn again | `households.draw`, `data/households.csv` |
| Demo | The first federation household of each type except `WP_EV_geen_ZP`: 5 containers and 2 Raspberry Pis | `households.mark_demo` |
| Smaller scale | Only if Experiment 1 does not fit in a night: the first 10 federation households of each type, 80 in total | `store.household_files` |

## 2. Samples

| Topic | Rule | In the code |
|---|---|---|
| Local time | A long series of 35,136 readings per meter, placed by local date and quarter-hour. 31 March (92 readings) and 27 October (100) are left empty. Nothing is interpolated | `windows.day_table` |
| Sample | 7 days in (672 values), the next day out (96 values). All 8 days must be complete. That leaves 343 target days per household | `windows.make_windows` |
| Split | 259 training days (8 Jan – 30 Sep), 37 validation days (1 Oct – 14 Nov), 47 test days (15 Nov – 31 Dec) | `config.SPLIT` |
| Choosing and scoring | Never on the same days. While the test period is closed, 1 – 22 Oct (22 days) chooses the round or epoch and 23 Oct – 14 Nov (15 days) gives the score. In the final runs all 37 validation days choose, and the 47 test days give the score | `evaluate.choose_and_score` |
| Inputs | The 672 values, the weekday of the target day, and whether it is a public holiday. No month or day of the year, because training ends in September | `windows.calendar_features` |
| Scale | Each sample is divided by the mean absolute load of its own 7 input days, and by at least 0.01 kW. The forecast is multiplied by the same number | `windows.window_scale` |

## 3. Forecasts without learning

| Topic | Rule | In the code |
|---|---|---|
| Four naive forecasts | Yesterday; the same weekday last week; the mean and the median of the last 7 days. All per quarter-hour | `evaluate.naive_forecasts` |
| The best one | The one with the lowest mean test MAE. It decides criterion 3. The contract names the 7-day median: if another one wins on the test days, both are reported | `compare.best_naive` |
| Start of every model | The smoothed median, a fifth forecast that is not in the contract: per quarter-hour the median of 21 values, the 7 days each with the quarter-hour before and the one after. The tables show it separately, so that one sees what learning adds | `models.smoothed_median` |

## 4. Models and training

| Topic | Rule | In the code |
|---|---|---|
| Candidates | A linear model, an MLP with two layers of 96, a small 1D-CNN and a GRU on hourly means. Each learns a correction to the smoothed median. The correction is 0 before training | `models.py` |
| Model choice | On the 16 development households, 3 seeds, each candidate with its own best learning rate. The MLP is the model, unless another candidate has a validation MAE more than 1% lower, in the mean and at the median household, both pooled and local-only, and trains at most 5 times slower. All four are reported. Applied on 30 December 2026: the MLP stays, see [notebook 04](../notebooks/04_which_model.ipynb) | `experiments/model_rates.yaml`, `model_study.yaml` |
| Loss | Mean absolute error on the scaled values, in batches of 32 days | `training.train` |
| FedAvg | 160 clients, all of them in every round, 1 local epoch, 300 rounds. SGD with momentum 0.9 and learning rate 0.5. The round is chosen on the validation loss | `server_app.py`, `client_app.py` |
| Gossip | The same settings. In every round each household trains 1 local epoch, then averages its model with one randomly drawn peer | `gossip.py` |
| Hybrid | The same as gossip, plus an average over all households after every 10th round | `gossip.py` |
| Scoring gossip and hybrid | At their own best validation round. Main figure: the average of all household models. Second figure: each household with its own model | `gossip.py` |
| Local-only and centralised | Adam with learning rate 0.0003, at most 100 epochs, stop after 10 epochs without a better validation loss | `variants.py` |
| Personalised | Fine-tuning of the FedAvg model with the same seed, on the household’s own data, with the same early stopping. Primary: all layers, Adam 0.0003. Secondary: only the output layer, Adam 0.001. The primary is not swapped after test results | `variants.py` |
| Learning rates | Compared in the dry run with one seed. A rate changes only if another one has a mean MAE more than 0.1% lower | `experiments/dry_run.yaml` |
| Seeds | 1, 2 and 3 for every learned variant. The same seed gives the same first weights, the same clients per round and the same order of the training days | `training.shuffler`, `strategy.py` |

## 5. Experiments

| Topic | Rule | In the code |
|---|---|---|
| Experiment 1 | Main comparison on the 160 federation households: local-only, centralised, FedAvg, gossip, hybrid, two kinds of fine-tuning; 3 seeds, 21 runs. The naive forecasts are added without training | `experiments/exp1.yaml` |
| Experiment 2 | FedAvg with 2 and 5 local epochs, and with 10%, 25% and 50% of the clients per round; 3 seeds, 15 runs. The reference is FedAvg from Experiment 1 | `experiments/exp2.yaml` |
| Experiment 3 | The 40 new households fine-tune the shared model on their last 1 to 8 weeks; 3 seeds, 24 runs. k weeks are the 7k days before 15 November. One week gives no training day, so week 1 is the shared model without fine-tuning | `experiments/exp3.yaml` |
| Recipe for Experiment 3 | One recipe for all new households, without early stopping: which layers and how many epochs. Chosen on the development households: train on the last 2, 4 and 8 weeks before 1 Oct, score on 1 Oct – 14 Nov, take the lowest mean MAE over the three. If the recipe in the starter is less than 0.1% behind, it stays | `experiments/recipe.yaml` |
| Repetition | Experiment 1 is run a second time. It matches when the mean test MAE of each variant is within 1% and no criterion changes side | `experiments/exp1.yaml` |

## 6. Measures and statistics

| Topic | Rule | In the code |
|---|---|---|
| Main measure | MAE in kW, because the models are trained on the absolute error. Means and medians over the households are both reported | `evaluate.mae` |
| Other measures | RMSE in kW. MASE: MAE divided by the household’s own mean absolute change from one day to the next on the training days. R², not defined for a flat series. Peak error: distance between the highest forecast and the highest actual value of the day. No percentage errors, because net load crosses zero | `evaluate.score` |
| Better | A lower MAE, averaged over the 3 seeds. A difference below 0.000001 kW is a tie and is counted separately | `compare.compare` |
| Test | Two-sided paired Wilcoxon test over the households, α = 0.05, zeros kept (Pratt). One p-value for all households. For the 8 types a Holm correction. Difference and p-value are reported in every case | `compare.compare_groups` |
| Small groups | With 5 households per type no test can reach 0.05 (smallest possible p = 0.0625), and with 10 it is weak. The report says so next to the table | – |
| Sub-question 9 | The smallest number of weeks from 2 to 8 with a median change in MAE below zero and p < 0.05 after a Holm correction over the seven tests. “Not within 8 weeks” is a valid answer | `compare.weeks_needed` |
| Convergence | The first round with 90% of the improvement between round 0 and the best round | `compare.converged_round` |
| Communication | Megabytes = training transfers × model size, counted the same way for the three methods. Evaluation traffic is listed separately | `rounds.csv` of each run |
| Time | Seconds per round are compared only inside one loop, because Flower trains on all processor cores. Inference time: mean seconds for one forecast on the processor of the PC | `experiments/round_time.yaml` |

## 7. Success criteria

| Contract | What decides | Evidence |
|---|---|---|
| 1. Complete, tested data pipeline | All tests pass on at least 80 + 40 households with 35,136 values each | `evidence/sc1_pytest.txt` |
| 2. Federated training works and is repeatable | (max − min) / min of the mean test MAE of FedAvg over the 3 seeds is below 5%, with at least 80 clients | Tables of Experiment 1 |
| 3. Personalised beats the best naive forecast | Lower mean test MAE. Target: lower for at least 60% of the households | Tables of Experiment 1 |
| 4. Learning together beats learning alone | Personalised has a lower test MAE than local-only for at least 60% of the households | Tables of Experiment 1 |
| 5. FedAvg, gossip and hybrid are compared | MAE, RMSE, MASE and R² side by side, with the differences | Tables of Experiment 1 |
| 6. Effect of personalisation | Personalised against shared: difference and p-value for all households and per type | Tables of Experiment 1 |
| 7. Readings stay on the client | Every message holds only weights and summary numbers, 0 readings | `python -m netload.leak_check` |
| 8. Real edge devices take part | Both Raspberry Pis complete 5 rounds in a row, each under 3 minutes and under 1 GB | Log of each Raspberry Pi |

## 8. The test period

15 November – 31 December stays closed until all settings are fixed. The code refuses these days, and an experiment that asks for them does not start.

1. Fix all settings in `pyproject.toml` and `experiments/`, commit, and set the tag `config-v1`.
2. Change `test-period-open` to `true` in `pyproject.toml` and commit only that line.
3. Start the experiments. From then on no setting changes because of a result.
