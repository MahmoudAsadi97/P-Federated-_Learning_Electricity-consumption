# Protocol

[Return to project](../README.md) · [Deviations from the contract](deviations.md) · [Manual of the code](starter.md)

**Status: proposal of 30 December 2026, completed on 1 January 2027, not yet approved by the author.** An AI assistant wrote it from its day-by-day plan, which is not in this repository. Read every line, change what you do not agree with, and replace this paragraph by the date of your approval.

The rules are fixed before the final runs, so that no choice can follow from a test result. Until the tag `config-v1` a rule can still change, with a commit that gives the reason. After the tag, every change goes into [deviations.md](deviations.md).

The words in this protocol:

- **Round**: the chosen households train once at home, then their models are averaged.
- **Epoch**: one pass over all training days.
- **Seed**: the number that fixes all random choices of a run. Three seeds are three runs with other random numbers.
- **SGD** and **Adam**: two ways to change the weights of a model after every batch of days.
- **MLP**: a small neural network in which all values are connected. **1D-CNN**: a network with filters that slide over the day. **GRU**: a network that reads the hours one after the other.
- **FedProx**: FedAvg with an extra term that keeps the household models close to the shared one.
- **Dry run**: the runs that compare learning rates, with one seed. **Rehearsal**: a complete experiment while the test period stays closed.
- **Holm correction**: a stricter rule for p-values, used when several tests are done at once.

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
| Choosing and scoring | The round or epoch is never chosen on the scored days. While the test period is closed, 1 – 22 Oct (22 days) chooses it and 23 Oct – 14 Nov (15 days) gives the score. The learning rates and the model are compared on this score, so it can be a little too good. In the final runs all 37 validation days choose, and the 47 test days only give the score | `evaluate.choose_and_score` |
| Inputs | The 672 values, the weekday of the target day, and whether it is a public holiday. No month or day of the year, because training ends in September | `windows.calendar_features` |
| Scale | Each sample is divided by the mean absolute load of its own 7 input days, and by at least 0.01 kW. The forecast is multiplied by the same number | `windows.window_scale` |

## 3. Forecasts without learning

| Topic | Rule | In the code |
|---|---|---|
| Four naive forecasts | Yesterday; the same weekday last week; the mean and the median of the last 7 days. All per quarter-hour | `evaluate.naive_forecasts` |
| The best one | The one with the lowest mean test MAE. It decides criterion 3. The contract names the 7-day median: if another one wins on the test days, both are reported | `compare.best_naive` |
| Start of every model | The smoothed median, a fifth forecast that this project adds: per quarter-hour the median of 21 values, the 7 days each with the quarter-hour before and the one after. At 0:00 and at 23:45 the missing neighbour is replaced by the value itself. The tables show it separately, so that one sees what learning adds | `models.smoothed_median` |

## 4. Models and training

| Topic | Rule | In the code |
|---|---|---|
| Candidates | A linear model, an MLP with two hidden layers of 96, a small 1D-CNN and a GRU on hourly means. Each learns a correction to the smoothed median. The correction is 0 before training | `models.py` |
| Model choice | On the 16 development households, 3 seeds, each candidate with its own learning rate: the best of 3 or 4, where a gain below 0.1% is a tie and changes nothing. The rate is chosen separately for centralised and for local-only training. The MLP is the model, unless another candidate has a validation MAE more than 1% lower, in the mean and in the median of the 16 household errors, both centralised and local-only, and trains at most 5 times slower. All four are reported. Applied on 30 December 2026: the MLP stays, see [notebook 04](../notebooks/04_which_model.ipynb) | `experiments/model_rates.yaml`, `model_rates_local.yaml`, `model_study.yaml` |
| Loss | Mean absolute error on the scaled values, in batches of 32 days | `training.train` |
| FedAvg | 160 clients, all of them in every round, 1 local epoch, 600 rounds. SGD with momentum 0.9 and learning rate 0.05. The round is chosen on the validation loss. Until 31 December it was 300 rounds with rate 0.5. A lower rate needs more rounds. With three seeds the mean MAE on 23 October – 14 November is 0.3% lower than before. On 1 – 22 October the loss is not lower, so this gain is not certain (`evidence/old_rate.txt`). 600 rounds are enough: over the last 100 rounds the validation loss falls by only about 0.1%, and a run of 900 rounds has no lower MAE | `server_app.py`, `client_app.py` |
| Gossip | The same settings as FedAvg. In every round each household trains 1 local epoch, then averages its model with one randomly drawn peer | `gossip.py` |
| Hybrid | The same as gossip, plus an average over all households after every 10th round | `gossip.py` |
| Scoring gossip and hybrid | At their own best validation round. Main result: the average of all household models. Second result: each household with the model it holds itself. That is the average of two models that were just trained: its own and that of the household it met last. The average is made only for the score: no household in a gossip network has it, and the traffic to make it is not counted. In the hybrid the households have it only right after an average over all (round 10, 20, …), and the best round is usually another one | `gossip.py` |
| Local-only and centralised | Adam with learning rate 0.0003, at most 100 epochs, stop after 10 epochs without a better validation loss | `variants.py` |
| Personalised | Fine-tuning of the FedAvg model with the same seed, on the household’s own data, with the same early stopping. Primary: all layers, Adam 0.0001. Secondary: only the output layer, Adam 0.0003. The primary is not swapped after test results. In the rehearsal of 31 December it had the lowest mean MAE of all variants, so it stays | `variants.py` |
| Rules for all variants | The optimizer starts fresh in every round (federated methods) or in every epoch (all other training). Round 0 or epoch 0, the start without training, may be the best one: then the start stays the forecast | `training.train`, `training.train_until_best` |
| Learning rates | Three to five rates for every variant, each about three times the one before, compared in the dry run with one seed. For gossip and hybrid the main result decides, the average of all household models. A rate changes only if another one has a mean MAE more than 0.1% lower. The new rate is then the largest one that is within 0.1% of the best, because it needs the fewest rounds or epochs. Applied on 31 December 2026: FedAvg, gossip and hybrid went from 0.5 to 0.05, fine-tuning of all layers from 0.0003 to 0.0001, of the output layer from 0.001 to 0.0003. Local-only and centralised stay at 0.0003. See `evidence/dry_run.txt` and `evidence/dry_run_gossip.txt` | `experiments/dry_run.yaml`, `dry_run_gossip.yaml` |
| If FedAvg is unstable | Judged on validation days: the validation loss explodes, or the mean MAE of the three seeds differs by more than 5%. Then first a lower learning rate, after that FedProx, as in the contract. FedProx is not in the code yet. In the rehearsal of 31 December FedAvg was stable: the three seeds differ by 0.14% | – |
| Seeds | 1, 2 and 3 for every learned variant. The same seed gives the same first weights, the same clients per round and the same order of the training days | `training.shuffler`, `strategy.py` |

## 5. Experiments

| Topic | Rule | In the code |
|---|---|---|
| Experiment 1 | Main comparison on the 160 federation households: local-only, centralised, FedAvg, gossip, hybrid, two kinds of fine-tuning; 3 seeds, 21 runs. The naive forecasts are added without training | `experiments/exp1.yaml` |
| Experiment 2 | FedAvg with 2 and 5 local epochs, and with 10%, 25% and 50% of the clients per round; 3 seeds, 15 runs. The reference is FedAvg from Experiment 1. The effect of the number of rounds is read from the validation loss and the megabytes per round of the FedAvg runs, without extra runs | `experiments/exp2.yaml`, `rounds.csv` of each run |
| Experiment 3 | The 40 new households fine-tune the shared model on their last 1 to 8 weeks; 3 seeds, 24 runs. k weeks are the 7k days before 15 November. One week gives no training day, so week 1 is the shared model without fine-tuning. 2 to 8 weeks give 7, 11, 13, 20, 27, 34 and 41 training days: 27 October (clock change) and the 7 days after it are left out. In the rehearsal the weeks end on 30 September, because 1 Oct – 14 Nov then gives the score | `experiments/exp3.yaml` |
| Recipe for Experiment 3 | One recipe for all new households, without early stopping: which layers and how many epochs, with the learning rates of fine-tuning in Experiment 1. Chosen on the development households: train on the last 2, 4 and 8 weeks before 1 Oct, score on 1 Oct – 14 Nov, take the lowest mean MAE over the three. If the recipe that is already in `exp3.yaml` is less than 0.1% behind, it stays. It is chosen before the tag `config-v1`, with the FedAvg models of the rehearsal of Experiment 1 (their round was chosen on 1 – 22 Oct, on other households). Applied on 31 December 2026: all layers, 2 epochs, Adam 0.0001. On the development households this is 0.15% better than the shared model alone. The recipe before (all layers, 5 epochs, 0.0003) was chosen for the old shared models. With the new ones it is about 1% worse than no fine-tuning, so it changed. This is a weak choice, because there are only 16 households. Without the household that changes most (1237 for the new recipe, 744 for the one before), the new recipe is only 0.06% better than the shared model alone, and the recipe before is 0.34% worse (notebook 06, section 5). The table of all recipes is in `evidence/rehearsal_recipe.txt` | `experiments/recipe.yaml` |
| Repetition | Experiment 1 is run a second time, in the clean install (line 6 of the [deviations](deviations.md)). It matches when the mean test MAE of each variant is within 1% and every success criterion gets the same answer as in the first run | `experiments/exp1.yaml` |

## 6. Measures and statistics

| Topic | Rule | In the code |
|---|---|---|
| Main measure | MAE in kW, because the models are trained on the absolute error | `evaluate.mae` |
| Other measures | RMSE, the root mean squared error, in kW. MASE: MAE divided by the MAE of the forecast “yesterday” on the household’s own 259 training days (8 Jan – 30 Sep), also for a new household. R², not defined for a flat series. Peak error: distance between the highest forecast and the highest actual value of the day. No percentage errors, because net load crosses zero | `evaluate.score` |
| Reported | For every measure: the mean and the median over all households, and the mean per household type. For the MAE also the share of households that improve, against the best naive forecast and against the start | `scripts/tables.py` |
| Better | A lower MAE, averaged over the 3 seeds. A difference below 0.000001 kW is a tie and is counted separately | `compare.compare` |
| Test | Two-sided paired Wilcoxon test over the households, α = 0.05. Households without a difference are kept (method of Pratt). One p-value for all households. For the 8 types a Holm correction. Difference and p-value are reported in every case. For sub-question 7 the same comparison is made for households with and without solar panels, a heat pump and an electric vehicle. These six p-values are not corrected: the groups overlap, so they only describe. The p-values in the table `fedavg_against` (FedAvg against every other forecast or setting) are not corrected either: they only describe | `compare.compare_groups` |
| Small groups | With 5 households per type no test can reach 0.05 (smallest possible p = 0.0625), and with 10 it is weak. The report says so next to the table | – |
| Sub-question 9 | The smallest number of weeks from 2 to 8 with a median and a mean change in MAE below zero and p < 0.05 after a Holm correction over the seven tests. “Not within 8 weeks” is a valid answer | `compare.weeks_needed` |
| Convergence | The first round with 90% of the improvement between round 0 and the best round | `compare.converged_round` |
| Communication | Megabytes = training transfers × model size, counted the same way for the three methods and added up to the round of convergence. A method can converge early to a worse model. So the report also gives the megabytes until a validation loss that every run reaches: the lowest loss of the run that ends worst. Every results folder has its own such loss, so compare these megabytes only inside one table. Notebook 06 uses the loss of Experiment 1 for Experiment 2 too. This second number shows which method needs less traffic with these settings. With another learning rate, or with fewer households per round, the order can change. Traffic that only serves the score is not in it; for FedAvg it is listed separately | `rounds.csv` of each run, table `training` |
| Time | Seconds per round are compared only in `round_time.yaml`, where all three methods run in the same program on one processor core. In Experiment 1, Flower trains on all cores. Inference time: mean seconds for one forecast on the processor of the PC | `experiments/round_time.yaml` |

## 7. Success criteria

| Contract | What decides | Evidence |
|---|---|---|
| 1. Complete, tested data pipeline | All tests pass, on at least 80 federation households (10 per type) and 40 new households with 35,136 values each | `evidence/sc1_pytest.txt` |
| 2. Federated training works and is repeatable | The three FedAvg runs with at least 80 clients complete, and (max − min) / min of their mean test MAE is below 5% | `log.txt` and `rounds.csv` (validation loss per round) of the three runs, and the output of `scripts/tables.py`, all copied to `evidence/` |
| 3. Personalised beats the best naive forecast | Lower mean test MAE. Target: lower for at least 60% of the households | Tables of Experiment 1 |
| 4. Learning together beats learning alone | Personalised has a lower test MAE than local-only for at least 60% of the households | Tables of Experiment 1 |
| 5. FedAvg, gossip and hybrid are compared | MAE, RMSE, MASE and R² side by side, with the differences | Tables `overall` and `three_methods` of Experiment 1 |
| 6. Effect of personalisation | Personalised against shared: difference and p-value for all households and per type | Tables of Experiment 1 |
| 7. Readings stay on the client | Every reply of a container or a Raspberry Pi in the demo holds only weights and summary numbers, 0 readings. Messages from the server are not recorded: the server has no readings | `pytest -m docker`, `python -m netload.leak_check` |
| 8. Real edge devices take part | Both Raspberry Pis complete 5 rounds in a row, each round takes under 3 minutes, and the memory stays under 1 GB | Log of each Raspberry Pi, checked with `python scripts/check_pis.py` |

## 8. The test period

15 November – 31 December stays closed until all settings are fixed. The code refuses these days, and an experiment that asks for them does not start.

1. Fix all settings in `pyproject.toml` and `experiments/`, also the recipe in `exp3.yaml`. This was done on 31 December, after the rehearsals. The dry run was completed on 1 January and gave the same choice. After the approval of this protocol, set the tag `config-v1`.
2. Change `test-period-open` to `true` in `pyproject.toml` and commit only that line.
3. Start the experiments. From then on no setting changes because of a result.
