# Status for feedback moment 1

[Return to project](../README.md) · [Protocol](protocol.md) · [Deviations from the contract](deviations.md)

**Draft of 1 January 2027, made by an AI assistant from the files in this repository.** The author checks it before the meeting, brings it up to date, fills in the words in [brackets] and deletes this paragraph.

Research question: how can federated learning with local personalisation support accurate next-day electricity net-load forecasting across households with different consumption patterns, while keeping raw smart-meter readings on each client?

## Researched

All errors are the mean absolute error (MAE) on validation days, 23 October to 14 November 2024. Only sub-question 9 uses all validation days, 1 October to 14 November. The code keeps the test period from 15 November closed, so **these are not the final results**. One exception: on 26 December, trial runs with a simpler model did use the test period, see line 9 of the [deviations](deviations.md).

| Sub-question | First answer | Where |
|---|---|---|
| 5. Data | Net load = 4 × (offtake − injection) in kW, in local time. The two clock-change days are left out. 259 days to train, 37 to validate and 47 to test. Every sample is divided by the mean absolute load of its own 7 days. 24 of the 2,400 meters are left out. 160 households form the federation, 40 are kept apart as new households, 16 are for development | [Data quality](data-quality.md), notebooks 01 to 03 |
| 3. Model (the part with own trials) | Of four small models, none is more than 1% better than an MLP with 84,000 weights, so the MLP stays | [Notebook 04](../notebooks/04_which_model.ipynb) |
| 6. FedAvg against the others | See the table below | [Notebook 06](../notebooks/06_does_learning_together_help.ipynb), section 3 |
| 7. Fine-tuning per household | 0.8% lower error than the shared model, better for 61% of the households. It helps a few households a lot: ten of them have 84% of this gain, and the household in the middle gains 0.2%. In the mean the gain is 1.2% with an electric vehicle and 0.2% without one, 1.0% with a heat pump and 0.3% without one, 0.6% with solar panels and 1.1% without them. But a few households make these differences: in all six groups the household in the middle gains only 0.13 to 0.21% | Notebook 06, section 4 |
| 8. Rounds, epochs, participation | More than 600 rounds do not help. With 10% of the households per round the model is almost as good (0.07% higher error), and the network sends a tenth of the data. With 2 local epochs the training needs fewer rounds, but the best model is 0.47% worse, with 5 epochs 1.34%. One seed so far | Notebook 06, sections 1, 2 and 6 |
| 9. Weeks of own data | The shared model works at once for a household that did not take part: 2.9% lower error than the best naive forecast, better for 87.5% of the 40 new households. Own data adds at most 0.2%. That is significant from 3 weeks on (here 14 training days; in the final runs 3 weeks give only 11) | Notebook 06, section 5 |
| 10. Prototype | Works on the computer of the AI assistant: 5 containers and two emulated Raspberry Pis train 5 rounds of about 50 seconds, and the dashboard shows it live. Not yet on the PC of the author, and not yet with a real Raspberry Pi | [User manual](user-manual.md), [log of the rehearsal](../evidence/rehearsal_demo.txt) |

| Forecast, mean of 160 households and 3 seeds | MAE (kW) | Against the best naive forecast | Better for |
|---|---|---|---|
| FedAvg, fine-tuned by every household | 0.498 | −4.0% | 84% of the households |
| One model on all data (centralised) | 0.502 | −3.3% | 87.5% |
| FedAvg | 0.502 | −3.2% | 85% |
| Hybrid, every household with the model it holds itself | 0.502 | −3.2% | 83% |
| Gossip, every household with the model it holds itself | 0.502 | −3.1% | 84% |
| Hybrid, average of all household models | 0.503 | −3.0% | 83% |
| Gossip, average of all household models | 0.504 | −2.8% | 81% |
| Every household alone (local-only) | 0.509 | −1.9% | 79% |
| Smoothed median, the start of every model | 0.510 | −1.6% | 89% |
| Median of the last 7 days, the best naive forecast | 0.519 | | |

The table shows the MAE only. On two other measures of the contract a simple forecast has the lowest error. On the RMSE it is the mean of the last 7 days: 0.916 kW against 0.920 kW for the fine-tuned model, which is not a significant difference. On the highest value of the day all four naive forecasts are better than every model: 1.11 to 1.61 kW against 1.76 kW. On MASE and R² the fine-tuned model is the best.

The theoretical sub-questions 1 to 4: [state of the literature review].

## Created and developed

- The dataset: 216 files, one per household, made from the raw Fluvius data by a tested pipeline.
- The [protocol](protocol.md) with all rules, fixed before the test period is opened, and the list of [deviations](deviations.md).
- The code: data pipeline, four models with one training function, FedAvg in Flower with 160 clients, gossip and hybrid in PyTorch, fine-tuning, the statistics with all tables, an API, a dashboard with three views and Docker containers. 150 automatic tests.
- An [installation manual](installation.md) and a [user manual](user-manual.md).
- Six notebooks. Notebook [05](../notebooks/05_one_round_by_hand.ipynb) recalculates three rounds of FedAvg and one round of gossip by hand.
- An AI assistant wrote the first version of the code, the documents, notebooks 03 to 06 and the draft of this page. It also drew the households, made all runs so far on its own computer, and proposed the model, the learning rates, the number of rounds and the recipe for new households, see the [AI-usage log](ai-usage.md). Read, run and changed by the author so far: [list of files].

## State of the success criteria

| Criterion | State on 1 January |
|---|---|
| 1. Data pipeline | All tests pass on the 160 + 40 households. To be repeated on the PC of the author |
| 2. Repeatable | On validation days: the three seeds of FedAvg differ by 0.14% (limit 5%) |
| 3. Better than the best naive forecast | On validation days: 4.0% lower error, lower for 84% of the households (target 60%) |
| 4. Better than learning alone | On validation days: for 70% of the households (minimum 60%) |
| 5. Three federated methods | Complete on validation days |
| 6. Effect of personalisation | On validation days: −0.8%, p < 0.001 |
| 7. Readings stay on the client | The test passes with 5 containers and two emulated Raspberry Pis on the computer of the AI assistant. To be repeated on the PC of the author with the real Raspberry Pis |
| 8. Two Raspberry Pis | Rehearsed with two emulated boards: 5 of 5 rounds, slowest round 50 seconds (limit 180), highest memory 921 MB (limit 953). This is no proof yet: that needs the two real boards |

## Different from the week plan of the contract

The AI assistant made the first version of the code on 29 December, about two weeks later than in the contract. The author started to work with it on [4 January], about three weeks later.

- Week 2 of the contract: the comparison of all variants is ready on validation days. The connection test with one Raspberry Pi moves to 11 January.
- Week 3: the three experiments are analysed on 13 January instead of 1 January.
- Week 4: the demo with 5 containers and 2 Raspberry Pis and the data-locality test are planned for 12 January instead of 8 January. Literature review and videos (4 January): [handed in or not].

All differences are in the list of [deviations](deviations.md).

## Plan for the coming period

| When | What |
|---|---|
| 7 – 9 January | Final runs of Experiments 1 to 3 on the test period, first tables and figures |
| 10 – 12 January | The demo on the PC of the author with 5 containers and 2 real Raspberry Pis, data-locality test |
| 13 January | Analysis complete, clean install, second run of Experiment 1 |
| 14 – 15 January | Results report, last corrections in both manuals, feedback moment 2 |
| 16 January | Hand-in |

## Questions

1. Is it enough to fine-tune only the FedAvg model, and to compare gossip and hybrid as shared models (deviation 3)?
2. A new household with one week of own data has no training day yet. May week 1 be the shared model without fine-tuning (deviation 4)?
3. Is a comparison of four small models enough for “several models from the literature” (deviation 5)?
4. The smoothed start already gives 1.6 of the 4.0 percentage points. Is it clear enough to decide criterion 3 against the 7-day median and to show next to it what the learning adds?
5. Gossip and hybrid have two scores. The average of all 160 household models has a 0.4% (gossip) and 0.3% (hybrid) higher error than FedAvg, but in a gossip network no household has that average. The models that the households hold themselves are in the mean less than 0.1% behind FedAvg, but only 36% (gossip) and 42% (hybrid) of the households have a lower error with them than with FedAvg. The protocol takes the average as the main score. Is that the right choice?
6. Are the simpler forms of gossip and hybrid enough (deviation 12)? All households train in common rounds, and the hybrid takes an average over all households after every 10th round.
