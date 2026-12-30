# Deviations from the contract

[Return to project](../README.md) · [Protocol](protocol.md)

The contract plan is dated 12 November 2026. Each line says what this project does differently, and why. A new line is added on the day of the decision. Lines 3, 4 and 5 are open questions to the coach.

| # | Written on | The contract says | This project | Reason |
|---|---|---|---|---|
| 1 | 30 Dec | Week 1 (14–18 Dec) delivers the dataset, the reference results and the chosen model. First comparison of all variants in week 2 (by 25 Dec), experiments analysed in week 3 (by 1 Jan), demo in week 4 (by 8 Jan), end in week 5 (by 15 Jan) | First version of the dataset, reference results and model study on 30 Dec. Planned: first comparison on 9 Jan, demo on 12 Jan, experiments analysed on 13 Jan, end on 16 Jan | To be written by the author |
| 2 | 30 Dec | First connection test with one Raspberry Pi in week 2 | No early test. Both boards join on 11 Jan | The boards are not set up yet |
| 3 | 30 Dec | The federated model is trained with FedAvg, gossip and hybrid; every client fine-tunes the shared model | Only the FedAvg model is fine-tuned. Gossip and hybrid are compared as shared models | Fewer runs. The comparison that the contract asks for stays complete |
| 4 | 30 Dec | New households personalise with 1 to 8 weeks of own data | With 1 week, the shared model is used without fine-tuning | The model needs 7 days to forecast the next one, so one week holds no training day |
| 5 | 30 Dec | Several models from the literature are investigated; the cited one is an LSTM | Four small candidates: linear, MLP, 1D-CNN, and a GRU on hourly means | A GRU is a smaller relative of the LSTM. Hourly means give it 168 steps instead of 672 |
| 6 | 30 Dec | Install test on a clean machine | Clean install in a fresh WSL distribution on the same PC | The plan has no second PC |
| 7 | 30 Dec | PC with a GPU, an Azure GPU machine as backup | Experiments 1 to 3 run on the processor of the PC. The model study of 30 December ran on another computer, also without a GPU, see `evidence/` | The models have only 20,000 to 84,000 weights |
| 8 | 30 Dec | The model starts from the naive forecast | Every model starts from the smoothed median, an extra forecast without learning that this project adds | On the 37 validation days its MAE is 1.7% lower than that of the 7-day median (160 federation households). Criterion 3 is decided against the best of the four naive forecasts of the protocol. The contract names one of them, the median of the last 7 days |
| 9 | 30 Dec | Same unseen test period for all variants | The test period was not fully unseen while this project was planned. On 26 Dec, trial runs with a simpler model on 113 meters, and the four naive forecasts on 200 meters (the 113 are among them), were also scored on the test period. 18 of these 200 meters are now in the study: 10 in the federation, 6 new households, 2 for development | The learning rates, the optimizer, the loss, the scaling and the model were compared again on 29 and 30 Dec, on training and validation days only. Not compared again in full runs: 1 local epoch, all clients in every round, a hybrid average after every 10th round, batches of 32 days and a patience of 10 epochs. Experiment 2 tests the first two |
| 10 | 30 Dec | The model is not fixed in advance; the best one of the investigation is used | The MLP is used, unless another candidate is clearly better ([protocol](protocol.md), section 4) | A difference below 1% on 16 households can be chance. On 30 December the MLP also had the lowest mean and median error, but only by a small distance |
| 11 | 30 Dec | An automated test records every client–server message during a run | Only the replies of the clients in the demo are recorded and checked, not the messages from the server ([protocol](protocol.md), section 7) | The server has no readings, so its messages cannot contain any |

The week plan of the contract names one date, 4 January in week 4. The other dates in line 1 are counted from it.
