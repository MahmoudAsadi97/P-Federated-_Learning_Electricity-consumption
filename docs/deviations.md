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
| 7 | 30 Dec | PC with a GPU, an Azure GPU machine as backup | All experiments run on the processor of the PC | The models have only 20,000 to 84,000 weights |
| 8 | 30 Dec | The model starts from the naive forecast | Every model starts from the smoothed median, a fifth forecast without learning that is not in the contract | On the validation days its MAE is 1.7% lower than that of the 7-day median (160 federation households). Criterion 3 is still decided against the best of the four forecasts in the contract |
| 9 | 30 Dec | Same unseen test period for all variants | The test period was not fully unseen while this project was planned. A planning run of 26 Dec, with a simpler model on 113 meters, was also scored on the test period. 8 of these meters are now in the study: 5 in the federation, 3 new households | No setting rests on that run. The settings were explored again on 29 Dec, on training and validation days only |

The week plan of the contract names one date, 4 January in week 4. The other dates in line 1 are counted from it.
