# Personalised federated forecasting of household net load

Mahmoud Asadi Heris · Howest · Creative Technologies & Artificial Intelligence

How can federated learning with local personalisation support accurate next-day electricity net-load forecasting across households with different consumption patterns, while keeping raw smart-meter readings on each client?

## Current results

The [executed audit notebook](notebooks/01_fluvius_audit.ipynb) checks 84,326,400 quarter-hour readings from 2,400 Flemish residential meters. Every meter matches the Belgian calendar. An early screening rule flags 24 profiles. They stay in the raw data but are left out of the study. See the [research decisions](docs/data-quality.md) for the reasoning.

The dataset of the study is ready: [216 households](data/households.csv), 27 of each of the eight household types, each with all 35,136 readings of 2024. Of these, 160 form the federation, 40 are the new households of Experiment 3, and 16 are for development. [Notebook 03](notebooks/03_one_sample_by_hand.ipynb) rebuilds one forecasting sample by hand. The [test log](evidence/sc1_pytest.txt) and the [planted mistakes](evidence/sc1_planted_mistakes.md) are the evidence for success criterion 1 (section 7 of the [protocol](docs/protocol.md)).

The forecasting model is chosen too. [Notebook 04](notebooks/04_which_model.ipynb) compares four small models on the 16 development households. No candidate has a mean absolute error (MAE) that is more than 1% lower than that of the MLP (multilayer perceptron, a small neural network) with 84,000 weights, so the MLP stays. When every one of these 16 households trains its own MLP, the mean MAE on 15 validation days is 4.0% lower than that of the best naive forecast, the median of the last 7 days. Every model starts from a smoothed version of this median, and this start alone gives 1.8 of the 4.0 percentage points. One household gives almost all of the rest: without it, training improves the start by only 0.1% instead of 2.3%.

All variants were compared on 31 December 2026, in a rehearsal on validation days: 160 households, scores on 23 October to 14 November 2024. A first rehearsal, with other learning rates, was on 29 December. Every number is the mean of three runs with other random numbers (three seeds).

- **FedAvg**: every household trains at home, and after every round a server takes the average of all models. This shared model has a mean MAE of 0.502 kW. That is 3.2% lower than the best naive forecast. One model that is trained on all readings together is about as good: less than half a percent better on the validation days.
- **Fine-tuning**: every household trains the shared model a little more on its own data. That gives 0.498 kW: 4.0% lower than the best naive forecast, and lower for 84% of the households. Against learning alone it is 2.1% lower, and lower for 70% of the households. It helps a few households a lot: ten of the 160 have 84% of its gain over the shared model.
- **Learning alone**, without the others: only 1.9% lower than the best naive forecast on these 160 households. (The 4.0% above is for the 16 development households.)
- **Gossip** has no server: after every round random pairs of households take the average of their two models. The average of all 160 models is 0.4% worse than FedAvg. The **hybrid** adds an average over all households after every 10th round, and is 0.3% worse.

These numbers are the mean absolute error. For the highest value of the day all four naive forecasts are still better than every model.

[Notebook 06](notebooks/06_does_learning_together_help.ipynb) has all results, also for new households.

**These are not the final results.** The code keeps the test period from 15 November closed until the author has approved the [protocol](docs/protocol.md). Trial runs of 26 December did use it, see line 9 of the [deviations](docs/deviations.md).

An AI assistant made everything after notebook 02, from 29 December 2026 to 1 January 2027: the data pipeline with its tests, the draw of the households, notebooks 03 to 06, the protocol, the rehearsals, and a first version of the models, the federated training, the API, the dashboard, the containers and their two manuals. The author still has to read, run and approve it, see the [AI-usage log](docs/ai-usage.md).

| Document | Content |
|---|---|
| [Protocol](docs/protocol.md) | The rules of the experiments. The first lines say whether the author has approved them |
| [Deviations](docs/deviations.md) | What this project does differently from the contract plan |
| [Status](docs/status-feedback-1.md) | One page for feedback moment 1: what is researched, created and developed, and what comes next |
| [Installation](docs/installation.md) | From an empty computer to the running demo, and how to add a Raspberry Pi |
| [User manual](docs/user-manual.md) | The dashboard with its three views, and what to do when something stops |
| [Manual of the code](docs/starter.md) | What each file does, and all commands of the experiments in their order |

## Reproduce the audit

Use Python 3.12. From the repository root in WSL or Linux, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Download [raw.zip](https://github.com/MahmoudAsadi97/P-Federated-_Learning_Electricity-consumption/releases/download/dataset-v1.0/raw.zip) into `notebooks/` and leave it compressed. Open `01_fluvius_audit.ipynb` in JupyterLab and run the cells in order. The kernel should start in the notebook directory. Cell 2 verifies the archive fingerprint. Cell 12 scans all eight CSV files in batches.

Cell 22 writes meter summaries, group counts, missing-value checks, the calendar and a source fingerprint under `notebooks/audit_1_3/`. These local files can be regenerated. The notebook includes the outputs from the reference run.

## Make the dataset

Only want to see the demo? The [installation manual](docs/installation.md) makes the same files with a much smaller environment.

For the experiments, use Linux or WSL, with [uv](https://docs.astral.sh/uv), about 9 GB of free disk space and the same `raw.zip` in `notebooks/`. From the repository root, run

```bash
uv venv --python 3.12 --clear
uv pip install -e ".[pc]" -r requirements.txt
source .venv/bin/activate
mkdir -p data/raw && cp notebooks/raw.zip data/raw/
python -m netload.ingest
python -m netload.households
python -m netload.export
pytest
```

This takes about three minutes after the download. The first line replaces the environment of the audit. The new one also runs the notebooks.

## Source

[Fluvius Open Data](https://opendata.fluvius.be/explore/dataset/1_50-verbruiksprofielen-dm-elek-kwartierwaarden-voor-een-volledig-jaar/) provides the 2024 meter profiles and field definitions. The portal gave 10 November 2026 as the date of the last update (checked on 26 December 2026). The temperature workbook and preparation log bundled in the project release are excluded from this analysis.

## Household eligibility

Run [Step 1.4](notebooks/02_household_eligibility.ipynb) after Cell 22 of the audit in the same directory. It compares inactivity thresholds and checks solar profiles using January–September observations. It writes local review reasons and group counts under `notebooks/audit_1_4/`. All 2,400 meters remain recorded. The draw that followed is in [households.csv](data/households.csv).
