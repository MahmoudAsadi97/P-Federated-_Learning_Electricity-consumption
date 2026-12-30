# Personalised federated forecasting of household net load

Mahmoud Asadi Heris · Howest · Creative Technologies & Artificial Intelligence

How can federated learning with local personalisation support accurate next-day electricity net-load forecasting across households with different consumption patterns, while keeping raw smart-meter readings on each client?

## Current results

The [executed audit notebook](notebooks/01_fluvius_audit.ipynb) checks 84,326,400 quarter-hour readings from 2,400 Flemish residential meters. Every meter matches the Belgian calendar. An early screening rule flags 24 profiles. They stay in the raw data but are left out of the study. See the [research decisions](docs/data-quality.md) for the reasoning.

The dataset of the study is ready: [216 households](data/households.csv), 27 of each of the eight household types, each with all 35,136 readings of 2024. Of these, 160 form the federation, 40 are the new households of Experiment 3, and 16 are for development. [Notebook 03](notebooks/03_one_sample_by_hand.ipynb) rebuilds one forecasting sample by hand. The [test log](evidence/sc1_pytest.txt) and the [planted mistakes](evidence/sc1_planted_mistakes.md) are the evidence for success criterion 1 (section 7 of the [protocol](docs/protocol.md)).

The forecasting model is chosen too. [Notebook 04](notebooks/04_which_model.ipynb) compares four small models on the 16 development households. No candidate has a mean absolute error (MAE) that is more than 1% lower than that of the MLP (multilayer perceptron, a small neural network) with 84,000 weights, so the MLP stays. When every household trains its own MLP, the mean MAE on 15 validation days is 4.0% lower than that of the best naive forecast, the median of the last 7 days. Every model starts from a smoothed version of this median, and this start alone gives 1.8 of the 4.0 percentage points. One household gives almost all of the rest: without it, training improves the start by only 0.1% instead of 2.3%.

An AI assistant made everything after notebook 02, on 29 and 30 December 2026: the data pipeline with its tests, the draw of the households, notebooks 03 and 04, the protocol, and a first version of the models, the federated training, the API, the dashboard and the containers. The author still has to read, run and approve it, see the [AI-usage log](docs/ai-usage.md).

The final runs of the three experiments have not been made yet. On 29 December the assistant ran a rehearsal, on training and validation days only. The code keeps the test period from 15 November closed. Trial runs of 26 December did use it, see line 9 of the [deviations](docs/deviations.md).

| Document | Content |
|---|---|
| [Protocol](docs/protocol.md) | The rules of the experiments. The first lines say whether the author has approved them |
| [Deviations](docs/deviations.md) | What this project does differently from the contract plan |
| [Manual](docs/starter.md) | What each file does, and all commands in their order |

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

Use Linux or WSL, with [uv](https://docs.astral.sh/uv), about 9 GB of free disk space and the same `raw.zip` in `notebooks/`. From the repository root, run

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
