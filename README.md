# Personalised federated forecasting of household net load

Mahmoud Asadi Heris · Howest · Creative Technologies & Artificial Intelligence

How can federated learning with local personalisation support accurate next-day electricity net-load forecasting across households with different consumption patterns, while keeping raw smart-meter readings on each client?

## Current results

The [executed audit notebook](notebooks/01_fluvius_audit.ipynb) checks 84,326,400 quarter-hour readings from 2,400 Flemish residential meters. Every meter matches the Belgian calendar. An early screening rule flags 24 profiles for review. No households have been removed.

See the [research decisions](docs/data-quality.md) for the reasoning and remaining questions. Forecasting, federated training and hardware demonstrations are planned.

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

## Source

[Fluvius Open Data](https://opendata.fluvius.be/explore/dataset/1_50-verbruiksprofielen-dm-elek-kwartierwaarden-voor-een-volledig-jaar/) provides the 2024 meter profiles and field definitions. The temperature workbook and preparation log bundled in the project release are excluded from this analysis.

## Household eligibility

Run [Step 1.4](notebooks/02_household_eligibility.ipynb) after Cell 22 of the audit in the same directory. It compares inactivity thresholds and checks solar profiles using January–September observations. It writes local review reasons and group counts under `notebooks/audit_1_4/`. All 2,400 meters remain recorded. Sampling is pending.
