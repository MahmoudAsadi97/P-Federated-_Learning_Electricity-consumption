"""Dashboard with two views: the results of all runs, and the forecast of one household from its own folder."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8080")
OWN_FOLDER = Path(os.environ.get("OWN_FOLDER", "out/41"))
COLOURS = {"smoothed median": "#8c8c8c", "local": "#f2a600", "fedavg": "#257de0", "finetune_all": "#008a17",
           "containers": "#257de0"}                # "containers" is the run of the demo


def ask(question):
    """Fetch one table from the API."""
    return pd.DataFrame(requests.get(API + question, timeout=10).json())


def line_per_variant(rounds):
    """Validation loss per round, averaged over the seeds; only for variants that exchange models."""
    rounds["variant"] = rounds["run"].str.replace(r"_s\d+$", "", regex=True)
    means = rounds.dropna(subset="megabytes").groupby(["variant", "round"], as_index=False)["val-loss"].mean()
    return px.line(means, x="round", y="val-loss", color="variant",
                   title="Validation loss per round (round 0 is the smoothed median)")


def change_per_type(per_type):
    """Mean MAE of the main forecasts against the 7-day median, per household type; the table shows all of them."""
    table = per_type.set_index("variant")
    shown = [name for name in COLOURS if name in table.index]
    change = 100 * (table.loc[shown] / table.loc["7-day median"] - 1)
    points = change.reset_index().melt(id_vars="variant", var_name="household type", value_name="change in %")
    chart = px.scatter(points, x="change in %", y="household type", color="variant", color_discrete_map=COLOURS,
                       title="Mean absolute error against the 7-day median (left of 0 is better)")
    return chart.update_traces(marker_size=12)


@st.fragment(run_every=5)                    # looks again every 5 seconds, so that a running demo moves on the screen
def show_results():
    """All runs, then the rounds and the tables of one experiment."""
    runs = ask("/runs")
    if runs.empty:
        st.info("No run has started yet.")
        return
    st.dataframe(runs, hide_index=True)
    experiment = st.selectbox("Experiment", runs["experiment"].unique())
    rounds = ask(f"/rounds?experiment={experiment}")
    if "megabytes" in rounds:
        st.plotly_chart(line_per_variant(rounds))
    overall, per_type = (ask(f"/table?experiment={experiment}&name={name}") for name in ("overall", "mae_per_type"))
    if overall.empty:
        st.info(f"No tables yet: run  python scripts/tables.py results/{experiment}")
        return
    st.dataframe(overall.round(3), hide_index=True)
    st.plotly_chart(change_per_type(per_type))


def show_forecast():
    """Forecast against actual for one day, read from the folder of this household; the API never sees it."""
    file = OWN_FOLDER / "forecast.npz"
    if not file.exists():
        st.info("This household has no forecast yet.")
        return
    own = np.load(file)
    day = st.selectbox("Day", own["dates"].astype(str), index=len(own["dates"]) - 1)
    place = list(own["dates"].astype(str)).index(day)
    chart = pd.DataFrame({"actual": own["actual"][place], "7-day median": own["naive"][place],
                          "forecast": own["forecast"][place]}, index=np.arange(96) / 4)
    st.plotly_chart(px.line(chart, labels={"index": "hour", "value": "net load (kW)", "variable": ""},
                            color_discrete_sequence=["steelblue", "darkgray", "darkorange"]))


st.title("Next-day net load")
results, forecast = st.tabs(["Results", "My household"])
with results:
    show_results()
with forecast:
    show_forecast()
st.caption("Data: Fluvius Open Data, quarter-hour values of 2024.")
