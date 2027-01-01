"""Dashboard with three views: a training while it runs, the results of an experiment, and the page of one household."""
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8080")
OWN_FOLDER = Path(os.environ.get("OWN_FOLDER", "out/41"))
# Colours that stay different for colour-blind readers. A variant has the same colour in every chart.
COLOURS = {"smoothed median": "#8c8c8c", "local": "#f2a600", "fedavg": "#257de0", "finetune_all": "#008a17",
           "gossip": "#f47230", "hybrid": "#00b894"}
OTHER_COLOUR = "#a9b4c0"
LINES = {"actual": "#6b7280", "7-day median": "#c2410c", "forecast": "#257de0"}
PER_TYPE = ["smoothed median", "local", "fedavg", "finetune_all"]       # the variants in the chart per household type
NAIVE = ["yesterday", "same weekday last week", "7-day mean", "7-day median"]           # in the table, not in a chart
TYPES = {"enkel_ZP": "solar", "geen_ZP": "no heat pump, EV or solar", "WP_met_ZP": "heat pump + solar",
         "WP_geen_ZP": "heat pump", "EV_met_ZP": "EV + solar", "EV_geen_ZP": "EV",
         "WP_EV_met_ZP": "heat pump + EV + solar", "WP_EV_geen_ZP": "heat pump + EV"}
MEANING = {"local": "every household trains alone", "centralised": "one model, trained on all readings together",
           "fedavg": "one shared model: a server averages the models",
           "gossip": "no server, random pairs average their models", "gossip_own": "gossip, every household's own copy",
           "hybrid": "gossip, and every 10th round an average", "hybrid_own": "hybrid, every household's own copy",
           "finetune_all": "the shared model, trained further at home",
           "finetune_output": "as finetune_all, but only the last layer",
           "part0.1": "FedAvg, 10% of the households per round", "part0.25": "FedAvg, 25% of the households per round",
           "part0.5": "FedAvg, 50% of the households per round", "epochs2": "FedAvg, 2 epochs at home per round",
           "epochs5": "FedAvg, 5 epochs at home per round", "smoothed median": "the start of every model, no learning",
           "weeks1": "new household: the shared model as it is"}
MEANING |= {f"weeks{weeks}": f"new household: trained further on its last {weeks} weeks" for weeks in range(2, 9)}
MEANING |= {name: "naive forecast, no learning" for name in NAIVE}
DAYS = {"test": "Scores on the test period, 15 November to 31 December 2024.",
        "report": "Scores on validation days, 23 October to 14 November 2024. These are not the final results.",
        "validation": "Scores on validation days, 1 October to 14 November 2024. These are not the final results."}


def ask(path, **parameters):
    """Fetch one table from the API; an empty table if the API does not answer."""
    try:
        return pd.DataFrame(requests.get(API + path, params=parameters, timeout=10).json())
    except requests.RequestException:
        st.warning(f"No answer from the API at {API}.")
        return pd.DataFrame()


def read(file):
    """Read a file of this household; empty if it is not there, or if its client is writing it at this moment."""
    try:
        with np.load(file) as content:
            return dict(content)
    except (OSError, EOFError, ValueError, zipfile.BadZipFile):
        return {}


def show_table(table, short=()):
    """Draw a whole table: three digits after the point, and one digit in the columns of `short`."""
    style = table.convert_dtypes().style.format(precision=3).format(precision=1, subset=list(short))
    st.dataframe(style, hide_index=True, height="content")


def show_chart(chart):
    """Draw a chart with the legend above it."""
    st.plotly_chart(chart.update_layout(legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "title": None},
                                        margin={"t": 40, "r": 20}))


# --- first view: a training while it runs ---

def show_demo(run):
    """A demo has few rounds: the last one in big numbers, all in a table, and at the end the error per client."""
    rounds = ask("/rounds", experiment=run["experiment"])
    rounds = rounds[rounds["run"] == run["run"]] if len(rounds) else rounds
    if rounds.empty:
        st.info(f"No round is finished yet. State of the run: {run['state']}.")
        return
    last = rounds.iloc[-1]
    answers = last[["trained", "scored"]].min() if last["round"] > 0 else last["scored"]     # round 0 has no training
    clients = max(run["clients"], rounds["scored"].max())            # more, if another client was still connected
    boxes = st.columns(4)
    boxes[0].metric("State", run["state"])
    boxes[1].metric("Round", f"{last['round']:.0f} of {run['rounds']:.0f}")
    boxes[2].metric("Clients that answered", f"{answers:.0f} of {clients}")
    boxes[3].metric("Seconds for this round", f"{last['seconds']:.0f}")
    names = {"round": "round", "trained": "clients that trained", "scored": "clients that scored",
             "val-mae-kw": "mean error on 1 to 22 October (kW)", "megabytes": "megabytes for training",
             "seconds": "seconds"}
    show_table(rounds[list(names)].rename(columns=names), short=["megabytes for training", "seconds"])
    if rounds["scored"].nunique() > 1:
        st.caption("With fewer clients the mean is over fewer households: do not compare it with the other rounds.")
    if run["state"] != "finished":
        return
    scores = ask("/scores", experiment=run["experiment"])
    scores = scores[scores["run"] == run["run"]] if len(scores) else scores
    if len(scores):
        scores = scores.merge(ask("/households"), left_on="household", right_on="meter").sort_values("demo")
        scores["type"] = scores["group"].map(TYPES)
        st.subheader(f"Error per client with the model of round {run['best round']:.0f}, the best one")
        st.caption(DAYS[run["scored days"]])
        show_table(scores[["demo", "household", "type", "mae"]].rename(
            columns={"demo": "device", "mae": "mean error (kW)"}))


@st.fragment(run_every=5)                    # looks again every 5 seconds, so that a running demo moves on the screen
def show_training():
    """The newest run of the demo, or all runs of an experiment with the loss per round."""
    runs = ask("/runs")
    if runs.empty:
        st.info("There is no run to show.")
        return
    experiment = st.selectbox("Experiment", runs["experiment"].unique())
    runs = runs[runs["experiment"] == experiment]
    if experiment.startswith("demo"):                # the runs of experiments/demo.yaml and demo_pi.yaml
        show_demo(runs.iloc[0])
        return
    st.write(", ".join(f"{number} runs {state}" for state, number in runs["state"].value_counts().items()))
    rounds = ask("/rounds", experiment=experiment)
    if "megabytes" in rounds:
        st.subheader("Validation loss per round")
        st.caption("Mean over the seeds. Round 0 is the smoothed median, the start of every model.")
        rounds["variant"] = rounds["run"].str.replace(r"_s\d+$", "", regex=True)
        means = rounds.dropna(subset="megabytes").groupby(["variant", "round"], as_index=False)["val-loss"].mean()
        show_chart(px.line(means, x="round", y="val-loss", color="variant", color_discrete_map=COLOURS,
                           labels={"val-loss": "validation loss"}))
    show_table(runs.drop(columns=["experiment", "scored days"]).sort_values("run").rename(
        columns={"round": "last round or epoch", "rounds": "planned rounds"}))


# --- second view: the results of an experiment ---

def change_per_variant(overall, best):
    """One bar per variant: its mean error against the best naive forecast."""
    table = overall[~overall["variant"].isin(NAIVE)].sort_values("mae", ascending=False)
    chart = px.bar(table, x="against naive %", y="variant", text_auto="+.1f", color="variant",
                   color_discrete_map={name: COLOURS.get(name, OTHER_COLOUR) for name in table["variant"]},
                   labels={"against naive %": f"change in mean error against the {best} (%)", "variant": ""})
    return chart.update_layout(showlegend=False)


def change_per_type(per_type, best):
    """One dot per main variant and household type: its mean error against the same naive forecast."""
    table = per_type.set_index("variant").rename(columns=TYPES)
    change = 100 * (table.loc[PER_TYPE] / table.loc[best] - 1)
    points = change.reset_index().melt(id_vars="variant", var_name="type", value_name="change")
    chart = px.scatter(points, x="change", y="type", color="variant", color_discrete_map=COLOURS,
                       labels={"change": f"change in mean error against the {best} (%)", "type": ""})
    return chart.update_traces(marker_size=12)


def show_results():
    """Every variant of one experiment against the best naive forecast, then the table with all measures."""
    runs = ask("/runs")
    names = {name for name in runs["experiment"] if not name.startswith("demo")} if len(runs) else []
    if not names:
        st.info("There is no experiment to show.")
        return
    experiment = st.selectbox("Results of", sorted(names, key=lambda name: ("exp" not in name, name)))
    overall, per_type = (ask("/table", experiment=experiment, name=name) for name in ("overall", "mae_per_type"))
    if overall.empty:
        st.info(f"No tables yet. Make them with: python scripts/tables.py results/{experiment}")
        return
    for days in runs[runs["experiment"] == experiment]["scored days"].dropna().unique():
        st.caption(DAYS[days])
    best = overall.loc[overall["against naive %"] == 0, "variant"].iloc[0]
    left, right = st.columns(2)
    with left:
        st.subheader("All households")
        st.caption(f"Left of 0 is better than the {best}, the best of the four naive forecasts. What is left of the "
                   "smoothed median, the start of every model, has been learned.")
        show_chart(change_per_variant(overall, best))
    if set(PER_TYPE) <= set(per_type["variant"]):
        with right:
            st.subheader("Per type of household")
            st.caption("With or without a heat pump, an electric vehicle (EV) and solar panels.")
            show_chart(change_per_type(per_type, best))
    overall.insert(1, "what it is", overall["variant"].map(MEANING).fillna(""))
    share = "better for (% of households)"
    names = {"variant": "variant", "what it is": "what it is", "mae": "MAE (kW)", "median mae": "median MAE (kW)",
             "better than naive %": share, "rmse": "RMSE (kW)", "mase": "MASE", "r2": "R²",
             "peak_error": "peak error (kW)"}
    show_table(overall[list(names)].rename(columns=names), short=[share])


# --- third view: the page of one household, read from its own folder; the API never sees these files ---

def sent_messages():
    """Return {name: content} of every message of its newest run; the client keeps a copy of what it sends."""
    runs = sorted((OWN_FOLDER / "messages").glob("*"), key=lambda folder: folder.stat().st_mtime)
    return {file.stem: read(file) for file in sorted(runs[-1].glob("*.npz"))} if runs else {}


def content_of(messages):
    """One row per message: the weights of the model, the single numbers, and anything else that is in it."""
    table = []
    for name, message in messages.items():
        weights = {key for key in message if key.startswith("arrays/")}
        numbers = {key for key in message if message[key].shape == ()}
        table.append({"message": name, "weights of the model": sum(message[key].size for key in weights),
                      "single numbers": ", ".join(key.split("/")[1] for key in message if key in numbers),
                      "anything else": ", ".join(key for key in message if key not in weights | numbers) or "nothing"})
    return pd.DataFrame(table)


@st.fragment(run_every=5)
def show_household():
    """Forecast against actual for one day, and the list of everything that left this household."""
    own, messages, homes = read(OWN_FOLDER / "forecast.npz"), sent_messages(), ask("/households")
    first = next(iter(messages.values()), None)
    if first:
        number = int(first["metrics/household"])
        kind = homes.set_index("meter")["group"].map(TYPES).get(number, "") if len(homes) else ""
        st.subheader(f"Household {number} ({kind})")
    if own:
        days = pd.to_datetime(own["dates"]).strftime("%A %d %B %Y").tolist()
        place = days.index(st.selectbox("Day", days, index=len(days) - 1))
        forecast, naive = (np.abs(own[name] - own["actual"]).mean(axis=1) for name in ("forecast", "naive"))
        boxes = st.columns(4)
        boxes[0].metric("This day: error of the forecast", f"{forecast[place]:.3f} kW")
        boxes[1].metric("This day: error of the 7-day median", f"{naive[place]:.3f} kW")
        boxes[2].metric(f"Mean of {len(days)} days: forecast", f"{forecast.mean():.3f} kW")
        boxes[3].metric(f"Mean of {len(days)} days: 7-day median", f"{naive.mean():.3f} kW")
        lines = pd.DataFrame({"actual": own["actual"][place], "7-day median": own["naive"][place],
                              "forecast": own["forecast"][place]}, index=np.arange(96) / 4)
        chart = px.line(lines, labels={"index": "hour", "value": "net load (kW)"}, color_discrete_map=LINES)
        show_chart(chart.update_xaxes(dtick=3))
        st.caption("Net load is what the household takes from the grid. Below 0, its solar panels give more than it "
                   "uses.")
    else:
        st.info("This household has no forecast yet.")
    st.subheader("What left this household")
    if messages:
        show_table(content_of(messages))
    st.caption("Every message of its newest run. The check  python -m netload.leak_check  also compares the content of "
               "these messages with the readings of the household.")


st.set_page_config(page_title="Next-day net load", layout="wide")
st.title("Next-day net load")
st.caption("Households train one forecasting model together. Their meter readings stay at home.")
training, results, household = st.tabs(["Training", "Results", "My household"])
with training:
    show_training()
with results:
    show_results()
with household:
    show_household()
st.caption("Data: Fluvius Open Data, quarter-hour values of 2024 (last update 10 November 2026).")
