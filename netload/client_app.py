"""The client: one household trains and scores the shared model on its own file.

Only model weights and summary numbers go into a reply.
"""
import time

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from netload.recorder import keep_forecast, record_reply
from netload.store import household_files
from netload.training import load_samples, new_model, score_model, shuffler, train

app = ClientApp(mods=[record_reply])


def own_file(context):
    """Container or Raspberry Pi: the file named in --node-config. Simulation: partition id -> households.csv."""
    if "data-file" in context.node_config:
        return context.node_config["data-file"]
    settings = context.run_config
    return household_files(settings["role"], settings["data-dir"])[context.node_config["partition-id"]]


def received_model(msg, context):
    """Build the model and fill it with the weights that the server sent."""
    model = new_model(context.run_config)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    return model


@app.train()
def train_shared_model(msg: Message, context: Context):
    """Train the received model on this household's training days and return the new weights."""
    start, settings = time.perf_counter(), context.run_config
    data = load_samples(own_file(context), "train")
    model = received_model(msg, context)
    order = shuffler(settings["seed"], msg.content["config"]["server-round"], data["meter"])
    loss = train(model, data, settings, order, settings["local-epochs"])
    numbers = {"household": data["meter"], "num-examples": len(data["targets"]), "train-loss": loss,
               "train-seconds": time.perf_counter() - start}
    content = RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": MetricRecord(numbers)})
    return Message(content, reply_to=msg)


@app.evaluate()
def score_shared_model(msg: Message, context: Context):
    """Score the received model on the days that the server names; test days only if the lock is open."""
    split, open_test = msg.content["config"]["split"], context.run_config["test-period-open"]
    data = load_samples(own_file(context), split, open_test)
    model = received_model(msg, context)
    numbers = score_model(model, data)
    if "local-folder" in context.node_config:          # container or Raspberry Pi: for its own page of the dashboard
        keep_forecast(model, data, context.node_config["local-folder"])
    return Message(RecordDict({"metrics": MetricRecord(numbers)}), reply_to=msg)


@app.query()
def who_are_you(msg: Message, context: Context):
    """Tell the server the number of this household."""
    numbers = {"household": load_samples(own_file(context), "validation")["meter"]}
    return Message(RecordDict({"metrics": MetricRecord(numbers)}), reply_to=msg)
