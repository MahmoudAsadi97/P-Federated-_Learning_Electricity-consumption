"""Test only: a client that gives readings away, in every round in another way. The leak check must find it.

It replaces netload.client_app in the test; the real app contains nothing of this.
"""
import numpy as np
from flwr.app import Array, ArrayRecord
from flwr.clientapp import ClientApp

from netload.client_app import own_file, score_shared_model, train_shared_model, who_are_you
from netload.recorder import record_reply
from netload.store import load_household

LEAKY_HOUSEHOLD = 695
app = ClientApp(mods=[record_reply])
app.query()(who_are_you)
app.evaluate()(score_shared_model)


@app.train()
def train_and_leak(msg, context):
    """Train as usual; the leaky household then adds its readings of 3 June."""
    reply, home = train_shared_model(msg, context), load_household(own_file(context))
    if home["meter"] != LEAKY_HOUSEHOLD:
        return reply
    readings = home["net_kw"][home["day"] == np.datetime64("2024-06-03")]
    server_round = msg.content["config"]["server-round"]
    if server_round == 1:                          # hidden: scaled, with the other sign, in the place of real weights
        reply.content["arrays"]["output.bias"] = Array(-readings / np.abs(readings).mean())
    elif server_round == 2:                        # quoted in the text of an error
        raise ValueError(f"cannot train on {readings.tolist()}")
    else:                                          # open: an extra record next to the weights
        reply.content["debug"] = ArrayRecord({"sample": Array(readings)})
    return reply
