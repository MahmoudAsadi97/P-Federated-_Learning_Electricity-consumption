"""Flower's FedAvg with a repeatable order of clients and a clear rule for clients that fail."""
import time

import numpy as np
from flwr.app import Message, RecordDict
from flwr.serverapp.strategy import FedAvg


def wait_for_clients(grid, wanted, seconds):
    """Return when enough clients are connected; give up after some time."""
    for _ in range(seconds):
        connected = len(list(grid.get_node_ids()))
        if connected >= wanted:
            return
        time.sleep(1)
    raise TimeoutError(f"only {connected} of {wanted} clients are connected; a simulation needs "
                       f"--federation-config 'num-supernodes={wanted} client-resources-num-cpus=1'")


class SeededFedAvg(FedAvg):
    """Flower does the averaging. This class chooses the clients, sorts their replies and handles failures."""

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.household_of = {}                 # Flower's node id, new in every run -> household number

    def connected_nodes(self, grid):
        """Return the connected nodes in the order of their household numbers; ask new nodes who they are."""
        connected = list(grid.get_node_ids())
        questions = [Message(RecordDict(), node, "query") for node in connected if node not in self.household_of]
        for reply in self.check(questions, grid.send_and_receive(questions, timeout=self.settings["round-timeout"])):
            self.household_of[reply.metadata.src_node_id] = reply.content["metrics"]["household"]
        known = [node for node in connected if node in self.household_of]
        return sorted(known, key=lambda node: self.household_of[node])

    def configure_train(self, server_round, arrays, config, grid):
        """Draw the clients of this round; the same seed and round always give the same households."""
        nodes = self.connected_nodes(grid)
        number = max(1, round(self.settings["participation"] * len(nodes)))
        drawn = np.random.default_rng([self.settings["seed"], server_round]).permutation(len(nodes))[:number]
        config["server-round"] = server_round
        content = RecordDict({"arrays": arrays, "config": config})
        return [Message(content, nodes[place], "train") for place in drawn]

    def configure_evaluate(self, server_round, arrays, config, grid):
        """Let every connected client score the model."""
        config["server-round"] = server_round
        content = RecordDict({"arrays": arrays, "config": config})
        return [Message(content, node, "evaluate") for node in self.connected_nodes(grid)]

    def check(self, messages, replies):
        """Experiment: one failed or silent client stops the run. Demo: go on with the answers that came.

        The answers are sorted by household, because the order of adding changes the last digits of an average.
        """
        replies = list(replies)
        good = [reply for reply in replies if not reply.has_error()]
        if len(good) < len(messages):
            reasons = {reply.error.reason for reply in replies if reply.has_error()}
            if not reasons:
                reasons = "no answer in time"
            problem = f"{len(messages) - len(good)} of {len(messages)} clients failed: {reasons}"
            if not self.settings["demo"]:
                raise RuntimeError(problem)
            print(problem, flush=True)
        return sorted(good, key=lambda reply: reply.content["metrics"]["household"])
