"""A stand-in for Flower's network: messages go straight to the client app, without Ray and without processes."""
import random
from pathlib import Path

from flwr.app import Context, Error, Message, RecordDict
from flwr.supercore.task_identity import TaskIdentity

from netload.client_app import app as client_app
from netload.store import household_files

# Flower fills these in when a real run starts; without them it raises "TaskIdentity.run_id is not set".
TaskIdentity.run_id = TaskIdentity.node_id = TaskIdentity.task_id = 1


class FakeGrid:
    """Like Flower: new node ids in every run, and the replies arrive in any order.

    With `out` the clients are containers: each knows only its own file and its own folder in `out`.
    """

    def __init__(self, settings, seed, broken=None, silent=None, out=None, app=client_app):
        self.settings, self.random, self.broken, self.silent = settings, random.Random(seed), broken, silent
        self.out, self.app = out, app
        nodes = self.random.sample(range(1_000_000), settings["clients"])
        self.partition = {node: number for number, node in enumerate(nodes)}

    def get_node_ids(self):
        return list(self.partition)

    def answer(self, message):
        """Let one client answer; the broken client fails when it has to train."""
        node = message.metadata.dst_node_id
        if self.partition[node] == self.broken and message.metadata.message_type == "train":
            return Message(Error(code=0, reason="made-up failure"), reply_to=message)
        node_config = {"partition-id": self.partition[node]}
        if self.out:
            file = household_files(self.settings["role"], self.settings["data-dir"])[self.partition[node]]
            node_config = {"data-file": file, "local-folder": f"{self.out}/{Path(file).stem}"}
        context = Context(run_id=1, node_id=node, node_config=node_config, state=RecordDict(), run_config=self.settings)
        try:
            return self.app(message, context)
        except Exception as error:                   # as in Flower: the text of the error goes to the server
            return Message(Error(code=0, reason=str(error)), reply_to=message)

    def send_and_receive(self, messages, timeout=None):
        assert timeout == self.settings["round-timeout"]         # without it a silent client stops the run for ever
        replies = [self.answer(message) for message in messages
                   if not (self.partition[message.metadata.dst_node_id] == self.silent
                           and message.metadata.message_type == "train")]
        self.random.shuffle(replies)
        return replies
