"""The server: run FedAvg round by round and store the results. It never loads household data."""
import math
import time

from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp

from netload import results
from netload.evaluate import choose_and_score
from netload.strategy import SeededFedAvg, wait_for_clients
from netload.training import megabytes, new_model, shared_model

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Train, keep the best round (most clients, then lowest validation loss), score it per household, store all."""
    settings = context.run_config
    choose, score = choose_and_score(settings)         # refuses to start while the test period is closed
    folder, begin = results.start(settings["results-dir"]), time.time()
    (folder / "owner.txt").write_text(str(context.run_id))
    wait_for_clients(grid, settings["clients"], settings["wait-seconds"])
    strategy = SeededFedAvg(settings)
    model = shared_model(settings) if settings["shared-model"] else new_model(settings)       # a demo may start trained
    weights = model.state_dict()
    arrays, model_mb = ArrayRecord(weights), megabytes(weights)

    def ask(messages):
        """Send the messages and return the checked answers; a round without any answer ends the run."""
        answers = strategy.check(messages, grid.send_and_receive(messages, timeout=settings["round-timeout"]))
        if not answers:
            raise RuntimeError("no client answered")
        return answers

    def check_owner():
        """After Ctrl-C an old run goes on inside Flower: it must not write into the folder of a newer run."""
        if (folder / "owner.txt").read_text() != str(context.run_id):
            raise RuntimeError("a newer run uses this folder")

    best = {"scored": 0, "val-loss": float("inf")}
    for server_round in range(settings["num-server-rounds"] + 1):
        start, to_train, trained, train_metrics = time.time(), [], [], {}
        if server_round > 0:                           # round 0 only scores the start, the smoothed median
            to_train = strategy.configure_train(server_round, arrays, ConfigRecord(), grid)
            trained = ask(to_train)
            arrays, train_metrics = strategy.aggregate_train(server_round, trained)
        to_score = strategy.configure_evaluate(server_round, arrays, ConfigRecord({"split": choose}), grid)
        scored = ask(to_score)
        val_metrics = strategy.aggregate_evaluate(server_round, scored)
        row = {"round": server_round, "trained": len(trained), "scored": len(scored),      # fewer if a client is lost
               "train-loss": train_metrics.get("train-loss"),          # both are means over the clients
               "train-seconds": train_metrics.get("train-seconds"),
               "val-loss": val_metrics["loss"], "val-mae-kw": val_metrics["mae"],
               "megabytes": (len(to_train) + len(trained)) * model_mb,   # the model goes out and comes back
               "evaluation-megabytes": len(to_score) * model_mb,       # listed separately
               "seconds": time.time() - start}
        check_owner()
        results.add_row(folder / "rounds.csv", row)
        print(f"round {server_round}: validation loss {row['val-loss']:.4f}, {row['seconds']:.1f} s", flush=True)
        if not math.isfinite(row["val-loss"]):         # training exploded: the best round before this one counts
            print("the validation loss is not a number any more: stop here, try a lower learning rate", flush=True)
            break
        # A demo goes on without a lost client, but a mean over fewer households cannot be compared with the others.
        lower = row["val-loss"] < best["val-loss"]
        if row["scored"] > best["scored"] or (row["scored"] == best["scored"] and lower):
            best, best_arrays = row, arrays

    messages = strategy.configure_evaluate(best["round"], best_arrays, ConfigRecord({"split": score}), grid)
    rows = [{"split": score, **reply.content["metrics"]} for reply in ask(messages)]
    check_owner()
    results.finish(folder, settings, rows, best_arrays.to_torch_state_dict(), time.time() - begin, best=best)
