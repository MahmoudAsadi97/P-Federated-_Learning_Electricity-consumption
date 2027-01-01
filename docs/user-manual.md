# User manual

[Return to project](../README.md) · [Installation](installation.md) · [Manual of the code and the experiments](starter.md)

Every household trains a small model that forecasts its net load of tomorrow. It uses only its own meter readings. After
every round a server takes the average of the models and sends this shared model back. The dashboard shows the training,
the results and what left the household. In the demo five households run in containers, and one or two on Raspberry Pis.

## Start, train again and stop

Type these commands in the project folder.

| You want to | Command |
|---|---|
| start everything and train 3 rounds | `docker compose up` |
| train 3 rounds again | `docker compose run --rm run` |
| train 5 rounds with the Raspberry Pis | `docker compose run --rm run experiments/demo_pi.yaml` |
| stop | Ctrl-C, then `docker compose down` |

Open the dashboard at <http://localhost:8501>. Views 1 and 3 look for news every 5 seconds by themselves. Reload the page
when you have made new tables for view 2.

**A demo of 3 or 5 rounds hardly changes the error.** A full training has 600 rounds. To show useful forecasts, let the demo
start from the trained model of Experiment 1: remove the `#` before `shared-model` in `experiments/demo.yaml` and in
`experiments/demo_pi.yaml`. This needs the file `results/exp1/fedavg_s1/model.pt`.

## View 1: Training

![A training with five containers and two Raspberry Pis](images/training.png)

- **Experiment**: the newest run is on top, so a demo that has just started shows by itself.
- **Round**: round 0 only scores the model at the start. Then every round is one full pass over all training days at home.
- **Clients that answered**: fewer than all means that a client was lost in this round. The training goes on without it.
- **Mean error**: how far the forecast is from the real net load on average, in kW, on days that are not used for training.
- **Megabytes sent**: the models that went from the server to the clients and back.
- After the last round a second table shows the error per client, and on which device it ran.

Another experiment, for example `exp1`, shows one line per variant: how the loss went down round after round.

## View 2: Results

![The results of an experiment](images/results.png)

Choose an experiment. The line below it says on which days the scores were made.

- **All households**: the mean error of every variant, compared with the best forecast that needs no learning. Left of 0 is
  better.
- **Per type of household**: the same for homes with or without a heat pump, an electric vehicle and solar panels.
- **The table** explains every variant in a few words and gives all error measures. Click on a column name to sort.

## View 3: My household

![The page of one household](images/household.png)

This is the page that a household would see at home. It reads the household's own folder and shows household 41, the first
container. The API and the server do not have these files.

- Choose a **day**: the grey line is the real net load, the blue line the forecast, the dark orange line the median of the
  last 7 days. Below 0 the solar panels give more than the home uses.
- **What left this household**: one row per message. Only the weights of the model and a few single numbers may leave.
  The last column must say "nothing".

## When something stops

A demo goes on with the clients that are left. These cases were tested on purpose.

| What you see | What happened | What you do |
|---|---|---|
| Fewer clients that answered, and a round that takes about one minute longer | A client stopped or hangs, or was switched off less than a minute before the start. The server waits for it: at most 80 seconds for the training and 80 for the scoring | Nothing. A client that comes back joins the next round. Only a container that was killed needs `docker compose start container-3` |
| The mean error jumps in such a round | The mean is over fewer households: the lost one had a high or a low error | Nothing. The demo never chooses such a round as the best one |
| State "failed" | The run has stopped, for example because the server started again | Start the run again. The clients come back by themselves within a minute. The last lines of `log.txt` in the folder of the run say what happened |
| "The server waits for its clients." for more than a minute | A client is missing at the start | Start this client, then the run |
| "No answer from the API" | The container of the API has stopped | `docker compose start api` |

## For programmers

The dashboard gets its numbers from a small read-only API. <http://localhost:8080/docs> lists its addresses and lets you
try them. It only reads the folder `results/` and the list of households. It cannot read any meter readings.
