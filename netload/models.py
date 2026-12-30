"""The four candidate models. All of them: smoothed 7-day median + a learned correction that starts at zero."""
import torch
from torch import nn

from netload.config import INPUT_DAYS, QUARTERS

WEEK = INPUT_DAYS * QUARTERS      # 672 scaled readings
INPUTS = WEEK + 8                 # followed by 7 weekday columns and 1 holiday column


def smoothed_median(week):
    """Median of 21 values per quarter-hour: the 7 days, each with the quarter-hour before and the one after."""
    days = nn.functional.pad(week.view(-1, INPUT_DAYS, QUARTERS), (1, 1), mode="replicate")     # 98 values per day
    return torch.cat([days[:, :, :-2], days[:, :, 1:-1], days[:, :, 2:]], dim=1).median(dim=1).values


class ResidualModel(nn.Module):
    """`body` turns the 680 inputs into `features` numbers; the output layer turns those into 96 corrections."""

    def __init__(self, body, features):
        super().__init__()
        self.body = body
        self.output = nn.Linear(features, QUARTERS)
        nn.init.zeros_(self.output.weight)       # zeros: before training the correction is 0,
        nn.init.zeros_(self.output.bias)         # so the forecast equals the smoothed median

    def forward(self, inputs):
        return smoothed_median(inputs[:, :WEEK]) + self.output(self.body(inputs))


class DayCNN(nn.Module):
    """1D convolutions along the day; the 7 input days are the 7 channels."""

    def __init__(self, channels=16):
        super().__init__()
        self.first = nn.Conv1d(INPUT_DAYS, channels, kernel_size=5, padding=2)
        self.second = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.hourly = nn.AvgPool1d(4)

    def forward(self, inputs):
        hidden = torch.relu(self.first(inputs[:, :WEEK].view(-1, INPUT_DAYS, QUARTERS)))
        hidden = hidden + torch.relu(self.second(hidden))                # the residual (skip) connection
        return torch.cat([self.hourly(hidden).flatten(1), inputs[:, WEEK:]], dim=1)


class HourlyGRU(nn.Module):
    """One GRU layer reads the week as 168 hourly means; its last state summarises the week."""

    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=hidden, batch_first=True)

    def forward(self, inputs):
        hours = inputs[:, :WEEK].view(-1, WEEK // 4, 4).mean(dim=2, keepdim=True)
        _, last = self.gru(hours)                                        # all states (not used), and the last one
        return torch.cat([last[0], inputs[:, WEEK:]], dim=1)


def make_model(name):
    """Return a new model with random weights in the body and zeros in the output layer."""
    if name == "linear":
        return ResidualModel(nn.Identity(), INPUTS)
    if name == "mlp":
        return ResidualModel(nn.Sequential(nn.Linear(INPUTS, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU()), 96)
    if name == "cnn":
        return ResidualModel(DayCNN(), 16 * 24 + 8)                      # 16 channels of 24 hours, 8 calendar columns
    if name == "gru":
        return ResidualModel(HourlyGRU(), 64 + 8)
    raise ValueError(f"unknown model: {name}")
