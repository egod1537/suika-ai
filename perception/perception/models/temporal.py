import torch
from torch import nn


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.clock = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 64))

    def forward(self, dt, mask):
        # Relative timestamps in nominal sample periods, including nonuniform intervals.
        return self.clock(torch.cat((dt * 30, mask.float()), dim=1))[:, :, None, None]
