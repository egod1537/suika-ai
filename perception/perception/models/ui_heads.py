import torch
import torch.nn.functional as F
from torch import nn

from .backbone import conv

DIGITS = 6
BLANK = 10


class PanelPool(nn.Module):
    """Exact adaptive 4x12 -> 2x8 bins without non-divisible MPS pooling."""

    def forward(self, x):
        if x.shape[-2:] != (4, 12):
            raise ValueError("UI encoder expects 96x32 crops")
        # Each adaptive bin spans two columns. Starts alternate 0,1,3,4,...
        even = F.avg_pool2d(x, (2, 2), stride=(2, 3))
        odd = F.avg_pool2d(x[:, :, :, 1:], (2, 2), stride=(2, 3))
        return torch.stack((even, odd), dim=-1).flatten(-2)


class UIHeads(nn.Module):
    def __init__(self, s, with_drop=False):
        super().__init__()
        self.encoder = nn.Sequential(
            conv(3, 16, stride=2),
            conv(16, 32, stride=2),
            conv(32, 48, stride=2),
            PanelPool(),
            nn.Flatten(),
        )
        n = 48 * 2 * 8
        self.current = nn.Linear(n, s)
        self.next_token = nn.Linear(n, s)
        self.drop_x = nn.Linear(n, 1)
        self.score = nn.Linear(n, DIGITS * 11)
        self.state = nn.Linear(n, 4)
        self.can_drop = nn.Linear(n, 2) if with_drop else None

    def forward(self, crops):
        b = crops.shape[0]
        f = self.encoder(crops.flatten(0, 1)).reshape(b, 4, -1)
        result = dict(
            current_type=self.current(f[:, 0]),
            next_type=self.next_token(f[:, 1]),
            drop_x=self.drop_x(f[:, 0]).sigmoid().flatten(),
            score=self.score(f[:, 2]).reshape(b, DIGITS, 11),
            gameplay_state=self.state(f[:, 3]),
        )
        if self.can_drop is not None:
            result["can_drop"] = self.can_drop(f[:, 3])
        return result
