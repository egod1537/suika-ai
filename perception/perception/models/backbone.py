import torch.nn as nn
import torch.nn.functional as F


def conv(a, b, k=3, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride, k // 2, groups=groups, bias=False),
        nn.GroupNorm(8, b),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        expanded = 3 * channels
        self.block = nn.Sequential(
            conv(channels, expanded, 1),
            conv(expanded, expanded, groups=expanded),
            nn.Conv2d(expanded, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x):
        return F.silu(x + self.block(x))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [32, 64, 96, 128]
        self.stages = nn.ModuleList(
            nn.Sequential(conv(a, b, stride=2), Residual(b), Residual(b))
            for a, b in zip([12] + channels, channels)
        )
        self.lateral = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in channels[1:])

    def forward(self, x):
        maps = []
        for stage in self.stages:
            x = stage(x)
            maps.append(x)
        x = self.lateral[2](maps[3])
        for i in (1, 0):
            lateral = self.lateral[i](maps[i + 1])
            x = lateral + F.interpolate(x, size=lateral.shape[-2:], mode="nearest")
        return x
