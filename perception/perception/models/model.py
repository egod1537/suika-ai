from torch import nn

from ..contracts import SIM_SCHEMA
from .backbone import Backbone
from .dense_heads import DenseHeads
from .temporal import Temporal
from .ui_heads import UIHeads


class PerceptionModel(nn.Module):
    def __init__(self, profile):
        super().__init__()
        self.backbone = Backbone()
        self.temporal = Temporal()
        self.dense = DenseHeads(profile.types)
        self.ui = UIHeads(profile.spawnable, profile.schema == SIM_SCHEMA)

    def forward(self, board, ui, dt, temporal_valid_mask):
        board = board * temporal_valid_mask[:, :, None, None, None]
        features = self.backbone(board.flatten(1, 2)) + self.temporal(
            dt, temporal_valid_mask
        )
        return self.dense(features) | {"ui": self.ui(ui)}
