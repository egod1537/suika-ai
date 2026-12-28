import torch.nn as nn

from .backbone import conv


class DenseHeads(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.shared = conv(64, 64)
        self.heads = nn.ModuleDict(
            {
                name: nn.Conv2d(64, n, 1)
                for name, n in dict(
                    class_center_logits=k,
                    center_offset=2,
                    log_radius=1,
                    velocity=2,
                    omega=1,
                    quality=1,
                ).items()
            }
        )
        nn.init.constant_(self.heads["class_center_logits"].bias, -3.0)

    def forward(self, x):
        x = self.shared(x)
        return {key: head(x) for key, head in self.heads.items()}
