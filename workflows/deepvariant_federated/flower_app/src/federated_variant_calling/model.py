import torch
from torch import nn


class BinaryClassifier(nn.Module):
    def __init__(self, num_features: int = 20):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(num_features, 32), nn.ReLU(),
                                     nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)
