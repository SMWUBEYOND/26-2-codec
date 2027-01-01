import torch
from torch import nn

class CodecProjector(nn.Module):
    def __init__(self, input_dim=512):
        super().__init__()
        self.proj = nn.Linear(input_dim, 2048)

    def forward(self, temporal_features):
        if temporal_features.ndim != 2 or temporal_features.shape[1] != self.proj.in_features:
            raise ValueError("Expected [M, input_dim]")
        return self.proj(temporal_features)
