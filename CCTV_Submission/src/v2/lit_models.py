from __future__ import annotations

import torch
from torch import nn

from src.temporal_model import GatedAttentionPool


class RSequenceClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        head: str,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()
        if head not in {"lstm", "bilstm", "gru"}:
            raise ValueError(f"Unknown recurrent head: {head}")
        self.head = head
        self.input_norm = nn.LayerNorm(int(input_dim))
        self.projection = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        rnn_class = nn.LSTM if head in {"lstm", "bilstm"} else nn.GRU
        self.rnn = rnn_class(
            input_size=int(hidden_dim),
            hidden_size=int(hidden_dim),
            num_layers=int(num_layers),
            batch_first=True,
            bidirectional=head == "bilstm",
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        head_dim = 2 * int(hidden_dim) if head == "bilstm" else int(hidden_dim)
        self.pool = GatedAttentionPool(head_dim)
        self.head_norm = nn.LayerNorm(head_dim)
        self.head_dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(head_dim, int(num_classes))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.projection(self.input_norm(x))
        output, _ = self.rnn(hidden)
        pooled = self.pool(output, mask)
        return self.classifier(self.head_dropout(self.head_norm(pooled)))


class MeanLinearClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_classes: int = 2, mlp: bool = False):
        super().__init__()
        layers = [nn.Flatten()] if mlp else []
        if mlp:
            layers.extend(
                [
                    nn.Linear(int(input_dim), int(hidden_dim)),
                    nn.GELU(),
                    nn.Dropout(0.2),
                    nn.Linear(int(hidden_dim), int(num_classes)),
                ]
            )
        else:
            layers.append(nn.Linear(int(input_dim), int(num_classes)))
        self.network = nn.Sequential(*layers)
        self.mlp = bool(mlp)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(dtype=x.dtype)
        pooled = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.network(pooled)
