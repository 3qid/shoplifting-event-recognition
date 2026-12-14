"""Temporal video classifiers operating on per-frame feature sequences.

All models accept a batch of frame features with shape ``(batch, frames, dim)``
and a boolean mask with shape ``(batch, frames)``. Masked positions are ignored
by pooling and by the recurrent encoder.

Supported architectures:
- ``attention_mil``: gated attention pooling over projected frame embeddings.
- ``gru``: bidirectional GRU followed by gated attention pooling.
- ``tcn``: dilated temporal convolutions followed by masked mean/max pooling.
"""

from __future__ import annotations

import torch
from torch import nn


def lengths_to_mask(lengths: torch.Tensor, max_frames: int) -> torch.Tensor:
    """Convert integer lengths to a boolean ``(batch, max_frames)`` mask."""
    if lengths.ndim != 1:
        raise ValueError("lengths must be a 1D tensor")
    positions = torch.arange(max_frames, device=lengths.device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)


def _prepare_mask(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    lengths: torch.Tensor | None,
) -> torch.Tensor:
    batch, frames, _ = x.shape
    if mask is None:
        if lengths is None:
            mask = torch.ones(
                (batch, frames), dtype=torch.bool, device=x.device
            )
        else:
            mask = lengths_to_mask(lengths.to(x.device), frames)
    mask = mask.to(device=x.device, dtype=torch.bool)
    if mask.shape != (batch, frames):
        raise ValueError(
            f"mask shape {tuple(mask.shape)} does not match {(batch, frames)}"
        )
    if not mask.any(dim=1).all():
        raise ValueError("every sequence must contain at least one valid frame")
    return mask


class GatedAttentionPool(nn.Module):
    """Attention-based multiple-instance pooling with a validity mask."""

    def __init__(self, input_dim: int, attention_dim: int | None = None):
        super().__init__()
        attention_dim = attention_dim or input_dim
        self.value = nn.Linear(input_dim, attention_dim)
        self.gate = nn.Linear(input_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        value = torch.tanh(self.value(hidden))
        gate = torch.sigmoid(self.gate(hidden))
        scores = self.score(value * gate).squeeze(-1)
        scores = scores.masked_fill(~mask, -1.0e9)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(weights.unsqueeze(-1) * hidden, dim=1)


class TemporalConvBlock(nn.Module):
    """Residual temporal convolution block with dilation."""

    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        padding = dilation
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=padding, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=padding, dilation=dilation
        )
        self.norm1 = nn.GroupNorm(1, channels)
        self.norm2 = nn.GroupNorm(1, channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_values = mask.unsqueeze(1).to(dtype=x.dtype)
        residual = x
        hidden = self.conv1(x * mask_values)
        hidden = self.activation(self.norm1(hidden))
        hidden = self.dropout(hidden)
        hidden = self.conv2(hidden)
        hidden = self.norm2(hidden)
        hidden = hidden + residual
        hidden = self.activation(hidden)
        return hidden * mask_values


class TemporalVideoClassifier(nn.Module):
    """Small sequence classifier for video-level binary classification."""

    def __init__(
        self,
        input_dim: int,
        architecture: str = "attention_mil",
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.2,
        num_classes: int = 2,
    ):
        super().__init__()
        if architecture not in {"attention_mil", "gru", "tcn"}:
            raise ValueError(f"Unknown temporal architecture: {architecture}")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.input_dim = int(input_dim)
        self.architecture = architecture
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.num_classes = int(num_classes)

        self.input_norm = nn.LayerNorm(input_dim)
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if architecture == "attention_mil":
            self.pool = GatedAttentionPool(hidden_dim)
            head_dim = hidden_dim
        elif architecture == "gru":
            self.gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.pool = GatedAttentionPool(2 * hidden_dim)
            head_dim = 2 * hidden_dim
        else:
            dilations = [2 ** (index % 4) for index in range(num_layers)]
            self.blocks = nn.ModuleList(
                TemporalConvBlock(hidden_dim, dilation, dropout)
                for dilation in dilations
            )
            head_dim = 2 * hidden_dim

        self.head_norm = nn.LayerNorm(head_dim)
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(head_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape (batch, frames, dim)")
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"expected input dim {self.input_dim}, got {x.shape[2]}"
            )
        mask = _prepare_mask(x, mask, lengths)

        hidden = self.projection(self.input_norm(x))

        if self.architecture == "attention_mil":
            pooled = self.pool(hidden, mask)
        elif self.architecture == "gru":
            lengths = mask.sum(dim=1).to(dtype=torch.long, device="cpu")
            packed = nn.utils.rnn.pack_padded_sequence(
                hidden,
                lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_output, _ = self.gru(packed)
            hidden, _ = nn.utils.rnn.pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=hidden.shape[1],
            )
            pooled = self.pool(hidden, mask)
        else:
            conv_input = hidden.transpose(1, 2)
            for block in self.blocks:
                conv_input = block(conv_input, mask)
            hidden = conv_input.transpose(1, 2)
            mask_values = mask.unsqueeze(-1).to(dtype=hidden.dtype)
            counts = mask.sum(dim=1, keepdim=True).clamp_min(1).to(hidden.dtype)
            mean = (hidden * mask_values).sum(dim=1) / counts
            maximum = hidden.masked_fill(~mask.unsqueeze(-1), -1.0e9).amax(dim=1)
            pooled = torch.cat([mean, maximum], dim=1)

        pooled = self.head_dropout(self.head_norm(pooled))
        return self.classifier(pooled)

    @torch.inference_mode()
    def predict_proba(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.softmax(self.forward(x, mask=mask, lengths=lengths), dim=1)


def build_temporal_model(
    architecture: str,
    input_dim: int,
    hidden_dim: int = 256,
    num_layers: int = 1,
    dropout: float = 0.2,
    num_classes: int = 2,
) -> TemporalVideoClassifier:
    return TemporalVideoClassifier(
        input_dim=input_dim,
        architecture=architecture,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        num_classes=num_classes,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
