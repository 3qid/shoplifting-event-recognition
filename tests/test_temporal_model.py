import pytest
import torch

from src.temporal_model import (
    build_temporal_model,
    count_parameters,
    lengths_to_mask,
)


@pytest.mark.parametrize("architecture", ["attention_mil", "gru", "tcn"])
def test_temporal_models_accept_masked_sequences(architecture):
    model = build_temporal_model(
        architecture,
        input_dim=16,
        hidden_dim=8,
        num_layers=2,
        dropout=0.1,
    )
    x = torch.randn(3, 6, 16)
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0, 0],
            [1, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )

    logits = model(x, mask=mask)

    assert logits.shape == (3, 2)
    assert torch.isfinite(logits).all()
    assert count_parameters(model) > 0


@pytest.mark.parametrize("architecture", ["attention_mil", "gru", "tcn"])
def test_temporal_models_ignore_padded_frames(architecture):
    model = build_temporal_model(
        architecture,
        input_dim=8,
        hidden_dim=8,
        num_layers=2,
        dropout=0.0,
    ).eval()
    first = torch.randn(2, 5, 8)
    second = first.clone()
    second[0, 3:] = torch.randn(2, 8)
    second[1, 2:] = torch.randn(3, 8)
    mask = torch.tensor(
        [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]],
        dtype=torch.bool,
    )

    with torch.inference_mode():
        first_logits = model(first, mask=mask)
        second_logits = model(second, mask=mask)

    torch.testing.assert_close(first_logits, second_logits)


def test_lengths_to_mask():
    lengths = torch.tensor([4, 2, 1])
    mask = lengths_to_mask(lengths, 5)
    expected = torch.tensor(
        [
            [1, 1, 1, 1, 0],
            [1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask, expected)


def test_invalid_architecture_is_rejected():
    with pytest.raises(ValueError, match="Unknown temporal architecture"):
        build_temporal_model("transformer", input_dim=8)


def test_empty_sequence_mask_is_rejected():
    model = build_temporal_model("attention_mil", input_dim=8, hidden_dim=8)
    with pytest.raises(ValueError, match="at least one valid frame"):
        model(
            torch.randn(1, 3, 8),
            mask=torch.zeros(1, 3, dtype=torch.bool),
        )
