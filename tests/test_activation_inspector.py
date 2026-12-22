"""Tests for activation inspection without downloading a pretrained model."""

import pytest
import torch

from tec.tools.activation_inspector import inspect_attention_values


class FakeModel:
    def to_tokens(self, prompt):
        return torch.tensor([[1, 2, 3]])

    def run_with_cache(self, tokens, names_filter):
        values = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
        cache = {
            "blocks.0.attn.hook_z": values,
            "blocks.0.mlp.hook_post": torch.zeros(1, 3, 8),
        }
        return torch.zeros(1, 3, 10), cache


def test_inspector_returns_final_token_attention_values_on_cpu():
    result = inspect_attention_values(FakeModel(), "A short prompt")

    assert list(result) == ["blocks.0.attn.hook_z"]
    assert result["blocks.0.attn.hook_z"].shape == (2, 4)
    assert result["blocks.0.attn.hook_z"].device.type == "cpu"
    torch.testing.assert_close(
        result["blocks.0.attn.hook_z"],
        torch.tensor([[16, 17, 18, 19], [20, 21, 22, 23]], dtype=torch.float32),
    )


def test_inspector_supports_explicit_token_position():
    result = inspect_attention_values(FakeModel(), "A short prompt", position=0)

    torch.testing.assert_close(
        result["blocks.0.attn.hook_z"],
        torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.float32),
    )


@pytest.mark.parametrize("prompt", ["", "   ", None])
def test_inspector_rejects_empty_prompt(prompt):
    with pytest.raises(ValueError, match="prompt"):
        inspect_attention_values(FakeModel(), prompt)


def test_inspector_rejects_out_of_range_position():
    with pytest.raises(IndexError):
        inspect_attention_values(FakeModel(), "A short prompt", position=3)
