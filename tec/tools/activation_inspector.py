"""Inspect selected neural network activations."""

from __future__ import annotations

from typing import Any

import torch


ATTENTION_VALUE_HOOK_SUFFIX = "attn.hook_z"


def inspect_attention_values(
    model: Any,
    prompt: str,
    position: int = -1,
) -> dict[str, torch.Tensor]:
    """Return attention-head value-weighted outputs at one token position.

    Returned tensors are detached CPU copies with shape [n_heads, d_head].
    These are descriptive activations; differences do not, by themselves,
    establish a causal role.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    tokens = model.to_tokens(prompt)
    if tokens.ndim != 2 or tokens.shape[0] != 1:
        raise ValueError("Expected tokenization to produce one batch of tokens")

    sequence_length = tokens.shape[1]
    resolved_position = position if position >= 0 else sequence_length + position
    if not 0 <= resolved_position < sequence_length:
        raise IndexError(
            f"position {position} is outside a sequence of length {sequence_length}"
        )

    # TransformerLens returns an ActivationCache by default. It exposes
    # items(), but is not registered as a collections.abc.Mapping.
    with torch.inference_mode():
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda name: name.endswith(ATTENTION_VALUE_HOOK_SUFFIX),
        )

    if not callable(getattr(cache, "items", None)):
        raise TypeError("The model cache must provide an items() method")

    activations: dict[str, torch.Tensor] = {}
    for hook_name, activation in cache.items():
        if not hook_name.endswith(ATTENTION_VALUE_HOOK_SUFFIX):
            continue
        if activation.ndim != 4:
            raise ValueError(
                f"Expected {hook_name} to have shape [batch, pos, head, d_head], "
                f"got {tuple(activation.shape)}"
            )
        if activation.shape[0] != 1:
            raise ValueError("Only single-prompt batches are currently supported")

        activations[hook_name] = (
            activation[0, resolved_position].detach().to(device="cpu").clone()
        )

    if not activations:
        raise RuntimeError(
            "No attention value activations were captured. "
            "Check the model architecture and TransformerLens hook names."
        )

    return activations
