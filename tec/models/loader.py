"""Load and configure transformer models for interpretability experiments."""

from __future__ import annotations

from typing import Any

import torch
from transformer_lens import HookedTransformer


def resolve_device(device: str = "auto") -> str:
    """Resolve an explicit device or choose CUDA when it is available."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but this PyTorch installation cannot access CUDA. "
            "Install a CUDA-enabled PyTorch build or use device='cpu'."
        )

    return device


def load_model(
    model_name: str = "gpt2",
    device: str = "auto",
    **kwargs: Any,
) -> HookedTransformer:
    """Load a pretrained model through TransformerLens.

    The default is GPT-2 Small. Model downloads are performed by the
    underlying Hugging Face/TransformerLens loading stack on first use.
    """
    if not model_name or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")

    resolved_device = resolve_device(device)
    return HookedTransformer.from_pretrained(
        model_name,
        device=resolved_device,
        **kwargs,
    )
