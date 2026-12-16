"""Fold ``alpha * gamma`` into ``mlp.down_proj.bias`` and restore it.

Folding is hook-free: once a bias is folded, generation runs through the
ordinary forward pass. ``fold_bias`` returns the state ``restore_bias`` uses to
put the original bias back (or remove one it created).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn
from transformers import PreTrainedModel

from egaa.hooks import decoder_layers


def fold_bias(
    model: PreTrainedModel,
    gammas: Mapping[int, torch.Tensor],
    alpha: float,
    active_layers: Sequence[int] | None = None,
) -> dict[int, dict[str, object]]:
    """Fold the steering direction into down_proj.bias on active layers.

    A layer without a bias gets a zero, non-trainable bias parameter first.
    Layers with a zero gamma, or excluded from ``active_layers``, are untouched.
    """
    layers = decoder_layers(model)
    active_set = set(gammas) if active_layers is None else set(active_layers)
    state: dict[int, dict[str, object]] = {}
    for layer in sorted(gammas):
        if layer not in active_set or layer >= len(layers):
            continue
        gamma = gammas[layer]
        if gamma is None or alpha == 0.0 or gamma.abs().max().item() == 0.0:
            continue
        down_proj = layers[layer].mlp.down_proj
        weight = down_proj.weight
        direction = gamma.detach().to(device=weight.device, dtype=weight.dtype)
        delta = float(alpha) * (weight.detach() @ direction)

        original_bias = down_proj.bias
        created = original_bias is None
        if created:
            down_proj.bias = nn.Parameter(
                torch.zeros(
                    weight.shape[0],
                    dtype=weight.dtype,
                    device=weight.device,
                ),
                requires_grad=False,
            )
        with torch.no_grad():
            down_proj.bias.add_(
                delta.to(dtype=down_proj.bias.dtype, device=down_proj.bias.device)
            )
        state[layer] = {
            "bias": original_bias,
            "created": created,
            "delta": delta,
        }
    return state


def restore_bias(
    model: PreTrainedModel,
    state: Mapping[int, Mapping[str, object]],
) -> None:
    """Restore pre-fold biases, removing any bias created by ``fold_bias``."""
    layers = decoder_layers(model)
    for layer in sorted(state):
        if layer >= len(layers):
            continue
        info = state[layer]
        down_proj = layers[layer].mlp.down_proj
        if info.get("created"):
            down_proj.bias = None
        else:
            original = info.get("bias")
            if original is not None:
                down_proj.bias = original  # type: ignore[assignment]
