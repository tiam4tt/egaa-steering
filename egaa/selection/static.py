"""Static neuron selection: keep an exact configured fraction by absolute gap."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch


def select_neurons(
    gaps: Mapping[int, torch.Tensor],
    fraction: float,
    scope: str = "per_layer",
    active_layers: Sequence[int] | None = None,
) -> dict[int, torch.Tensor]:
    """Return one float32 selection mask per gap layer.

    ``scope="per_layer"`` keeps ``max(1, floor(fraction * d_ff))`` neurons in
    each active layer; ``scope="global"`` keeps that fraction across all active
    layers combined. Inactive layers receive an all-zero mask. Layers absent
    from ``active_layers`` are never selected, and a non-positive fraction
    selects nothing.
    """
    if scope not in ("per_layer", "global"):
        raise ValueError(f"unknown selection scope {scope!r}")
    layers = sorted(gaps)
    active_set = set(layers) if active_layers is None else set(active_layers)
    active = [layer for layer in layers if layer in active_set]
    masks = {
        layer: torch.zeros_like(gaps[layer], dtype=torch.float32) for layer in layers
    }
    if fraction <= 0:
        return masks

    if scope == "per_layer":
        for layer in active:
            width = gaps[layer].numel()
            if width == 0:
                continue
            k = min(width, max(1, math.floor(fraction * width)))
            abs_gap = gaps[layer].abs()
            if k >= width:
                indices = torch.arange(width, device=abs_gap.device)
            else:
                _, indices = torch.topk(abs_gap, k)
            masks[layer][indices] = 1.0
        return masks

    widths = [gaps[layer].numel() for layer in active]
    total = sum(widths)
    if total == 0:
        return masks
    k = min(total, max(1, math.floor(fraction * total)))
    flat = torch.cat([gaps[layer].abs().detach().cpu().reshape(-1) for layer in active])
    if k >= flat.numel():
        flat_indices = torch.arange(flat.numel())
    else:
        _, flat_indices = torch.topk(flat, k)

    spans: list[tuple[int, int, int]] = []
    start = 0
    for layer, width in zip(active, widths, strict=True):
        spans.append((layer, start, start + width))
        start += width
    for index in flat_indices.tolist():
        for layer, lo, hi in spans:
            if lo <= index < hi:
                masks[layer][index - lo] = 1.0
                break
    return masks
