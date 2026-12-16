"""Dynamic neuron selection with a per-layer RMS energy gate."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch


def select_neurons(
    gaps: Mapping[int, torch.Tensor],
    baseline_rms: Mapping[int, float] | float,
    tau: float,
    fraction: float,
    scope: str = "per_layer",
    active_layers: Sequence[int] | None = None,
) -> dict[int, torch.Tensor]:
    """Gate by ``abs(clean_gap) > tau * baseline_rms``, then cap by fraction.

    ``baseline_rms`` is supplied by the caller (for example a corpus RMS
    baseline or the combined positive/negative baseline); this module never
    computes it. Like static selection, the cap rounds up to one neuron when
    ``fraction > 0`` and there is a non-empty pool, even when the fraction
    would floor to zero. A layer with no survivors passing the energy gate
    still gets an all-zero mask, as do inactive layers and any run with a
    non-positive fraction. ``scope`` applies the cap per layer or across all
    active layers.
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

    def baseline_for(layer: int) -> float:
        if isinstance(baseline_rms, Mapping):
            if layer not in baseline_rms:
                raise ValueError(f"no baseline RMS supplied for layer {layer}")
            return float(baseline_rms[layer])
        return float(baseline_rms)

    survivors: list[tuple[float, int, int]] = []
    for layer in active:
        abs_gap = gaps[layer].abs().detach().cpu()
        gate = abs_gap > (tau * baseline_for(layer))
        for index in torch.nonzero(gate, as_tuple=False).flatten().tolist():
            survivors.append((float(abs_gap[index]), layer, int(index)))

    if scope == "per_layer":
        for layer in active:
            width = gaps[layer].numel()
            k = (
                min(width, max(1, math.floor(fraction * width)))
                if fraction > 0 and width > 0
                else 0
            )
            if k <= 0:
                continue
            ranked = sorted(
                (item for item in survivors if item[1] == layer),
                key=lambda item: item[0],
                reverse=True,
            )[:k]
            if ranked:
                indices = torch.tensor([item[2] for item in ranked])
                masks[layer][indices] = 1.0
        return masks

    total = sum(gaps[layer].numel() for layer in active)
    k = (
        min(total, max(1, math.floor(fraction * total)))
        if fraction > 0 and total > 0
        else 0
    )
    if k <= 0:
        return masks
    survivors.sort(key=lambda item: item[0], reverse=True)
    for _, layer, index in survivors[:k]:
        masks[layer][index] = 1.0
    return masks
