"""Stage 0 universal profiling, contrastive calibration, and persistence.

Every input and output path, and every algorithm input, is supplied by the
caller. Calibration returns selection masks, steering directions, and the full
cleaned gaps; it never reads prompts, corpora, or checkpoints on its own.
"""

from __future__ import annotations

import gc
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from egaa.hooks import capture_all_tokens, capture_last_token, decoder_layers
from egaa.selection import dynamic as dynamic_selection
from egaa.selection import static as static_selection

logger = logging.getLogger(__name__)


def compute_corpus_rms_baseline(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    chunks: list[str],
) -> dict[int, float]:
    """Mean per-token down_proj input RMS for each layer over ``chunks``.

    Token 0 of each chunk is skipped, matching Stage 0's BOS-sink exclusion.
    The result is a caller-suppliable baseline for the dynamic selector.
    """
    layers = decoder_layers(model)
    rms_sums = {i: 0.0 for i in range(len(layers))}
    total_tokens = 0
    for chunk in chunks:
        acts = capture_all_tokens(model, tokenizer, chunk)
        n_tokens = max(0, acts[0].shape[0] - 1)
        for layer_idx in range(len(layers)):
            a = acts[layer_idx]
            if a.shape[0] <= 1:
                continue
            rms = torch.sqrt(a[1:].float().pow(2).mean(dim=-1))
            rms_sums[layer_idx] += rms.sum().item()
        total_tokens += n_tokens
        del acts
    denom = max(total_tokens, 1)
    return {i: rms_sums[i] / denom for i in range(len(layers))}


def compute_universal_masks(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    chunks: list[str],
    kappa: float,
    threshold: float,
    on_chunk: Callable[[int, int, int], None] | None = None,
) -> tuple[dict[int, torch.Tensor], int, int]:
    """Accumulate per-layer firing counts one chunk at a time.

    Returns ``(masks, total_universal, total_tokens)``. Activations are
    discarded after each chunk; only the per-layer count vectors persist.
    """
    layers = decoder_layers(model)
    n_layers = len(layers)
    d_ff = getattr(layers[0].mlp.down_proj, "in_features", None)
    if d_ff is None:
        d_ff = model.config.intermediate_size
    device = torch.device("cpu")
    try:
        device = next(model.parameters()).device
    except StopIteration:
        pass

    fire_counts = {i: torch.zeros(d_ff, dtype=torch.float64) for i in range(n_layers)}
    total_tokens = 0
    for chunk_idx, chunk in enumerate(chunks):
        acts = capture_all_tokens(model, tokenizer, chunk)
        n_tokens = max(0, acts[0].shape[0] - 1)
        for layer_idx in range(n_layers):
            a = acts[layer_idx]
            if a.shape[0] <= 1:
                continue
            a = a[1:].float()
            rms = torch.sqrt(a.pow(2).mean(dim=-1))
            firing = a.abs() > (kappa * rms).unsqueeze(-1)
            fire_counts[layer_idx] += firing.sum(dim=0).cpu().to(torch.float64)
            del a, rms, firing
        total_tokens += n_tokens
        del acts
        gc.collect()
        if device.type == "cuda":
            for device_idx in range(torch.cuda.device_count()):
                with torch.cuda.device(device_idx):
                    torch.cuda.empty_cache()
        if (chunk_idx + 1) % 5 == 0 or chunk_idx == len(chunks) - 1:
            logger.info(
                "chunk %d/%d tokens=%d", chunk_idx + 1, len(chunks), total_tokens
            )
        if on_chunk is not None:
            on_chunk(chunk_idx + 1, len(chunks), total_tokens)

    masks: dict[int, torch.Tensor] = {}
    per_layer: list[int] = []
    for layer_idx in range(n_layers):
        firing_rate = fire_counts[layer_idx] / max(total_tokens, 1)
        mask = (firing_rate >= threshold).to(torch.float32)
        masks[layer_idx] = mask
        per_layer.append(int(mask.sum().item()))
    total_universal = sum(per_layer)
    logger.info(
        "Stage 0: tokens=%d universal=%d/%d per_layer=%s",
        total_tokens,
        total_universal,
        n_layers * d_ff,
        per_layer,
    )
    return masks, total_universal, total_tokens


def universal_cache_path(
    source_id: str,
    kappa: float,
    threshold: float,
    cache_dir: str | Path,
    n_chunks: int,
) -> Path:
    """Build a sanitized Stage 0 cache path for a configuration.

    ``n_chunks`` belongs to the identity because chunk boundaries decide which
    tokens survive the per-chunk first-token drop.
    """
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", source_id).strip("_")
    name = f"universal_{tag}_k{kappa:g}_t{threshold:g}_n{n_chunks}"
    return Path(cache_dir) / f"{name}.npz"


def load_cached_universal(
    path: str | Path,
    fp: str,
    kappa: float,
    threshold: float,
    source_id: str,
    corpus_hash16: str,
    n_chunks: int,
) -> tuple[dict[int, torch.Tensor], int, int] | None:
    """Load cached Stage 0 masks, or return ``None`` on any metadata mismatch."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["fingerprint"]) != fp:
                return None
            if float(data["kappa"]) != kappa:
                return None
            if float(data["threshold"]) != threshold:
                return None
            if str(data["source_id"]) != source_id:
                return None
            if str(data["corpus_hash16"]) != corpus_hash16:
                return None
            if int(data["n_chunks"]) != n_chunks:
                return None
            stacked = np.asarray(data["masks"], dtype=np.float32)
            n_tokens = int(data["n_tokens"])
            n_universal = int(data["n_universal"])
    except (KeyError, ValueError, OSError, TypeError):
        return None
    if stacked.ndim != 2:
        return None
    masks = {i: torch.from_numpy(row.copy()) for i, row in enumerate(stacked)}
    return masks, n_tokens, n_universal


def save_cached_universal(
    path: str | Path,
    masks: dict[int, torch.Tensor],
    fp: str,
    kappa: float,
    threshold: float,
    source_id: str,
    corpus_hash16: str,
    tokens: int,
    n_universal: int,
    n_chunks: int,
) -> None:
    """Persist Stage 0 masks with the metadata needed to validate a cache hit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stacked = torch.stack([masks[i] for i in sorted(masks)]).cpu().numpy()
    np.savez(
        path,
        masks=stacked,
        fingerprint=np.array(fp),
        kappa=np.array(kappa),
        threshold=np.array(threshold),
        source_id=np.array(source_id),
        corpus_hash16=np.array(corpus_hash16),
        n_tokens=np.array(tokens),
        n_universal=np.array(n_universal),
        n_chunks=np.array(n_chunks),
    )
    logger.info("Stage 0 cache saved to %s", path)


def _matrix(acts: torch.Tensor) -> torch.Tensor | None:
    """Return ``[n, d_ff]`` captures, or ``None`` for an empty prompt list."""
    if acts.ndim == 2 and acts.shape[0] > 0:
        return acts
    return None


def _combined_baseline(
    positive_acts: Mapping[int, torch.Tensor],
    negative_acts: Mapping[int, torch.Tensor],
) -> dict[int, float]:
    """Mean last-token RMS over the combined positive and negative lists."""
    result: dict[int, float] = {}
    for layer in sorted(positive_acts):
        parts = [
            part
            for part in (_matrix(positive_acts[layer]), _matrix(negative_acts[layer]))
            if part is not None
        ]
        if not parts:
            result[layer] = 0.0
            continue
        rows = torch.cat(parts, dim=0).float()
        result[layer] = float(torch.sqrt(rows.pow(2).mean(dim=-1)).mean().item())
    return result


def _mean_or_zero(
    acts: torch.Tensor,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    if acts.ndim == 2 and acts.shape[0] > 0:
        return acts.mean(dim=0)
    return torch.zeros(width, dtype=torch.float32, device=device)


def calibrate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    positive: list[str],
    negative: list[str],
    universal_masks: Mapping[int, torch.Tensor] | None,
    selection_mode: str = "static",
    fraction: float = 0.01,
    tau: float = 0.0,
    scope: str = "per_layer",
    active_layers: Sequence[int] | None = None,
    baseline_rms: Mapping[int, float] | float | None = None,
    eps: float = 1e-6,
) -> dict[str, object]:
    """Compute cleaned gaps, selection masks, and steering directions.

    ``universal_masks=None`` disables Stage 0 masking. ``selection_mode`` is
    ``"static"`` or ``"dynamic"``; dynamic mode gates each layer by
    ``abs(gap) > tau * baseline_rms``. When no baseline is supplied, the
    combined positive/negative last-token RMS is used. Returns a mapping with
    ``masks``, ``gammas``, ``gaps``, and ``baseline_rms``.
    """
    if selection_mode not in ("static", "dynamic"):
        raise ValueError(f"unknown selection mode {selection_mode!r}")
    positive_acts = capture_last_token(model, tokenizer, positive)
    negative_acts = capture_last_token(model, tokenizer, negative)
    layers = decoder_layers(model)
    n_layers = len(layers)

    gaps: dict[int, torch.Tensor] = {}
    for layer in range(n_layers):
        if positive_acts[layer].numel():
            device = positive_acts[layer].device
        elif negative_acts[layer].numel():
            device = negative_acts[layer].device
        else:
            device = torch.device("cpu")
        width = getattr(layers[layer].mlp.down_proj, "in_features", 0)
        if not width:
            width = (
                positive_acts[layer].shape[1]
                if positive_acts[layer].ndim == 2
                else negative_acts[layer].shape[1]
                if negative_acts[layer].ndim == 2
                else 0
            )
        pos_mean = _mean_or_zero(positive_acts[layer], width, device)
        neg_mean = _mean_or_zero(negative_acts[layer], width, device)
        gap = pos_mean - neg_mean
        univ = None if universal_masks is None else universal_masks.get(layer)
        if univ is not None:
            gap = gap * (1.0 - univ.to(device=gap.device, dtype=gap.dtype))
        gaps[layer] = gap

    baseline: Mapping[int, float] | float | None = None
    if selection_mode == "static":
        masks = static_selection.select_neurons(
            gaps, fraction, scope=scope, active_layers=active_layers
        )
    else:
        baseline = (
            baseline_rms
            if baseline_rms is not None
            else _combined_baseline(positive_acts, negative_acts)
        )
        masks = dynamic_selection.select_neurons(
            gaps,
            baseline,
            tau,
            fraction,
            scope=scope,
            active_layers=active_layers,
        )

    gammas = {layer: gaps[layer] * masks[layer] for layer in gaps}
    active = sum(1 for gamma in gammas.values() if gamma.norm(2) > eps)
    selected = sum(int(mask.sum().item()) for mask in masks.values())
    logger.info(
        "calibration: mode=%s scope=%s active_layers=%d/%d selected=%d",
        selection_mode,
        scope,
        active,
        n_layers,
        selected,
    )
    return {
        "masks": masks,
        "gammas": gammas,
        "gaps": gaps,
        "baseline_rms": baseline,
    }


def selected_count(masks: Mapping[int, torch.Tensor]) -> int:
    """Count all selected neurons across layers."""
    return sum(int(mask.sum().item()) for mask in masks.values())


def _metadata_arrays(metadata: Mapping[str, object]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for key, value in metadata.items():
        if value is None:
            raise ValueError(f"metadata value for {key!r} must not be None")
        arrays[key] = np.asarray(str(value) if isinstance(value, Path) else value)
    return arrays


def save_calibration(
    path: str | Path,
    masks: Mapping[int, torch.Tensor],
    gammas: Mapping[int, torch.Tensor],
    gaps: Mapping[int, torch.Tensor],
    universal_masks: Mapping[int, torch.Tensor] | None,
    metadata: Mapping[str, object],
) -> None:
    """Save masks, directions, gaps, and a readable metadata JSON sidecar.

    ``path`` and all metadata are caller-provided; no benchmark analysis or
    fixed output location is involved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for layer in sorted(masks):
        arrays[f"mask_{layer}"] = masks[layer].detach().cpu().numpy()
        arrays[f"gamma_{layer}"] = gammas[layer].detach().cpu().numpy()
        arrays[f"gap_{layer}"] = gaps[layer].detach().cpu().numpy()
    if universal_masks is not None:
        arrays["universal"] = (
            torch.stack([universal_masks[i] for i in sorted(universal_masks)])
            .detach()
            .cpu()
            .numpy()
        )
    meta = dict(metadata)
    meta.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
    arrays.update(_metadata_arrays(meta))
    np.savez(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("calibration saved to %s", path)


def _decode_metadata(value: np.ndarray) -> object:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return arr.item()
    return arr.tolist()


def load_calibration(path: str | Path) -> dict[str, object]:
    """Load masks, gammas, gaps, optional universal masks, and metadata."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"calibration not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        layers = sorted(
            int(key.split("_", 1)[1]) for key in keys if key.startswith("mask_")
        )
        if not layers:
            raise ValueError("calibration file has no mask_<layer> arrays")
        missing = [layer for layer in layers if f"gamma_{layer}" not in keys]
        if missing:
            raise ValueError(
                f"calibration file has no gamma_<layer> arrays for layers {missing}"
            )
        masks = {
            i: torch.from_numpy(np.asarray(data[f"mask_{i}"], dtype=np.float32))
            for i in layers
        }
        gammas = {
            i: torch.from_numpy(np.asarray(data[f"gamma_{i}"], dtype=np.float32))
            for i in layers
        }
        gaps = {
            i: torch.from_numpy(np.asarray(data[f"gap_{i}"], dtype=np.float32))
            for i in layers
            if f"gap_{i}" in keys
        }
        universal = (
            torch.from_numpy(np.asarray(data["universal"], dtype=np.float32))
            if "universal" in keys
            else None
        )
        metadata = {
            key: _decode_metadata(data[key])
            for key in sorted(keys)
            if not key.startswith(("mask_", "gamma_", "gap_")) and key != "universal"
        }
    return {
        "masks": masks,
        "gammas": gammas,
        "gaps": gaps,
        "universal": universal,
        "metadata": metadata,
    }
