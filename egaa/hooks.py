"""Decoder layer lookup, activation capture, and steering pre-hooks.

Hooks are registered on ``layers[i].mlp.down_proj`` and always removed in a
``finally`` block. Directions are matched to each forward's dtype and device.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from egaa.model import chat_prefix, device_of, encode


def decoder_layers(model: PreTrainedModel) -> Sequence[nn.Module]:
    """Resolve the decoder layer stack across common model layouts."""
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("layers",),
    ):
        obj: object = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            return obj  # type: ignore[return-value]
    raise ValueError("could not resolve decoder layers from model")


def remove_hooks(handles: list[torch.utils.hooks.RemovableHandle]) -> None:
    """Detach every registered forward pre-hook."""
    for handle in handles:
        handle.remove()


def register_steer_hooks(
    model: PreTrainedModel,
    gammas: dict[int, torch.Tensor],
    alpha: float,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Add ``alpha * gamma`` to the down_proj input of every non-empty layer."""
    layers = decoder_layers(model)
    handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        for layer_idx in range(min(len(layers), len(gammas))):
            gamma = gammas[layer_idx]
            if gamma is None or gamma.abs().max().item() == 0.0:
                continue
            direction = gamma.view(1, 1, -1)
            down_proj = layers[layer_idx].mlp.down_proj

            def hook_fn(
                _module: nn.Module,
                inputs: tuple[torch.Tensor, ...],
                direction_t: torch.Tensor = direction,
                alpha_val: float = alpha,
            ) -> torch.Tensor:
                x = inputs[0]
                matched = direction_t.to(dtype=x.dtype, device=x.device)
                return x + (alpha_val * matched).to(x.dtype)

            handles.append(down_proj.register_forward_pre_hook(hook_fn))
    except BaseException:
        remove_hooks(handles)
        raise
    return handles


def register_steer_hooks_per_row(
    model: PreTrainedModel,
    gammas: dict[int, torch.Tensor],
    row_alphas: list[float],
) -> list[torch.utils.hooks.RemovableHandle]:
    """Apply ``row_alphas[row] * gamma`` to each forward row."""
    layers = decoder_layers(model)
    alpha_vector = torch.as_tensor(list(row_alphas), dtype=torch.float32)
    handles: list[torch.utils.hooks.RemovableHandle] = []
    if alpha_vector.numel() == 0 or alpha_vector.abs().max().item() == 0.0:
        return handles
    try:
        for layer_idx in range(min(len(layers), len(gammas))):
            gamma = gammas[layer_idx]
            if gamma is None or gamma.abs().max().item() == 0.0:
                continue
            direction = gamma.view(1, 1, -1)
            down_proj = layers[layer_idx].mlp.down_proj

            def hook_fn(
                _module: nn.Module,
                inputs: tuple[torch.Tensor, ...],
                direction_t: torch.Tensor = direction,
                alpha_t: torch.Tensor = alpha_vector,
            ) -> torch.Tensor:
                x = inputs[0]
                if x.shape[0] != alpha_t.numel():
                    raise RuntimeError(
                        f"forward rows {x.shape[0]} does not match "
                        f"{alpha_t.numel()} row alphas"
                    )
                matched = direction_t.to(dtype=x.dtype, device=x.device)
                weights = alpha_t.to(dtype=x.dtype, device=x.device).view(-1, 1, 1)
                return x + (weights * matched).to(x.dtype)

            handles.append(down_proj.register_forward_pre_hook(hook_fn))
    except BaseException:
        remove_hooks(handles)
        raise
    return handles


def capture_all_tokens(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
) -> dict[int, torch.Tensor]:
    """Capture the full ``[T, d_ff]`` down_proj input on each layer's device."""
    layers = decoder_layers(model)
    captured: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(layers))}
    handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        for idx, layer in enumerate(layers):

            def record(
                _module: nn.Module,
                inputs: tuple[torch.Tensor, ...],
                idx: int = idx,
            ) -> None:
                captured[idx].append(inputs[0][0].detach())

            handles.append(layer.mlp.down_proj.register_forward_pre_hook(record))

        ids = torch.tensor(
            [encode(tokenizer, chat_prefix(tokenizer, text))],
            device=device_of(model),
            dtype=torch.long,
        )
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
    finally:
        remove_hooks(handles)

    return {i: torch.cat(rows, dim=0) for i, rows in captured.items()}


def capture_last_token(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
) -> dict[int, torch.Tensor]:
    """Capture ``[len(prompts), d_ff]`` at ``t=-1`` on each layer's device."""
    layers = decoder_layers(model)
    captured: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(layers))}
    handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        for idx, layer in enumerate(layers):

            def record(
                _module: nn.Module,
                inputs: tuple[torch.Tensor, ...],
                idx: int = idx,
            ) -> None:
                captured[idx].append(inputs[0][0, -1, :].detach().float())

            handles.append(layer.mlp.down_proj.register_forward_pre_hook(record))

        for prompt in prompts:
            ids = torch.tensor(
                [encode(tokenizer, chat_prefix(tokenizer, prompt))],
                device=device_of(model),
                dtype=torch.long,
            )
            with torch.no_grad():
                model(input_ids=ids, use_cache=False)
    finally:
        remove_hooks(handles)

    return {
        i: torch.stack(rows) if rows else torch.empty(0) for i, rows in captured.items()
    }
