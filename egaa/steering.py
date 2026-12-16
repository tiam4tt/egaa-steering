"""Per-row alpha steered batch generation."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from egaa.hooks import register_steer_hooks_per_row, remove_hooks
from egaa.model import PromptInput, generate_batch


def generate_rows_with_count(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    row_prompts: Sequence[PromptInput],
    max_new_tokens: int,
    gammas: dict[int, torch.Tensor],
    row_alphas: Sequence[float],
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> list[tuple[str, int]]:
    """Generate one steered continuation per forward row.

    Rows may repeat the same prompt with different alphas. Hooks are skipped
    entirely when every alpha is zero and are always removed in ``finally``.
    """
    if len(row_prompts) != len(row_alphas):
        raise ValueError(
            f"row count mismatch: {len(row_prompts)} prompts vs "
            f"{len(row_alphas)} row alphas"
        )
    if not row_prompts:
        return []
    alpha_list = [float(alpha) for alpha in row_alphas]
    handles = (
        []
        if all(alpha == 0.0 for alpha in alpha_list)
        else register_steer_hooks_per_row(model, gammas, alpha_list)
    )
    try:
        return generate_batch(
            model,
            tokenizer,
            row_prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    finally:
        remove_hooks(handles)
