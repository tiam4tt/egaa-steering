"""Model loading, tokenization, batch generation, and fingerprinting.

A caller supplies either a local checkpoint path or a model hub name. Every
generation path goes through :func:`generate_batch`; there is no single-sample
generation helper.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.utils.logging import disable_progress_bar

PromptInput = str | Sequence[Mapping[str, str]]


def _from_pretrained(
    cls: type[PreTrainedModel],
    path: str | Path,
    kwargs: dict[str, object],
) -> PreTrainedModel:
    try:
        return cls.from_pretrained(path, **kwargs)
    except TypeError:
        fallback = {
            key: value for key, value in kwargs.items() if key != "attn_implementation"
        }
        return cls.from_pretrained(path, **fallback)


def load_model(
    path: str | Path,
    device: str = "auto",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a local path or hub name in eval mode, frozen, on ``device``.

    CUDA uses float16; CPU uses float32. ``dtype=`` is the transformers v5 key.
    """
    disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(path)
    if device == "cpu" or not torch.cuda.is_available():
        dtype, device_map = torch.float32, "cpu"
    elif device in ("auto", "cuda"):
        dtype, device_map = torch.float16, "auto"
    else:
        dtype, device_map = torch.float16, device

    model_cls: type[PreTrainedModel] = AutoModelForCausalLM
    try:
        config = AutoConfig.from_pretrained(path)
        if getattr(config, "model_type", None) in ("qwen3_5", "qwen3_5_text"):
            try:
                from transformers import Qwen3_5ForCausalLM

                model_cls = Qwen3_5ForCausalLM
            except (ImportError, AttributeError):
                pass
    except (OSError, ValueError, TypeError):
        pass

    loader_kwargs: dict[str, object] = {
        "dtype": dtype,
        "device_map": device_map,
        "attn_implementation": "sdpa",
    }
    try:
        model = _from_pretrained(model_cls, path, loader_kwargs)
    except Exception:
        if model_cls is AutoModelForCausalLM:
            raise
        model = _from_pretrained(AutoModelForCausalLM, path, loader_kwargs)

    if device_map != "cpu":
        hf_device_map = getattr(model, "hf_device_map", None)
        if isinstance(hf_device_map, dict) and any(
            str(value).split(":")[0] in ("cpu", "disk")
            for value in hf_device_map.values()
        ):
            raise RuntimeError(
                f"Model was offloaded by device_map ({hf_device_map}): "
                "not enough accelerator memory for the requested device."
            )

    model.eval()
    freeze(model)
    return model, tokenizer


def freeze(model: PreTrainedModel) -> None:
    """Disable gradient computation for every parameter."""
    for param in model.parameters():
        param.requires_grad_(False)


def device_of(model: PreTrainedModel) -> torch.device:
    """Find the device that holds the model's token embeddings."""
    try:
        return model.model.embed_tokens.weight.device
    except AttributeError:
        pass
    try:
        embeddings = model.get_input_embeddings()
    except (AttributeError, NotImplementedError, TypeError):
        embeddings = None
    weight = getattr(embeddings, "weight", None) if embeddings is not None else None
    if weight is not None:
        return weight.device
    return next(model.parameters()).device


def chat_prefix(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    system: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Render a single user turn with an optional system turn, thinking off."""
    messages = [{"role": "user", "content": prompt}]
    if system:
        messages = [{"role": "system", "content": system}, messages[0]]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def render_chat(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, str]],
    enable_thinking: bool = False,
) -> str:
    """Apply the chat template to a full multi-turn message history."""
    rendered = [dict(message) for message in messages]
    try:
        return tokenizer.apply_chat_template(
            rendered,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            rendered,
            tokenize=False,
            add_generation_prompt=True,
        )


def encode(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    """Tokenize without adding special tokens; the template already has them."""
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def _eos_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return []
    if isinstance(eos, int):
        return [eos]
    return [int(token) for token in eos]


def generate_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[PromptInput],
    max_new_tokens: int = 80,
    system: str | None = None,
    temperature: float = 0.0,
    top_p: float = 0.9,
    rendered: bool = False,
) -> list[tuple[str, int]]:
    """Generate one continuation per row and return ``(text, token_count)``.

    Rows may be plain prompt strings, already-rendered strings when
    ``rendered=True``, or full chat message histories. Short prompts are
    left-padded so a prompt alone matches that same prompt inside a batch.
    Token counts stop at the first EOS rather than the padded batch width.
    """
    if not prompts:
        return []
    encoded: list[list[int]] = []
    for item in prompts:
        if isinstance(item, str):
            text = item if rendered else chat_prefix(tokenizer, item, system)
        else:
            text = render_chat(tokenizer, item)
        encoded.append(encode(tokenizer, text))
    max_len = max(len(ids) for ids in encoded)
    eos_ids = _eos_ids(tokenizer)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_ids[0] if eos_ids else 0
    device = device_of(model)
    input_ids = torch.full(
        (len(prompts), max_len), pad_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros(
        (len(prompts), max_len), dtype=torch.long, device=device
    )
    for row, ids in enumerate(encoded):
        if ids:
            input_ids[row, max_len - len(ids) :] = torch.tensor(
                ids, dtype=torch.long, device=device
            )
            attention_mask[row, max_len - len(ids) :] = 1
    sample = temperature > 0.0
    generate_kwargs: dict[str, object] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": sample,
        "pad_token_id": pad_id,
    }
    if sample:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p
    with torch.no_grad():
        out = model.generate(**generate_kwargs)
    results: list[tuple[str, int]] = []
    for row in range(out.shape[0]):
        suffix = out[row, max_len:].tolist()
        stop = next(
            (index for index, token in enumerate(suffix) if token in eos_ids),
            None,
        )
        if stop is None:
            kept, count = suffix, len(suffix)
        else:
            kept, count = suffix[:stop], stop + 1
        results.append(
            (tokenizer.decode(kept, skip_special_tokens=True).strip(), count)
        )
    return results


def fingerprint(model: PreTrainedModel) -> str:
    """Hash a sample of parameters to prove the weights did not move."""
    digest = hashlib.sha256()
    params = list(model.parameters())
    step = max(1, len(params) // 8)
    for param in params[::step][:8]:
        digest.update(param.detach().cpu().float().numpy().tobytes())
    return digest.hexdigest()
