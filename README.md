# Energy-Gated Activation Addition (EGAA)

EGAA is a lightweight method for steering AI language models without retraining them. It finds the small group of internal neurons tied to a specific behavior, filters out general grammar neurons and weak noise, and adjusts only what matters. It can also fold those changes directly into the model so it runs at full normal speed.

*Experiments and deeper analysis of this method are underway*

## How it works

EGAA steers a language model's behavior in three steps without retraining it.

1. **Stage 0 — Filter out grammar neurons (optional, recommended).** Runs ordinary text through the model and masks neurons that fire on almost every word so steering does not break basic writing quality. Results are cached per model, corpus, and settings.
* `n_chunks`: Number of text sections sampled from your corpus.
* `kappa`: How strongly a neuron must fire on a word to count as active.
* `threshold`: Share of words a neuron must fire on to be masked (e.g., `0.90` = 90%).


2. **Stage 1 — Pick the behavior neurons.** Compares model reactions on your `positive` (wanted) and `negative` (unwanted) prompt lists, skips the masked neurons from Stage 0, and ranks the rest by difference.
* `selection_mode`:
* `static`: Always keeps a fixed percentage of top-ranked neurons.
* `dynamic`: Keeps a neuron only if its change beats `tau` times the layer's normal activity, up to the percentage cap.


* `fraction`: Percentage of neurons to keep (maximum cap in `dynamic` mode).
* `tau`: Minimum activity bar for `dynamic` mode. Higher values keep fewer neurons and skip weak layers.
* `scope`: Applies `fraction` inside each layer (`"per_layer"`) or across the whole model (`"global"`).
* `active_layers`: Restricts which layers are allowed to be modified.


3. **Stage 2 — Apply the steering shift.** Adds the scaled difference to the selected neurons during generation.
* `alpha`: Steering strength. `0` makes no change, positive values push toward `positive`, negative values pull toward `negative`.
* `row_alphas`: Lets you pass a different `alpha` for each prompt in the same batch.
* `fold_bias`: Writes the shift directly into the model weights for normal-speed generation without runtime hooks. Call `restore_bias` afterward to undo it.

## Example

Replace the placeholder paths with your own model, prompt lists, and plain-text corpus.

```python
from pathlib import Path
from egaa import calibration, corpus, model, prompts, steering

llm, tokenizer = model.load_model("/path/to/model")
pos = prompts.load_prompts("/path/to/positive.txt")
neg = prompts.load_prompts("/path/to/negative.txt")
chunks = corpus.chunk_corpus(Path("/path/to/corpus.txt").read_text(encoding="utf-8"), n_chunks=20)

# Stage 0: mask grammar neurons (optional)
universal, _, _ = calibration.compute_universal_masks(
    llm, tokenizer, chunks, kappa=0.5, threshold=0.90
)

# Stage 1: find behavior neurons
result = calibration.calibrate(
    llm, tokenizer, pos, neg,
    universal_masks=universal,
    selection_mode="dynamic",
    fraction=0.01,
    tau=0.5,
)

# Stage 2: steer per prompt in one batch
rows = steering.generate_rows_with_count(
    llm, tokenizer,
    ["Write a short reply.", "Write a short reply."],
    max_new_tokens=80,
    gammas=result["gammas"],
    row_alphas=[0.0, 0.5],
)

```

For hook-free generation at normal speed, call `state = folding.fold_bias(llm, result["gammas"], alpha)` before generating and `folding.restore_bias(llm, state)` afterward.

## Requirements

* Python 3.13 or newer.
* PyTorch, Transformers (v5 API), and Accelerate.
* Your own model (local folder path or Hugging Face model ID), UTF-8 prompt files (one prompt per line), and a plain-text sample file.

## Limitations and behavior

* **Tuning required:** Quality depends on the model, prompt lists, corpus, selection settings, and `alpha`. High or poorly tuned `alpha` values can break coherence or cause repetition. Test on held-out prompts before fixing a value.
* **Stage 0 is not a guarantee:** Masking high-frequency neurons reduces interference with basic writing quality, but it does not prevent degraded output when pushed too hard.
* **No-op at zero:** `alpha = 0` adds nothing. If every prompt in a batch uses `alpha = 0`, no steering hooks are registered.
* **Shared batch path:** All generation runs through `generate_batch` with left-padding so a prompt produces the same output alone or inside a batch.
* **Minimal scope:** EGAA does not include dataset downloaders, evaluation suites, or safety filters.


---

## License

[MIT License](LICENSE)