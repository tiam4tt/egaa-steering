"""Paragraph-aligned corpus chunking for universal neuron profiling."""

from __future__ import annotations


def chunk_corpus(text: str, n_chunks: int = 20) -> list[str]:
    """Split text into approximately ``n_chunks`` paragraph-aligned pieces.

    Paragraphs are separated by blank lines. The actual chunk count may differ
    from ``n_chunks`` when there are fewer paragraphs than requested or when
    paragraph counts do not divide evenly. Each chunk holds complete
    paragraphs; text is never split mid-sentence. Empty input yields no chunks.
    """
    if not text or not text.strip():
        return []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []
    if len(paragraphs) <= n_chunks:
        return paragraphs
    # Historical floor behavior: n_chunks is part of the Stage 0 cache identity,
    # so changing this rounding changes which tokens survive the first-token drop.
    per_chunk = max(1, len(paragraphs) // n_chunks)
    chunks: list[str] = []
    for i in range(0, len(paragraphs), per_chunk):
        chunks.append("\n\n".join(paragraphs[i : i + per_chunk]))
    return chunks
