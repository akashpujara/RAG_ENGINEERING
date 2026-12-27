
"""Sentence-aware chunking with source sentence provenance."""

from __future__ import annotations

import pandas as pd

from .preprocessing import clean_text, word_count


def create_sentence_chunks(
    sentences: list[str],
    max_words: int = 100,
    overlap_sentences: int = 1,
) -> list[dict]:

    if max_words < 1:
        raise ValueError("max_words must be >= 1")

    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")

    clean_sentences = [clean_text(s) for s in sentences]
    clean_sentences = [
        (i, s)
        for i, s in enumerate(clean_sentences)
        if s
    ]

    chunks = []
    current = []
    current_words = 0

    for sentence_id, sentence in clean_sentences:

        n_words = word_count(sentence)

        # Check whether the next sentence fits.
        if current and current_words + n_words > max_words:

            chunks.append(current)

            # Prepare a possible overlap.
            overlap = (
                current[-overlap_sentences:]
                if overlap_sentences > 0
                else []
            )

            overlap_words = sum(
                word_count(text)
                for _, text in overlap
            )

            # Keep overlap only when it fits with the next sentence.
            if overlap_words + n_words <= max_words:
                current = overlap
                current_words = overlap_words
            else:
                current = []
                current_words = 0

        # Keep long individual sentences intact.
        current.append((sentence_id, sentence))
        current_words += n_words

    if current:
        chunks.append(current)

    return [
        {
            "chunk_text": " ".join(text for _, text in group),
            "sentence_ids": [sid for sid, _ in group],
            "start_sentence_id": group[0][0],
            "end_sentence_id": group[-1][0],
            "word_count": word_count(
                " ".join(text for _, text in group)
            ),
        }
        for group in chunks
    ]


def build_chunks(
    documents_df: pd.DataFrame,
    max_words=100,
    overlap_sentences=1,
):

    required = {"doc_id", "title", "sentences", "source"}

    missing = required - set(documents_df.columns)

    if missing:
        raise ValueError(
            f"documents_df missing required columns: {sorted(missing)}"
        )

    rows = []

    for doc in documents_df.itertuples(index=False):

        chunks = create_sentence_chunks(
            doc.sentences,
            max_words=max_words,
            overlap_sentences=overlap_sentences,
        )

        for i, chunk in enumerate(chunks):

            rows.append({
                "doc_id": doc.doc_id,
                "title": doc.title,
                "chunk_id": f"{doc.doc_id}_CHUNK_{i:03d}",
                "chunk_text": chunk["chunk_text"],
                "sentence_ids": chunk["sentence_ids"],
                "start_sentence_id": chunk["start_sentence_id"],
                "end_sentence_id": chunk["end_sentence_id"],
                "word_count": chunk["word_count"],
                "source": doc.source,
            })

    return pd.DataFrame(rows)
