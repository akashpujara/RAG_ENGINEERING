"""Data quality and artifact alignment checks."""
from __future__ import annotations

import numpy as np

def validate_documents(df):
    required = {"doc_id", "title", "sentences", "clean_text", "source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing document columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Document table is empty")
    if df["doc_id"].isna().any() or df["doc_id"].duplicated().any():
        raise ValueError("doc_id must be non-null and unique")
    if df["clean_text"].isna().any() or (df["clean_text"].str.len() == 0).any():
        raise ValueError("Document text contains null or empty values")
    if df["sentences"].isna().any():
        raise ValueError("Sentence provenance is missing")
    return True

def validate_chunks(df):
    required = {"doc_id", "chunk_id", "chunk_text", "sentence_ids", "word_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing chunk columns: {sorted(missing)}")
    if df.empty or df["chunk_id"].isna().any() or df["chunk_id"].duplicated().any():
        raise ValueError("Chunks must be non-empty and chunk_id must be unique")
    if (df["chunk_text"].str.len() == 0).any():
        raise ValueError("Empty chunk text found")
    return True

def validate_embeddings(embeddings, metadata):
    arr = np.asarray(embeddings)
    if arr.ndim != 2:
        raise ValueError("Embeddings must be a 2D matrix")
    if arr.shape[0] != len(metadata):
        raise ValueError("Embedding rows and metadata rows are misaligned")
    if not np.isfinite(arr).all():
        raise ValueError("Embeddings contain NaN or infinite values")
    return True
