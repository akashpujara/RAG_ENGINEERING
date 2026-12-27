"""HotpotQA loading and canonical extraction with stable document identity."""
from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
from datasets import load_dataset

from .preprocessing import clean_text, word_count

def load_hotpotqa(
    repository: str = "hotpotqa/hotpot_qa",
    configuration: str = "distractor",
    train_samples: int | None = 1000,
    validation_samples: int | None = 200,
):
    """Load reproducible slices. A slice may still download underlying shards."""
    train_split = "train" if train_samples is None else f"train[:{train_samples}]"
    val_split = "validation" if validation_samples is None else f"validation[:{validation_samples}]"
    train = load_dataset(repository, configuration, split=train_split)
    validation = load_dataset(repository, configuration, split=val_split)
    return train, validation

def _stable_doc_id(title: str, sentences: list[str]) -> str:
    payload = title + "\n" + "\n".join(sentences)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"DOC_{digest}"

def extract_documents(dataset, source: str = "HotpotQA") -> pd.DataFrame:
    """
    Extract unique title+content documents.
    Do not deduplicate by title alone: the same title can be paired with
    different content in dataset records.
    """
    unique: dict[str, dict[str, Any]] = {}
    for record in dataset:
        titles = record["context"]["title"]
        grouped_sentences = record["context"]["sentences"]
        if len(titles) != len(grouped_sentences):
            raise ValueError(f"Title/sentence group mismatch for {record.get('id')}")
        for title, raw_sentences in zip(titles, grouped_sentences):
            sentences = [clean_text(s) for s in raw_sentences]
            sentences = [s for s in sentences if s]
            title_clean = clean_text(title)
            if not title_clean or not sentences:
                continue
            doc_id = _stable_doc_id(title_clean, sentences)
            text = " ".join(sentences)
            unique.setdefault(doc_id, {
                "doc_id": doc_id,
                "title": title_clean,
                "sentences": sentences,
                "text": text,
                "clean_text": clean_text(text),
                "word_count": word_count(text),
                "sentence_count": len(sentences),
                "source": source,
            })
    columns = [
        "doc_id", "title", "sentences", "text", "clean_text",
        "word_count", "sentence_count", "source"
    ]
    return pd.DataFrame(list(unique.values()), columns=columns)

def extract_questions(dataset, split_name: str) -> pd.DataFrame:
    rows = []
    for record in dataset:
        rows.append({
            "question_id": str(record["id"]),
            "split": split_name,
            "question": clean_text(record["question"]),
            "answer": clean_text(record["answer"]),
            "question_type": record["type"],
            "difficulty": record["level"],
        })
    return pd.DataFrame(rows)

def extract_supporting_facts(dataset, split_name: str) -> pd.DataFrame:
    rows = []
    for record in dataset:
        sf = record["supporting_facts"]
        for title, sentence_id in zip(sf["title"], sf["sent_id"]):
            rows.append({
                "question_id": str(record["id"]),
                "split": split_name,
                "document_title": clean_text(title),
                "sentence_id": int(sentence_id),
            })
    return pd.DataFrame(rows)

def extract_question_candidates(dataset, split_name: str) -> pd.DataFrame:
    """Preserve question-to-candidate-document mapping for leakage-safe evaluation."""
    rows = []
    for record in dataset:
        qid = str(record["id"])
        for candidate_rank, (title, sentences) in enumerate(
            zip(record["context"]["title"], record["context"]["sentences"])
        ):
            rows.append({
                "question_id": qid,
                "split": split_name,
                "candidate_rank": candidate_rank,
                "document_title": clean_text(title),
                "candidate_text": clean_text(" ".join(sentences)),
            })
    return pd.DataFrame(rows)
