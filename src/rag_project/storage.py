"""Persist Phase 1 datasets and a reproducibility manifest."""
from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

def save_phase1_artifacts(
    output_dir,
    documents,
    questions_train,
    questions_validation,
    supporting_train,
    supporting_validation,
    candidates_train,
    candidates_validation,
    chunks,
    config,
):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    tables = {
        "documents.parquet": documents,
        "questions_train.parquet": questions_train,
        "questions_validation.parquet": questions_validation,
        "supporting_facts_train.parquet": supporting_train,
        "supporting_facts_validation.parquet": supporting_validation,
        "question_candidates_train.parquet": candidates_train,
        "question_candidates_validation.parquet": candidates_validation,
        "chunks.parquet": chunks,
    }
    for filename, frame in tables.items():
        frame.to_parquet(output / filename, index=False)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "row_counts": {name: int(len(frame)) for name, frame in tables.items()},
        "files": list(tables.keys()),
        "notes": [
            "Documents are deduplicated by stable hash of title and sentence content.",
            "Question-candidate associations and supporting facts are preserved.",
            "Train and validation artifacts remain separate.",
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output
