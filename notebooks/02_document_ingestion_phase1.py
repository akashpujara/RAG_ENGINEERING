# Kaggle notebook cells: execute top-to-bottom.
# Cell 1 — Install dependencies
!pip install -q datasets pandas pyarrow pyyaml matplotlib

# Cell 2 — Project paths and imports
import sys
from pathlib import Path
import yaml
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path("/kaggle/working/rag-engineering-project")
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_project.ingestion import (
    load_hotpotqa, extract_documents, extract_questions,
    extract_supporting_facts, extract_question_candidates
)
from rag_project.chunking import build_chunks
from rag_project.validation import validate_documents, validate_chunks
from rag_project.storage import save_phase1_artifacts

with open(PROJECT_ROOT / "configs/project.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Cell 3 — Load controlled dataset samples
ds = config["dataset"]
train_dataset, validation_dataset = load_hotpotqa(
    repository=ds["repository"],
    configuration=ds["configuration"],
    train_samples=ds["train_samples"],
    validation_samples=ds["validation_samples"],
)
print("Train examples:", len(train_dataset))
print("Validation examples:", len(validation_dataset))

# Cell 4 — Extract canonical tables
documents_df = extract_documents(train_dataset, source="HotpotQA")
questions_train_df = extract_questions(train_dataset, "train_sample")
questions_validation_df = extract_questions(validation_dataset, "validation_sample")
supporting_train_df = extract_supporting_facts(train_dataset, "train_sample")
supporting_validation_df = extract_supporting_facts(validation_dataset, "validation_sample")
candidates_train_df = extract_question_candidates(train_dataset, "train_sample")
candidates_validation_df = extract_question_candidates(validation_dataset, "validation_sample")

# Cell 5 — Data quality checks
assert validate_documents(documents_df)
assert questions_train_df["question_id"].is_unique
assert questions_validation_df["question_id"].is_unique
assert set(supporting_train_df["question_id"]).issubset(set(questions_train_df["question_id"]))
assert set(candidates_train_df["question_id"]).issubset(set(questions_train_df["question_id"]))

print("Unique documents:", len(documents_df))
print("Train questions:", len(questions_train_df))
print("Validation questions:", len(questions_validation_df))
print("Train supporting facts:", len(supporting_train_df))
print("Train question-candidate pairs:", len(candidates_train_df))

# Cell 6 — Build chunks with sentence provenance
ch = config["chunking"]
chunks_df = build_chunks(
    documents_df,
    max_words=ch["max_words"],
    overlap_sentences=ch["overlap_sentences"],
)
assert validate_chunks(chunks_df)
print("Chunks:", len(chunks_df))
display(chunks_df.head())

# Cell 7 — Inspect data distributions
display(documents_df[["word_count", "sentence_count"]].describe())
display(chunks_df["word_count"].describe())
chunks_df["word_count"].hist(bins=30)
plt.title("Chunk word-count distribution")
plt.xlabel("Words per chunk")
plt.ylabel("Frequency")
plt.show()

# Cell 8 — Save processed data and manifest
output_dir = PROJECT_ROOT / config["paths"]["data_dir"]
save_phase1_artifacts(
    output_dir=output_dir,
    documents=documents_df,
    questions_train=questions_train_df,
    questions_validation=questions_validation_df,
    supporting_train=supporting_train_df,
    supporting_validation=supporting_validation_df,
    candidates_train=candidates_train_df,
    candidates_validation=candidates_validation_df,
    chunks=chunks_df,
    config=config,
)
print("Saved Phase 1 artifacts to:", output_dir)

# Cell 9 — Reload and verify persisted artifacts
reloaded_documents = pd.read_parquet(output_dir / "documents.parquet")
reloaded_chunks = pd.read_parquet(output_dir / "chunks.parquet")
assert len(reloaded_documents) == len(documents_df)
assert len(reloaded_chunks) == len(chunks_df)
assert reloaded_documents["doc_id"].is_unique
assert reloaded_chunks["chunk_id"].is_unique
print("Persistence and alignment checks passed.")
