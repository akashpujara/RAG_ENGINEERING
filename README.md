# RAG Engineering Project

A reproducible Retrieval-Augmented Generation learning and engineering project using HotpotQA.

## Execution strategy
- Kaggle: dataset processing, GPU embedding, retrieval and generation experiments.
- GitHub: source control, code review, documentation and experiment definitions.
- Local environment: unit tests and lightweight development where practical.

## Phase 1 scope
- Load controlled HotpotQA distractor samples.
- Extract documents using stable content-aware IDs.
- Preserve question, supporting-fact and question-to-candidate mappings.
- Normalise text without discarding sentence provenance.
- Build sentence-aware chunks.
- Validate data quality and persist Parquet artifacts plus a manifest.

## Repository layout
- `configs/`: central project configuration.
- `src/rag_project/`: reusable Python modules.
- `notebooks/`: ordered experiment notebooks/scripts.
- `tests/`: automated unit tests.
- `data/` and `artifacts/`: generated locally; do not commit large data/model files.

## Kaggle setup
1. Create a Kaggle notebook with Internet enabled.
2. Upload/clone this repository or add its files to the notebook working directory.
3. Ensure the repository root is `/kaggle/working/rag-engineering-project`.
4. Run `notebooks/02_document_ingestion_phase1.py` top-to-bottom (copy its sections into notebook cells).
5. Confirm the final persistence checks pass.

## Important dataset design note
The current 1,000 training and 200 validation examples are development samples, not a final benchmark. The notebook preserves validation questions, candidate documents and supporting facts separately. Formal evaluation must use a documented split and must not tune on the held-out evaluation set.

## Tests
From the repository root:
```bash
pip install -e ".[dev]"
pytest -q
```

## Artifact policy
Generated Parquet files, embeddings, FAISS indexes, model checkpoints and secrets should not be committed. Store compact manifests and experiment summaries in Git.
