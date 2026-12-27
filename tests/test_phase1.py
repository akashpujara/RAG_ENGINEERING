import pandas as pd
from rag_project.preprocessing import clean_text
from rag_project.chunking import create_sentence_chunks, build_chunks
from rag_project.validation import validate_documents, validate_chunks

def test_clean_text():
    assert clean_text("  A\n B\tC  ") == "A B C"

def test_chunk_provenance_and_overlap():
    sentences = ["one two.", "three four.", "five six."]
    chunks = create_sentence_chunks(sentences, max_words=3, overlap_sentences=1)
    assert chunks[0]["sentence_ids"] == [0]
    assert chunks[1]["sentence_ids"] == [0, 1]
    assert chunks[2]["sentence_ids"] == [1, 2]

def test_document_validation():
    df = pd.DataFrame([{
        "doc_id": "DOC_a", "title": "Title", "sentences": ["Text."],
        "clean_text": "Text.", "source": "test"
    }])
    assert validate_documents(df)

def test_chunk_validation():
    df = pd.DataFrame([{
        "doc_id": "DOC_a", "chunk_id": "DOC_a_CHUNK_000",
        "chunk_text": "Text.", "sentence_ids": [0], "word_count": 1
    }])
    assert validate_chunks(df)
