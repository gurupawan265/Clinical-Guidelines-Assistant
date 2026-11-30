"""
Unit tests for Medical BM25 Keyword Retriever (Phase 2.3).

Covers all 11 required test specifications:
1. BM25 index construction from Documents
2. Correct chunk ID and metadata preservation
3. Ranking behavior for exact keyword matches
4. Ranking behavior for multi-word clinical queries
5. Medical abbreviations (CKD, COPD, AKI, HbA1c, etc.)
6. Empty and whitespace-only queries raise explicit ValueError / TypeError
7. top_k behavior (limits returned chunks accurately)
8. Deterministic ranking for tied scores (broken by chunk_id string sort)
9. Empty corpus handling raises explicit ValueError
10. Out-of-domain queries (returns low or zero BM25 scores without fabrication)
11. Reproducible indexing from the same corpus (identical corpus fingerprints and search rankings)
"""

import os
import sys
import pytest
from langchain_core.documents import Document

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rag.bm25_retriever import (
    BM25Retriever,
    tokenize_medical_text,
    compute_corpus_fingerprint,
    DEFAULT_BM25_INDEX_PATH,
)


@pytest.fixture
def sample_clinical_corpus():
    return [
        Document(
            page_content="## Chronic Kidney Disease (CKD)\n\nCKD is defined by persistent kidney damage or eGFR < 60 mL/min/1.73m2.",
            metadata={"chunk_id": "ckd_chunk_001", "source_id": "niddk_ckd", "topic": "Kidney Disease"}
        ),
        Document(
            page_content="## Acute Kidney Injury (AKI)\n\nAKI is characterized by rapid reduction in kidney excretory function and sudden serum creatinine rise.",
            metadata={"chunk_id": "aki_chunk_001", "source_id": "kdigo_aki", "topic": "Kidney Disease"}
        ),
        Document(
            page_content="## Diabetes Glycemic Targets\n\nDiagnostic confirmation requires HbA1c >= 6.5% or fasting plasma glucose >= 7.0 mmol/L.",
            metadata={"chunk_id": "dm_chunk_001", "source_id": "who_diabetes", "topic": "Diabetes"}
        ),
        Document(
            page_content="## Chronic Obstructive Pulmonary Disease (COPD)\n\nCOPD symptoms include progressive dyspnea, chronic cough, and airflow limitation.",
            metadata={"chunk_id": "copd_chunk_001", "source_id": "who_copd", "topic": "Respiratory"}
        ),
        Document(
            page_content="## Stroke Warning Signs\n\nFAST protocol helps identify stroke: Face drooping, Arm weakness, Speech difficulty, Time to call emergency.",
            metadata={"chunk_id": "stroke_chunk_001", "source_id": "who_stroke", "topic": "Stroke"}
        ),
    ]


# ---------------------------------------------------------------------------
# Test 1: BM25 index construction
# ---------------------------------------------------------------------------

def test_bm25_index_construction(sample_clinical_corpus):
    retriever = BM25Retriever.from_documents(sample_clinical_corpus)
    assert retriever is not None
    assert len(retriever.documents) == len(sample_clinical_corpus)
    assert len(retriever.tokenized_corpus) == len(sample_clinical_corpus)
    assert retriever.corpus_fingerprint is not None


# ---------------------------------------------------------------------------
# Test 2: Chunk ID and metadata preservation
# ---------------------------------------------------------------------------

def test_chunk_id_and_metadata_preservation(sample_clinical_corpus):
    retriever = BM25Retriever.from_documents(sample_clinical_corpus)
    results = retriever.search("HbA1c glycemic targets", top_k=1)

    assert len(results) == 1
    top = results[0]
    assert top["chunk_id"] == "dm_chunk_001"
    assert top["document"].metadata["source_id"] == "who_diabetes"
    assert top["document"].metadata["topic"] == "Diabetes"
    assert "HbA1c >= 6.5%" in top["document"].page_content


# ---------------------------------------------------------------------------
# Test 3: Ranking behavior for exact keyword matches
# ---------------------------------------------------------------------------

def test_exact_keyword_ranking(sample_clinical_corpus):
    retriever = BM25Retriever.from_documents(sample_clinical_corpus)
    results = retriever.search("dyspnea airflow limitation", top_k=3)

    assert len(results) >= 1
    assert results[0]["chunk_id"] == "copd_chunk_001"
    assert results[0]["score"] > 0.0


# ---------------------------------------------------------------------------
# Test 4: Ranking behavior for multi-word clinical queries
# ---------------------------------------------------------------------------

def test_multi_word_clinical_queries(sample_clinical_corpus):
    retriever = BM25Retriever.from_documents(sample_clinical_corpus)
    results = retriever.search("serum creatinine rise acute reduction in kidney function", top_k=2)

    assert len(results) >= 1
    # AKI chunk should be rank 1
    assert results[0]["chunk_id"] == "aki_chunk_001"
    assert "creatinine" in results[0]["document"].page_content.lower()


# ---------------------------------------------------------------------------
# Test 5: Medical abbreviations (CKD, COPD, AKI, HbA1c, FAST)
# ---------------------------------------------------------------------------

def test_medical_abbreviations(sample_clinical_corpus):
    retriever = BM25Retriever.from_documents(sample_clinical_corpus)

    # Test HbA1c
    dm_res = retriever.search("hba1c", top_k=1)
    assert dm_res[0]["chunk_id"] == "dm_chunk_001"

    # Test CKD
    ckd_res = retriever.search("CKD eGFR", top_k=1)
    assert ckd_res[0]["chunk_id"] == "ckd_chunk_001"

    # Test AKI
    aki_res = retriever.search("AKI", top_k=1)
    assert aki_res[0]["chunk_id"] == "aki_chunk_001"

    # Test COPD
    copd_res = retriever.search("COPD", top_k=1)
    assert copd_res[0]["chunk_id"] == "copd_chunk_001"

    # Test FAST
    fast_res = retriever.search("FAST protocol", top_k=1)
    assert fast_res[0]["chunk_id"] == "stroke_chunk_001"


# ---------------------------------------------------------------------------
# Test 6: Empty and whitespace-only queries
# ---------------------------------------------------------------------------

def test_empty_and_whitespace_queries(sample_clinical_corpus):
    retriever = BM25Retriever.from_documents(sample_clinical_corpus)

    with pytest.raises(ValueError, match="cannot be empty or whitespace-only"):
        retriever.search("")

    with pytest.raises(ValueError, match="cannot be empty or whitespace-only"):
        retriever.search("   \n\t  ")

    with pytest.raises(TypeError, match="Query must be a string"):
        retriever.search(12345)  # type: ignore

    with pytest.raises(TypeError, match="Query must be a string"):
        retriever.search(None)  # type: ignore


# ---------------------------------------------------------------------------
# Test 7: top_k behavior
# ---------------------------------------------------------------------------

def test_top_k_behavior(sample_clinical_corpus):
    retriever = BM25Retriever.from_documents(sample_clinical_corpus)

    assert len(retriever.search("kidney", top_k=1)) == 1
    assert len(retriever.search("kidney", top_k=2)) == 2
    assert len(retriever.search("kidney", top_k=10)) == len(sample_clinical_corpus)
    assert len(retriever.search("kidney", top_k=0)) == 0


# ---------------------------------------------------------------------------
# Test 8: Deterministic ranking for tied scores
# ---------------------------------------------------------------------------

def test_deterministic_ranking_for_tied_scores():
    # Documents with identical content but different chunk IDs
    tied_docs = [
        Document(page_content="General dietary counseling for primary health.", metadata={"chunk_id": "chunk_Z"}),
        Document(page_content="General dietary counseling for primary health.", metadata={"chunk_id": "chunk_A"}),
        Document(page_content="General dietary counseling for primary health.", metadata={"chunk_id": "chunk_M"}),
    ]
    retriever = BM25Retriever.from_documents(tied_docs)
    results_1 = retriever.search("counseling", top_k=3)
    results_2 = retriever.search("counseling", top_k=3)

    # Identical scores should be ordered alphabetically by chunk_id
    assert [r["chunk_id"] for r in results_1] == ["chunk_A", "chunk_M", "chunk_Z"]
    assert [r["chunk_id"] for r in results_1] == [r["chunk_id"] for r in results_2]


# ---------------------------------------------------------------------------
# Test 9: Empty corpus handling
# ---------------------------------------------------------------------------

def test_empty_corpus_handling():
    with pytest.raises(ValueError, match="Cannot initialize BM25Retriever with an empty document collection"):
        BM25Retriever.from_documents([])


# ---------------------------------------------------------------------------
# Test 10: Out-of-domain queries
# ---------------------------------------------------------------------------

def test_out_of_domain_queries(sample_clinical_corpus):
    retriever = BM25Retriever.from_documents(sample_clinical_corpus)
    # Query with terms that do not appear anywhere in medical corpus
    results = retriever.search("Docker kubernetes cluster pod networking", top_k=3)

    # All returned chunks have a BM25 score of 0.0
    for res in results:
        assert res["score"] == 0.0, "Disjoint out-of-domain terms must have score 0.0"


# ---------------------------------------------------------------------------
# Test 11: Reproducible indexing from same corpus
# ---------------------------------------------------------------------------

def test_reproducible_indexing(sample_clinical_corpus):
    r1 = BM25Retriever.from_documents(sample_clinical_corpus)
    r2 = BM25Retriever.from_documents(sample_clinical_corpus)

    assert r1.corpus_fingerprint == r2.corpus_fingerprint

    res1 = r1.search("kidney failure and creatinine", top_k=5)
    res2 = r2.search("kidney failure and creatinine", top_k=5)

    assert len(res1) == len(res2)
    for a, b in zip(res1, res2):
        assert a["chunk_id"] == b["chunk_id"]
        assert a["score"] == b["score"]
