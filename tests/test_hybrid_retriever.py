"""
Unit tests for HybridRRFRetriever (Phase 2.4).

Tests (31 total):
1. RRF score calculation for chunks appearing in both retrievers.
2. RRF score calculation for chunks appearing in only one retriever.
3. Disjoint candidate pool fusion.
4. Custom weighting support (e.g. dense_weight != bm25_weight, single zero weight).
5. Independent empty-retriever cases:
   - Dense returns empty while BM25 returns candidates.
   - BM25 returns empty while Dense returns candidates.
   - Both retrievers return empty.
6. Deterministic 4-tuple tie-breaking order:
   - Tie-breaker 1: Higher RRF score takes precedence.
   - Tie-breaker 2: Equal RRF score -> better best rank wins.
   - Tie-breaker 3: Equal RRF score & equal best rank -> better combined rank wins (tested through retrieve()).
   - Tie-breaker 4: Equal RRF, best rank, and combined rank -> lexicographical chunk_id wins.
7. Deterministic ordering stability over repeated queries.
8. Input validation for query (non-string, empty, whitespace).
9. Strict input validation for top_k (booleans, non-integers, zero, negative).
10. Strict constructor parameter validation (rrf_k, candidate_pool_size, weights, NaN, inf).
11. Rejection when both weights are zero.
12. Fail-fast error propagation when underlying retrievers crash (no silent fallback).
13. Corpus consistency verification: matching corpus succeeds.
14. Corpus consistency failure: fingerprint mismatch.
15. Corpus consistency failure: chunk ID set mismatch with count and sample diffs.
16. Corpus consistency failure: duplicate chunk IDs in BM25.
17. Corpus consistency failure: duplicate chunk IDs in Chroma.
18. Corpus consistency failure: empty/missing chunk IDs in BM25.
19. Corpus consistency failure: missing chunk_id metadata in Chroma.
20. Corpus consistency failure: empty chunk_id metadata in Chroma.
21. Corpus consistency failure: empty record ID in Chroma.
22. Corpus consistency failure: record ID vs metadata chunk_id mismatch.
23. Corpus consistency failure: empty Chroma collection.
24. Return structure and metadata enrichment verification for retrieve() and get_documents().
"""

from unittest.mock import MagicMock, patch
import pytest
from langchain_core.documents import Document

from src.rag.hybrid_retriever import (
    HybridRRFRetriever,
    CorpusInconsistencyError,
    RetrieverExecutionError,
    verify_corpus_consistency,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_documents():
    """Provides 3 sample documents with chunk metadata."""
    return [
        Document(
            page_content="Guideline section on heart attack treatment and aspirin dosage.",
            metadata={"chunk_id": "chunk_001", "source_id": "medlineplus_heart_attack", "topic": "Heart Attack"}
        ),
        Document(
            page_content="Guideline section on acute stroke warning signs and FAST protocol.",
            metadata={"chunk_id": "chunk_002", "source_id": "medlineplus_stroke", "topic": "Stroke"}
        ),
        Document(
            page_content="Guideline section on cardiovascular disease prevention and statins.",
            metadata={"chunk_id": "chunk_003", "source_id": "who_cardiovascular", "topic": "Cardiovascular Diseases"}
        ),
    ]


@pytest.fixture
def mock_retrievers(sample_documents):
    """Sets up mock BGE collection, embedder, and BM25 retriever with consistent corpus."""
    mock_col = MagicMock()
    mock_embedder = MagicMock()
    mock_bm25 = MagicMock()

    # Default query embedding
    mock_embedder.embed_query.return_value = [0.1] * 384

    # Setup matching corpus for consistency check
    chunk_ids = [d.metadata["chunk_id"] for d in sample_documents]
    mock_bm25.corpus_fingerprint = "verified_mock_fingerprint_12345678"
    mock_bm25.chunk_ids = list(chunk_ids)

    # Patch compute_corpus_fingerprint to match mock_bm25
    with patch("src.rag.hybrid_retriever.compute_corpus_fingerprint", return_value="verified_mock_fingerprint_12345678"):
        mock_col.get.return_value = {
            "ids": list(chunk_ids),
            "documents": [d.page_content for d in sample_documents],
            "metadatas": [dict(d.metadata) for d in sample_documents],
        }

    return mock_col, mock_embedder, mock_bm25, sample_documents


# ---------------------------------------------------------------------------
# Test Category 1: RRF Calculation & Fusion Behavior
# ---------------------------------------------------------------------------

def test_rrf_score_calculation_both_retrievers(mock_retrievers):
    """Verifies exact RRF arithmetic when a chunk appears in both dense and sparse results."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_001"]],
        "documents": [[docs[0].page_content]],
        "metadatas": [[docs[0].metadata]],
        "distances": [[0.1]],
    }
    mock_bm25.search.return_value = [
        {"rank": 2, "chunk_id": "chunk_001", "score": 12.5, "document": docs[0]}
    ]

    retriever = HybridRRFRetriever(
        bge_collection=mock_col,
        bge_embedder=mock_embedder,
        bm25_retriever=mock_bm25,
        rrf_k=60,
        candidate_pool_size=10,
        dense_weight=1.0,
        bm25_weight=1.0,
        verify_corpus=False
    )

    results = retriever.retrieve("aspirin for heart attack", top_k=5)
    assert len(results) == 1

    expected_score = round(1.0 / (60 + 1) + 1.0 / (60 + 2), 6)
    assert results[0]["chunk_id"] == "chunk_001"
    assert results[0]["rrf_score"] == expected_score
    assert results[0]["dense_rank"] == 1
    assert results[0]["bm25_rank"] == 2
    assert results[0]["dense_similarity"] == 0.9
    assert results[0]["bm25_score"] == 12.5


def test_rrf_score_calculation_single_retriever(mock_retrievers):
    """Verifies RRF arithmetic when a chunk appears in only one retriever."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_001"]],
        "documents": [[docs[0].page_content]],
        "metadatas": [[docs[0].metadata]],
        "distances": [[0.2]],
    }
    mock_bm25.search.return_value = []

    retriever = HybridRRFRetriever(
        bge_collection=mock_col,
        bge_embedder=mock_embedder,
        bm25_retriever=mock_bm25,
        rrf_k=60,
        verify_corpus=False
    )

    results = retriever.retrieve("heart attack", top_k=5)
    assert len(results) == 1
    expected_score = round(1.0 / (60 + 1), 6)
    assert results[0]["rrf_score"] == expected_score
    assert results[0]["dense_rank"] == 1
    assert results[0]["bm25_rank"] is None
    assert results[0]["dense_similarity"] == 0.8
    assert results[0]["bm25_score"] is None


def test_disjoint_candidate_pools(mock_retrievers):
    """Verifies fusion when dense and sparse candidate pools are completely disjoint."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_001"]],
        "documents": [[docs[0].page_content]],
        "metadatas": [[docs[0].metadata]],
        "distances": [[0.1]],
    }
    mock_bm25.search.return_value = [
        {"rank": 1, "chunk_id": "chunk_002", "score": 8.0, "document": docs[1]}
    ]

    retriever = HybridRRFRetriever(
        bge_collection=mock_col,
        bge_embedder=mock_embedder,
        bm25_retriever=mock_bm25,
        rrf_k=60,
        verify_corpus=False
    )

    results = retriever.retrieve("cardiovascular conditions", top_k=5)
    assert len(results) == 2
    assert results[0]["rrf_score"] == results[1]["rrf_score"]
    assert results[0]["chunk_id"] == "chunk_001"
    assert results[1]["chunk_id"] == "chunk_002"


def test_custom_weights_and_single_zero_weight(mock_retrievers):
    """Verifies custom weights (dense_weight=2.0, bm25_weight=0.5, and single zero weight)."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_001"]],
        "documents": [[docs[0].page_content]],
        "metadatas": [[docs[0].metadata]],
        "distances": [[0.1]],
    }
    mock_bm25.search.return_value = [
        {"rank": 1, "chunk_id": "chunk_002", "score": 10.0, "document": docs[1]}
    ]

    # Weighted: dense=2.0, bm25=0.5
    retriever = HybridRRFRetriever(
        bge_collection=mock_col,
        bge_embedder=mock_embedder,
        bm25_retriever=mock_bm25,
        dense_weight=2.0,
        bm25_weight=0.5,
        rrf_k=60,
        verify_corpus=False
    )
    res = retriever.retrieve("test", top_k=5)
    expected_dense = round(2.0 / 61, 6)
    expected_bm25 = round(0.5 / 61, 6)
    assert res[0]["chunk_id"] == "chunk_001"
    assert res[0]["rrf_score"] == expected_dense
    assert res[1]["chunk_id"] == "chunk_002"
    assert res[1]["rrf_score"] == expected_bm25

    # Single zero weight: dense=0.0, bm25=1.0 (pure BM25)
    retriever_bm25_only = HybridRRFRetriever(
        bge_collection=mock_col,
        bge_embedder=mock_embedder,
        bm25_retriever=mock_bm25,
        dense_weight=0.0,
        bm25_weight=1.0,
        verify_corpus=False
    )
    res_bm25_only = retriever_bm25_only.retrieve("test", top_k=5)
    assert res_bm25_only[0]["chunk_id"] == "chunk_002"
    assert res_bm25_only[0]["rrf_score"] == round(1.0 / 61, 6)


# ---------------------------------------------------------------------------
# Test Category 2: Independent Empty-Retriever Cases
# ---------------------------------------------------------------------------

def test_empty_dense_with_valid_bm25(mock_retrievers):
    """Verifies retrieval when dense returns no results but BM25 returns candidates."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers

    mock_col.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    mock_bm25.search.return_value = [
        {"rank": 1, "chunk_id": "chunk_002", "score": 11.2, "document": docs[1]},
        {"rank": 2, "chunk_id": "chunk_001", "score": 8.4, "document": docs[0]},
    ]

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, rrf_k=60, verify_corpus=False)
    results = retriever.retrieve("acute stroke FAST", top_k=5)

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk_002"
    assert results[0]["dense_rank"] is None
    assert results[0]["bm25_rank"] == 1
    assert results[0]["rrf_score"] == round(1.0 / (60 + 1), 6)

    assert results[1]["chunk_id"] == "chunk_001"
    assert results[1]["dense_rank"] is None
    assert results[1]["bm25_rank"] == 2
    assert results[1]["rrf_score"] == round(1.0 / (60 + 2), 6)


def test_empty_bm25_with_valid_dense(mock_retrievers):
    """Verifies retrieval when BM25 returns no results but dense returns candidates."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_003", "chunk_001"]],
        "documents": [[docs[2].page_content, docs[0].page_content]],
        "metadatas": [[docs[2].metadata, docs[0].metadata]],
        "distances": [[0.15, 0.25]],
    }
    mock_bm25.search.return_value = []

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, rrf_k=60, verify_corpus=False)
    results = retriever.retrieve("cardiovascular prevention statin", top_k=5)

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk_003"
    assert results[0]["dense_rank"] == 1
    assert results[0]["bm25_rank"] is None
    assert results[0]["dense_similarity"] == 0.85
    assert results[0]["rrf_score"] == round(1.0 / (60 + 1), 6)

    assert results[1]["chunk_id"] == "chunk_001"
    assert results[1]["dense_rank"] == 2
    assert results[1]["bm25_rank"] is None
    assert results[1]["dense_similarity"] == 0.75
    assert results[1]["rrf_score"] == round(1.0 / (60 + 2), 6)


def test_both_retrievers_empty(mock_retrievers):
    """Verifies retrieval when both dense and BM25 return no results."""
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers

    mock_col.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    mock_bm25.search.return_value = []

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)
    results = retriever.retrieve("completely unindexed token query", top_k=5)
    assert results == []


# ---------------------------------------------------------------------------
# Test Category 3: Deterministic 4-Tuple Tie-Breaking
# ---------------------------------------------------------------------------

def test_tie_breaker_1_higher_rrf_score_wins(mock_retrievers):
    """Tie-breaker 1: Higher RRF score strictly takes precedence over ranks and chunk_id."""
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_z", "chunk_a"]],
        "documents": [["doc z", "doc a"]],
        "metadatas": [[{"chunk_id": "chunk_z"}, {"chunk_id": "chunk_a"}]],
        "distances": [[0.1, 0.2]],
    }
    mock_bm25.search.return_value = [
        {"rank": 1, "chunk_id": "chunk_z", "score": 10.0, "document": Document(page_content="doc z", metadata={"chunk_id": "chunk_z"})},
    ]

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)
    results = retriever.retrieve("test query", top_k=2)

    assert results[0]["chunk_id"] == "chunk_z"
    assert results[1]["chunk_id"] == "chunk_a"
    assert results[0]["rrf_score"] > results[1]["rrf_score"]


def test_tie_breaker_2_better_best_rank_wins(mock_retrievers):
    """
    Tie-breaker 2: When RRF scores are equal, candidate with the better best individual rank wins.
    Configured weights:
    k=10, candidate_pool_size=10
    Candidate 1: Dense 1, BM25 None -> RRF = 11.0 / (10 + 1) = 1.0 (best_rank=1)
    Candidate 2: Dense None, BM25 2 -> RRF = 12.0 / (10 + 2) = 1.0 (best_rank=2)
    """
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_zzz"]],
        "documents": [["doc zzz"]],
        "metadatas": [[{"chunk_id": "chunk_zzz"}]],
        "distances": [[0.1]],
    }
    mock_bm25.search.return_value = [
        {"rank": 2, "chunk_id": "chunk_aaa", "score": 10.0, "document": Document(page_content="doc aaa", metadata={"chunk_id": "chunk_aaa"})},
    ]

    retriever = HybridRRFRetriever(
        mock_col, mock_embedder, mock_bm25,
        rrf_k=10,
        candidate_pool_size=10,
        dense_weight=11.0,
        bm25_weight=12.0,
        verify_corpus=False
    )
    results = retriever.retrieve("test query", top_k=2)

    assert results[0]["rrf_score"] == results[1]["rrf_score"] == 1.0
    assert results[0]["chunk_id"] == "chunk_zzz"
    assert results[1]["chunk_id"] == "chunk_aaa"


def test_tie_breaker_3_better_combined_rank_wins(mock_retrievers):
    """
    Tie-breaker 3: When RRF scores and best individual ranks are equal,
    the candidate with the better combined rank sum wins through retrieve().

    Mathematical construction:
    k=10, dense_weight=13.0, bm25_weight=24.0, candidate_pool_size=10
    Candidate 1 (chunk_zzz): Dense rank 1, BM25 rank 2
      RRF = 13/(10+1) + 24/(10+2) = 13/11 + 2 = 35/11 = 3.181818...
      best_rank = min(1, 2) = 1
      combined_rank = 1 + 2 = 3

    Candidate 2 (chunk_aaa): Dense rank 3, BM25 rank 1
      RRF = 13/(10+3) + 24/(10+1) = 1 + 24/11 = 35/11 = 3.181818...
      best_rank = min(3, 1) = 1
      combined_rank = 3 + 1 = 4

    Equality:
      RRF(1) == RRF(2) == 35/11
      best_rank(1) == best_rank(2) == 1
      combined_rank(1) = 3 < combined_rank(2) = 4

    Candidate 1 (chunk_zzz) has a lower combined rank sum (3 < 4), so it must
    be ranked first, despite chunk_aaa being lexicographically smaller.
    """
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_zzz", "chunk_other", "chunk_aaa"]],
        "documents": [["doc z", "doc other", "doc a"]],
        "metadatas": [[{"chunk_id": "chunk_zzz"}, {"chunk_id": "chunk_other"}, {"chunk_id": "chunk_aaa"}]],
        "distances": [[0.1, 0.2, 0.3]],
    }
    mock_bm25.search.return_value = [
        {"rank": 1, "chunk_id": "chunk_aaa", "score": 20.0, "document": Document(page_content="doc a", metadata={"chunk_id": "chunk_aaa"})},
        {"rank": 2, "chunk_id": "chunk_zzz", "score": 15.0, "document": Document(page_content="doc z", metadata={"chunk_id": "chunk_zzz"})},
    ]

    retriever = HybridRRFRetriever(
        mock_col, mock_embedder, mock_bm25,
        rrf_k=10,
        candidate_pool_size=10,
        dense_weight=13.0,
        bm25_weight=24.0,
        verify_corpus=False
    )

    results = retriever.retrieve("test combined rank tie-breaking", top_k=2)

    # Both must have identical RRF score to 6 decimal places
    assert results[0]["rrf_score"] == results[1]["rrf_score"] == round(35.0 / 11.0, 6)
    # Both must have identical best rank (1)
    assert results[0]["dense_rank"] == 1 or results[0]["bm25_rank"] == 1
    assert results[1]["dense_rank"] == 1 or results[1]["bm25_rank"] == 1

    # Candidate 1 (chunk_zzz, combined_rank=3) must win over Candidate 2 (chunk_aaa, combined_rank=4)
    assert results[0]["chunk_id"] == "chunk_zzz"
    assert results[1]["chunk_id"] == "chunk_aaa"


def test_tie_breaker_4_lexicographical_chunk_id(mock_retrievers):
    """
    Tie-breaker 4: When RRF scores, best ranks, and combined ranks are all equal,
    lexicographically smaller chunk_id wins deterministically.
    """
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers

    # Candidate 1: Dense 1, BM25 missing -> RRF = 1/61, best_rank=1, combined=1+21=22
    # Candidate 2: Dense missing, BM25 1 -> RRF = 1/61, best_rank=1, combined=21+1=22
    mock_col.query.return_value = {
        "ids": [["chunk_002_bbb"]],
        "documents": [["doc b"]],
        "metadatas": [[{"chunk_id": "chunk_002_bbb"}]],
        "distances": [[0.1]],
    }
    mock_bm25.search.return_value = [
        {"rank": 1, "chunk_id": "chunk_001_aaa", "score": 10.0, "document": Document(page_content="doc a", metadata={"chunk_id": "chunk_001_aaa"})},
    ]

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)
    results = retriever.retrieve("symmetric tie query", top_k=2)

    assert results[0]["rrf_score"] == results[1]["rrf_score"]
    assert results[0]["chunk_id"] == "chunk_001_aaa"
    assert results[1]["chunk_id"] == "chunk_002_bbb"


def test_repeated_runs_return_identical_ordering(mock_retrievers):
    """Verifies that multiple repeated retrieval invocations yield identical results."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_001", "chunk_002"]],
        "documents": [[docs[0].page_content, docs[1].page_content]],
        "metadatas": [[docs[0].metadata, docs[1].metadata]],
        "distances": [[0.2, 0.2]],
    }
    mock_bm25.search.return_value = [
        {"rank": 1, "chunk_id": "chunk_002", "score": 5.0, "document": docs[1]},
        {"rank": 2, "chunk_id": "chunk_001", "score": 5.0, "document": docs[0]},
    ]

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)

    first_run = retriever.retrieve("deterministic check", top_k=2)
    for _ in range(5):
        subsequent_run = retriever.retrieve("deterministic check", top_k=2)
        assert [r["chunk_id"] for r in first_run] == [r["chunk_id"] for r in subsequent_run]
        assert [r["rrf_score"] for r in first_run] == [r["rrf_score"] for r in subsequent_run]


# ---------------------------------------------------------------------------
# Test Category 4: Strict Input & Parameter Validation
# ---------------------------------------------------------------------------

def test_query_validation(mock_retrievers):
    """Rejects non-string queries and empty/whitespace queries."""
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers
    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)

    for invalid_query in [None, 123, True, ["query"], {"q": "text"}]:
        with pytest.raises(TypeError, match="Query must be a string"):
            retriever.retrieve(invalid_query)

    for empty_query in ["", "   ", "\n\t"]:
        with pytest.raises(ValueError, match="Query text cannot be empty or whitespace-only"):
            retriever.retrieve(empty_query)


def test_top_k_validation(mock_retrievers):
    """Rejects invalid top_k: booleans, floats, non-positive numbers, strings."""
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers
    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)

    for b in [True, False]:
        with pytest.raises(TypeError, match="must be an integer, got bool"):
            retriever.retrieve("valid query", top_k=b)

    for invalid_val in [0, -1, -10]:
        with pytest.raises(ValueError, match="must be a positive integer"):
            retriever.retrieve("valid query", top_k=invalid_val)

    for non_int in [1.5, "5", [5], None]:
        with pytest.raises(TypeError, match="must be an integer"):
            retriever.retrieve("valid query", top_k=non_int)


def test_constructor_parameter_validation(mock_retrievers):
    """Validates rrf_k, candidate_pool_size, weights, rejecting booleans, NaN, and inf."""
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers

    for bad_k in [True, False, 0, -5, 1.5, "60"]:
        with pytest.raises((TypeError, ValueError)):
            HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, rrf_k=bad_k, verify_corpus=False)

    for bad_pool in [True, False, 0, -20, 20.5, "20"]:
        with pytest.raises((TypeError, ValueError)):
            HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, candidate_pool_size=bad_pool, verify_corpus=False)

    for bad_weight in [True, False]:
        with pytest.raises(TypeError, match="must be a float or int, got bool"):
            HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, dense_weight=bad_weight, verify_corpus=False)

    for non_finite in [float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError, match="must be a finite number"):
            HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, dense_weight=non_finite, verify_corpus=False)

    for negative in [-0.1, -10.0]:
        with pytest.raises(ValueError, match="must be non-negative"):
            HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, bm25_weight=negative, verify_corpus=False)


def test_both_weights_zero_rejected(mock_retrievers):
    """Rejects configurations where both weights are zero."""
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers
    with pytest.raises(ValueError, match="At least one retriever weight must be strictly positive"):
        HybridRRFRetriever(
            mock_col, mock_embedder, mock_bm25,
            dense_weight=0.0, bm25_weight=0.0,
            verify_corpus=False
        )


# ---------------------------------------------------------------------------
# Test Category 5: Fail-Fast Error Handling on Retriever Crashes
# ---------------------------------------------------------------------------

def test_dense_embedder_failure_raises_clean_error(mock_retrievers):
    """Verifies that an unhandled dense embedder exception raises RetrieverExecutionError."""
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers
    mock_embedder.embed_query.side_effect = RuntimeError("CUDA OOM or embedding model crash")

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)
    with pytest.raises(RetrieverExecutionError, match="Underlying dense retriever failed"):
        retriever.retrieve("heart attack", top_k=5)


def test_chroma_query_failure_raises_clean_error(mock_retrievers):
    """Verifies that an unhandled Chroma query exception raises RetrieverExecutionError."""
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers
    mock_col.query.side_effect = Exception("Chroma SQLite connection lost")

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)
    with pytest.raises(RetrieverExecutionError, match="Underlying dense retriever failed"):
        retriever.retrieve("heart attack", top_k=5)


def test_bm25_search_failure_raises_clean_error(mock_retrievers):
    """Verifies that an unhandled BM25 search exception raises RetrieverExecutionError."""
    mock_col, mock_embedder, mock_bm25, _ = mock_retrievers
    mock_col.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    mock_bm25.search.side_effect = RuntimeError("BM25 internal tokenizer memory error")

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)
    with pytest.raises(RetrieverExecutionError, match="Underlying BM25 retriever failed"):
        retriever.retrieve("heart attack", top_k=5)


# ---------------------------------------------------------------------------
# Test Category 6: Corpus Consistency Verification
# ---------------------------------------------------------------------------

def test_corpus_consistency_success(mock_retrievers):
    """Verifies that identical matching indexes pass verification."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers
    chunk_ids = [d.metadata["chunk_id"] for d in docs]

    mock_bm25.corpus_fingerprint = "match_fp_1234"
    mock_bm25.chunk_ids = list(chunk_ids)

    mock_col.get.return_value = {
        "ids": list(chunk_ids),
        "documents": [d.page_content for d in docs],
        "metadatas": [dict(d.metadata) for d in docs],
    }

    with patch("src.rag.hybrid_retriever.compute_corpus_fingerprint", return_value="match_fp_1234"):
        fp = verify_corpus_consistency(mock_col, mock_bm25)
        assert fp == "match_fp_1234"


def test_corpus_consistency_fingerprint_mismatch(mock_retrievers):
    """Verifies that differing corpus fingerprints raise CorpusInconsistencyError."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers
    chunk_ids = [d.metadata["chunk_id"] for d in docs]

    mock_bm25.corpus_fingerprint = "bm25_fingerprint_abc"
    mock_bm25.chunk_ids = list(chunk_ids)

    mock_col.get.return_value = {
        "ids": list(chunk_ids),
        "documents": [d.page_content for d in docs],
        "metadatas": [dict(d.metadata) for d in docs],
    }

    with patch("src.rag.hybrid_retriever.compute_corpus_fingerprint", return_value="chroma_fingerprint_xyz"):
        with pytest.raises(CorpusInconsistencyError, match="Corpus fingerprint mismatch"):
            verify_corpus_consistency(mock_col, mock_bm25)


def test_corpus_consistency_chunk_id_set_mismatch(mock_retrievers):
    """Verifies that chunk ID set differences raise CorpusInconsistencyError with sample IDs."""
    mock_col, _, mock_bm25, docs = mock_retrievers

    mock_bm25.corpus_fingerprint = "fp"
    mock_bm25.chunk_ids = ["chunk_001", "chunk_bm25_unique"]

    mock_col.get.return_value = {
        "ids": ["chunk_001", "chunk_chroma_unique"],
        "documents": [docs[0].page_content, docs[1].page_content],
        "metadatas": [{"chunk_id": "chunk_001"}, {"chunk_id": "chunk_chroma_unique"}],
    }

    with pytest.raises(CorpusInconsistencyError, match="Chunk ID set mismatch between BM25 and Chroma"):
        verify_corpus_consistency(mock_col, mock_bm25)


def test_corpus_consistency_duplicate_ids_bm25(mock_retrievers):
    """Verifies that duplicate chunk IDs in BM25 raise CorpusInconsistencyError."""
    mock_col, _, mock_bm25, _ = mock_retrievers

    mock_bm25.corpus_fingerprint = "fp"
    mock_bm25.chunk_ids = ["chunk_001", "chunk_001"]

    with pytest.raises(CorpusInconsistencyError, match="Duplicate chunk IDs found in BM25 index"):
        verify_corpus_consistency(mock_col, mock_bm25)


def test_corpus_consistency_duplicate_ids_chroma(mock_retrievers):
    """Verifies that duplicate record IDs in Chroma raise CorpusInconsistencyError."""
    mock_col, _, mock_bm25, docs = mock_retrievers

    mock_bm25.corpus_fingerprint = "fp"
    mock_bm25.chunk_ids = ["chunk_001", "chunk_002"]

    mock_col.get.return_value = {
        "ids": ["chunk_001", "chunk_001"],
        "documents": [docs[0].page_content, docs[0].page_content],
        "metadatas": [{"chunk_id": "chunk_001"}, {"chunk_id": "chunk_001"}],
    }

    with pytest.raises(CorpusInconsistencyError, match="Duplicate chunk IDs found in Chroma collection"):
        verify_corpus_consistency(mock_col, mock_bm25)


def test_corpus_consistency_empty_or_missing_chunk_id_bm25(mock_retrievers):
    """Verifies that empty chunk IDs in BM25 raise CorpusInconsistencyError."""
    mock_col, _, mock_bm25, _ = mock_retrievers

    mock_bm25.corpus_fingerprint = "fp"
    mock_bm25.chunk_ids = ["chunk_001", ""]

    with pytest.raises(CorpusInconsistencyError, match="contains empty or missing chunk IDs"):
        verify_corpus_consistency(mock_col, mock_bm25)


def test_corpus_consistency_missing_chunk_id_metadata_chroma(mock_retrievers):
    """Verifies that missing chunk_id key in Chroma metadata raises CorpusInconsistencyError."""
    mock_col, _, mock_bm25, docs = mock_retrievers

    mock_bm25.corpus_fingerprint = "fp"
    mock_bm25.chunk_ids = ["chunk_001"]

    mock_col.get.return_value = {
        "ids": ["chunk_001"],
        "documents": [docs[0].page_content],
        "metadatas": [{"topic": "Heart Attack"}],  # missing 'chunk_id' key
    }

    with pytest.raises(CorpusInconsistencyError, match="missing required 'chunk_id' in metadata"):
        verify_corpus_consistency(mock_col, mock_bm25)


def test_corpus_consistency_empty_chunk_id_metadata_chroma(mock_retrievers):
    """Verifies that empty string chunk_id in Chroma metadata raises CorpusInconsistencyError."""
    mock_col, _, mock_bm25, docs = mock_retrievers

    mock_bm25.corpus_fingerprint = "fp"
    mock_bm25.chunk_ids = ["chunk_001"]

    mock_col.get.return_value = {
        "ids": ["chunk_001"],
        "documents": [docs[0].page_content],
        "metadatas": [{"chunk_id": ""}],  # empty chunk_id string
    }

    with pytest.raises(CorpusInconsistencyError, match="missing required 'chunk_id' in metadata"):
        verify_corpus_consistency(mock_col, mock_bm25)


def test_corpus_consistency_empty_record_id_chroma(mock_retrievers):
    """Verifies that empty record ID in Chroma raises CorpusInconsistencyError."""
    mock_col, _, mock_bm25, docs = mock_retrievers

    mock_bm25.corpus_fingerprint = "fp"
    mock_bm25.chunk_ids = ["chunk_001"]

    mock_col.get.return_value = {
        "ids": [""],  # empty record ID
        "documents": [docs[0].page_content],
        "metadatas": [{"chunk_id": "chunk_001"}],
    }

    with pytest.raises(CorpusInconsistencyError, match="empty record ID"):
        verify_corpus_consistency(mock_col, mock_bm25)


def test_corpus_consistency_record_id_metadata_mismatch(mock_retrievers):
    """Verifies that Chroma record ID mismatching metadata chunk_id raises CorpusInconsistencyError."""
    mock_col, _, mock_bm25, docs = mock_retrievers

    mock_bm25.corpus_fingerprint = "fp"
    mock_bm25.chunk_ids = ["chunk_001"]

    mock_col.get.return_value = {
        "ids": ["chunk_001"],
        "documents": [docs[0].page_content],
        "metadatas": [{"chunk_id": "different_chunk_id"}],
    }

    with pytest.raises(CorpusInconsistencyError, match="Chroma record ID mismatch"):
        verify_corpus_consistency(mock_col, mock_bm25)


def test_corpus_consistency_empty_chroma_collection(mock_retrievers):
    """Verifies that an empty Chroma collection raises CorpusInconsistencyError."""
    mock_col, _, mock_bm25, _ = mock_retrievers

    mock_bm25.corpus_fingerprint = "fp"
    mock_bm25.chunk_ids = ["chunk_001"]

    mock_col.get.return_value = {
        "ids": [],
        "documents": [],
        "metadatas": [],
    }

    with pytest.raises(CorpusInconsistencyError, match="Chroma collection contains 0 records"):
        verify_corpus_consistency(mock_col, mock_bm25)


# ---------------------------------------------------------------------------
# Test Category 7: Return Structure & Document Metadata Enrichment
# ---------------------------------------------------------------------------

def test_return_structure_and_document_metadata_preservation(mock_retrievers):
    """Verifies complete return dictionary and LangChain Document enrichment."""
    mock_col, mock_embedder, mock_bm25, docs = mock_retrievers

    mock_col.query.return_value = {
        "ids": [["chunk_001", "chunk_002"]],
        "documents": [[docs[0].page_content, docs[1].page_content]],
        "metadatas": [[dict(docs[0].metadata), dict(docs[1].metadata)]],
        "distances": [[0.1, 0.3]],
    }
    mock_bm25.search.return_value = [
        {"rank": 1, "chunk_id": "chunk_002", "score": 15.0, "document": docs[1]},
        {"rank": 2, "chunk_id": "chunk_001", "score": 10.0, "document": docs[0]},
    ]

    retriever = HybridRRFRetriever(mock_col, mock_embedder, mock_bm25, verify_corpus=False)

    # Test retrieve() structure
    results = retriever.retrieve("heart attack and stroke", top_k=2)
    assert len(results) == 2

    for expected_rank, item in enumerate(results, start=1):
        assert item["rank"] == expected_rank
        assert isinstance(item["chunk_id"], str)
        assert isinstance(item["rrf_score"], float)
        assert isinstance(item["document"], Document)
        # Check enriched metadata on Document
        meta = item["document"].metadata
        assert meta["chunk_id"] == item["chunk_id"]
        assert meta["rrf_score"] == item["rrf_score"]
        assert meta["dense_rank"] == item["dense_rank"]
        assert meta["bm25_rank"] == item["bm25_rank"]
        # Check original metadata preserved
        assert "source_id" in meta
        assert "topic" in meta

    # Test get_documents() structure
    doc_results = retriever.get_documents("heart attack and stroke", top_k=2)
    assert len(doc_results) == 2
    assert all(isinstance(d, Document) for d in doc_results)
    assert doc_results[0].metadata["chunk_id"] == results[0]["chunk_id"]
    assert doc_results[1].metadata["chunk_id"] == results[1]["chunk_id"]
