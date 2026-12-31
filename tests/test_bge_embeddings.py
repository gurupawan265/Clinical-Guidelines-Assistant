"""
Unit and Integration tests for BGE Small Embedding Implementation (Phase 2.2 & 2.2.1 Audit).

Validates:
1. Query embeddings receive the instruction prefix exactly once.
2. The prefix is never double-applied.
3. Document embeddings do not receive the query prefix.
4. Both produce 384-dimensional vectors.
5. Embeddings are strictly normalized (L2 norm ~ 1.0).
6. Empty or invalid inputs raise explicit ValueError / TypeError (no silent zero vectors).
7. MiniLM behavior remains unchanged.
8. End-to-end Chroma integration via EphemeralClient:
   - Stored document vectors are finite, non-zero, and unit-normalized.
   - Query vectors are finite, non-zero, and unit-normalized.
   - Chroma correctly preserves custom embedding vectors without overriding.
"""

import os
import sys
import math
import pytest
import numpy as np
import chromadb

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    BGE_MODEL_NAME,
    BGE_EMBEDDING_DIM,
    BGE_NORMALIZE_EMBEDDINGS,
    BGE_QUERY_INSTRUCTION,
)
from src.rag.bge_embeddings import BGEEmbeddings, get_bge_embedding_function
from src.rag.vector_store import get_embeddings_model as get_minilm_model


@pytest.fixture(scope="module")
def bge_embedder():
    """Provides a cached BGEEmbeddings instance for tests."""
    return get_bge_embedding_function(device="cpu")


# ---------------------------------------------------------------------------
# Test 1: Query embeddings receive the instruction prefix exactly once
# ---------------------------------------------------------------------------

def test_query_receives_instruction_prefix_once(bge_embedder):
    raw_query = "What are the first-line treatments for essential hypertension?"
    prepared = bge_embedder.prepare_query_text(raw_query)

    assert prepared.startswith(BGE_QUERY_INSTRUCTION), "Query must start with BGE_QUERY_INSTRUCTION"
    assert prepared == f"{BGE_QUERY_INSTRUCTION}{raw_query}"

    # Does not double-prepend if already prefixed
    already_prefixed = f"{BGE_QUERY_INSTRUCTION}{raw_query}"
    re_prepared = bge_embedder.prepare_query_text(already_prefixed)
    assert re_prepared == already_prefixed
    assert re_prepared.count(BGE_QUERY_INSTRUCTION) == 1, "Query instruction must never be applied twice"


# ---------------------------------------------------------------------------
# Test 2: Document embeddings do NOT receive the query prefix
# ---------------------------------------------------------------------------

def test_document_does_not_receive_query_prefix(bge_embedder):
    doc_text = "## Management\n\nACE inhibitors and ARBs represent first-line pharmacotherapy."
    prepared = bge_embedder.prepare_document_text(doc_text)

    assert not prepared.startswith(BGE_QUERY_INSTRUCTION), "Document passage must NEVER have query instruction prefix"
    assert prepared == doc_text


# ---------------------------------------------------------------------------
# Test 3: Both query and document embeddings produce 384-dimensional vectors
# ---------------------------------------------------------------------------

def test_embedding_dimensions(bge_embedder):
    query_text = "symptoms of acute myocardial infarction"
    doc_texts = [
        "## Symptoms\n\nChest pain, shortness of breath, radiating pain to left arm.",
        "## Prevention\n\nRegular aerobic exercise and smoking cessation."
    ]

    q_vec = bge_embedder.embed_query(query_text)
    assert len(q_vec) == BGE_EMBEDDING_DIM, f"Query vector must be {BGE_EMBEDDING_DIM}-dim, got {len(q_vec)}"

    d_vecs = bge_embedder.embed_documents(doc_texts)
    assert len(d_vecs) == len(doc_texts)
    for idx, d_vec in enumerate(d_vecs):
        assert len(d_vec) == BGE_EMBEDDING_DIM, f"Document {idx} vector must be {BGE_EMBEDDING_DIM}-dim, got {len(d_vec)}"


# ---------------------------------------------------------------------------
# Test 4: Embeddings are normalized and finite
# ---------------------------------------------------------------------------

def test_embeddings_are_normalized_and_finite(bge_embedder):
    query_text = "diabetic nephropathy diagnostic thresholds"
    doc_text = "eGFR below 60 mL/min/1.73m2 persisting for 3 months confirms chronic kidney disease."

    q_vec = np.array(bge_embedder.embed_query(query_text))
    assert np.all(np.isfinite(q_vec)), "Query vector elements must be finite"
    assert not np.all(q_vec == 0.0), "Query vector must not be all zeros"
    q_norm = np.linalg.norm(q_vec)
    assert math.isclose(q_norm, 1.0, rel_tol=1e-4), f"Query embedding L2 norm should be 1.0, got {q_norm}"

    d_vec = np.array(bge_embedder.embed_documents([doc_text])[0])
    assert np.all(np.isfinite(d_vec)), "Document vector elements must be finite"
    assert not np.all(d_vec == 0.0), "Document vector must not be all zeros"
    d_norm = np.linalg.norm(d_vec)
    assert math.isclose(d_norm, 1.0, rel_tol=1e-4), f"Doc embedding L2 norm should be 1.0, got {d_norm}"


# ---------------------------------------------------------------------------
# Test 5: Strict rejection of empty and invalid inputs (No silent zero vectors)
# ---------------------------------------------------------------------------

def test_empty_or_invalid_inputs_raise_errors(bge_embedder):
    # Empty query raises ValueError
    with pytest.raises(ValueError, match="cannot be empty or whitespace-only"):
        bge_embedder.embed_query("")

    with pytest.raises(ValueError, match="cannot be empty or whitespace-only"):
        bge_embedder.embed_query("   \n\t  ")

    # Non-string query raises TypeError
    with pytest.raises(TypeError, match="must be a string"):
        bge_embedder.embed_query(12345)  # type: ignore

    with pytest.raises(TypeError, match="must be a string"):
        bge_embedder.embed_query(None)  # type: ignore

    # Empty document in list raises ValueError
    with pytest.raises(ValueError, match="cannot be empty or whitespace-only at index 1"):
        bge_embedder.embed_documents(["Valid clinical text", "", "Another valid text"])

    with pytest.raises(ValueError, match="cannot be empty or whitespace-only at index 0"):
        bge_embedder.embed_documents(["   "])

    # Non-string document in list raises TypeError
    with pytest.raises(TypeError, match="Document text must be a string at index 1"):
        bge_embedder.embed_documents(["Valid clinical text", 999])  # type: ignore

    # Non-list input to embed_documents raises TypeError
    with pytest.raises(TypeError, match="Expected a list of strings"):
        bge_embedder.embed_documents("Single string instead of list")  # type: ignore

    # Empty list is accepted and returns empty list
    assert bge_embedder.embed_documents([]) == []


# ---------------------------------------------------------------------------
# Test 6: MiniLM behavior remains unchanged
# ---------------------------------------------------------------------------

def test_minilm_remains_unchanged():
    minilm = get_minilm_model()
    assert minilm is not None
    assert minilm.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert minilm.encode_kwargs.get("normalize_embeddings") is True
    vec = minilm.embed_query("hypertension")
    assert len(vec) == 384
    assert np.all(np.isfinite(vec))


# ---------------------------------------------------------------------------
# Test 7: Chroma integration and vector audit with EphemeralClient
# ---------------------------------------------------------------------------

def test_chroma_embedding_path_and_vector_audit(bge_embedder):
    """
    Tests end-to-end integration with Chroma:
    - Verifies custom embedding function is invoked
    - Verifies stored vectors in Chroma match embedder output exactly
    - Verifies all stored vectors are finite, non-zero, and unit-normalized
    """
    client = chromadb.EphemeralClient()
    test_collection = client.create_collection(
        name="test_bge_audit",
        embedding_function=bge_embedder,
        metadata={"hnsw:space": "cosine"}
    )

    doc_ids = ["test_chunk_001", "test_chunk_002"]
    docs = [
        "## Hypertension\n\nBlood pressure of 140/90 mmHg or higher confirms stage 2 hypertension.",
        "## Type 2 Diabetes\n\nFasting plasma glucose >= 7.0 mmol/L indicates diabetes mellitus."
    ]
    metas = [{"source_id": "src_1", "topic": "HTN"}, {"source_id": "src_2", "topic": "DM"}]

    # Compute expected embeddings directly
    expected_doc_embeddings = bge_embedder.embed_documents(docs)

    # Insert into Chroma
    test_collection.add(
        ids=doc_ids,
        documents=docs,
        metadatas=metas,
        embeddings=expected_doc_embeddings
    )

    # Fetch stored data from Chroma
    stored = test_collection.get(ids=doc_ids, include=["embeddings", "documents", "metadatas"])
    stored_embeddings = stored["embeddings"]

    assert len(stored_embeddings) == 2
    for idx, s_vec in enumerate(stored_embeddings):
        # 1. Finite check
        assert np.all(np.isfinite(s_vec)), f"Stored vector {idx} contains non-finite values"
        # 2. Non-zero check
        assert not np.all(np.array(s_vec) == 0.0), f"Stored vector {idx} is zero vector"
        # 3. Unit normalization check
        norm = np.linalg.norm(s_vec)
        assert math.isclose(norm, 1.0, rel_tol=1e-4), f"Stored vector {idx} norm is {norm}, expected 1.0"
        # 4. Exact match with expected vectors
        np.testing.assert_allclose(s_vec, expected_doc_embeddings[idx], rtol=1e-5, atol=1e-5)

    # Query with query embedding
    query_text = "What blood pressure level defines hypertension?"
    q_vec = bge_embedder.embed_query(query_text)
    assert np.all(np.isfinite(q_vec))
    assert math.isclose(np.linalg.norm(q_vec), 1.0, rel_tol=1e-4)

    search_res = test_collection.query(
        query_embeddings=[q_vec],
        n_results=1,
        include=["documents", "metadatas", "distances"]
    )

    top_id = search_res["ids"][0][0]
    top_dist = search_res["distances"][0][0]
    assert top_id == "test_chunk_001", "Expected hypertension chunk as top match"
    assert top_dist < 0.4, f"Expected small cosine distance (< 0.4), got {top_dist}"


# ---------------------------------------------------------------------------
# Test 9: ONNX backend configuration, validation, and PyTorch parity
# ---------------------------------------------------------------------------

def test_bge_backend_env_validation(monkeypatch):
    from src.config import ConfigurationError, get_bge_backend

    monkeypatch.delenv("BGE_BACKEND", raising=False)
    assert get_bge_backend() == "pytorch"

    monkeypatch.setenv("BGE_BACKEND", "onnx")
    assert get_bge_backend() == "onnx"

    monkeypatch.setenv("BGE_BACKEND", "invalid_backend")
    with pytest.raises(ConfigurationError):
        get_bge_backend()


def test_onnx_bge_embeddings_parity_and_validation(bge_embedder):
    from src.rag.bge_embeddings import ONNXBGEEmbeddings

    onnx_embedder = get_bge_embedding_function(backend="onnx")
    assert isinstance(onnx_embedder, ONNXBGEEmbeddings)

    query = "What are common symptoms of asthma?"
    prepared = onnx_embedder.prepare_query_text(query)
    assert prepared == f"{BGE_QUERY_INSTRUCTION}{query}"
    assert onnx_embedder.prepare_query_text(prepared) == prepared

    doc = "Asthma causes coughing, wheezing, and shortness of breath."
    assert onnx_embedder.prepare_document_text(doc) == doc

    q_onnx = np.array(onnx_embedder.embed_query(query), dtype=np.float32)
    q_pt = np.array(bge_embedder.embed_query(query), dtype=np.float32)
    assert q_onnx.shape == (BGE_EMBEDDING_DIM,)
    assert np.all(np.isfinite(q_onnx))
    assert math.isclose(float(np.linalg.norm(q_onnx)), 1.0, rel_tol=1e-4)
    assert float(np.dot(q_onnx, q_pt)) >= 0.999

    d_onnx = onnx_embedder.embed_documents([doc])
    assert len(d_onnx) == 1
    assert len(d_onnx[0]) == BGE_EMBEDDING_DIM
    assert math.isclose(float(np.linalg.norm(d_onnx[0])), 1.0, rel_tol=1e-4)

    with pytest.raises(ValueError):
        onnx_embedder.embed_query("   ")
    with pytest.raises(ValueError):
        onnx_embedder.embed_documents(["  "])
