"""
Core Hybrid Retriever with Reciprocal Rank Fusion (RRF) for Healthcare Guidelines Assistant (Phase 2.4).

Combines:
- BGE Small dense retrieval (semantic vector search in Chroma).
- BM25 medical keyword retrieval (exact lexical term match with specialized tokenization).

Features:
- Pure Reciprocal Rank Fusion (RRF) rank aggregation.
- Configurable RRF smoothing constant (k) and candidate pool size.
- Configurable dense and sparse component weights.
- Retriever-neutral, deterministic 4-tuple tie-breaking:
    1. Higher RRF score (descending)
    2. Better best rank across retrievers (ascending: min(dense_rank, bm25_rank))
    3. Better combined rank; missing rank treated as candidate_pool_size + 1 (ascending)
    4. Lexicographically smaller chunk_id (ascending)
- Comprehensive corpus consistency verification via SHA-256 fingerprint and chunk ID set comparison.
- Strict numeric validation (rejecting booleans, NaN, infinity, and invalid values).
- Fail-fast exception handling (no silent fallbacks).
- Standalone class design without root logging side effects or heavy framework inheritance.
"""

import math
import logging
from typing import List, Dict, Any, Optional

import chromadb
from langchain_core.documents import Document

from src.config import (
    RRF_K_CONSTANT,
    HYBRID_CANDIDATE_POOL_SIZE,
    HYBRID_DENSE_WEIGHT,
    HYBRID_BM25_WEIGHT,
)
from src.rag.bge_embeddings import BGEEmbeddings, get_bge_embedding_function
from src.rag.bm25_retriever import (
    BM25Retriever,
    compute_corpus_fingerprint,
    CHROMA_DB_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_BM25_INDEX_PATH,
)

logger = logging.getLogger("hybrid_retriever")


class CorpusInconsistencyError(Exception):
    """Raised when dense and sparse indexes diverge or have inconsistent corpus fingerprints."""
    pass


class RetrieverExecutionError(Exception):
    """Raised when an underlying retriever encounters an unhandled runtime failure."""
    pass


def _validate_positive_integer(name: str, value: Any) -> int:
    """Validates that a value is a strictly positive integer, explicitly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Parameter '{name}' must be an integer, got {type(value).__name__} ({value!r})")
    if value <= 0:
        raise ValueError(f"Parameter '{name}' must be a positive integer (> 0), got {value}")
    return value


def _validate_weight(name: str, value: Any) -> float:
    """Validates that a retriever weight is a finite, non-negative number, explicitly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Weight '{name}' must be a float or int, got {type(value).__name__} ({value!r})")
    if not math.isfinite(value):
        raise ValueError(f"Weight '{name}' must be a finite number (got {value})")
    if value < 0:
        raise ValueError(f"Weight '{name}' must be non-negative (>= 0), got {value}")
    return float(value)


def verify_corpus_consistency(
    bge_collection: chromadb.Collection,
    bm25_retriever: BM25Retriever,
) -> str:
    """
    Verifies that the Chroma collection and BM25 index represent the exact same corpus.

    Checks:
    1. BM25 index exposes a valid non-empty corpus_fingerprint.
    2. Chroma collection contains non-empty records.
    3. Every Chroma record ID matches its metadata 'chunk_id'.
    4. No missing or duplicate chunk IDs exist in either index.
    5. Count parity between Chroma records and BM25 documents.
    6. Explicit chunk-ID set comparison (raises error with sample discrepancies if sets differ).
    7. Chroma's computed corpus fingerprint matches the BM25 index fingerprint.

    Raises:
        CorpusInconsistencyError: If any discrepancy or fingerprint mismatch is found.
    Returns:
        str: The verified SHA-256 fingerprint.
    """
    # 1. Verify BM25 fingerprint attribute
    bm25_fp = getattr(bm25_retriever, "corpus_fingerprint", None)
    if not bm25_fp or not isinstance(bm25_fp, str):
        raise CorpusInconsistencyError(
            "BM25 retriever instance does not have a valid 'corpus_fingerprint' attribute."
        )

    # 2. Check BM25 chunk IDs for duplicates or missing values
    bm25_chunk_ids = getattr(bm25_retriever, "chunk_ids", [])
    if not bm25_chunk_ids:
        raise CorpusInconsistencyError("BM25 retriever has no chunk IDs.")
    if any(not cid for cid in bm25_chunk_ids):
        raise CorpusInconsistencyError("BM25 retriever contains empty or missing chunk IDs.")
    if len(bm25_chunk_ids) != len(set(bm25_chunk_ids)):
        raise CorpusInconsistencyError(
            f"Duplicate chunk IDs found in BM25 index ({len(bm25_chunk_ids)} total vs {len(set(bm25_chunk_ids))} unique)."
        )

    # 3. Retrieve all Chroma records
    try:
        chroma_data = bge_collection.get(include=["metadatas", "documents"])
    except Exception as e:
        raise CorpusInconsistencyError(f"Failed to fetch records from Chroma collection for verification: {e}") from e

    chroma_ids = chroma_data.get("ids", [])
    chroma_metas = chroma_data.get("metadatas", [])
    chroma_docs = chroma_data.get("documents", [])

    if not chroma_ids:
        raise CorpusInconsistencyError("Chroma collection contains 0 records.")
    if len(chroma_ids) != len(chroma_metas) or len(chroma_ids) != len(chroma_docs):
        raise CorpusInconsistencyError("Chroma data length mismatch across ids, metadatas, and documents.")

    # 4. Check Chroma record IDs and metadata chunk_id agreement
    for idx, (rec_id, meta) in enumerate(zip(chroma_ids, chroma_metas)):
        if not rec_id:
            raise CorpusInconsistencyError(f"Chroma record at index {idx} has an empty record ID.")
        if not meta or not isinstance(meta, dict):
            raise CorpusInconsistencyError(f"Chroma record '{rec_id}' has missing or non-dict metadata.")
        meta_cid = meta.get("chunk_id")
        if not meta_cid:
            raise CorpusInconsistencyError(f"Chroma record '{rec_id}' is missing required 'chunk_id' in metadata.")
        if rec_id != meta_cid:
            raise CorpusInconsistencyError(
                f"Chroma record ID mismatch: record id '{rec_id}' != metadata chunk_id '{meta_cid}'."
            )

    if len(chroma_ids) != len(set(chroma_ids)):
        raise CorpusInconsistencyError(
            f"Duplicate chunk IDs found in Chroma collection ({len(chroma_ids)} total vs {len(set(chroma_ids))} unique)."
        )

    # 5. Check count parity
    if len(chroma_ids) != len(bm25_chunk_ids):
        raise CorpusInconsistencyError(
            f"Corpus size mismatch: Chroma has {len(chroma_ids)} chunks, but BM25 has {len(bm25_chunk_ids)} chunks."
        )

    # 6. Explicit chunk-ID set comparison
    bm25_id_set = set(bm25_chunk_ids)
    chroma_id_set = set(chroma_ids)
    if bm25_id_set != chroma_id_set:
        only_in_bm25 = sorted(list(bm25_id_set - chroma_id_set))
        only_in_chroma = sorted(list(chroma_id_set - bm25_id_set))
        sample_bm25 = only_in_bm25[:5]
        sample_chroma = only_in_chroma[:5]
        raise CorpusInconsistencyError(
            f"Chunk ID set mismatch between BM25 and Chroma! "
            f"BM25 unique: {len(bm25_id_set)}, Chroma unique: {len(chroma_id_set)}. "
            f"IDs only in BM25 (count={len(only_in_bm25)}, sample={sample_bm25}); "
            f"IDs only in Chroma (count={len(only_in_chroma)}, sample={sample_chroma})."
        )

    # 7. Compute Chroma corpus fingerprint using compute_corpus_fingerprint
    chroma_doc_objects = [
        Document(page_content=doc_text, metadata=dict(meta_dict))
        for doc_text, meta_dict in zip(chroma_docs, chroma_metas)
    ]
    chroma_fp = compute_corpus_fingerprint(chroma_doc_objects)

    if chroma_fp != bm25_fp:
        raise CorpusInconsistencyError(
            f"Corpus fingerprint mismatch! "
            f"Chroma ({chroma_fp[:12]}...) != BM25 ({bm25_fp[:12]}...). "
            f"Indexes were built from different corpus snapshots."
        )

    logger.info("Corpus consistency verified across Chroma and BM25 (%d chunks, fingerprint=%s[:8]).",
                len(chroma_ids), chroma_fp[:8])
    return chroma_fp


class HybridRRFRetriever:
    """
    Standalone Hybrid Retriever combining BGE dense retrieval and BM25 sparse retrieval
    using Reciprocal Rank Fusion (RRF).

    Invariants & Design Principles:
    - Pure ordinal rank fusion (RRF scores are relative ranking signals, not probabilities).
    - Retriever-neutral 4-tuple deterministic tie-breaking.
    - Full metadata and text preservation.
    - Fail-fast exception handling on underlying retriever crashes.
    - Zero index mutation or automatic rebuilding.
    """

    def __init__(
        self,
        bge_collection: chromadb.Collection,
        bge_embedder: BGEEmbeddings,
        bm25_retriever: BM25Retriever,
        rrf_k: int = RRF_K_CONSTANT,
        candidate_pool_size: int = HYBRID_CANDIDATE_POOL_SIZE,
        dense_weight: float = HYBRID_DENSE_WEIGHT,
        bm25_weight: float = HYBRID_BM25_WEIGHT,
        verify_corpus: bool = True,
    ):
        # 1. Parameter Validation with strict types
        self.rrf_k = _validate_positive_integer("rrf_k", rrf_k)
        self.candidate_pool_size = _validate_positive_integer("candidate_pool_size", candidate_pool_size)
        self.dense_weight = _validate_weight("dense_weight", dense_weight)
        self.bm25_weight = _validate_weight("bm25_weight", bm25_weight)

        if self.dense_weight == 0.0 and self.bm25_weight == 0.0:
            raise ValueError("At least one retriever weight must be strictly positive (both cannot be zero).")

        self.bge_col = bge_collection
        self.bge_embedder = bge_embedder
        self.bm25_retriever = bm25_retriever

        # 2. Corpus Consistency Verification
        self.corpus_fingerprint: Optional[str] = None
        if verify_corpus:
            self.corpus_fingerprint = verify_corpus_consistency(
                bge_collection=self.bge_col,
                bm25_retriever=self.bm25_retriever,
            )

    @classmethod
    def from_existing_indexes(
        cls,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        chroma_persist_dir: str = CHROMA_DB_DIR,
        bm25_index_path: str = DEFAULT_BM25_INDEX_PATH,
        rrf_k: int = RRF_K_CONSTANT,
        candidate_pool_size: int = HYBRID_CANDIDATE_POOL_SIZE,
        dense_weight: float = HYBRID_DENSE_WEIGHT,
        bm25_weight: float = HYBRID_BM25_WEIGHT,
        verify_corpus: bool = True,
        device: str = "cpu",
    ) -> "HybridRRFRetriever":
        """
        Factory method instantiating the HybridRRFRetriever from existing disk indexes.
        Does not mutate, write to, or rebuild any index.
        """
        logger.info("Connecting to Chroma collection '%s' at '%s'...", collection_name, chroma_persist_dir)
        client = chromadb.PersistentClient(path=chroma_persist_dir)
        col = client.get_collection(name=collection_name)

        logger.info("Initializing BGE embedding function on %s...", device)
        embedder = get_bge_embedding_function(device=device)

        logger.info("Loading persisted BM25 index from '%s'...", bm25_index_path)
        bm25 = BM25Retriever.load(filepath=bm25_index_path)

        return cls(
            bge_collection=col,
            bge_embedder=embedder,
            bm25_retriever=bm25,
            rrf_k=rrf_k,
            candidate_pool_size=candidate_pool_size,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            verify_corpus=verify_corpus,
        )

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Executes hybrid retrieval combining BGE dense retrieval and BM25 sparse retrieval.

        Args:
            query: User search query string (non-empty).
            top_k: Number of fused results to return (positive integer).

        Returns:
            List of dictionaries in fused rank order:
            [
                {
                    "rank": int,                 # 1-based final fused rank
                    "chunk_id": str,             # Unique chunk identifier
                    "rrf_score": float,          # Combined RRF score
                    "dense_rank": Optional[int], # 1-based rank in dense pool (None if missing)
                    "bm25_rank": Optional[int],  # 1-based rank in BM25 pool (None if missing)
                    "dense_similarity": Optional[float], # 1.0 - distance (None if missing)
                    "bm25_score": Optional[float],       # Raw BM25 score (None if missing)
                    "document": Document,        # LangChain Document with enriched metadata
                },
                ...
            ]

        Raises:
            TypeError: If query is not a string or top_k is not an integer.
            ValueError: If query is empty/whitespace or top_k <= 0.
            RetrieverExecutionError: If either underlying retriever crashes.
        """
        # 1. Input Validation
        if not isinstance(query, str):
            raise TypeError(f"Query must be a string, got {type(query).__name__}")
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query text cannot be empty or whitespace-only")
        valid_top_k = _validate_positive_integer("top_k", top_k)

        # 2. Dense Candidate Pool Retrieval
        try:
            query_vec = self.bge_embedder.embed_query(clean_query)
            dense_raw = self.bge_col.query(
                query_embeddings=[query_vec],
                n_results=self.candidate_pool_size,
                include=["documents", "metadatas", "distances"]
            )
        except Exception as e:
            logger.error("BGE dense retrieval failed: %s", e)
            raise RetrieverExecutionError(f"Underlying dense retriever failed: {e}") from e

        dense_pool: Dict[str, Dict[str, Any]] = {}
        if dense_raw and dense_raw.get("ids") and dense_raw["ids"][0]:
            raw_ids = dense_raw["ids"][0]
            raw_docs = dense_raw["documents"][0] if dense_raw.get("documents") else []
            raw_metas = dense_raw["metadatas"][0] if dense_raw.get("metadatas") else []
            raw_dists = dense_raw["distances"][0] if dense_raw.get("distances") else []

            for rank_idx, cid in enumerate(raw_ids, start=1):
                doc_text = raw_docs[rank_idx - 1] if rank_idx - 1 < len(raw_docs) else ""
                meta = raw_metas[rank_idx - 1] if rank_idx - 1 < len(raw_metas) else {}
                dist = raw_dists[rank_idx - 1] if rank_idx - 1 < len(raw_dists) else 0.0
                sim = round(1.0 - float(dist), 4)

                dense_pool[cid] = {
                    "rank": rank_idx,
                    "similarity": sim,
                    "doc_text": doc_text,
                    "metadata": dict(meta or {}),
                }

        # 3. BM25 Sparse Candidate Pool Retrieval
        try:
            bm25_raw = self.bm25_retriever.search(clean_query, top_k=self.candidate_pool_size)
        except Exception as e:
            logger.error("BM25 sparse retrieval failed: %s", e)
            raise RetrieverExecutionError(f"Underlying BM25 retriever failed: {e}") from e

        bm25_pool: Dict[str, Dict[str, Any]] = {}
        for item in bm25_raw:
            cid = item["chunk_id"]
            bm25_pool[cid] = {
                "rank": item["rank"],
                "score": float(item["score"]),
                "document": item["document"],
            }

        # 4. Handle Disjoint & Combined Candidates
        all_chunk_ids = set(dense_pool.keys()) | set(bm25_pool.keys())
        if not all_chunk_ids:
            return []

        missing_rank_penalty = self.candidate_pool_size + 1
        scored_candidates: List[Dict[str, Any]] = []

        for cid in all_chunk_ids:
            dense_info = dense_pool.get(cid)
            bm25_info = bm25_pool.get(cid)

            dense_rank = dense_info["rank"] if dense_info else None
            bm25_rank = bm25_info["rank"] if bm25_info else None
            dense_sim = dense_info["similarity"] if dense_info else None
            bm25_score = bm25_info["score"] if bm25_info else None

            # Calculate RRF score
            rrf_score = 0.0
            if dense_rank is not None:
                rrf_score += self.dense_weight * (1.0 / (self.rrf_k + dense_rank))
            if bm25_rank is not None:
                rrf_score += self.bm25_weight * (1.0 / (self.rrf_k + bm25_rank))

            # Tie-breaker 2: Best individual rank across retrievers (1 is best)
            active_ranks = [r for r in (dense_rank, bm25_rank) if r is not None]
            best_rank = min(active_ranks) if active_ranks else missing_rank_penalty

            # Tie-breaker 3: Combined rank sum (unretrieved is treated as candidate_pool_size + 1)
            eff_dense_rank = dense_rank if dense_rank is not None else missing_rank_penalty
            eff_bm25_rank = bm25_rank if bm25_rank is not None else missing_rank_penalty
            combined_rank = eff_dense_rank + eff_bm25_rank

            # Document content and metadata extraction
            if bm25_info:
                base_doc = bm25_info["document"]
                page_content = base_doc.page_content
                doc_meta = dict(base_doc.metadata)
            else:
                page_content = dense_info["doc_text"]
                doc_meta = dict(dense_info["metadata"])

            # Enrich metadata with hybrid fusion details
            doc_meta.update({
                "chunk_id": cid,
                "rrf_score": round(rrf_score, 6),
                "dense_rank": dense_rank,
                "bm25_rank": bm25_rank,
                "dense_similarity": dense_sim,
                "bm25_score": bm25_score,
            })

            enriched_doc = Document(page_content=page_content, metadata=doc_meta)

            scored_candidates.append({
                "chunk_id": cid,
                "rrf_score": rrf_score,
                "best_rank": best_rank,
                "combined_rank": combined_rank,
                "dense_rank": dense_rank,
                "bm25_rank": bm25_rank,
                "dense_similarity": dense_sim,
                "bm25_score": bm25_score,
                "document": enriched_doc,
            })

        # 5. Deterministic 4-Tuple Sorting:
        #    1. Higher RRF score (descending -> -rrf_score)
        #    2. Better best rank (ascending -> best_rank)
        #    3. Better combined rank (ascending -> combined_rank)
        #    4. Lexicographically smaller chunk_id (ascending -> chunk_id)
        scored_candidates.sort(
            key=lambda item: (
                -item["rrf_score"],
                item["best_rank"],
                item["combined_rank"],
                item["chunk_id"],
            )
        )

        # 6. Format Return Structure
        top_candidates = scored_candidates[:valid_top_k]
        results: List[Dict[str, Any]] = []

        for final_rank, item in enumerate(top_candidates, start=1):
            results.append({
                "rank": final_rank,
                "chunk_id": item["chunk_id"],
                "rrf_score": round(float(item["rrf_score"]), 6),
                "dense_rank": item["dense_rank"],
                "bm25_rank": item["bm25_rank"],
                "dense_similarity": item["dense_similarity"],
                "bm25_score": item["bm25_score"],
                "document": item["document"],
            })

        return results

    def get_documents(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Returns the top-K fused LangChain Document objects with enriched metadata.

        Args:
            query: User search query string.
            top_k: Number of documents to return.

        Returns:
            List of Document objects in fused rank order.
        """
        results = self.retrieve(query=query, top_k=top_k)
        return [res["document"] for res in results]
