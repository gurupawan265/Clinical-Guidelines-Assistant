"""
Comparative Retrieval Evaluation: BGE Dense vs BM25 Sparse vs Hybrid RRF (Phase 2.4 - Step 5).

Evaluates all three retrieval architectures across 56 queries on the identical
257-chunk clinical corpus (`clinical_guidelines_v2` & `data/bm25/bm25_index.pkl`):
  1. 28 Standard Clinical Queries (`tests/eval_embeddings.py`) -> Source Hit@1/3/5 & MRR@5
  2. 12 Verified Hard Clinical Queries (`tests/eval_hard_queries.py`) -> Chunk Hit@1/3/5 & MRR@5
  3. 16 Out-of-Domain (OOD) Queries (`scripts/audit_retrieval_and_thresholds.py`) -> Observational audit only

Timing Protocol:
  - Excludes model loading, Chroma connection, BM25 loading, corpus verification,
    and dataset validation.
  - 3 unmeasured warm-up queries per retriever (1 standard, 1 hard, 1 OOD).
  - 5 timed repetitions per query (280 timed calls per retriever) using `time.perf_counter()`.
  - Hybrid RRF uses configured candidate_pool_size=20 per backend before fusing to top_k=5,
    whereas standalone BGE and BM25 query top_k=5 directly.
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import chromadb
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.audit_retrieval_and_thresholds import IRRELEVANT_QUERIES
from src.config import (
    BGE_MODEL_NAME,
    HYBRID_BM25_WEIGHT,
    HYBRID_CANDIDATE_POOL_SIZE,
    HYBRID_DENSE_WEIGHT,
    RRF_K_CONSTANT,
)
from src.rag.bge_embeddings import BGEEmbeddings, get_bge_embedding_function
from src.rag.bm25_retriever import (
    CHROMA_DB_DIR,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_COLLECTION_NAME,
    BM25Retriever,
)
from src.rag.hybrid_retriever import HybridRRFRetriever
from tests.eval_embeddings import EVAL_QUERIES
from tests.eval_hard_queries import (
    HARD_CLINICAL_EVAL_QUERIES,
    verify_dataset_against_index,
)

# Suppress third-party verbose loggers during benchmark timing
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)

RETRIEVER_KEYS = ("bge_dense", "bm25_sparse", "hybrid_rrf")
RETRIEVER_LABELS = {
    "bge_dense": "BGE Dense",
    "bm25_sparse": "BM25 Sparse",
    "hybrid_rrf": "Hybrid RRF",
}

MEASURED_REPS = 5
DEFAULT_TOP_K = 5


# ---------------------------------------------------------------------------
# Initialization & Read-Only Verification
# ---------------------------------------------------------------------------

def init_retrievers_readonly() -> Dict[str, Any]:
    """
    Initializes Chroma read-only collection, BGE embedder, persisted BM25 index,
    and HybridRRFRetriever without modifying or rebuilding any index.
    Validates corpus fingerprint consistency and hard-query dataset integrity.
    """
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    existing_collections = [c.name for c in client.list_collections()]
    if DEFAULT_COLLECTION_NAME not in existing_collections:
        raise RuntimeError(
            f"Required collection '{DEFAULT_COLLECTION_NAME}' not found in '{CHROMA_DB_DIR}'. "
            "Refusing to create or rebuild automatically."
        )

    bge_col = client.get_collection(name=DEFAULT_COLLECTION_NAME)
    bge_embedder = get_bge_embedding_function(device="cpu")

    # Strictly use .load() so missing files fail cleanly instead of triggering a rebuild
    bm25_retriever = BM25Retriever.load(filepath=DEFAULT_BM25_INDEX_PATH)

    hybrid_retriever = HybridRRFRetriever(
        bge_collection=bge_col,
        bge_embedder=bge_embedder,
        bm25_retriever=bm25_retriever,
        rrf_k=RRF_K_CONSTANT,
        candidate_pool_size=HYBRID_CANDIDATE_POOL_SIZE,
        dense_weight=HYBRID_DENSE_WEIGHT,
        bm25_weight=HYBRID_BM25_WEIGHT,
        verify_corpus=True,
    )

    hard_validation = verify_dataset_against_index(
        documents=bm25_retriever.documents,
        queries=HARD_CLINICAL_EVAL_QUERIES,
        raise_on_error=True,
    )

    return {
        "bge_col": bge_col,
        "bge_embedder": bge_embedder,
        "bm25_retriever": bm25_retriever,
        "hybrid_retriever": hybrid_retriever,
        "corpus_size": len(bm25_retriever.documents),
        "corpus_fingerprint": hybrid_retriever.corpus_fingerprint,
        "hard_validation": hard_validation,
    }


# ---------------------------------------------------------------------------
# Raw Retrieval Runners & Result Normalization (Normalization Excluded from Timing)
# ---------------------------------------------------------------------------

def _normalize_bge_results(raw_res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalizes Chroma query() output into a uniform list of ranked dicts."""
    ids = raw_res.get("ids", [[]])[0] if raw_res and raw_res.get("ids") else []
    metas = raw_res.get("metadatas", [[]])[0] if raw_res and raw_res.get("metadatas") else []
    dists = raw_res.get("distances", [[]])[0] if raw_res and raw_res.get("distances") else []

    normalized: List[Dict[str, Any]] = []
    for idx, rec_id in enumerate(ids):
        meta = dict(metas[idx] or {}) if idx < len(metas) else {}
        dist = float(dists[idx]) if idx < len(dists) else 1.0
        sim = round(1.0 - dist, 4)
        chunk_id = meta.get("chunk_id") or rec_id
        normalized.append({
            "rank": idx + 1,
            "chunk_id": chunk_id,
            "source_id": meta.get("source_id", ""),
            "section_path": meta.get("section_path", ""),
            "score": sim,
            "dense_similarity": sim,
            "bm25_score": None,
            "dense_rank": idx + 1,
            "bm25_rank": None,
        })
    return normalized


def _normalize_bm25_results(raw_res: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalizes BM25Retriever.search() output into a uniform list of ranked dicts."""
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_res):
        meta = dict(item["document"].metadata or {})
        score = float(item["score"])
        normalized.append({
            "rank": item.get("rank", idx + 1),
            "chunk_id": item["chunk_id"],
            "source_id": meta.get("source_id", ""),
            "section_path": meta.get("section_path", ""),
            "score": score,
            "dense_similarity": None,
            "bm25_score": score,
            "dense_rank": None,
            "bm25_rank": item.get("rank", idx + 1),
        })
    return normalized


def _normalize_hybrid_results(raw_res: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalizes HybridRRFRetriever.retrieve() output into a uniform list of ranked dicts."""
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_res):
        meta = dict(item["document"].metadata or {})
        normalized.append({
            "rank": item.get("rank", idx + 1),
            "chunk_id": item["chunk_id"],
            "source_id": meta.get("source_id", ""),
            "section_path": meta.get("section_path", ""),
            "score": float(item["rrf_score"]),
            "dense_similarity": item.get("dense_similarity"),
            "bm25_score": item.get("bm25_score"),
            "dense_rank": item.get("dense_rank"),
            "bm25_rank": item.get("bm25_rank"),
        })
    return normalized


def build_retriever_runners(env: Dict[str, Any], top_k: int) -> Dict[str, Tuple[Callable[[str], Any], Callable[[Any], List[Dict[str, Any]]]]]:
    """
    Returns raw timed callables and post-timing normalizers for each retriever.
    Raw callables contain zero logging, normalization, or metric computation.
    """
    bge_embedder: BGEEmbeddings = env["bge_embedder"]
    bge_col = env["bge_col"]
    bm25_retriever: BM25Retriever = env["bm25_retriever"]
    hybrid_retriever: HybridRRFRetriever = env["hybrid_retriever"]

    def run_bge(query_text: str) -> Dict[str, Any]:
        q_vec = bge_embedder.embed_query(query_text)
        return bge_col.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

    def run_bm25(query_text: str) -> List[Dict[str, Any]]:
        return bm25_retriever.search(query_text, top_k=top_k)

    def run_hybrid(query_text: str) -> List[Dict[str, Any]]:
        return hybrid_retriever.retrieve(query_text, top_k=top_k)

    return {
        "bge_dense": (run_bge, _normalize_bge_results),
        "bm25_sparse": (run_bm25, _normalize_bm25_results),
        "hybrid_rrf": (run_hybrid, _normalize_hybrid_results),
    }


def build_unified_query_list() -> List[Dict[str, Any]]:
    """Assembles the 56 queries (28 standard + 12 hard + 16 OOD) with group tags."""
    if len(EVAL_QUERIES) != 28:
        raise ValueError(f"Expected 28 standard queries, got {len(EVAL_QUERIES)}")
    if len(HARD_CLINICAL_EVAL_QUERIES) != 12:
        raise ValueError(f"Expected 12 hard queries, got {len(HARD_CLINICAL_EVAL_QUERIES)}")
    if len(IRRELEVANT_QUERIES) != 16:
        raise ValueError(f"Expected 16 OOD queries, got {len(IRRELEVANT_QUERIES)}")

    unified: List[Dict[str, Any]] = []
    for q in EVAL_QUERIES:
        unified.append({"group": "standard", "data": q})
    for q in HARD_CLINICAL_EVAL_QUERIES:
        unified.append({"group": "hard", "data": q})
    for q in IRRELEVANT_QUERIES:
        unified.append({"group": "ood", "data": q})
    return unified


def run_benchmark(
    env: Dict[str, Any],
    top_k: int = DEFAULT_TOP_K,
    repetitions: int = MEASURED_REPS,
) -> Dict[str, Any]:
    """
    Executes the full warm-up and 5-repetition timed benchmark across all 56 queries
    for each of the three retrievers.
    """
    runners = build_retriever_runners(env, top_k=top_k)
    unified_queries = build_unified_query_list()

    # 3 representative warm-up queries: 1 standard, 1 hard, 1 OOD
    warmup_queries = [
        EVAL_QUERIES[0]["query"],
        HARD_CLINICAL_EVAL_QUERIES[0]["query"],
        IRRELEVANT_QUERIES[0]["query"],
    ]

    raw_records: Dict[str, List[Dict[str, Any]]] = {}

    for key in RETRIEVER_KEYS:
        raw_fn, normalize_fn = runners[key]

        # Unmeasured warm-up runs
        for wq in warmup_queries:
            _ = raw_fn(wq)

        # Timed phase: store raw outputs & latencies only; normalize outside timing loop
        timed_entries: List[Tuple[str, Dict[str, Any], List[float], List[Any]]] = []
        for entry in unified_queries:
            group = entry["group"]
            q_data = entry["data"]
            q_text = q_data["query"]

            rep_latencies: List[float] = []
            rep_raw_outputs: List[Any] = []
            for _ in range(repetitions):
                t0 = time.perf_counter()
                out = raw_fn(q_text)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                rep_latencies.append(lat_ms)
                rep_raw_outputs.append(out)

            timed_entries.append((group, q_data, rep_latencies, rep_raw_outputs))

        # Post-timing normalization & determinism verification
        retriever_records: List[Dict[str, Any]] = []
        for group, q_data, rep_latencies, rep_raw_outputs in timed_entries:
            rep_normalized = [normalize_fn(raw_out) for raw_out in rep_raw_outputs]
            rep_chunk_lists = [[item["chunk_id"] for item in norm] for norm in rep_normalized]
            is_deterministic = all(clist == rep_chunk_lists[0] for clist in rep_chunk_lists[1:])

            retriever_records.append({
                "group": group,
                "id": q_data["id"],
                "query": q_data["query"],
                "metadata": q_data,
                "latencies_ms": rep_latencies,
                "results": rep_normalized[0],
                "is_deterministic": is_deterministic,
                "rep_chunk_lists": rep_chunk_lists,
            })

        raw_records[key] = retriever_records

    return {
        "warmup_queries_count": len(warmup_queries),
        "repetitions": repetitions,
        "top_k": top_k,
        "total_queries": len(unified_queries),
        "records": raw_records,
    }


# ---------------------------------------------------------------------------
# Metric Computation (Standard, Hard, OOD, Latency, Determinism)
# ---------------------------------------------------------------------------

def _first_match_rank(items: List[Dict[str, Any]], predicate: Callable[[Dict[str, Any]], bool]) -> int:
    """Returns the 1-based rank of the first matching item, or 0 if not present."""
    for idx, item in enumerate(items, start=1):
        if predicate(item):
            return idx
    return 0


def _compute_rank_summary(ranks: List[int]) -> Dict[str, Any]:
    """Computes Hit@1, Hit@3, Hit@5 (percentages) and MRR@5 from 1-based ranks (0 = miss)."""
    n = len(ranks)
    if n == 0:
        return {"count": 0, "hit_1": 0.0, "hit_3": 0.0, "hit_5": 0.0, "mrr_5": 0.0}

    h1 = sum(1 for r in ranks if r == 1) / n * 100.0
    h3 = sum(1 for r in ranks if 0 < r <= 3) / n * 100.0
    h5 = sum(1 for r in ranks if 0 < r <= 5) / n * 100.0
    mrr5 = float(np.mean([(1.0 / r) if 0 < r <= 5 else 0.0 for r in ranks]))

    return {
        "count": n,
        "hits_1_count": sum(1 for r in ranks if r == 1),
        "hits_3_count": sum(1 for r in ranks if 0 < r <= 3),
        "hits_5_count": sum(1 for r in ranks if 0 < r <= 5),
        "hit_1": round(h1, 2),
        "hit_3": round(h3, 2),
        "hit_5": round(h5, 2),
        "mrr_5": round(mrr5, 4),
    }


def compute_standard_metrics(records_by_retriever: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Evaluates Source Hit@1/3/5 and Source MRR@5 across the 28 standard clinical queries."""
    summary: Dict[str, Any] = {}
    per_query: Dict[str, List[Dict[str, Any]]] = {}

    for key in RETRIEVER_KEYS:
        std_recs = [r for r in records_by_retriever[key] if r["group"] == "standard"]
        ranks: List[int] = []
        q_rows: List[Dict[str, Any]] = []

        for rec in std_recs:
            target_src = rec["metadata"]["target_source"]
            items = rec["results"]
            src_rank = _first_match_rank(items, lambda x: x["source_id"] == target_src)
            ranks.append(src_rank)
            top1 = items[0] if items else {}
            q_rows.append({
                "id": rec["id"],
                "domain": rec["metadata"]["domain"],
                "query": rec["query"],
                "target_source": target_src,
                "source_rank": src_rank,
                "top1_source": top1.get("source_id", ""),
                "top1_chunk_id": top1.get("chunk_id", ""),
                "top1_section": top1.get("section_path", ""),
                "top1_score": top1.get("score"),
            })

        summary[key] = _compute_rank_summary(ranks)
        per_query[key] = q_rows

    return {"summary": summary, "per_query": per_query}


def compute_hard_metrics(records_by_retriever: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """
    Evaluates Chunk Hit@1/3/5, Chunk MRR@5, Source Hit@1/3/5, and per-category breakdown
    across the 12 verified hard clinical queries.
    """
    summary: Dict[str, Any] = {}
    per_query: Dict[str, List[Dict[str, Any]]] = {}
    per_category: Dict[str, Dict[str, Any]] = {}

    for key in RETRIEVER_KEYS:
        hard_recs = [r for r in records_by_retriever[key] if r["group"] == "hard"]
        chunk_ranks: List[int] = []
        source_ranks: List[int] = []
        q_rows: List[Dict[str, Any]] = []
        cat_buckets: Dict[str, List[int]] = {}

        for rec in hard_recs:
            meta = rec["metadata"]
            exp_src = meta["expected_source_id"]
            exp_chunks = set(meta["expected_chunk_ids"])
            cat = meta["category"]
            items = rec["results"]

            c_rank = _first_match_rank(items, lambda x: x["chunk_id"] in exp_chunks)
            s_rank = _first_match_rank(items, lambda x: x["source_id"] == exp_src)

            chunk_ranks.append(c_rank)
            source_ranks.append(s_rank)
            cat_buckets.setdefault(cat, []).append(c_rank)

            top1 = items[0] if items else {}
            q_rows.append({
                "id": rec["id"],
                "category": cat,
                "query": rec["query"],
                "expected_source_id": exp_src,
                "expected_chunk_ids": meta["expected_chunk_ids"],
                "chunk_rank": c_rank,
                "source_rank": s_rank,
                "top1_chunk_id": top1.get("chunk_id", ""),
                "top1_source": top1.get("source_id", ""),
                "top1_score": top1.get("score"),
            })

        chunk_stats = _compute_rank_summary(chunk_ranks)
        source_stats = _compute_rank_summary(source_ranks)
        summary[key] = {
            "chunk": chunk_stats,
            "source": source_stats,
        }
        per_query[key] = q_rows
        per_category[key] = {
            cat: _compute_rank_summary(c_ranks)
            for cat, c_ranks in sorted(cat_buckets.items())
        }

    return {
        "summary": summary,
        "per_query": per_query,
        "per_category": per_category,
    }


def _score_distribution(values: List[float]) -> Dict[str, Any]:
    """Computes min, max, mean, and median for observational OOD score reporting."""
    if not values:
        return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0}
    arr = np.array(values, dtype=float)
    return {
        "count": len(values),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
    }


def compute_ood_observations(records_by_retriever: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """
    Collects purely observational retrieval behavior across the 16 OOD queries.
    Does not compute Hit@K, MRR, precision, or recall.
    """
    ood_by_ret: Dict[str, List[Dict[str, Any]]] = {
        key: [r for r in records_by_retriever[key] if r["group"] == "ood"]
        for key in RETRIEVER_KEYS
    }

    score_distributions: Dict[str, Dict[str, Any]] = {}
    for key in RETRIEVER_KEYS:
        top1_scores = [r["results"][0]["score"] for r in ood_by_ret[key] if r["results"]]
        score_distributions[key] = _score_distribution(top1_scores)

    bm25_zero_top1_count = sum(
        1 for r in ood_by_ret["bm25_sparse"]
        if r["results"] and r["results"][0]["score"] == 0.0
    )
    hybrid_zero_bm25_top1_count = sum(
        1 for r in ood_by_ret["hybrid_rrf"]
        if r["results"] and r["results"][0]["bm25_score"] == 0.0
    )
    hybrid_missing_bm25_top1_count = sum(
        1 for r in ood_by_ret["hybrid_rrf"]
        if r["results"] and r["results"][0]["bm25_score"] is None
    )

    per_query_rows: List[Dict[str, Any]] = []
    agree_bge_bm25 = 0
    agree_bge_hybrid = 0
    agree_bm25_hybrid = 0
    agree_all_three = 0

    n_ood = len(ood_by_ret["bge_dense"])
    for idx in range(n_ood):
        bge_r = ood_by_ret["bge_dense"][idx]
        bm25_r = ood_by_ret["bm25_sparse"][idx]
        hyb_r = ood_by_ret["hybrid_rrf"][idx]

        bge_top1 = bge_r["results"][0] if bge_r["results"] else {}
        bm25_top1 = bm25_r["results"][0] if bm25_r["results"] else {}
        hyb_top1 = hyb_r["results"][0] if hyb_r["results"] else {}

        bge_src = bge_top1.get("source_id", "")
        bm25_src = bm25_top1.get("source_id", "")
        hyb_src = hyb_top1.get("source_id", "")

        if bge_src and bge_src == bm25_src:
            agree_bge_bm25 += 1
        if bge_src and bge_src == hyb_src:
            agree_bge_hybrid += 1
        if bm25_src and bm25_src == hyb_src:
            agree_bm25_hybrid += 1
        if bge_src and bge_src == bm25_src == hyb_src:
            agree_all_three += 1

        per_query_rows.append({
            "id": bge_r["id"],
            "category": bge_r["metadata"]["category"],
            "query": bge_r["query"],
            "bge_top1_source": bge_src,
            "bge_top1_chunk_id": bge_top1.get("chunk_id", ""),
            "bge_top1_similarity": bge_top1.get("score"),
            "bm25_top1_source": bm25_src,
            "bm25_top1_chunk_id": bm25_top1.get("chunk_id", ""),
            "bm25_top1_score": bm25_top1.get("score"),
            "hybrid_top1_source": hyb_src,
            "hybrid_top1_chunk_id": hyb_top1.get("chunk_id", ""),
            "hybrid_top1_rrf_score": hyb_top1.get("score"),
            "hybrid_top1_dense_similarity": hyb_top1.get("dense_similarity"),
            "hybrid_top1_bm25_score": hyb_top1.get("bm25_score"),
            "hybrid_top1_dense_rank": hyb_top1.get("dense_rank"),
            "hybrid_top1_bm25_rank": hyb_top1.get("bm25_rank"),
        })

    return {
        "total_queries": n_ood,
        "score_distributions": score_distributions,
        "bm25_zero_top1_count": bm25_zero_top1_count,
        "hybrid_top1_with_zero_bm25_score_count": hybrid_zero_bm25_top1_count,
        "hybrid_top1_with_missing_bm25_count": hybrid_missing_bm25_top1_count,
        "top1_source_agreement": {
            "bge_vs_bm25": agree_bge_bm25,
            "bge_vs_hybrid": agree_bge_hybrid,
            "bm25_vs_hybrid": agree_bm25_hybrid,
            "all_three": agree_all_three,
        },
        "per_query": per_query_rows,
    }


def _latency_stats(latencies_ms: List[float]) -> Dict[str, Any]:
    """Computes mean, median, P95, and sample std dev (ddof=1) over timed runs."""
    arr = np.array(latencies_ms, dtype=float)
    n = len(arr)
    if n == 0:
        return {"calls": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "std_ms": 0.0}
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {
        "calls": n,
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "std_ms": round(std_val, 3),
    }


def compute_latency_metrics(records_by_retriever: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Computes overall and per-dataset latency statistics (280 total calls/retriever)."""
    result: Dict[str, Any] = {}
    for key in RETRIEVER_KEYS:
        recs = records_by_retriever[key]
        all_lats = [lat for r in recs for lat in r["latencies_ms"]]
        std_lats = [lat for r in recs if r["group"] == "standard" for lat in r["latencies_ms"]]
        hard_lats = [lat for r in recs if r["group"] == "hard" for lat in r["latencies_ms"]]
        ood_lats = [lat for r in recs if r["group"] == "ood" for lat in r["latencies_ms"]]
        result[key] = {
            "overall": _latency_stats(all_lats),
            "standard": _latency_stats(std_lats),
            "hard": _latency_stats(hard_lats),
            "ood": _latency_stats(ood_lats),
        }
    return result


def compute_determinism_metrics(records_by_retriever: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Checks ranked chunk_id list equality across the 5 repetitions for all 56 queries."""
    result: Dict[str, Any] = {}
    for key in RETRIEVER_KEYS:
        recs = records_by_retriever[key]
        det_count = sum(1 for r in recs if r["is_deterministic"])
        inconsistent_ids = [r["id"] for r in recs if not r["is_deterministic"]]
        result[key] = {
            "total_queries": len(recs),
            "deterministic_queries": det_count,
            "inconsistent_queries": len(inconsistent_ids),
            "inconsistent_query_ids": inconsistent_ids,
        }
    return result


def _compare_pair_ranks(rank_a: int, rank_b: int) -> str:
    """Returns 'win' if rank_a is strictly better than rank_b (with 0 treated as miss)."""
    if rank_a == rank_b:
        return "tie"
    if rank_a == 0:
        return "loss"
    if rank_b == 0:
        return "win"
    return "win" if rank_a < rank_b else "loss"


def compute_complementarity_analysis(
    std_metrics: Dict[str, Any],
    hard_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Computes head-to-head rank wins/ties/losses and lists query-level disagreements."""
    def summarize_suite(rows_by_ret: Dict[str, List[Dict[str, Any]]], rank_field: str) -> Dict[str, Any]:
        vs_bge = {"win": 0, "tie": 0, "loss": 0}
        vs_bm25 = {"win": 0, "tie": 0, "loss": 0}
        notable_cases: List[Dict[str, Any]] = []

        for bge_r, bm25_r, hyb_r in zip(
            rows_by_ret["bge_dense"],
            rows_by_ret["bm25_sparse"],
            rows_by_ret["hybrid_rrf"],
        ):
            r_bge = bge_r[rank_field]
            r_bm25 = bm25_r[rank_field]
            r_hyb = hyb_r[rank_field]

            vs_bge[_compare_pair_ranks(r_hyb, r_bge)] += 1
            vs_bm25[_compare_pair_ranks(r_hyb, r_bm25)] += 1

            if len({r_bge, r_bm25, r_hyb}) > 1:
                notable_cases.append({
                    "id": hyb_r["id"],
                    "query": hyb_r["query"],
                    "bge_rank": r_bge,
                    "bm25_rank": r_bm25,
                    "hybrid_rank": r_hyb,
                    "bge_top1_source": bge_r["top1_source"],
                    "bm25_top1_source": bm25_r["top1_source"],
                    "hybrid_top1_source": hyb_r["top1_source"],
                })

        return {
            "hybrid_vs_bge": vs_bge,
            "hybrid_vs_bm25": vs_bm25,
            "disagreement_count": len(notable_cases),
            "disagreements": notable_cases,
        }

    return {
        "standard_source_rank": summarize_suite(std_metrics["per_query"], "source_rank"),
        "hard_chunk_rank": summarize_suite(hard_metrics["per_query"], "chunk_rank"),
    }


# ---------------------------------------------------------------------------
# Report Formatting
# ---------------------------------------------------------------------------

def _fmt_rank(rank: int) -> str:
    return f"Rank {rank}" if rank > 0 else "MISS"


def print_comparative_report(report: Dict[str, Any]) -> None:
    """Prints all sections (A through G) of the comparative evaluation report."""
    cfg = report["config"]
    std = report["standard_queries"]["summary"]
    hard = report["hard_queries"]["summary"]
    hard_per_q = report["hard_queries"]["per_query"]
    hard_per_cat = report["hard_queries"]["per_category"]
    ood = report["ood_audit"]
    lat = report["latency"]
    comp = report["complementarity"]
    det = report["determinism"]

    sep = "=" * 92
    subsep = "-" * 92

    print("\n" + sep)
    print("  PHASE 2.4 STEP 5 — COMPARATIVE RETRIEVAL EVALUATION (BGE vs BM25 vs HYBRID RRF)")
    print(sep)

    # Section A
    print("\n[A] CONFIGURATION & CORPUS INTEGRITY")
    print(subsep)
    print(f"Chroma Collection       : {cfg['collection_name']}")
    print(f"Embedding Model         : {cfg['embedding_model']} (device={cfg['device']})")
    print(f"BM25 Index Path         : {cfg['bm25_index_path']}")
    print(f"Corpus Size             : {cfg['corpus_size']} chunks")
    print(f"Corpus SHA-256          : {cfg['corpus_fingerprint']}")
    print(f"Hard Dataset Validation : {cfg['hard_queries_validated']} / 12 PASS (all_valid={cfg['hard_validation_passed']})")
    print(
        f"Hybrid RRF Settings     : k={cfg['rrf_k']}, candidate_pool_size={cfg['candidate_pool_size']}, "
        f"dense_weight={cfg['dense_weight']}, bm25_weight={cfg['bm25_weight']}"
    )
    print(
        f"Evaluation Queries      : {cfg['total_queries']} total "
        f"(28 standard + 12 hard + 16 OOD), top_k={cfg['top_k']}"
    )
    print(
        f"Timing Protocol         : {cfg['warmup_queries_per_retriever']} warm-up calls/retriever + "
        f"{cfg['measured_repetitions']} timed reps/query ({cfg['measured_calls_per_retriever']} timed calls/retriever)."
    )
    print(
        "Fairness Note           : Standalone BGE and BM25 retrieve top_k=5 directly; Hybrid RRF retrieves "
        f"up to {cfg['candidate_pool_size']} candidates from each backend before fusing to top_k={cfg['top_k']}."
    )

    # Section B
    print("\n[B] STANDARD CLINICAL QUERY COMPARISON (28 Queries — Exact Target Source Match)")
    print(subsep)
    print(f"{'Metric':<28} | {'BGE Dense':>16} | {'BM25 Sparse':>16} | {'Hybrid RRF':>16}")
    print(subsep)
    for label, field, suffix in (
        ("Source Hit@1", "hit_1", "%"),
        ("Source Hit@3", "hit_3", "%"),
        ("Source Hit@5", "hit_5", "%"),
        ("Source MRR@5", "mrr_5", ""),
    ):
        bge_v = f"{std['bge_dense'][field]:.2f}{suffix}" if suffix else f"{std['bge_dense'][field]:.4f}"
        bm25_v = f"{std['bm25_sparse'][field]:.2f}{suffix}" if suffix else f"{std['bm25_sparse'][field]:.4f}"
        hyb_v = f"{std['hybrid_rrf'][field]:.2f}{suffix}" if suffix else f"{std['hybrid_rrf'][field]:.4f}"
        print(f"{label:<28} | {bge_v:>16} | {bm25_v:>16} | {hyb_v:>16}")

    # Section C
    print("\n[C] HARD CLINICAL QUERY COMPARISON (12 Verified Queries — Chunk & Source Match)")
    print(subsep)
    print(f"{'Metric':<28} | {'BGE Dense':>16} | {'BM25 Sparse':>16} | {'Hybrid RRF':>16}")
    print(subsep)
    for label, level, field, suffix in (
        ("Chunk Hit@1", "chunk", "hit_1", "%"),
        ("Chunk Hit@3", "chunk", "hit_3", "%"),
        ("Chunk Hit@5", "chunk", "hit_5", "%"),
        ("Chunk MRR@5", "chunk", "mrr_5", ""),
        ("Source Hit@1", "source", "hit_1", "%"),
        ("Source Hit@5", "source", "hit_5", "%"),
    ):
        b_d = hard["bge_dense"][level][field]
        m_d = hard["bm25_sparse"][level][field]
        h_d = hard["hybrid_rrf"][level][field]
        b_s = f"{b_d:.2f}{suffix}" if suffix else f"{b_d:.4f}"
        m_s = f"{m_d:.2f}{suffix}" if suffix else f"{m_d:.4f}"
        h_s = f"{h_d:.2f}{suffix}" if suffix else f"{h_d:.4f}"
        print(f"{label:<28} | {b_s:>16} | {m_s:>16} | {h_s:>16}")

    print("\nHard Queries — Per-Category Chunk MRR@5 & Hit@1 / Hit@5 Breakdown:")
    print(f"{'Category':<28} | {'BGE (H1/H5/MRR)':>18} | {'BM25 (H1/H5/MRR)':>18} | {'Hybrid (H1/H5/MRR)':>18}")
    print(subsep)
    for cat in sorted(hard_per_cat["bge_dense"].keys()):
        b_c = hard_per_cat["bge_dense"][cat]
        m_c = hard_per_cat["bm25_sparse"][cat]
        h_c = hard_per_cat["hybrid_rrf"][cat]
        b_txt = f"{b_c['hit_1']:.0f}%/{b_c['hit_5']:.0f}%/{b_c['mrr_5']:.3f}"
        m_txt = f"{m_c['hit_1']:.0f}%/{m_c['hit_5']:.0f}%/{m_c['mrr_5']:.3f}"
        h_txt = f"{h_c['hit_1']:.0f}%/{h_c['hit_5']:.0f}%/{h_c['mrr_5']:.3f}"
        print(f"{cat:<28} | {b_txt:>18} | {m_txt:>18} | {h_txt:>18}")

    print("\nHard Queries — Per-Query Chunk Rank & Source Rank:")
    print(f"{'ID':<10} | {'Category':<26} | {'BGE (Chk/Src)':>14} | {'BM25 (Chk/Src)':>14} | {'Hybrid (Chk/Src)':>16}")
    print(subsep)
    for b_q, m_q, h_q in zip(
        hard_per_q["bge_dense"],
        hard_per_q["bm25_sparse"],
        hard_per_q["hybrid_rrf"],
    ):
        b_pair = f"{_fmt_rank(b_q['chunk_rank'])}/{_fmt_rank(b_q['source_rank'])}"
        m_pair = f"{_fmt_rank(m_q['chunk_rank'])}/{_fmt_rank(m_q['source_rank'])}"
        h_pair = f"{_fmt_rank(h_q['chunk_rank'])}/{_fmt_rank(h_q['source_rank'])}"
        print(f"{h_q['id']:<10} | {h_q['category']:<26} | {b_pair:>14} | {m_pair:>14} | {h_pair:>16}")

    # Section D
    print("\n[D] OUT-OF-DOMAIN OBSERVATIONAL AUDIT (16 OOD Queries — No Relevance Labels)")
    print(subsep)
    print(f"{'Retriever':<16} | {'Score Metric':<18} | {'Min':>10} | {'Max':>10} | {'Mean':>10} | {'Median':>10}")
    print(subsep)
    for key, metric_name in (
        ("bge_dense", "Cosine Sim"),
        ("bm25_sparse", "BM25 Score"),
        ("hybrid_rrf", "RRF Score"),
    ):
        dist = ood["score_distributions"][key]
        print(
            f"{RETRIEVER_LABELS[key]:<16} | {metric_name:<18} | "
            f"{dist['min']:>10.4f} | {dist['max']:>10.4f} | {dist['mean']:>10.4f} | {dist['median']:>10.4f}"
        )

    agr = ood["top1_source_agreement"]
    print(f"\nBM25 Top-1 Zero-Score Count               : {ood['bm25_zero_top1_count']} / {ood['total_queries']}")
    print(f"Hybrid Top-1 with Underlying bm25_score=0 : {ood['hybrid_top1_with_zero_bm25_score_count']} / {ood['total_queries']}")
    print(f"Hybrid Top-1 Missing from BM25 Pool       : {ood['hybrid_top1_with_missing_bm25_count']} / {ood['total_queries']}")
    print(
        f"Top-1 Source Agreement                    : BGE=BM25: {agr['bge_vs_bm25']}/16 | "
        f"BGE=Hybrid: {agr['bge_vs_hybrid']}/16 | BM25=Hybrid: {agr['bm25_vs_hybrid']}/16 | All 3: {agr['all_three']}/16"
    )
    print(
        "Important Note: BM25 returns top_k chunks sorted lexicographically by chunk_id even when all scores are 0.0. "
        "Hybrid RRF therefore assigns rank-based RRF credit (bm25_weight/(k+rank)) to zero-score BM25 candidates. "
        "RRF scores are ordinal ranking signals, NOT calibrated relevance probabilities or OOD rejection gates."
    )

    print("\nOOD Per-Query Top-1 Retrievals:")
    print(f"{'ID':<7} | {'BGE Top-1 (Sim)':<30} | {'BM25 Top-1 (Score)':<30} | {'Hybrid Top-1 (RRF / DenseSim / BM25)':<40}")
    print("-" * 116)
    for row in ood["per_query"]:
        bge_sim_s = "N/A" if row["bge_top1_similarity"] is None else f"{row['bge_top1_similarity']:.3f}"
        bm25_sc_s = "N/A" if row["bm25_top1_score"] is None else f"{row['bm25_top1_score']:.2f}"
        hyb_rrf_s = "N/A" if row["hybrid_top1_rrf_score"] is None else f"{row['hybrid_top1_rrf_score']:.4f}"
        bge_txt = f"{row['bge_top1_source'][:20]} ({bge_sim_s})"
        bm25_txt = f"{row['bm25_top1_source'][:20]} ({bm25_sc_s})"
        hyb_bm25_s = "None" if row["hybrid_top1_bm25_score"] is None else f"{row['hybrid_top1_bm25_score']:.2f}"
        hyb_den_s = "None" if row["hybrid_top1_dense_similarity"] is None else f"{row['hybrid_top1_dense_similarity']:.3f}"
        hyb_txt = f"{row['hybrid_top1_source'][:18]} ({hyb_rrf_s}/{hyb_den_s}/{hyb_bm25_s})"
        print(f"{row['id']:<7} | {bge_txt:<30} | {bm25_txt:<30} | {hyb_txt:<40}")

    # Section E
    print("\n[E] LATENCY BENCHMARK (ms — Excludes Model/Index Load & Verification)")
    print(subsep)
    print(f"{'Group / Retriever':<32} | {'Calls':>6} | {'Mean (ms)':>10} | {'Median':>10} | {'P95':>10} | {'Std Dev':>10}")
    print(subsep)
    for grp_name, grp_label in (
        ("overall", "Overall (56q x 5)"),
        ("standard", "Standard (28q x 5)"),
        ("hard", "Hard (12q x 5)"),
        ("ood", "OOD (16q x 5)"),
    ):
        for key in RETRIEVER_KEYS:
            s = lat[key][grp_name]
            label = f"{grp_label} - {RETRIEVER_LABELS[key]}"
            print(
                f"{label:<32} | {s['calls']:>6} | {s['mean_ms']:>10.3f} | "
                f"{s['median_ms']:>10.3f} | {s['p95_ms']:>10.3f} | {s['std_ms']:>10.3f}"
            )
        print(subsep)

    # Section F
    print("\n[F] HEAD-TO-HEAD DISAGREEMENT & COMPLEMENTARITY ANALYSIS")
    print(subsep)
    std_c = comp["standard_source_rank"]
    hard_c = comp["hard_chunk_rank"]
    print(
        f"Standard Queries (Source Rank): Hybrid vs BGE -> "
        f"Win={std_c['hybrid_vs_bge']['win']}, Tie={std_c['hybrid_vs_bge']['tie']}, Loss={std_c['hybrid_vs_bge']['loss']} | "
        f"Hybrid vs BM25 -> Win={std_c['hybrid_vs_bm25']['win']}, Tie={std_c['hybrid_vs_bm25']['tie']}, Loss={std_c['hybrid_vs_bm25']['loss']}"
    )
    print(
        f"Hard Queries (Chunk Rank)     : Hybrid vs BGE -> "
        f"Win={hard_c['hybrid_vs_bge']['win']}, Tie={hard_c['hybrid_vs_bge']['tie']}, Loss={hard_c['hybrid_vs_bge']['loss']} | "
        f"Hybrid vs BM25 -> Win={hard_c['hybrid_vs_bm25']['win']}, Tie={hard_c['hybrid_vs_bm25']['tie']}, Loss={hard_c['hybrid_vs_bm25']['loss']}"
    )

    print(f"\nStandard Query Disagreements ({std_c['disagreement_count']} queries):")
    for d in std_c["disagreements"]:
        print(
            f"  [{d['id']}] BGE={_fmt_rank(d['bge_rank'])} ({d['bge_top1_source']}) | "
            f"BM25={_fmt_rank(d['bm25_rank'])} ({d['bm25_top1_source']}) | "
            f"Hybrid={_fmt_rank(d['hybrid_rank'])} ({d['hybrid_top1_source']})"
        )

    print(f"\nHard Query Disagreements ({hard_c['disagreement_count']} queries):")
    for d in hard_c["disagreements"]:
        print(
            f"  [{d['id']}] BGE={_fmt_rank(d['bge_rank'])} ({d['bge_top1_source']}) | "
            f"BM25={_fmt_rank(d['bm25_rank'])} ({d['bm25_top1_source']}) | "
            f"Hybrid={_fmt_rank(d['hybrid_rank'])} ({d['hybrid_top1_source']})"
        )

    # Section G
    print("\n[G] DETERMINISM RESULTS (5 Repetitions x 56 Queries)")
    print(subsep)
    print(f"{'Retriever':<16} | {'Total':>6} | {'Deterministic':>14} | {'Inconsistent':>13} | {'Inconsistent IDs'}")
    print(subsep)
    for key in RETRIEVER_KEYS:
        d = det[key]
        bad_ids = ", ".join(d["inconsistent_query_ids"]) if d["inconsistent_query_ids"] else "None"
        print(
            f"{RETRIEVER_LABELS[key]:<16} | {d['total_queries']:>6} | "
            f"{d['deterministic_queries']:>14} | {d['inconsistent_queries']:>13} | {bad_ids}"
        )
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def evaluate_all(top_k: int = DEFAULT_TOP_K, repetitions: int = MEASURED_REPS) -> Dict[str, Any]:
    """Orchestrates read-only initialization, benchmarking, and metric aggregation."""
    env = init_retrievers_readonly()
    bench = run_benchmark(env, top_k=top_k, repetitions=repetitions)
    recs = bench["records"]

    std_metrics = compute_standard_metrics(recs)
    hard_metrics = compute_hard_metrics(recs)
    ood_audit = compute_ood_observations(recs)
    latency_metrics = compute_latency_metrics(recs)
    determinism_metrics = compute_determinism_metrics(recs)
    complementarity = compute_complementarity_analysis(std_metrics, hard_metrics)

    return {
        "config": {
            "collection_name": DEFAULT_COLLECTION_NAME,
            "embedding_model": BGE_MODEL_NAME,
            "device": "cpu",
            "bm25_index_path": DEFAULT_BM25_INDEX_PATH,
            "corpus_size": env["corpus_size"],
            "corpus_fingerprint": env["corpus_fingerprint"],
            "hard_validation_passed": env["hard_validation"]["all_valid"],
            "hard_queries_validated": env["hard_validation"]["total_queries"],
            "rrf_k": RRF_K_CONSTANT,
            "candidate_pool_size": HYBRID_CANDIDATE_POOL_SIZE,
            "dense_weight": HYBRID_DENSE_WEIGHT,
            "bm25_weight": HYBRID_BM25_WEIGHT,
            "top_k": top_k,
            "total_queries": bench["total_queries"],
            "warmup_queries_per_retriever": bench["warmup_queries_count"],
            "measured_repetitions": repetitions,
            "measured_calls_per_retriever": bench["total_queries"] * repetitions,
        },
        "standard_queries": std_metrics,
        "hard_queries": hard_metrics,
        "ood_audit": ood_audit,
        "latency": latency_metrics,
        "complementarity": complementarity,
        "determinism": determinism_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Comparative retrieval evaluation: BGE Dense vs BM25 Sparse vs Hybrid RRF."
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional output path to save the full evaluation report as JSON.",
    )
    args = parser.parse_args()

    report = evaluate_all(top_k=DEFAULT_TOP_K, repetitions=MEASURED_REPS)
    print_comparative_report(report)

    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved evaluation report JSON to '{args.json_out}'.")


if __name__ == "__main__":
    main()
