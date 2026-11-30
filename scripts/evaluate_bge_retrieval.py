"""
Standalone Retrieval Evaluation Script for BGE Small Dense Index (Phase 2.2).

Evaluates the new `clinical_guidelines_v2` Chroma collection using the 28 curated
clinical evaluation queries established in Phase 2.1.1 across all 8 health domains.

Metrics Evaluated:
- Hit Rate@1, Hit Rate@3, Hit Rate@5: Target source chunk retrieved in top-k
- MRR@5 (Mean Reciprocal Rank): 1 / rank of first relevant chunk
- Topic Hit Rate@5: Target topic matched in top-5
- Average Query Latency: Time to embed and search top-5 in milliseconds
- Cosine Similarity Distribution: Min, max, and average similarity of top-1 hits
- Domain-by-Domain Performance Breakdown
"""

import os
import sys
import time
import logging
from typing import List, Dict, Any, Tuple

import chromadb
import numpy as np

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    BGE_MODEL_NAME,
    BGE_EMBEDDING_DIM,
    BGE_QUERY_INSTRUCTION,
)
from src.rag.bge_embeddings import get_bge_embedding_function
from tests.eval_embeddings import EVAL_QUERIES

logger = logging.getLogger("eval_bge_retrieval")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s: %(message)s")

CHROMA_DB_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
COLLECTION_NAME_V2 = "clinical_guidelines_v2"


def evaluate_bge_dense_retrieval(top_k: int = 5) -> Dict[str, Any]:
    """
    Executes retrieval against `clinical_guidelines_v2` for all 28 evaluation queries.
    """
    logger.info("Connecting to Chroma DB at '%s'...", CHROMA_DB_DIR)
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

    # Verify collection exists
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME_V2 not in existing:
        raise RuntimeError(f"Collection '{COLLECTION_NAME_V2}' does not exist. Run scripts/build_bge_index.py first.")

    collection = client.get_collection(name=COLLECTION_NAME_V2)
    meta = collection.metadata or {}
    logger.info("Connected to collection '%s' (Records: %d, Meta: %s)",
                COLLECTION_NAME_V2, collection.count(), meta)

    embedder = get_bge_embedding_function(device="cpu")

    query_results: List[Dict[str, Any]] = []
    latencies: List[float] = []

    domain_stats: Dict[str, Dict[str, Any]] = {}

    for q in EVAL_QUERIES:
        qid = q["id"]
        domain = q["domain"]
        query_text = q["query"]
        target_source = q["target_source"]
        target_topic = q["target_topic"]

        if domain not in domain_stats:
            domain_stats[domain] = {
                "total": 0,
                "hit_1": 0,
                "hit_3": 0,
                "hit_5": 0,
                "mrr_sum": 0.0,
                "latencies": []
            }
        domain_stats[domain]["total"] += 1

        t0 = time.perf_counter()
        # Embed query using BGEEmbeddings (applies BGE_QUERY_INSTRUCTION)
        query_vec = embedder.embed_query(query_text)

        # Query Chroma
        search_res = collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)
        domain_stats[domain]["latencies"].append(latency_ms)

        retrieved_ids = search_res["ids"][0] if search_res["ids"] else []
        retrieved_metas = search_res["metadatas"][0] if search_res["metadatas"] else []
        retrieved_distances = search_res["distances"][0] if search_res["distances"] else []

        # Find first rank of relevant source
        rank_source = 0
        rank_topic = 0
        top1_similarity = 0.0
        if retrieved_distances:
            # Cosine distance in Chroma: d = 1 - cos_sim -> cos_sim = 1 - d
            top1_similarity = 1.0 - retrieved_distances[0]

        for r_idx, r_meta in enumerate(retrieved_metas):
            r_sid = (r_meta or {}).get("source_id", "")
            r_top = (r_meta or {}).get("topic", "")

            if r_sid == target_source and rank_source == 0:
                rank_source = r_idx + 1

            if r_top.lower() == target_topic.lower() and rank_topic == 0:
                rank_topic = r_idx + 1

        is_hit_1 = (rank_source == 1)
        is_hit_3 = (0 < rank_source <= 3)
        is_hit_5 = (0 < rank_source <= 5)
        mrr = (1.0 / rank_source) if rank_source > 0 else 0.0

        if is_hit_1:
            domain_stats[domain]["hit_1"] += 1
        if is_hit_3:
            domain_stats[domain]["hit_3"] += 1
        if is_hit_5:
            domain_stats[domain]["hit_5"] += 1
        domain_stats[domain]["mrr_sum"] += mrr

        query_results.append({
            "id": qid,
            "domain": domain,
            "query": query_text,
            "target_source": target_source,
            "target_topic": target_topic,
            "rank_source": rank_source,
            "rank_topic": rank_topic,
            "hit_1": is_hit_1,
            "hit_3": is_hit_3,
            "hit_5": is_hit_5,
            "mrr": round(mrr, 4),
            "top1_similarity": round(top1_similarity, 4),
            "latency_ms": round(latency_ms, 2),
            "top1_title": (retrieved_metas[0] or {}).get("title", "") if retrieved_metas else "",
            "top1_section": (retrieved_metas[0] or {}).get("section_path", "") if retrieved_metas else "",
        })

    # Global aggregations
    n_queries = len(EVAL_QUERIES)
    total_hit_1 = sum(1 for r in query_results if r["hit_1"])
    total_hit_3 = sum(1 for r in query_results if r["hit_3"])
    total_hit_5 = sum(1 for r in query_results if r["hit_5"])
    total_topic_hit_5 = sum(1 for r in query_results if 0 < r["rank_topic"] <= 5)

    hit_rate_1 = (total_hit_1 / n_queries) * 100.0
    hit_rate_3 = (total_hit_3 / n_queries) * 100.0
    hit_rate_5 = (total_hit_5 / n_queries) * 100.0
    topic_hit_rate_5 = (total_topic_hit_5 / n_queries) * 100.0
    mrr_5 = float(np.mean([r["mrr"] for r in query_results]))
    avg_latency = float(np.mean(latencies))
    median_latency = float(np.median(latencies))
    similarities = [r["top1_similarity"] for r in query_results]

    return {
        "collection_name": COLLECTION_NAME_V2,
        "embedding_model": BGE_MODEL_NAME,
        "total_queries": n_queries,
        "hit_rate_1": round(hit_rate_1, 1),
        "hit_rate_3": round(hit_rate_3, 1),
        "hit_rate_5": round(hit_rate_5, 1),
        "topic_hit_rate_5": round(topic_hit_rate_5, 1),
        "mrr_5": round(mrr_5, 4),
        "avg_latency_ms": round(avg_latency, 2),
        "median_latency_ms": round(median_latency, 2),
        "avg_top1_similarity": round(float(np.mean(similarities)), 4),
        "min_top1_similarity": round(float(np.min(similarities)), 4),
        "max_top1_similarity": round(float(np.max(similarities)), 4),
        "domain_stats": domain_stats,
        "query_results": query_results,
    }


def print_evaluation_report(eval_summary: Dict[str, Any]) -> None:
    """Prints a structured retrieval evaluation benchmark report."""
    print("\n" + "=" * 75)
    print("      BGE SMALL DENSE RETRIEVAL EVALUATION REPORT (Phase 2.2)      ")
    print("=" * 75)
    print(f"Index Evaluated       : {eval_summary['collection_name']}")
    print(f"Embedding Model       : {eval_summary['embedding_model']}")
    print(f"Total Benchmark Queries: {eval_summary['total_queries']} clinical questions")
    print("-" * 75)
    print(f"Hit Rate @ 1          : {eval_summary['hit_rate_1']}% ({int(eval_summary['hit_rate_1'] * eval_summary['total_queries'] / 100)} / {eval_summary['total_queries']})")
    print(f"Hit Rate @ 3          : {eval_summary['hit_rate_3']}% ({int(eval_summary['hit_rate_3'] * eval_summary['total_queries'] / 100)} / {eval_summary['total_queries']})")
    print(f"Hit Rate @ 5          : {eval_summary['hit_rate_5']}% ({int(eval_summary['hit_rate_5'] * eval_summary['total_queries'] / 100)} / {eval_summary['total_queries']})")
    print(f"Topic Hit Rate @ 5    : {eval_summary['topic_hit_rate_5']}%")
    print(f"Mean Reciprocal Rank  : {eval_summary['mrr_5']}")
    print("-" * 75)
    print(f"Avg Query Latency     : {eval_summary['avg_latency_ms']} ms")
    print(f"Median Query Latency  : {eval_summary['median_latency_ms']} ms")
    print(f"Top-1 Cosine Sim Range: {eval_summary['min_top1_similarity']} - {eval_summary['max_top1_similarity']} (Avg: {eval_summary['avg_top1_similarity']})")
    print("-" * 75)
    print("DOMAIN-BY-DOMAIN ACCURACY BREAKDOWN:")
    print(f"{'Health Domain':<30} | {'Queries':<7} | {'Hit@1':<7} | {'Hit@5':<7} | {'MRR@5':<7} | {'Avg Lat':<8}")
    print("-" * 75)
    for dom, stats in sorted(eval_summary["domain_stats"].items()):
        tot = stats["total"]
        h1_pct = f"{(stats['hit_1'] / tot * 100):.0f}%"
        h5_pct = f"{(stats['hit_5'] / tot * 100):.0f}%"
        mrr = f"{(stats['mrr_sum'] / tot):.3f}"
        avg_lat = f"{np.mean(stats['latencies']):.1f}ms"
        print(f"{dom:<30} | {tot:<7} | {h1_pct:<7} | {h5_pct:<7} | {mrr:<7} | {avg_lat:<8}")
    print("-" * 75)
    print("SAMPLE DETAILED QUERY EVALUATIONS:")
    for res in eval_summary["query_results"][:6]:
        status_tag = f"Rank {res['rank_source']}" if res['rank_source'] > 0 else "MISS"
        print(f"  [{res['id']}] {res['query'][:55]}...")
        print(f"       -> Target: {res['target_source']} | Status: {status_tag} | Latency: {res['latency_ms']}ms | Sim: {res['top1_similarity']}")
        print(f"       -> Top-1 Section: {res['top1_section']}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    report = evaluate_bge_dense_retrieval(top_k=5)
    print_evaluation_report(report)
