"""
Head-to-Head Evaluation: BM25 Keyword Retrieval vs BGE Small Dense Retrieval (Phase 2.3).

Executes across:
1. 28 Clinical Evaluation Queries covering 8 health domains.
2. 16 Out-of-Domain & Irrelevant Queries (Programming, Hardware, Movies, Sports, etc.).
3. Evaluates on the exact same 257 section-aware chunks from `clinical_guidelines_v2`.

Metrics computed:
- Hit Rate@1, Hit Rate@3, Hit Rate@5
- MRR@5 (Mean Reciprocal Rank)
- Average & Median query latency (milliseconds)
- Score distributions (Relevant vs Irrelevant)
- Disagreement and complementary retrieval analysis
"""

import os
import sys
import time
import logging
from typing import List, Dict, Any, Tuple

import numpy as np

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rag.bm25_retriever import BM25Retriever, DEFAULT_BM25_INDEX_PATH
from src.rag.bge_embeddings import get_bge_embedding_function
import chromadb
from tests.eval_embeddings import EVAL_QUERIES
from scripts.audit_retrieval_and_thresholds import IRRELEVANT_QUERIES

logger = logging.getLogger("eval_bm25_vs_bge")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s: %(message)s")

CHROMA_DB_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
COLLECTION_NAME_V2 = "clinical_guidelines_v2"


def is_clinically_relevant(target_source: str, target_topic: str, retrieved_chunk: Dict[str, Any]) -> bool:
    """
    Assesses genuine clinical relevance:
    1. Exact source match (e.g. medlineplus_heart_attack for heart attack query).
    2. Direct clinical evidence match: a reputable guideline section discussing the exact same clinical entity
       (e.g., who_cardiovascular discussing 'Symptoms of heart attacks and strokes' is valid clinical evidence).
    """
    sid = retrieved_chunk.get("source_id", "")
    sec = retrieved_chunk.get("section_path", "").lower()
    top = retrieved_chunk.get("topic", "").lower()

    if sid == target_source:
        return True

    # Check if section specifically targets the clinical question's condition
    t_lower = target_topic.lower()
    if t_lower in sec or t_lower in top:
        return True

    # Known cross-source clinical overlaps
    if "heart attack" in t_lower and ("heart attack" in sec or "cardiovascular diseases" in sid):
        return True
    if "kidney failure" in t_lower and ("kidney" in sec or "dialysis" in sec):
        return True

    return False


def run_evaluation(top_k: int = 5) -> Dict[str, Any]:
    # 1. Load BM25 retriever
    logger.info("Loading BM25 retriever from '%s'...", DEFAULT_BM25_INDEX_PATH)
    bm25_retriever = BM25Retriever.load_or_build(index_path=DEFAULT_BM25_INDEX_PATH)

    # 2. Connect to Chroma BGE collection
    logger.info("Connecting to BGE Chroma collection '%s'...", COLLECTION_NAME_V2)
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    bge_col = client.get_collection(COLLECTION_NAME_V2)
    bge_embedder = get_bge_embedding_function(device="cpu")

    # -----------------------------------------------------------------------
    # Part 1: Evaluate 28 Clinical Queries
    # -----------------------------------------------------------------------
    bm25_clinical_results = []
    bge_clinical_results = []
    bm25_latencies = []
    bge_latencies = []

    for q in EVAL_QUERIES:
        qid = q["id"]
        query_text = q["query"]
        target_src = q["target_source"]
        target_top = q["target_topic"]

        # --- BM25 Retrieval ---
        t0 = time.perf_counter()
        bm25_res = bm25_retriever.search(query_text, top_k=top_k)
        bm25_lat = (time.perf_counter() - t0) * 1000.0
        bm25_latencies.append(bm25_lat)

        bm25_rank_strict = 0
        bm25_rank_evidence = 0
        for r_idx, res in enumerate(bm25_res):
            meta = res["document"].metadata
            if meta.get("source_id") == target_src and bm25_rank_strict == 0:
                bm25_rank_strict = r_idx + 1
            if is_clinically_relevant(target_src, target_top, meta) and bm25_rank_evidence == 0:
                bm25_rank_evidence = r_idx + 1

        bm25_clinical_results.append({
            "id": qid,
            "query": query_text,
            "target_source": target_src,
            "rank_strict": bm25_rank_strict,
            "rank_evidence": bm25_rank_evidence,
            "top1_source": bm25_res[0]["document"].metadata.get("source_id") if bm25_res else "",
            "top1_section": bm25_res[0]["document"].metadata.get("section_path") if bm25_res else "",
            "top1_score": bm25_res[0]["score"] if bm25_res else 0.0,
            "latency_ms": round(bm25_lat, 2),
        })

        # --- BGE Retrieval ---
        t0 = time.perf_counter()
        q_vec = bge_embedder.embed_query(query_text)
        bge_res = bge_col.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        bge_lat = (time.perf_counter() - t0) * 1000.0
        bge_latencies.append(bge_lat)

        bge_metas = bge_res["metadatas"][0] if bge_res["metadatas"] else []
        bge_dists = bge_res["distances"][0] if bge_res["distances"] else []

        bge_rank_strict = 0
        bge_rank_evidence = 0
        for r_idx, meta in enumerate(bge_metas):
            m = meta or {}
            if m.get("source_id") == target_src and bge_rank_strict == 0:
                bge_rank_strict = r_idx + 1
            if is_clinically_relevant(target_src, target_top, m) and bge_rank_evidence == 0:
                bge_rank_evidence = r_idx + 1

        bge_clinical_results.append({
            "id": qid,
            "query": query_text,
            "target_source": target_src,
            "rank_strict": bge_rank_strict,
            "rank_evidence": bge_rank_evidence,
            "top1_source": (bge_metas[0] or {}).get("source_id") if bge_metas else "",
            "top1_section": (bge_metas[0] or {}).get("section_path") if bge_metas else "",
            "top1_sim": round(1.0 - bge_dists[0], 4) if bge_dists else 0.0,
            "latency_ms": round(bge_lat, 2),
        })

    # -----------------------------------------------------------------------
    # Part 2: Evaluate 16 Out-of-Domain Queries on BM25
    # -----------------------------------------------------------------------
    bm25_irr_results = []
    bm25_irr_scores = []
    for item in IRRELEVANT_QUERIES:
        qid = item["id"]
        cat = item["category"]
        q_text = item["query"]

        t0 = time.perf_counter()
        res_list = bm25_retriever.search(q_text, top_k=top_k)
        lat = (time.perf_counter() - t0) * 1000.0

        top_chunks = []
        for r in res_list:
            m = r["document"].metadata
            top_chunks.append({
                "rank": r["rank"],
                "chunk_id": r["chunk_id"],
                "source_id": m.get("source_id", ""),
                "title": m.get("title", ""),
                "section_path": m.get("section_path", ""),
                "bm25_score": r["score"],
                "genuinely_relevant": False,  # Query is entirely non-medical
            })

        top1_sc = top_chunks[0]["bm25_score"] if top_chunks else 0.0
        bm25_irr_scores.append(top1_sc)

        bm25_irr_results.append({
            "id": qid,
            "category": cat,
            "query": q_text,
            "latency_ms": round(lat, 2),
            "top1_score": top1_sc,
            "top1_section": top_chunks[0]["section_path"] if top_chunks else "",
            "top1_source": top_chunks[0]["source_id"] if top_chunks else "",
            "retrieved_chunks": top_chunks,
        })

    # Summary Computations
    n_clin = len(EVAL_QUERIES)

    # BM25 Strict Metrics
    bm25_h1_strict = sum(1 for r in bm25_clinical_results if r["rank_strict"] == 1) / n_clin * 100
    bm25_h3_strict = sum(1 for r in bm25_clinical_results if 0 < r["rank_strict"] <= 3) / n_clin * 100
    bm25_h5_strict = sum(1 for r in bm25_clinical_results if 0 < r["rank_strict"] <= 5) / n_clin * 100
    bm25_mrr_strict = float(np.mean([(1.0 / r["rank_strict"]) if r["rank_strict"] > 0 else 0.0 for r in bm25_clinical_results]))

    # BM25 Evidence Metrics
    bm25_h1_ev = sum(1 for r in bm25_clinical_results if r["rank_evidence"] == 1) / n_clin * 100
    bm25_h3_ev = sum(1 for r in bm25_clinical_results if 0 < r["rank_evidence"] <= 3) / n_clin * 100
    bm25_h5_ev = sum(1 for r in bm25_clinical_results if 0 < r["rank_evidence"] <= 5) / n_clin * 100
    bm25_mrr_ev = float(np.mean([(1.0 / r["rank_evidence"]) if r["rank_evidence"] > 0 else 0.0 for r in bm25_clinical_results]))

    # BGE Strict Metrics
    bge_h1_strict = sum(1 for r in bge_clinical_results if r["rank_strict"] == 1) / n_clin * 100
    bge_h3_strict = sum(1 for r in bge_clinical_results if 0 < r["rank_strict"] <= 3) / n_clin * 100
    bge_h5_strict = sum(1 for r in bge_clinical_results if 0 < r["rank_strict"] <= 5) / n_clin * 100
    bge_mrr_strict = float(np.mean([(1.0 / r["rank_strict"]) if r["rank_strict"] > 0 else 0.0 for r in bge_clinical_results]))

    # BGE Evidence Metrics
    bge_h1_ev = sum(1 for r in bge_clinical_results if r["rank_evidence"] == 1) / n_clin * 100
    bge_h3_ev = sum(1 for r in bge_clinical_results if 0 < r["rank_evidence"] <= 3) / n_clin * 100
    bge_h5_ev = sum(1 for r in bge_clinical_results if 0 < r["rank_evidence"] <= 5) / n_clin * 100
    bge_mrr_ev = float(np.mean([(1.0 / r["rank_evidence"]) if r["rank_evidence"] > 0 else 0.0 for r in bge_clinical_results]))

    return {
        "bm25": {
            "h1_strict": round(bm25_h1_strict, 1),
            "h3_strict": round(bm25_h3_strict, 1),
            "h5_strict": round(bm25_h5_strict, 1),
            "mrr_strict": round(bm25_mrr_strict, 4),
            "h1_evidence": round(bm25_h1_ev, 1),
            "h3_evidence": round(bm25_h3_ev, 1),
            "h5_evidence": round(bm25_h5_ev, 1),
            "mrr_evidence": round(bm25_mrr_ev, 4),
            "avg_latency_ms": round(float(np.mean(bm25_latencies)), 2),
            "median_latency_ms": round(float(np.median(bm25_latencies)), 2),
            "clinical_results": bm25_clinical_results,
            "irr_results": bm25_irr_results,
            "irr_scores": bm25_irr_scores,
        },
        "bge": {
            "h1_strict": round(bge_h1_strict, 1),
            "h3_strict": round(bge_h3_strict, 1),
            "h5_strict": round(bge_h5_strict, 1),
            "mrr_strict": round(bge_mrr_strict, 4),
            "h1_evidence": round(bge_h1_ev, 1),
            "h3_evidence": round(bge_h3_ev, 1),
            "h5_evidence": round(bge_h5_ev, 1),
            "mrr_evidence": round(bge_mrr_ev, 4),
            "avg_latency_ms": round(float(np.mean(bge_latencies)), 2),
            "median_latency_ms": round(float(np.median(bge_latencies)), 2),
            "clinical_results": bge_clinical_results,
        }
    }


def print_comparison_report(eval_data: Dict[str, Any]) -> None:
    bm25 = eval_data["bm25"]
    bge = eval_data["bge"]

    print("\n" + "=" * 75)
    print("      HEAD-TO-HEAD EVALUATION: BGE DENSE vs BM25 KEYWORD (Phase 2.3)      ")
    print("=" * 75)
    print(f"{'Metric':<35} | {'BGE Small Dense':<16} | {'BM25 Keyword':<16}")
    print("-" * 75)
    print(f"{'Hit Rate @ 1 (Target Source)':<35} | {bge['h1_strict']:>14}% | {bm25['h1_strict']:>14}%")
    print(f"{'Hit Rate @ 3 (Target Source)':<35} | {bge['h3_strict']:>14}% | {bm25['h3_strict']:>14}%")
    print(f"{'Hit Rate @ 5 (Target Source)':<35} | {bge['h5_strict']:>14}% | {bm25['h5_strict']:>14}%")
    print(f"{'MRR @ 5 (Target Source)':<35} | {bge['mrr_strict']:>15.4f} | {bm25['mrr_strict']:>15.4f}")
    print("-" * 75)
    print(f"{'Hit Rate @ 1 (Clinical Evidence)':<35} | {bge['h1_evidence']:>14}% | {bm25['h1_evidence']:>14}%")
    print(f"{'Hit Rate @ 5 (Clinical Evidence)':<35} | {bge['h5_evidence']:>14}% | {bm25['h5_evidence']:>14}%")
    print(f"{'MRR @ 5 (Clinical Evidence)':<35} | {bge['mrr_evidence']:>15.4f} | {bm25['mrr_evidence']:>15.4f}")
    print("-" * 75)
    print(f"{'Average Query Latency':<35} | {bge['avg_latency_ms']:>13.2f} ms | {bm25['avg_latency_ms']:>13.2f} ms")
    print(f"{'Median Query Latency':<35} | {bge['median_latency_ms']:>13.2f} ms | {bm25['median_latency_ms']:>13.2f} ms")
    print("=" * 75)

    print("\nOUT-OF-DOMAIN QUERY AUDIT ON BM25 (16 Queries):")
    print(f"{'ID':<7} | {'Category':<22} | {'BM25 Score':<11} | {'Top-1 Retrieved Section':<30}")
    print("-" * 75)
    for r in bm25["irr_results"]:
        sec = r["top1_section"][:28] + ".." if len(r["top1_section"]) > 28 else r["top1_section"]
        print(f"{r['id']:<7} | {r['category']:<22} | {r['top1_score']:<11.4f} | {sec:<30}")

    print("\nBM25 vs BGE DISAGREEMENT & COMPLEMENTARITY ANALYSIS:")
    for bge_r, bm25_r in zip(bge["clinical_results"], bm25["clinical_results"]):
        if bge_r["top1_source"] != bm25_r["top1_source"]:
            print(f"  [{bge_r['id']}] '{bge_r['query'][:52]}...'")
            print(f"       Target: {bge_r['target_source']}")
            print(f"       -> BGE Top-1 : {bge_r['top1_source']} (Rank {bge_r['rank_strict']}, Sim {bge_r['top1_sim']}) | Section: {bge_r['top1_section']}")
            print(f"       -> BM25 Top-1: {bm25_r['top1_source']} (Rank {bm25_r['rank_strict']}, Score {bm25_r['top1_score']}) | Section: {bm25_r['top1_section']}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    report = run_evaluation(top_k=5)
    print_comparison_report(report)
