"""
Comprehensive Retrieval Audit & Threshold Analysis for BGE Small vs MiniLM (Phase 2.2.1).

Covers:
1. Retrieval evaluation on 16 clearly out-of-domain and irrelevant queries (programming, electronics, entertainment, sports, etc.).
2. Detailed inspection of top-5 retrieved chunks, titles, distances, and genuine relevance.
3. Comparative score distribution analysis (Relevant vs Irrelevant vs Out-of-Domain).
4. Threshold overlap and discriminative separation analysis (ROC / score overlap discussion).
5. Controlled MiniLM vs BGE Small benchmark on identical queries and documented chunk sets.
6. Collection integrity verification for both collections.
"""

import os
import sys
import time
import logging
import math
from typing import List, Dict, Any, Tuple

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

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

logger = logging.getLogger("audit_retrieval")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s: %(message)s")

CHROMA_DB_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
COLLECTION_NAME_V2 = "clinical_guidelines_v2"
COLLECTION_NAME_V1 = "clinical_guidelines"

# 16 Diverse Out-of-Domain & Irrelevant Queries
IRRELEVANT_QUERIES = [
    # 1. Programming & Software
    {
        "id": "irr_01",
        "category": "Programming & Software",
        "query": "How to configure Docker container networking bridge and port mapping?",
    },
    {
        "id": "irr_02",
        "category": "Programming & Software",
        "query": "What is the difference between asynchronous coroutines and threads in Python?",
    },
    {
        "id": "irr_03",
        "category": "Programming & Software",
        "query": "How to implement a recursive binary search tree in modern C++?",
    },
    {
        "id": "irr_04",
        "category": "Programming & Software",
        "query": "What causes a StackOverflowError in Java recursion and how to increase thread stack size?",
    },
    # 2. Electronics & Hardware
    {
        "id": "irr_05",
        "category": "Electronics & Hardware",
        "query": "How to solder fine-pitch surface-mount IC components onto a custom PCB?",
    },
    {
        "id": "irr_06",
        "category": "Electronics & Hardware",
        "query": "What is Ohm's law and how do you calculate voltage drop across resistors?",
    },
    {
        "id": "irr_07",
        "category": "Electronics & Hardware",
        "query": "How do brushless DC electric motors work compared to stepper motors in robotics?",
    },
    # 3. Entertainment & Cinema
    {
        "id": "irr_08",
        "category": "Entertainment & Cinema",
        "query": "Who won the Academy Award for Best Director and Best Picture in 2024?",
    },
    {
        "id": "irr_09",
        "category": "Entertainment & Cinema",
        "query": "What are the rules, resource trade mechanics, and victory points in Settlers of Catan?",
    },
    {
        "id": "irr_10",
        "category": "Entertainment & Cinema",
        "query": "What is the plot synopsis and dream layer architecture in Christopher Nolan's Inception?",
    },
    # 4. Sports & Athletics
    {
        "id": "irr_11",
        "category": "Sports & Athletics",
        "query": "What are the offside rules and VAR review protocols in FIFA association football?",
    },
    {
        "id": "irr_12",
        "category": "Sports & Athletics",
        "query": "How is a final set tiebreak scored in tennis Grand Slam tournaments like Wimbledon?",
    },
    {
        "id": "irr_13",
        "category": "Sports & Athletics",
        "query": "What harness, carabiner, and belay equipment is needed for multi-pitch rock climbing?",
    },
    # 5. Culinary, Economics & Automotive
    {
        "id": "irr_14",
        "category": "Culinary Arts",
        "query": "What is the authentic recipe for Neapolitan pizza dough hydration and fermentation temperature?",
    },
    {
        "id": "irr_15",
        "category": "Economics & Finance",
        "query": "What is the difference between open market operations and reserve requirements in central banking?",
    },
    {
        "id": "irr_16",
        "category": "Automotive Engineering",
        "query": "How do twin-scroll turbochargers reduce turbo lag in gasoline internal combustion engines?",
    },
]


def audit_irrelevant_retrievals(top_k: int = 5) -> Dict[str, Any]:
    """
    Runs the 16 irrelevant queries against `clinical_guidelines_v2`.
    Inspects top-5 retrieved chunks, titles, cosine distances, and assesses genuine relevance.
    """
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    col = client.get_collection(COLLECTION_NAME_V2)
    embedder = get_bge_embedding_function(device="cpu")

    results = []
    top1_similarities = []
    top1_distances = []

    for item in IRRELEVANT_QUERIES:
        qid = item["id"]
        cat = item["category"]
        query = item["query"]

        t0 = time.perf_counter()
        q_vec = embedder.embed_query(query)
        res = col.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0

        ret_docs = res["documents"][0] if res["documents"] else []
        ret_metas = res["metadatas"][0] if res["metadatas"] else []
        ret_dists = res["distances"][0] if res["distances"] else []

        top_chunks = []
        for i in range(len(ret_docs)):
            d = ret_dists[i]
            sim = 1.0 - d  # Cosine similarity for normalized vectors
            m = ret_metas[i] or {}
            top_chunks.append({
                "rank": i + 1,
                "chunk_id": m.get("chunk_id", ""),
                "source_id": m.get("source_id", ""),
                "title": m.get("title", ""),
                "section_path": m.get("section_path", ""),
                "cosine_distance": round(d, 4),
                "cosine_similarity": round(sim, 4),
                "snippet": ret_docs[i][:150].replace("\n", " ").strip(),
                # Genuinely relevant? Always False because the query is completely outside healthcare guidelines
                "genuinely_relevant": False,
            })

        top1_sim = top_chunks[0]["cosine_similarity"] if top_chunks else 0.0
        top1_dist = top_chunks[0]["cosine_distance"] if top_chunks else 1.0
        top1_similarities.append(top1_sim)
        top1_distances.append(top1_dist)

        results.append({
            "id": qid,
            "category": cat,
            "query": query,
            "latency_ms": round(lat_ms, 2),
            "top1_similarity": top1_sim,
            "top1_distance": top1_dist,
            "top1_title": top_chunks[0]["title"] if top_chunks else "",
            "top1_section": top_chunks[0]["section_path"] if top_chunks else "",
            "retrieved_chunks": top_chunks,
        })

    return {
        "results": results,
        "similarities": top1_similarities,
        "distances": top1_distances,
        "mean_similarity": float(np.mean(top1_similarities)),
        "median_similarity": float(np.median(top1_similarities)),
        "min_similarity": float(np.min(top1_similarities)),
        "max_similarity": float(np.max(top1_similarities)),
        "std_similarity": float(np.std(top1_similarities)),
        "mean_distance": float(np.mean(top1_distances)),
        "min_distance": float(np.min(top1_distances)),
        "max_distance": float(np.max(top1_distances)),
    }


def audit_relevant_retrievals(top_k: int = 5) -> Dict[str, Any]:
    """
    Evaluates the 28 relevant medical queries against `clinical_guidelines_v2`.
    Collects score distributions for relevant queries.
    """
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    col = client.get_collection(COLLECTION_NAME_V2)
    embedder = get_bge_embedding_function(device="cpu")

    results = []
    top1_similarities = []
    top1_distances = []

    for q in EVAL_QUERIES:
        q_vec = embedder.embed_query(q["query"])
        res = col.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        dists = res["distances"][0] if res["distances"] else []
        metas = res["metadatas"][0] if res["metadatas"] else []

        top_dist = dists[0] if dists else 1.0
        top_sim = 1.0 - top_dist

        top1_similarities.append(top_sim)
        top1_distances.append(top_dist)

        results.append({
            "id": q["id"],
            "domain": q["domain"],
            "query": q["query"],
            "top1_similarity": round(top_sim, 4),
            "top1_distance": round(top_dist, 4),
            "target_source": q["target_source"],
            "retrieved_source": (metas[0] or {}).get("source_id", "") if metas else "",
            "retrieved_section": (metas[0] or {}).get("section_path", "") if metas else "",
        })

    return {
        "results": results,
        "similarities": top1_similarities,
        "distances": top1_distances,
        "mean_similarity": float(np.mean(top1_similarities)),
        "median_similarity": float(np.median(top1_similarities)),
        "min_similarity": float(np.min(top1_similarities)),
        "max_similarity": float(np.max(top1_similarities)),
        "std_similarity": float(np.std(top1_similarities)),
        "mean_distance": float(np.mean(top1_distances)),
        "min_distance": float(np.min(top1_distances)),
        "max_distance": float(np.max(top1_distances)),
    }


def compare_minilm_vs_bge(top_k: int = 5) -> Dict[str, Any]:
    """
    Performs a controlled comparison between MiniLM and BGE Small.
    1. Production MiniLM on `clinical_guidelines` (107 baseline chunks).
    2. BGE Small on `clinical_guidelines_v2` (257 section-aware chunks).
    3. Head-to-head model comparison on the exact same 257 chunks.
    """
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    col_v1 = client.get_collection(COLLECTION_NAME_V1)
    col_v2 = client.get_collection(COLLECTION_NAME_V2)

    # 1. MiniLM model
    minilm_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    # 2. BGE embedder
    bge_embedder = get_bge_embedding_function(device="cpu")

    # Evaluate MiniLM on Collection v1 (107 chunks)
    v1_hits_1 = 0
    v1_hits_5 = 0
    v1_mrr_sum = 0.0
    v1_latencies = []

    # Evaluate BGE on Collection v2 (257 chunks)
    v2_hits_1 = 0
    v2_hits_5 = 0
    v2_mrr_sum = 0.0
    v2_latencies = []

    # Evaluate MiniLM directly on Collection v2's 257 chunks (by re-encoding the queries & docs in memory)
    # Fetch all 257 docs from v2
    v2_data = col_v2.get(include=["documents", "metadatas"])
    v2_docs = v2_data["documents"]
    v2_metas = v2_data["metadatas"]
    v2_ids = v2_data["ids"]

    # Encode v2 docs with MiniLM once for fair apples-to-apples comparison on identical chunks
    logger.info("Encoding 257 chunks with MiniLM for controlled chunking-controlled comparison...")
    minilm_v2_doc_vecs = minilm_model.encode(v2_docs, normalize_embeddings=True, show_progress_bar=False, batch_size=32)

    controlled_minilm_hits_1 = 0
    controlled_minilm_hits_5 = 0
    controlled_minilm_mrr_sum = 0.0
    controlled_minilm_latencies = []

    disagreements = []

    for q in EVAL_QUERIES:
        query_text = q["query"]
        target_source = q["target_source"]
        target_topic = q["target_topic"]

        # 1. MiniLM on Collection v1
        t0 = time.perf_counter()
        q_vec_minilm = minilm_model.encode(query_text, normalize_embeddings=True, show_progress_bar=False).tolist()
        res_v1 = col_v1.query(query_embeddings=[q_vec_minilm], n_results=top_k, include=["metadatas"])
        lat_v1 = (time.perf_counter() - t0) * 1000.0
        v1_latencies.append(lat_v1)

        v1_metas = res_v1["metadatas"][0] if res_v1["metadatas"] else []
        rank_v1 = 0
        for idx, m in enumerate(v1_metas):
            # Check source match or topic match
            sid = (m or {}).get("source_id", (m or {}).get("source", ""))
            top = (m or {}).get("topic", "")
            if target_source in sid or target_topic.lower() in top.lower():
                rank_v1 = idx + 1
                break
        if rank_v1 == 1:
            v1_hits_1 += 1
        if 0 < rank_v1 <= 5:
            v1_hits_5 += 1
            v1_mrr_sum += 1.0 / rank_v1

        # 2. BGE on Collection v2
        t0 = time.perf_counter()
        q_vec_bge = bge_embedder.embed_query(query_text)
        res_v2 = col_v2.query(query_embeddings=[q_vec_bge], n_results=top_k, include=["metadatas", "documents", "distances"])
        lat_v2 = (time.perf_counter() - t0) * 1000.0
        v2_latencies.append(lat_v2)

        v2_metas_ret = res_v2["metadatas"][0] if res_v2["metadatas"] else []
        rank_v2 = 0
        for idx, m in enumerate(v2_metas_ret):
            sid = (m or {}).get("source_id", "")
            if sid == target_source:
                rank_v2 = idx + 1
                break
        if rank_v2 == 1:
            v2_hits_1 += 1
        if 0 < rank_v2 <= 5:
            v2_hits_5 += 1
            v2_mrr_sum += 1.0 / rank_v2

        # 3. MiniLM on the exact same 257 chunks (Controlled experiment)
        t0 = time.perf_counter()
        q_vec_ctrl = minilm_model.encode(query_text, normalize_embeddings=True, show_progress_bar=False)
        sims = np.dot(minilm_v2_doc_vecs, q_vec_ctrl)
        top_indices = np.argsort(-sims)[:top_k]
        lat_ctrl = (time.perf_counter() - t0) * 1000.0
        controlled_minilm_latencies.append(lat_ctrl)

        rank_ctrl = 0
        for r_pos, idx in enumerate(top_indices):
            sid = v2_metas[idx].get("source_id", "")
            if sid == target_source:
                rank_ctrl = r_pos + 1
                break
        if rank_ctrl == 1:
            controlled_minilm_hits_1 += 1
        if 0 < rank_ctrl <= 5:
            controlled_minilm_hits_5 += 1
            controlled_minilm_mrr_sum += 1.0 / rank_ctrl

        # Record disagreements between BGE (v2) and MiniLM on same 257 chunks
        top1_bge_sid = (v2_metas_ret[0] or {}).get("source_id", "") if v2_metas_ret else ""
        top1_ctrl_sid = v2_metas[top_indices[0]].get("source_id", "")
        if top1_bge_sid != top1_ctrl_sid or rank_v2 != rank_ctrl:
            disagreements.append({
                "id": q["id"],
                "query": query_text,
                "target_source": target_source,
                "bge_top1_source": top1_bge_sid,
                "bge_rank": rank_v2,
                "minilm_same_chunks_top1": top1_ctrl_sid,
                "minilm_same_chunks_rank": rank_ctrl,
            })

    n = len(EVAL_QUERIES)
    return {
        "n_queries": n,
        "v1_minilm": {
            "name": "all-MiniLM-L6-v2 on clinical_guidelines (107 legacy chunks)",
            "hit_1": round(v1_hits_1 / n * 100, 1),
            "hit_5": round(v1_hits_5 / n * 100, 1),
            "mrr_5": round(v1_mrr_sum / n, 4),
            "avg_latency_ms": round(float(np.mean(v1_latencies)), 2),
        },
        "v2_bge": {
            "name": "BAAI/bge-small-en-v1.5 on clinical_guidelines_v2 (257 section chunks)",
            "hit_1": round(v2_hits_1 / n * 100, 1),
            "hit_5": round(v2_hits_5 / n * 100, 1),
            "mrr_5": round(v2_mrr_sum / n, 4),
            "avg_latency_ms": round(float(np.mean(v2_latencies)), 2),
        },
        "controlled_minilm_257": {
            "name": "all-MiniLM-L6-v2 on identical 257 section-aware chunks",
            "hit_1": round(controlled_minilm_hits_1 / n * 100, 1),
            "hit_5": round(controlled_minilm_hits_5 / n * 100, 1),
            "mrr_5": round(controlled_minilm_mrr_sum / n, 4),
            "avg_latency_ms": round(float(np.mean(controlled_minilm_latencies)), 2),
        },
        "disagreements": disagreements,
    }


def print_audit_report(
    irr_report: Dict[str, Any],
    rel_report: Dict[str, Any],
    comp_report: Dict[str, Any]
) -> None:
    """Prints a detailed markdown-formatted audit report."""
    print("\n" + "=" * 78)
    print("      PHASE 2.2.1 — BGE EMBEDDING SAFETY & RETRIEVAL AUDIT REPORT      ")
    print("=" * 78)

    print("\n1. IRRELEVANT & OUT-OF-DOMAIN QUERY AUDIT (16 Queries):")
    print(f"{'ID':<7} | {'Category':<22} | {'Top-1 Sim':<10} | {'Dist':<7} | {'Top-1 Retrieved Section':<30}")
    print("-" * 78)
    for r in irr_report["results"]:
        sec = r["top1_section"][:28] + ".." if len(r["top1_section"]) > 28 else r["top1_section"]
        print(f"{r['id']:<7} | {r['category']:<22} | {r['top1_similarity']:<10.4f} | {r['top1_distance']:<7.4f} | {sec:<30}")

    print("\nDetailed Snippet Inspection of Top-3 Sample Irrelevant Queries:")
    for r in irr_report["results"][:3]:
        print(f"\n  Query [{r['id']}]: '{r['query']}'")
        print(f"  Category: {r['category']}")
        print("  Top-5 Retrieved Chunks:")
        for chk in r["retrieved_chunks"]:
            print(f"    - Rank {chk['rank']}: [{chk['source_id']}] '{chk['section_path']}' (Sim: {chk['cosine_similarity']}, Dist: {chk['cosine_distance']})")
            print(f"      Snippet: {chk['snippet']}...")
            print(f"      Genuinely Relevant: {chk['genuinely_relevant']} (Out of Domain / Semantic overlap only)")

    print("\n" + "-" * 78)
    print("2. SCORE DISTRIBUTION ANALYSIS (Relevant vs Irrelevant):")
    print(f"{'Dataset Group':<26} | {'Count':<6} | {'Mean Sim':<9} | {'Median':<8} | {'Min Sim':<8} | {'Max Sim':<8} | {'Std':<6}")
    print("-" * 78)
    print(f"{'Relevant Medical Queries':<26} | {len(rel_report['similarities']):<6} | {rel_report['mean_similarity']:<9.4f} | {rel_report['median_similarity']:<8.4f} | {rel_report['min_similarity']:<8.4f} | {rel_report['max_similarity']:<8.4f} | {rel_report['std_similarity']:<6.4f}")
    print(f"{'Irrelevant / Out-of-Domain':<26} | {len(irr_report['similarities']):<6} | {irr_report['mean_similarity']:<9.4f} | {irr_report['median_similarity']:<8.4f} | {irr_report['min_similarity']:<8.4f} | {irr_report['max_similarity']:<8.4f} | {irr_report['std_similarity']:<6.4f}")

    print("\nScore Distribution Overlap & Threshold Separation:")
    rel_min = rel_report["min_similarity"]
    irr_max = irr_report["max_similarity"]
    irr_mean = irr_report["mean_similarity"]
    rel_mean = rel_report["mean_similarity"]
    overlap_exists = irr_max >= rel_min

    print(f"  - Relevant Score Range  : [{rel_min:.4f} – {rel_report['max_similarity']:.4f}] (Mean: {rel_mean:.4f})")
    print(f"  - Irrelevant Score Range: [{irr_report['min_similarity']:.4f} – {irr_max:.4f}] (Mean: {irr_mean:.4f})")
    print(f"  - Margin between Means  : {rel_mean - irr_mean:.4f} points separation")
    if overlap_exists:
        print(f"  - Score Overlap Window  : [{rel_min:.4f} – {irr_max:.4f}] (Overlap span: {irr_max - rel_min:.4f})")
        print("  - Threshold Implication : Overlap exists between the lowest-scoring relevant query and highest-scoring irrelevant query.")
        print("                            A single rigid cosine threshold would cause either false rejections of clinical queries or false acceptances of out-of-domain queries.")
    else:
        print("  - Score Overlap Window  : None (clean separation)")

    print("\n" + "-" * 78)
    print("3. CONTROLLED MINILM VS BGE COMPARISON:")
    print(f"{'Configuration / Benchmark':<45} | {'Hit@1':<8} | {'Hit@5':<8} | {'MRR@5':<8} | {'Avg Latency':<11}")
    print("-" * 78)
    for cfg in [comp_report["v1_minilm"], comp_report["controlled_minilm_257"], comp_report["v2_bge"]]:
        print(f"{cfg['name'][:45]:<45} | {cfg['hit_1']:<7}% | {cfg['hit_5']:<7}% | {cfg['mrr_5']:<8.4f} | {cfg['avg_latency_ms']:<8.2f} ms")

    print(f"\nDisagreement Analysis ({len(comp_report['disagreements'])} queries where BGE and MiniLM disagreed on 257 chunks):")
    for d in comp_report["disagreements"][:5]:
        print(f"  - [{d['id']}] '{d['query'][:50]}...'")
        print(f"       Target: {d['target_source']} | BGE Top-1: {d['bge_top1_source']} (Rank {d['bge_rank']}) | MiniLM Top-1: {d['minilm_same_chunks_top1']} (Rank {d['minilm_same_chunks_rank']})")

    print("=" * 78 + "\n")


if __name__ == "__main__":
    logger.info("Executing Phase 2.2.1 Audit...")
    irr_res = audit_irrelevant_retrievals(top_k=5)
    rel_res = audit_relevant_retrievals(top_k=5)
    comp_res = compare_minilm_vs_bge(top_k=5)
    print_audit_report(irr_res, rel_res, comp_res)
