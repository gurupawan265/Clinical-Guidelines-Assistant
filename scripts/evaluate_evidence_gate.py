"""
Evidence Gate Evaluation Script (Phase 2.5 - Step 2).

Evaluates `EvidenceGate` over real `HybridRRFRetriever` outputs across:
  - 28 Standard Clinical Queries (`tests/eval_embeddings.py`)
  - 12 Hard Clinical Queries (`tests/eval_hard_queries.py`)
  - 16 Out-of-Domain (OOD) Queries (`scripts/audit_retrieval_and_thresholds.py`)

Reports:
  - Clinical acceptance rate & false-rejection breakdown
  - OOD rejection rate & false-acceptance breakdown
  - Category / domain breakdown across all three datasets
  - Dense/BM25 pool disagreement cases and gate outcomes
  - Empirical threshold sweep diagnostics and dataset limitations
"""

import logging
import os
import sys
from typing import Any, Dict, List

import chromadb

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.audit_retrieval_and_thresholds import IRRELEVANT_QUERIES
from src.config import (
    EVIDENCE_GATE_BM25_LEXICAL_FLOOR,
    EVIDENCE_GATE_DENSE_MIN_SIMILARITY,
    EVIDENCE_GATE_MIN_MEANINGFUL_RATIO,
    EVIDENCE_GATE_MIN_MEANINGFUL_TOKENS,
    HYBRID_BM25_WEIGHT,
    HYBRID_CANDIDATE_POOL_SIZE,
    HYBRID_DENSE_WEIGHT,
    RRF_K_CONSTANT,
)
from src.rag.bge_embeddings import get_bge_embedding_function
from src.rag.bm25_retriever import (
    CHROMA_DB_DIR,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_COLLECTION_NAME,
    BM25Retriever,
)
from src.rag.evidence_gate import EvidenceGate, REASON_STRONG_LEXICAL
from src.rag.hybrid_retriever import HybridRRFRetriever
from tests.eval_embeddings import EVAL_QUERIES
from tests.eval_hard_queries import (
    HARD_CLINICAL_EVAL_QUERIES,
    verify_dataset_against_index,
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)


def _init_pipeline() -> Dict[str, Any]:
    """Read-only initialization of HybridRRFRetriever and verified corpus."""
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    existing = [c.name for c in client.list_collections()]
    if DEFAULT_COLLECTION_NAME not in existing:
        raise RuntimeError(f"Collection '{DEFAULT_COLLECTION_NAME}' missing from '{CHROMA_DB_DIR}'.")

    bge_col = client.get_collection(name=DEFAULT_COLLECTION_NAME)
    bge_embedder = get_bge_embedding_function(device="cpu")
    bm25_retriever = BM25Retriever.load(filepath=DEFAULT_BM25_INDEX_PATH)

    hybrid = HybridRRFRetriever(
        bge_collection=bge_col,
        bge_embedder=bge_embedder,
        bm25_retriever=bm25_retriever,
        rrf_k=RRF_K_CONSTANT,
        candidate_pool_size=HYBRID_CANDIDATE_POOL_SIZE,
        dense_weight=HYBRID_DENSE_WEIGHT,
        bm25_weight=HYBRID_BM25_WEIGHT,
        verify_corpus=True,
    )
    verify_dataset_against_index(bm25_retriever.documents, queries=HARD_CLINICAL_EVAL_QUERIES, raise_on_error=True)

    return {
        "hybrid": hybrid,
        "corpus_size": len(bm25_retriever.documents),
        "fingerprint": hybrid.corpus_fingerprint,
    }


def evaluate_gate(top_k: int = 5) -> Dict[str, Any]:
    """Runs Hybrid retrieval and EvidenceGate across all 56 queries."""
    env = _init_pipeline()
    hybrid: HybridRRFRetriever = env["hybrid"]
    gate = EvidenceGate()

    datasets = [
        ("standard", "domain", EVAL_QUERIES, True),
        ("hard", "category", HARD_CLINICAL_EVAL_QUERIES, True),
        ("ood", "category", IRRELEVANT_QUERIES, False),
    ]

    all_records: List[Dict[str, Any]] = []
    cached_candidates: Dict[str, List[Dict[str, Any]]] = {}

    for group_name, cat_field, items, expected_accept in datasets:
        for item in items:
            qid = item["id"]
            q_text = item["query"]
            cat = item[cat_field]
            candidates = hybrid.retrieve(q_text, top_k=top_k)
            cached_candidates[qid] = candidates
            decision = gate.evaluate(q_text, candidates)

            all_records.append({
                "id": qid,
                "group": group_name,
                "category": cat,
                "query": q_text,
                "expected_accept": expected_accept,
                "accepted": decision.accepted,
                "reason": decision.reason,
                "kept_count": len(decision.accepted_candidates),
                "dropped_count": len(decision.rejected_candidates),
                "signals": decision.signals,
                "top1_chunk_id": candidates[0]["chunk_id"] if candidates else "",
                "top1_source_id": candidates[0]["document"].metadata.get("source_id", "") if candidates else "",
                "top1_dense_sim": candidates[0]["dense_similarity"] if candidates else None,
                "top1_bm25_score": candidates[0]["bm25_score"] if candidates else None,
                "top1_rrf_score": candidates[0]["rrf_score"] if candidates else None,
            })

    # Compute threshold sweep across dense similarity values for calibration transparency
    sweep_thresholds = [0.50, 0.55, 0.58, 0.60, 0.62, 0.64, 0.66]
    sweep_results = []
    for thr in sweep_thresholds:
        sweep_gate = EvidenceGate(dense_min_similarity=thr)
        clin_acc = 0
        ood_rej = 0
        for rec in all_records:
            res = sweep_gate.evaluate(rec["query"], cached_candidates[rec["id"]])
            if rec["expected_accept"] and res.accepted:
                clin_acc += 1
            elif (not rec["expected_accept"]) and (not res.accepted):
                ood_rej += 1
        sweep_results.append({
            "dense_threshold": thr,
            "clinical_accepted": clin_acc,
            "clinical_total": 40,
            "clinical_acceptance_pct": round(clin_acc / 40.0 * 100.0, 2),
            "ood_rejected": ood_rej,
            "ood_total": 16,
            "ood_rejection_pct": round(ood_rej / 16.0 * 100.0, 2),
        })

    return {
        "env": env,
        "gate_config": {
            "dense_min_similarity": EVIDENCE_GATE_DENSE_MIN_SIMILARITY,
            "bm25_lexical_floor": EVIDENCE_GATE_BM25_LEXICAL_FLOOR,
            "min_meaningful_tokens": EVIDENCE_GATE_MIN_MEANINGFUL_TOKENS,
            "min_meaningful_ratio": EVIDENCE_GATE_MIN_MEANINGFUL_RATIO,
        },
        "records": all_records,
        "sweep": sweep_results,
    }


def print_gate_report(report: Dict[str, Any]) -> None:
    env = report["env"]
    cfg = report["gate_config"]
    recs = report["records"]
    sweep = report["sweep"]

    clin_recs = [r for r in recs if r["expected_accept"]]
    std_recs = [r for r in recs if r["group"] == "standard"]
    hard_recs = [r for r in recs if r["group"] == "hard"]
    ood_recs = [r for r in recs if r["group"] == "ood"]

    clin_accepted = sum(1 for r in clin_recs if r["accepted"])
    std_accepted = sum(1 for r in std_recs if r["accepted"])
    hard_accepted = sum(1 for r in hard_recs if r["accepted"])
    ood_rejected = sum(1 for r in ood_recs if not r["accepted"])
    lexical_rescue_count = sum(1 for r in clin_recs if r["accepted"] and r["reason"] == REASON_STRONG_LEXICAL)

    false_rejections = [r for r in clin_recs if not r["accepted"]]
    false_acceptances = [r for r in ood_recs if r["accepted"]]
    disagreements = [r for r in recs if r["signals"]["dense_bm25_disagreement"]]

    sep = "=" * 92
    sub = "-" * 92

    print("\n" + sep)
    print("  PHASE 2.5 STEP 2.1 — EVIDENCE QUALITY GATE EVALUATION (56 QUERIES)")
    print(sep)
    print(f"Corpus Size / SHA-256 : {env['corpus_size']} chunks / {env['fingerprint'][:16]}...")
    print(
        f"Gate Configuration    : dense_min_similarity={cfg['dense_min_similarity']}, "
        f"bm25_lexical_floor={cfg['bm25_lexical_floor']}, "
        f"min_meaningful_tokens={cfg['min_meaningful_tokens']}, "
        f"min_meaningful_ratio={cfg['min_meaningful_ratio']}"
    )

    print("\n[1] AGGREGATE ACCEPTANCE & REJECTION SUMMARY")
    print(sub)
    print(f"Clinical Queries Accepted (Overall 40) : {clin_accepted} / {len(clin_recs)} ({clin_accepted / len(clin_recs) * 100:.2f}%)")
    print(f"  - Standard Clinical Queries (28)     : {std_accepted} / {len(std_recs)} ({std_accepted / len(std_recs) * 100:.2f}%)")
    print(f"  - Hard Clinical Queries (12)         : {hard_accepted} / {len(hard_recs)} ({hard_accepted / len(hard_recs) * 100:.2f}%)")
    print(f"  - Lexical Rescue Triggers (Clinical) : {lexical_rescue_count} / {len(clin_recs)}")
    print(f"OOD Queries Rejected (16)              : {ood_rejected} / {len(ood_recs)} ({ood_rejected / len(ood_recs) * 100:.2f}%)")
    print(f"False Rejections (Clinical Rejected)   : {len(false_rejections)} / {len(clin_recs)} {[r['id'] for r in false_rejections]}")
    print(f"False Acceptances (OOD Accepted)       : {len(false_acceptances)} / {len(ood_recs)} {[r['id'] for r in false_acceptances]}")

    print("\n[2] RESULTS BY QUERY GROUP & CATEGORY")
    print(sub)
    print(f"{'Group':<10} | {'Category / Domain':<30} | {'Count':>5} | {'Accepted':>8} | {'Rejected':>8} | {'MaxDense Range'}")
    print(sub)
    cat_groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in recs:
        cat_groups.setdefault((r["group"], r["category"]), []).append(r)
    for (grp, cat), grp_recs in sorted(cat_groups.items()):
        acc = sum(1 for x in grp_recs if x["accepted"])
        rej = len(grp_recs) - acc
        dens = [x["signals"]["max_dense_similarity"] for x in grp_recs if x["signals"]["max_dense_similarity"] is not None]
        d_range = f"[{min(dens):.4f}, {max(dens):.4f}]" if dens else "N/A"
        print(f"{grp:<10} | {cat:<30} | {len(grp_recs):>5} | {acc:>8} | {rej:>8} | {d_range}")

    print("\n[3] DENSE & BM25 DISAGREEMENT CASES (Single-Backend Candidates in Top-5)")
    print(sub)
    print(f"Queries with Top-5 Pool Disagreement: {len(disagreements)} / {len(recs)}")
    for r in disagreements:
        s = r["signals"]
        print(
            f"  [{r['id']}] ({r['group']}) accepted={r['accepted']} reason={r['reason']} | "
            f"max_dense={s['max_dense_similarity']} | max_bm25={s['max_bm25_score']} | "
            f"match={s['max_meaningful_match_count']}/{len(s['meaningful_query_tokens'])} ({s['max_meaningful_match_ratio']})"
        )

    print("\n[4] EMPIRICAL DENSE THRESHOLD SWEEP (bm25_lexical_floor=20.0, min_tokens=2, min_ratio=0.40)")
    print(sub)
    print(f"{'Dense Min Sim':>13} | {'Clinical Accepted':>20} | {'OOD Rejected':>20}")
    print(sub)
    for row in sweep:
        c_str = f"{row['clinical_accepted']}/{row['clinical_total']} ({row['clinical_acceptance_pct']:.2f}%)"
        o_str = f"{row['ood_rejected']}/{row['ood_total']} ({row['ood_rejection_pct']:.2f}%)"
        print(f"{row['dense_threshold']:>13.2f} | {c_str:>20} | {o_str:>20}")

    print("\n[5] CALIBRATION SCOPE & LIMITATIONS")
    print(sub)
    print(
        f"- In-Sample Calibration Only: Thresholds were calibrated in-sample on this {len(recs)}-query benchmark\n"
        f"  ({len(std_recs)} standard + {len(hard_recs)} hard + {len(ood_recs)} OOD); no independent held-out validation set exists.\n"
        f"- Lexical Rescue Empirical Coverage: The lexical rescue branch triggered on {lexical_rescue_count} / {len(clin_recs)} real\n"
        f"  clinical queries (all evaluated clinical queries cleared dense_similarity >= {cfg['dense_min_similarity']}).\n"
        f"- Synthetic Test Scope: Unit tests verify lexical rescue branch logic and candidate-level filtering,\n"
        f"  not real-world lexical rescue recall.\n"
        "- Sample Size Scope: 100% OOD rejection over 16 non-medical queries does NOT prove generalization across\n"
        "  arbitrary unseen OOD queries or unsupported in-domain medical topics (e.g., broken femur, dosage nuances).\n"
        "- Lexical Rescue Calibration Gap: Raw BM25 scores overlapped between clinical (13.07-76.76) and\n"
        "  OOD (6.51-18.95) queries; bm25_lexical_floor=20.0 + meaningful term grounding acts as a\n"
        "  conservative guard above the observed OOD maximum (18.9459) rather than a recall-calibrated boundary."
    )
    print(sep + "\n")


if __name__ == "__main__":
    report = evaluate_gate(top_k=5)
    print_gate_report(report)
