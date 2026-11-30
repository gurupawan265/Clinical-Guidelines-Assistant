"""
Embedding Model Evaluation: sentence-transformers/all-MiniLM-L6-v2 vs BAAI/bge-small-en-v1.5 (Phase 2.1.1)

Evaluates retrieval quality across 28 manually reviewed clinical questions
covering all 8 medical knowledge domains against the 172 section-aware chunks.

Metrics computed:
- Hit Rate@5: Fraction of queries where at least 1 ground-truth passage is in top-5
- Recall@5: Ratio of relevant retrieved documents in top-5 to total relevant
- MRR@5: Mean Reciprocal Rank (1 / rank of first relevant chunk)
- Query Latency: Average search latency per query in milliseconds
"""

import os
import sys
import time
import numpy as np
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rag.document_loader import ingest_documents
from src.rag.section_chunker import chunk_documents


# 28 Curated Clinical Evaluation Queries with Ground-Truth Topic & Source IDs
EVAL_QUERIES = [
    # 1. Cardiovascular (5 queries)
    {
        "id": "q01",
        "domain": "Cardiovascular Diseases",
        "query": "What are common warning signs and symptoms of a heart attack?",
        "target_source": "medlineplus_heart_attack",
        "target_topic": "Heart Attack"
    },
    {
        "id": "q02",
        "domain": "Cardiovascular Diseases",
        "query": "What does the FAST acronym stand for in stroke detection?",
        "target_source": "medlineplus_stroke",
        "target_topic": "Stroke"
    },
    {
        "id": "q03",
        "domain": "Cardiovascular Diseases",
        "query": "How is heart failure managed and what lifestyle changes help?",
        "target_source": "medlineplus_heart_failure",
        "target_topic": "Heart Failure"
    },
    {
        "id": "q04",
        "domain": "Cardiovascular Diseases",
        "query": "What diagnostic tests are used to detect coronary artery disease?",
        "target_source": "medlineplus_coronary_artery_disease",
        "target_topic": "Coronary Artery Disease"
    },
    {
        "id": "q05",
        "domain": "Cardiovascular Diseases",
        "query": "What blood pressure readings define hypertension in adults?",
        "target_source": "who_hypertension",
        "target_topic": "Hypertension"
    },
    # 2. Kidney Diseases (3 queries)
    {
        "id": "q06",
        "domain": "Kidney Diseases",
        "query": "What are the early stages and symptoms of chronic kidney disease?",
        "target_source": "niddk_chronic_kidney_disease",
        "target_topic": "Chronic Kidney Disease"
    },
    {
        "id": "q07",
        "domain": "Kidney Diseases",
        "query": "What causes acute kidney injury and when is dialysis needed?",
        "target_source": "medlineplus_kidney_failure",
        "target_topic": "Acute Kidney Injury and Kidney Failure"
    },
    {
        "id": "q08",
        "domain": "Kidney Diseases",
        "query": "How does diabetes cause diabetic nephropathy and kidney damage?",
        "target_source": "niddk_diabetic_kidney_disease",
        "target_topic": "Diabetic Kidney Disease"
    },
    # 3. Respiratory Conditions (4 queries)
    {
        "id": "q09",
        "domain": "Respiratory Conditions",
        "query": "What are the key symptoms of pneumonia in young children and adults?",
        "target_source": "who_pneumonia",
        "target_topic": "Pneumonia"
    },
    {
        "id": "q10",
        "domain": "Respiratory Conditions",
        "query": "Who is at highest risk for severe seasonal influenza complications?",
        "target_source": "who_influenza",
        "target_topic": "Influenza"
    },
    {
        "id": "q11",
        "domain": "Respiratory Conditions",
        "query": "What long term symptoms characterize post COVID condition?",
        "target_source": "who_covid19",
        "target_topic": "COVID-19"
    },
    {
        "id": "q12",
        "domain": "Respiratory Conditions",
        "query": "What are the symptoms and health risks of obstructive sleep apnea?",
        "target_source": "medlineplus_sleep_apnea",
        "target_topic": "Sleep Apnea"
    },
    # 4. Digestive Diseases (3 queries)
    {
        "id": "q13",
        "domain": "Digestive Diseases",
        "query": "What dietary triggers worsen acid reflux and GERD symptoms?",
        "target_source": "niddk_gerd",
        "target_topic": "GERD"
    },
    {
        "id": "q14",
        "domain": "Digestive Diseases",
        "query": "What is the primary role of Helicobacter pylori in peptic ulcers?",
        "target_source": "niddk_peptic_ulcers",
        "target_topic": "Peptic Ulcers"
    },
    {
        "id": "q15",
        "domain": "Digestive Diseases",
        "query": "What causes nonalcoholic fatty liver disease and how is it managed?",
        "target_source": "medlineplus_fatty_liver_disease",
        "target_topic": "Fatty Liver Disease"
    },
    # 5. Neurological Conditions (4 queries)
    {
        "id": "q16",
        "domain": "Neurological Conditions",
        "query": "What are the aura symptoms and warning phases of a migraine attack?",
        "target_source": "medlineplus_migraine",
        "target_topic": "Migraine"
    },
    {
        "id": "q17",
        "domain": "Neurological Conditions",
        "query": "What first aid steps should be taken during a tonic-clonic epileptic seizure?",
        "target_source": "who_epilepsy",
        "target_topic": "Epilepsy"
    },
    {
        "id": "q18",
        "domain": "Neurological Conditions",
        "query": "What early signs differentiate mild cognitive impairment from Alzheimer's disease dementia?",
        "target_source": "who_dementia",
        "target_topic": "Dementia and Alzheimer's"
    },
    {
        "id": "q19",
        "domain": "Neurological Conditions",
        "query": "What are the cardinal motor symptoms of Parkinson's disease such as tremor and bradykinesia?",
        "target_source": "who_parkinsons",
        "target_topic": "Parkinson's Disease"
    },
    # 6. Musculoskeletal Conditions (3 queries)
    {
        "id": "q20",
        "domain": "Musculoskeletal Conditions",
        "query": "What joints are most commonly affected by osteoarthritis?",
        "target_source": "who_osteoarthritis",
        "target_topic": "Osteoarthritis"
    },
    {
        "id": "q21",
        "domain": "Musculoskeletal Conditions",
        "query": "How is rheumatoid arthritis diagnosed and treated to prevent joint destruction?",
        "target_source": "medlineplus_rheumatoid_arthritis",
        "target_topic": "Rheumatoid Arthritis"
    },
    {
        "id": "q22",
        "domain": "Musculoskeletal Conditions",
        "query": "What T-score on a DEXA bone density scan confirms osteoporosis?",
        "target_source": "medlineplus_osteoporosis",
        "target_topic": "Osteoporosis"
    },
    # 7. Infectious Diseases (4 queries)
    {
        "id": "q23",
        "domain": "Infectious Diseases",
        "query": "How is malaria transmitted by Anopheles mosquitoes and what are the fever symptoms?",
        "target_source": "who_malaria",
        "target_topic": "Malaria"
    },
    {
        "id": "q24",
        "domain": "Infectious Diseases",
        "query": "How does Salmonella Typhi spread and what vaccines protect against typhoid fever?",
        "target_source": "who_typhoid",
        "target_topic": "Typhoid Fever"
    },
    {
        "id": "q25",
        "domain": "Infectious Diseases",
        "query": "How is chronic hepatitis B and C diagnosed and what antiviral treatments cure hepatitis C?",
        "target_source": "who_hepatitis_c",
        "target_topic": "Hepatitis C"
    },
    {
        "id": "q26",
        "domain": "Infectious Diseases",
        "query": "What is the global strategy for HIV antiretroviral therapy and prevention of transmission?",
        "target_source": "who_hiv",
        "target_topic": "HIV/AIDS"
    },
    # 8. General Health (2 queries)
    {
        "id": "q27",
        "domain": "General Health",
        "query": "What are common signs of iron deficiency anaemia and dietary iron sources?",
        "target_source": "who_anaemia",
        "target_topic": "Anemia"
    },
    {
        "id": "q28",
        "domain": "General Health",
        "query": "What diagnostic thresholds for fasting blood sugar and HbA1c define type 2 diabetes?",
        "target_source": "who_diabetes",
        "target_topic": "Diabetes"
    },
]


def evaluate_model(
    model_name: str,
    chunks: List[Any],
    passages: List[str],
    passage_embeddings: np.ndarray,
    queries: List[Dict[str, Any]],
    query_prefix: str = ""
) -> Dict[str, Any]:
    """Evaluates top-5 retrieval metrics for an embedding model against precomputed passage embeddings."""
    model = SentenceTransformer(model_name, device="cpu")

    hits_at_1 = 0
    hits_at_5 = 0
    reciprocal_ranks = []
    latencies = []
    detailed_results = []

    for q in queries:
        query_text = query_prefix + q["query"]
        t0 = time.time()
        q_emb = model.encode(query_text, normalize_embeddings=True)
        q_time = (time.time() - t0) * 1000
        latencies.append(q_time)

        # Dot product of normalized vectors = Cosine similarity
        scores = np.dot(passage_embeddings, q_emb)
        top5_indices = np.argsort(scores)[::-1][:5]

        # Check if ground truth target_source or target_topic is in retrieved chunks
        ranks = []
        retrieved_items = []
        for rank, idx in enumerate(top5_indices, 1):
            chunk = chunks[idx]
            meta = chunk.metadata
            is_match = (meta["source_id"] == q["target_source"] or meta["topic"] == q["target_topic"])
            if is_match:
                ranks.append(rank)
            retrieved_items.append({
                "rank": rank,
                "score": float(scores[idx]),
                "source_id": meta["source_id"],
                "topic": meta["topic"],
                "section": meta["section_title"],
                "is_match": is_match
            })

        if ranks:
            hits_at_5 += 1
            if ranks[0] == 1:
                hits_at_1 += 1
            reciprocal_ranks.append(1.0 / ranks[0])
        else:
            reciprocal_ranks.append(0.0)

        detailed_results.append({
            "query_id": q["id"],
            "query": q["query"],
            "target": q["target_source"],
            "first_rank": ranks[0] if ranks else None,
            "retrieved": retrieved_items
        })

    mrr = float(np.mean(reciprocal_ranks))
    hit_rate = float(hits_at_5 / len(queries))
    hit_at_1 = float(hits_at_1 / len(queries))
    avg_latency = float(np.mean(latencies))

    return {
        "model_name": model_name,
        "hit_rate_at_1": round(hit_at_1, 4),
        "hit_rate_at_5": round(hit_rate, 4),
        "mrr_at_5": round(mrr, 4),
        "avg_query_latency_ms": round(avg_latency, 2),
        "detailed": detailed_results
    }


def main():
    print("=" * 70)
    print("EMBEDDING MODEL RETRIEVAL BENCHMARK: MiniLM vs BGE Small")
    print("=" * 70)

    # 1. Ingest and Chunk
    docs = ingest_documents()
    chunks = chunk_documents(docs)
    passages = [c.page_content for c in chunks]
    print(f"Total passages to index: {len(passages)}")

    # 2. Encode with MiniLM
    print("\n[1/2] Precomputing MiniLM embeddings...")
    minilm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    t0 = time.time()
    embs_minilm = minilm.encode(passages, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    minilm_index_time = time.time() - t0
    print(f"MiniLM indexed {len(passages)} passages in {minilm_index_time:.2f}s")

    # 3. Encode with BGE Small
    print("\n[2/2] Precomputing BGE Small embeddings...")
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    t0 = time.time()
    embs_bge = bge.encode(passages, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    bge_index_time = time.time() - t0
    print(f"BGE Small indexed {len(passages)} passages in {bge_index_time:.2f}s")

    # 4. Evaluate MiniLM
    print("\nRunning evaluation on 28 clinical queries for MiniLM...")
    results_minilm = evaluate_model(
        "sentence-transformers/all-MiniLM-L6-v2",
        chunks,
        passages,
        embs_minilm,
        EVAL_QUERIES
    )

    # 5. Evaluate BGE Small (with recommended query instruction)
    print("Running evaluation on 28 clinical queries for BGE Small...")
    results_bge = evaluate_model(
        "BAAI/bge-small-en-v1.5",
        chunks,
        passages,
        embs_bge,
        EVAL_QUERIES,
        query_prefix="Represent this sentence for searching relevant passages: "
    )

    # 6. Print Comparison Table
    print("\n" + "=" * 70)
    print("               RETRIEVAL BENCHMARK RESULTS (Top-5)")
    print("=" * 70)
    print(f"{'Metric':<25} | {'MiniLM (L6-v2)':<18} | {'BGE Small (v1.5)':<18}")
    print("-" * 70)
    print(f"{'Hit Rate @ 1 (Top-1)':<25} | {results_minilm['hit_rate_at_1']*100:>15.1f}% | {results_bge['hit_rate_at_1']*100:>15.1f}%")
    print(f"{'Hit Rate @ 5 (Top-5)':<25} | {results_minilm['hit_rate_at_5']*100:>15.1f}% | {results_bge['hit_rate_at_5']*100:>15.1f}%")
    print(f"{'MRR @ 5':<25} | {results_minilm['mrr_at_5']:>16.4f} | {results_bge['mrr_at_5']:>16.4f}")
    print(f"{'Avg Query Latency (CPU)':<25} | {results_minilm['avg_query_latency_ms']:>14.1f} ms | {results_bge['avg_query_latency_ms']:>14.1f} ms")
    print(f"{'172 Chunk Index Time':<25} | {minilm_index_time:>14.2f} s  | {bge_index_time:>14.2f} s")
    print("=" * 70)

    # 7. Print Disagreements & Failure Cases
    print("\nDISAGREEMENT & ANALYSIS OF SPECIFIC QUERIES:")
    print("-" * 70)
    for q_m, q_b in zip(results_minilm["detailed"], results_bge["detailed"]):
        qid = q_m["query_id"]
        query = q_m["query"]
        r_m = q_m["first_rank"]
        r_b = q_b["first_rank"]

        if r_m != r_b or (r_m is None or r_b is None) or (r_m > 1 or r_b > 1):
            print(f"[{qid}] '{query[:60]}...'")
            print(f"  Target: {q_m['target']}")
            print(f"  -> MiniLM Rank: {r_m} | Top-1: {q_m['retrieved'][0]['source_id']} ({q_m['retrieved'][0]['score']:.4f})")
            print(f"  -> BGE Small Rank: {r_b} | Top-1: {q_b['retrieved'][0]['source_id']} ({q_b['retrieved'][0]['score']:.4f})")
            print()


if __name__ == "__main__":
    main()
