
# Hybrid Retrieval using Reciprocal Rank Fusion (RRF)

This document describes the architecture, algorithm, corpus consistency guarantees, evaluation methodology, and measured benchmark results for **Phase 2.4: Hybrid RRF Retrieval** in the Clinical Guidelines Assistant.

> [!NOTE]
> Phase 2.4 delivers and evaluates `HybridRRFRetriever` as a **standalone, verified module**. Integration into the production `/chat` pipeline and out-of-domain (OOD) rejection gating are intentionally deferred to future phases.

---

## A. Overview

Clinical question answering places competing demands on a retrieval system:

1. **Dense semantic retrieval (`BGE Dense`):** Encodes queries and passages into dense vectors so paraphrases and clinical synonyms (e.g., *pyrosis* $\leftrightarrow$ *heartburn*, *fatty liver disease* $\leftrightarrow$ *steatotic liver disease*) match even without shared keywords. However, dense vectors can blur exact numbers, rare acronyms, or lookalike conditions with similar vocabulary.
2. **Sparse lexical retrieval (`BM25 Sparse`):** Scores exact token matches weighted by inverse document frequency (IDF), making it strong on medical abbreviations (`TIA`, `PrEP`, `MDR-TB`), drug names (`amoxicillin`), and exact cutoffs (`140/90`). However, BM25 fails when query phrasing uses synonyms absent from the text and matches unstopped common grammatical words.
3. **Hybrid retrieval via Reciprocal Rank Fusion (`Hybrid RRF`):** Combines candidate rankings from both retrievers using ordinal rank fusion rather than raw scores. Because dense cosine similarities (bounded in $[-1, 1]$) and BM25 scores (unbounded $\ge 0$) live on incompatible numerical scales, RRF avoids fragile score normalization by fusing 1-based ranks directly.

---

## B. Existing Architecture

The hybrid retriever builds directly on the existing Phase 2.1.2–2.3 retrieval components over the canonical **257-chunk clinical corpus** (`36` WHO, NIDDK, and MedlinePlus guideline sources across `8` clinical domains, `BGE_CHUNKING_VERSION = "2.1.2"`, `BGE_MAX_CHUNK_TOKENS = 480`).

### 1. BGE Small Dense Path (`src/rag/bge_embeddings.py`)
- **Model:** `BAAI/bge-small-en-v1.5` running on CPU (`device="cpu"`).
- **Embeddings:** `384`-dimensional L2-normalized vectors (`BGE_EMBEDDING_DIM = 384`, `BGE_NORMALIZE_EMBEDDINGS = True`, `BGE_MAX_SEQ_LENGTH = 512`).
- **Asymmetric Instruction Prefixing:** Queries receive the retrieval instruction prefix `"Represent this sentence for searching relevant passages: "` via `BGEEmbeddings.embed_query()`, whereas indexed document chunks are embedded without any prefix.
- **Vector Store:** Persistent Chroma collection `clinical_guidelines_v2` (`DEFAULT_COLLECTION_NAME` in `src/rag/bm25_retriever.py`), returning cosine distances converted to cosine similarity via $\text{sim} = 1 - \text{distance}$.

### 2. BM25Okapi Sparse Path (`src/rag/bm25_retriever.py`)
- **Scoring Engine:** `rank_bm25.BM25Okapi` with standard parameters $k_1 = 1.5$ and $b = 0.75$, persisted to `data/bm25/bm25_index.pkl`.
- **Medical Tokenizer (`tokenize_medical_text()`):**
  - Lowercases text and extracts alphanumeric/hyphenated/underscored tokens with `\b[a-z0-9]+(?:[-_][a-z0-9]+)*\b`.
  - Preserves medical abbreviations and measurements (`hba1c`, `ckd`, `copd`, `egfr`, `73m2`).
  - Expands hyphenated compounds (e.g., `type-2` emits `["type-2", "type", "2"]`) so hyphenated and unhyphenated queries both match.
  - Strips punctuation such as slashes and parentheses without stemming, synonym expansion, or stopword removal.
  - Breaks raw BM25 score ties deterministically by `(-score, chunk_id)`.

### Architecture Diagram

```mermaid
flowchart TD
    Q["User Query (Raw String)"] --> BGE["BGE Dense Backend (BAAI/bge-small-en-v1.5, 384-dim CPU)"]
    Q --> BM25["BM25 Sparse Backend (BM25Okapi + tokenize_medical_text)"]

    BGE -->|"Query Chroma clinical_guidelines_v2 (Cosine Distance)"| DP["Dense Candidate Pool (Top 20, 1-based Ranks)"]
    BM25 -->|"Search data/bm25/bm25_index.pkl (Exact Lexical Match)"| SP["BM25 Candidate Pool (Top 20, 1-based Ranks)"]

    DP --> UNION["Candidate Union by chunk_id"]
    SP --> UNION

    UNION --> RRF["Reciprocal Rank Fusion (k = 60, w_dense = 1.0, w_bm25 = 1.0)"]
    RRF --> SORT["Deterministic 4-Tuple Tie-Break Sort"]
    SORT --> OUT["Top-K Fused Results (top_k = 5, List of Dicts + Enriched Documents)"]
```

---

## C. Hybrid RRF Algorithm

Implemented in `HybridRRFRetriever` ([src/rag/hybrid_retriever.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/hybrid_retriever.py)) using constants from [src/config.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/config.py#L60-L64):

### Configured Parameters
| Constant | Value | Role |
|---|---:|---|
| `RRF_K_CONSTANT` | `60` | Rank smoothing constant $k$ |
| `HYBRID_CANDIDATE_POOL_SIZE` | `20` | Candidates fetched from each backend before fusion |
| `HYBRID_DENSE_WEIGHT` | `1.0` | Weight applied to BGE dense rank contribution |
| `HYBRID_BM25_WEIGHT` | `1.0` | Weight applied to BM25 sparse rank contribution |
| Default `top_k` | `5` | Final number of fused results returned |

### RRF Formula
For every unique `chunk_id` $d$ present in the union of the dense top-20 pool and the BM25 top-20 pool:

$$\text{RRF}(d) = \sum_{i \in \{\text{dense},\,\text{bm25}\}} \mathbb{I}\!\left[d \in \text{Pool}_i\right] \cdot \frac{w_i}{k + \text{rank}_i(d)}$$

Where:
- $\text{rank}_i(d) \in \{1, 2, \dots, 20\}$ is the **1-based rank** of chunk $d$ in retriever $i$.
- A chunk absent from a retriever's top-20 candidate pool contributes **$0$** from that retriever.
- A chunk retrieved by both backends accumulates contributions from both.

### Deterministic 4-Tuple Tie-Breaking Policy
To ensure reproducible ordering independent of Python set iteration order and unbiased toward either backend, fused candidates are sorted by the following 4-tuple key:

1. **Higher RRF score** (`-rrf_score`, descending).
2. **Better best individual rank across retrievers** (`min` of active ranks $\in \{1, \dots, 20\}$, ascending).
3. **Better combined rank sum** (`eff_dense_rank + eff_bm25_rank`, ascending), where an unretrieved backend is penalized as `candidate_pool_size + 1` ($= 21$).
4. **Lexicographically smaller `chunk_id`** (`chunk_id`, ascending).

### Worked Numerical Example (`k = 60`, `pool_size = 20`, `weights = 1.0`)

Suppose a query retrieves the following candidates:

| Candidate `chunk_id` | Dense Rank | BM25 Rank | RRF Calculation | `rrf_score` (6 dec.) | Best Rank | Combined Rank |
|---|---:|---:|---|---:|---:|---:|
| `chunk_b_both` | `2` | `3` | $\frac{1.0}{60 + 2} + \frac{1.0}{60 + 3} = \frac{1}{62} + \frac{1}{63}$ | `0.032002` | `2` | $2 + 3 = 5$ |
| `chunk_a_dense_only` | `1` | `None` | $\frac{1.0}{60 + 1} + 0 = \frac{1}{61}$ | `0.016393` | `1` | $1 + 21 = 22$ |
| `chunk_c_bm25_only` | `None` | `1` | $0 + \frac{1.0}{60 + 1} = \frac{1}{61}$ | `0.016393` | `1` | $21 + 1 = 22$ |

- **Final Order:** `1. chunk_b_both` $\rightarrow$ `2. chunk_a_dense_only` $\rightarrow$ `3. chunk_c_bm25_only`.
- **Why:** `chunk_b_both` wins by Tie-Breaker 1 (`0.032002 > 0.016393`). `chunk_a_dense_only` and `chunk_c_bm25_only` tie on RRF score (`0.016393`), tie on best rank (`1`), and tie on combined rank (`22`), so Tie-Breaker 4 selects `"chunk_a_dense_only" < "chunk_c_bm25_only"` lexicographically.

---

## D. Corpus Consistency

Before running fusion when `verify_corpus=True`, `verify_corpus_consistency()` ([src/rag/hybrid_retriever.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/hybrid_retriever.py#L78-L188)) verifies that Chroma and BM25 index the exact same corpus snapshot:

1. **Non-empty & Duplicate-Free Chunk IDs:** Checks that `bm25_retriever.chunk_ids` and Chroma `ids` are non-empty, contain no blank IDs, and contain no duplicates.
2. **Chroma Record-ID / Metadata Parity:** Verifies `record_id == metadata["chunk_id"]` for every Chroma record.
3. **Count & Set Parity:** Checks `len(chroma_ids) == len(bm25_chunk_ids)` and `set(bm25_chunk_ids) == set(chroma_ids)`, reporting missing ID samples from either side on mismatch.
4. **Cryptographic Fingerprint Validation:** Recomputes `compute_corpus_fingerprint()` (SHA-256 over sorted `chunk_id::content_hash\n` lines) across the `257` Chroma documents and verifies equality with `bm25_retriever.corpus_fingerprint` (`aacd64badca2062a9cb22286e72ea3844279aaa54b6dd82a9e59b151eedd641b`).
5. **No Automatic Index Rebuilding:** Any discrepancy raises `CorpusInconsistencyError` immediately instead of silently rebuilding an index. Automatic rebuilding during evaluation or serving could overwrite curated disk artifacts or mask corpus drift. Similarly, read-only instantiation calls `BM25Retriever.load()` rather than `BM25Retriever.load_or_build()`.
6. **Why `clinical_guidelines_v2` Is Used Instead of Legacy `CHROMA_COLLECTION_NAME`:** `src/config.py` retains `CHROMA_COLLECTION_NAME = "clinical_guidelines"` for legacy MiniLM compatibility, whereas the Phase 2.1.2–2.3 BGE/BM25 pipeline indexes `257` section-aware chunks into `DEFAULT_COLLECTION_NAME = "clinical_guidelines_v2"` ([src/rag/bm25_retriever.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/bm25_retriever.py#L41)).

---

## E. Evaluation Methodology

The comparative benchmark in [scripts/evaluate_hybrid_rrf.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/scripts/evaluate_hybrid_rrf.py) evaluates all three retrievers across **56 total queries** at `top_k = 5` on identical raw query strings:

| Dataset | Count | Source File | Labels & Metrics |
|---|---:|---|---|
| **Standard Clinical** | `28` | [tests/eval_embeddings.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/tests/eval_embeddings.py) (`EVAL_QUERIES`) | Source-level labels (`target_source` across `8` domains). Computes **Source Hit@1, Hit@3, Hit@5** and **Source MRR@5**. |
| **Hard Clinical** | `12` | [tests/eval_hard_queries.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/tests/eval_hard_queries.py) (`HARD_CLINICAL_EVAL_QUERIES`) | Verified chunk & source labels across `6` challenge categories (`2` each: `medical_abbreviations`, `synonyms`, `numerical_thresholds`, `multi_concept`, `closely_related_conditions`, `exact_clinical_terminology`). Computes **Chunk Hit@1, Hit@3, Hit@5, Chunk MRR@5** (using the earliest matched expected chunk rank), **Source Hit@1/5**, and per-category breakdown. |
| **OOD / Irrelevant** | `16` | [scripts/audit_retrieval_and_thresholds.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/scripts/audit_retrieval_and_thresholds.py) (`IRRELEVANT_QUERIES`) | Non-medical queries across `7` domains. **No Hit@K, MRR, precision, or recall** is computed; reports score distributions (`min`, `max`, `mean`, `median`), BM25 zero-score counts, Hybrid underlying backend scores, and top-1 source agreement. |

### Metric Definitions
- $\text{Hit@}K = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\left(1 \le \text{rank}_i \le K\right) \times 100\%$
- $\text{MRR@}5 = \frac{1}{N}\sum_{i=1}^{N} \text{rr}_i$, where $\text{rr}_i = \frac{1}{\text{rank}_i}$ if $1 \le \text{rank}_i \le 5$, else $0$.

### Timing & Determinism Protocol
- **Excluded Initialization:** Model weight loading, Chroma `PersistentClient` setup, `BM25Retriever.load()`, `verify_corpus_consistency()`, and `verify_dataset_against_index()` run before timing starts.
- **Warm-Up & Repetitions:** `3` unmeasured warm-up calls per retriever (`1` standard, `1` hard, `1` OOD query), followed by **`5` timed repetitions per query** (`56 × 5 = 280` timed calls per retriever) using `time.perf_counter()` in milliseconds. Normalization, metrics, and determinism comparisons happen strictly outside the timed interval.
- **Determinism Check:** Compares the ranked `top_k = 5` `chunk_id` lists across all `5` repetitions for every query (`56` per retriever).

---

## F. Actual Benchmark Results

All results below are directly measured from `scripts/evaluate_hybrid_rrf.py` on the `257`-chunk corpus (`12 / 12` hard queries validated with `all_valid=True`).

### 1. Standard Clinical Queries (`28` Queries — Exact Target Source Match)

| Metric | BGE Dense | BM25 Sparse | Hybrid RRF |
|---|---:|---:|---:|
| **Source Hit@1** | 92.86% | 100.00% | 96.43% |
| **Source Hit@3** | 100.00% | 100.00% | 100.00% |
| **Source Hit@5** | 100.00% | 100.00% | 100.00% |
| **Source MRR@5** | 0.9583 | 1.0000 | 0.9821 |

### 2. Hard Clinical Queries (`12` Queries — Chunk & Source Match)

| Metric | BGE Dense | BM25 Sparse | Hybrid RRF |
|---|---:|---:|---:|
| **Chunk Hit@1** | 100.00% | 91.67% | 91.67% |
| **Chunk Hit@3** | 100.00% | 100.00% | 100.00% |
| **Chunk Hit@5** | 100.00% | 100.00% | 100.00% |
| **Chunk MRR@5** | 1.0000 | 0.9583 | 0.9583 |
| **Source Hit@1** | 100.00% | 100.00% | 100.00% |
| **Source Hit@5** | 100.00% | 100.00% | 100.00% |

#### Per-Category Hard Query Breakdown (`Chunk Hit@1 / Hit@5 / MRR@5`)
| Challenge Category | Queries | BGE Dense | BM25 Sparse | Hybrid RRF |
|---|---:|:---:|:---:|:---:|
| `medical_abbreviations` | 2 | 100% / 100% / 1.000 | 100% / 100% / 1.000 | 100% / 100% / 1.000 |
| `synonyms` | 2 | 100% / 100% / 1.000 | 100% / 100% / 1.000 | 100% / 100% / 1.000 |
| `numerical_thresholds` | 2 | 100% / 100% / 1.000 | 50% / 100% / 0.750 | 50% / 100% / 0.750 |
| `multi_concept` | 2 | 100% / 100% / 1.000 | 100% / 100% / 1.000 | 100% / 100% / 1.000 |
| `closely_related_conditions` | 2 | 100% / 100% / 1.000 | 100% / 100% / 1.000 | 100% / 100% / 1.000 |
| `exact_clinical_terminology` | 2 | 100% / 100% / 1.000 | 100% / 100% / 1.000 | 100% / 100% / 1.000 |

### 3. Head-to-Head Disagreement Summary (`40` In-Domain Queries)
Only `3` queries out of `40` produced ranking differences across the three retrievers:
- **`q01` (Standard — Heart Attack Warning Signs):** BGE ranked `medlineplus_heart_attack` at `Rank 2` (behind `who_cardiovascular`); BM25 ranked it `Rank 1`, and **Hybrid RRF fused it to `Rank 1`** (Hybrid improves over BGE).
- **`q07` (Standard — Acute Kidney Injury / Dialysis):** BM25 ranked `medlineplus_kidney_failure` at `Rank 1`, BGE ranked it `Rank 3` (behind `niddk_diabetic_kidney_disease` and `niddk_chronic_kidney_disease`), and **Hybrid RRF ranked `niddk_chronic_kidney_disease` 1st and `medlineplus_kidney_failure` 2nd** (losing 1 top-1 rank vs BM25 while improving over BGE).
- **`hard_q06` (Hard — Adult BMI 25 / 30 Cutoffs):** BGE ranked target chunk `who_obesity_chunk_002_682182b4` at `Rank 1`; BM25 and Hybrid RRF both ranked it `Rank 2` (within `who_obesity`).

> [!IMPORTANT]
> On this 257-chunk benchmark, **Hybrid RRF does not outperform both standalone retrievers simultaneously**: BM25 leads Standard Source Hit@1 (`100.00%` vs Hybrid `96.43%`), while BGE Dense leads Hard Chunk Hit@1 (`100.00%` vs Hybrid `91.67%`). All three retrievers tie at `100.00%` Hit@3 and Hit@5 on both clinical datasets, demonstrating balanced rank fusion rather than universal top-1 dominance on a relatively small 257-chunk corpus.

### 4. Determinism Verification
| Retriever | Total Queries | Deterministic (`5/5` Reps Match) | Inconsistent |
|---|---:|---:|---:|
| **BGE Dense** | 56 | 56 | 0 |
| **BM25 Sparse** | 56 | 56 | 0 |
| **Hybrid RRF** | 56 | 56 | 0 |

---

## G. OOD Findings and Limitations

### Observed OOD Top-1 Score Distributions (`16` Non-Medical Queries)
| Retriever | Score Metric | Min | Max | Mean | Median |
|---|---|---:|---:|---:|---:|
| **BGE Dense** | Cosine Similarity | 0.4382 | 0.5544 | 0.4961 | 0.4996 |
| **BM25 Sparse** | Raw BM25 Score | 6.7805 | 18.9459 | 12.9824 | 12.6358 |
| **Hybrid RRF** | Fused RRF Score | 0.0164 | 0.0323 | 0.0295 | 0.0306 |

Additional OOD observations:
- **BM25 Top-1 Zero-Score Count:** `0 / 16` (`0 / 80` across top-5; `0 / 320` across top-20 pools).
- **Hybrid Top-1 Backend Contributions:** `0 / 16` had `bm25_score == 0.0`, while `1 / 16` (`irr_02`) had `bm25_score = None` (absent from BM25 top-20 pool).
- **Top-1 Source Agreement:** BGE=BM25 `1/16`, BGE=Hybrid `3/16`, BM25=Hybrid `4/16`, All 3 `1/16` (`irr_07` $\rightarrow$ `who_parkinsons`).

### Key Findings & OOD Limitations
1. **Common-Token Overlap Makes Positive BM25 Scores Misleading:** Because `tokenize_medical_text()` has no stopword filtering, every OOD natural-language question matches ubiquitous words in the 257-chunk medical corpus (`and` in `253/257` chunks, `of` in `244`, `in` in `233`, `the` in `229`, `to` in `224`, `a` in `221`, `for` in `196`, `is` in `185`, `what` in `54`, `how` in `42`), plus occasional out-of-context homographs (such as `"c"` from C++ matching `"Hepatitis C"` in `irr_03`, or `"who"` matching World Health Organization in `irr_08`). None of the true technical OOD domain words (`docker`, `python`, `coroutines`, `pcb`, `ohm`, `wimbledon`, `turbochargers`) appear in the corpus vocabulary. Positive BM25 scores (`6.78–18.95`) therefore indicate function-word matching, not topical relevance.
2. **BM25 Always Returns `top_k` Candidates (Even at Score `0`):** Even if a query yields `0.0` BM25 scores across all documents, `BM25Retriever.search()` sorts all `257` chunks by `(-score, chunk_id)[:top_k]` and returns `top_k` lexicographically ordered chunks. `HybridRRFRetriever` adds rank credit `bm25_weight / (k + rank)` to every candidate in `bm25_pool`, regardless of whether its raw BM25 score reflects true relevance.
3. **Why RRF Scores Are Not Relevance Probabilities:** Notice that the maximum possible equal-weight RRF score (`k = 60`) for a rank-1 hit in both backends is $\frac{2}{61} \approx 0.032787$, while the observed OOD maximum was `0.0323` (`irr_15`, where both backends happened to rank `who_cardiovascular` highly on generic terms like `difference`, `between`, `open`, `market`, `operations`, `central`). Because RRF sums bounded inverse ranks without inspecting absolute semantic similarity or lexical rarity, an RRF score measures **inter-retriever rank consensus**, never probability of relevance.
4. **OOD Rejection Is Not Implemented:** Neither `HybridRRFRetriever` nor its underlying backends reject OOD queries today. Any OOD gate must evaluate calibrated relevance signals outside RRF fusion.

### Detailed Case Study: `irr_02` Zero-Overlap & Deterministic Tie-Breaking
For `irr_02` (*"What is the difference between asynchronous coroutines and threads in Python?"*):
- **Pool Overlap:** The BGE top-20 pool and BM25 top-20 pool shared **`0` overlapping `chunk_id`s**.
- **Equal RRF Tie:**
  - Dense Rank 1 (`who_covid19_chunk_007_e3d76790`, `dense_sim = 0.5544`, not in BM25 top-20): $\text{RRF} = \frac{1}{61} = 0.016393$, `best_rank = 1`, `combined_rank = 1 + 21 = 22`.
  - BM25 Rank 1 (`who_dengue_chunk_006_b6c8f89b`, `bm25_score = 11.0934`, not in Dense top-20): $\text{RRF} = \frac{1}{61} = 0.016393$, `best_rank = 1`, `combined_rank = 21 + 1 = 22`.
- **Tie Resolution:** Equal on Tie-Breakers 1, 2, and 3, Tie-Breaker 4 compares `chunk_id` strings: `"who_covid19_chunk_007_e3d76790" < "who_dengue_chunk_006_b6c8f89b"`. Thus `who_covid19_chunk_007_e3d76790` takes Hybrid Rank 1 with `bm25_score = None` and `rrf_score = 0.0164`.

---

## H. Performance Analysis

Measured latencies (`ms` via `time.perf_counter()`, `5` repetitions per query after `3` warm-up runs; initialization and verification excluded):

| Query Group | Calls / Retriever | Retriever | Mean (ms) | Median (ms) | P95 (ms) | Std Dev (ms) |
|---|---:|---|---:|---:|---:|---:|
| **Overall (56q)** | 280 | **BGE Dense** | 25.412 | 24.780 | 33.428 | 4.546 |
| **Overall (56q)** | 280 | **BM25 Sparse** | 0.788 | 0.692 | 1.370 | 0.308 |
| **Overall (56q)** | 280 | **Hybrid RRF** | 29.061 | 28.890 | 37.277 | 4.723 |
| **Standard (28q)** | 140 | **BGE Dense** | 25.896 | 25.288 | 34.707 | 4.801 |
| **Standard (28q)** | 140 | **BM25 Sparse** | 0.689 | 0.639 | 1.140 | 0.233 |
| **Standard (28q)** | 140 | **Hybrid RRF** | 25.746 | 25.248 | 31.405 | 3.287 |
| **Hard (12q)** | 60 | **BGE Dense** | 26.790 | 25.940 | 34.152 | 4.531 |
| **Hard (12q)** | 60 | **BM25 Sparse** | 1.169 | 1.126 | 1.802 | 0.287 |
| **Hard (12q)** | 60 | **Hybrid RRF** | 32.832 | 32.130 | 40.092 | 4.737 |
| **OOD (16q)** | 80 | **BGE Dense** | 23.532 | 23.022 | 30.345 | 3.415 |
| **OOD (16q)** | 80 | **BM25 Sparse** | 0.677 | 0.617 | 0.994 | 0.196 |
| **OOD (16q)** | 80 | **Hybrid RRF** | 32.032 | 32.048 | 35.647 | 1.954 |

### Why Hybrid RRF Latency Exceeds Standalone BGE Dense
- **Dominant Cost:** CPU transformer query encoding (`BGEEmbeddings.embed_query()`) drives $\sim 23\text{–}27\text{ ms}$ of every dense or hybrid request, whereas pure BM25 executes in $\sim 0.7\text{–}1.2\text{ ms}$.
- **Candidate Pool Overhead (`+3.65 ms` overall mean):** Standalone BGE and BM25 retrieve `top_k = 5` directly, whereas `HybridRRFRetriever` retrieves `candidate_pool_size = 20` full documents and metadata dicts from Chroma, retrieves `top_k = 20` from BM25, builds the candidate union (`20–40` items), enriches `Document` metadata copies, and performs the 4-tuple sort. This extra backend fetch and Python fusion account for the modest difference (`29.061 ms` vs `25.412 ms` mean, `37.277 ms` vs `33.428 ms` P95).

---

## I. Current Implementation Status

| Component / Capability | Status | Reference |
|---|---|---|
| Configuration constants (`RRF_K_CONSTANT`, weights, pool size) | **Completed** | [src/config.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/config.py#L60-L64) |
| Standalone `HybridRRFRetriever` & corpus consistency checks | **Completed** | [src/rag/hybrid_retriever.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/hybrid_retriever.py) |
| Hybrid RRF unit test suite (`31` unit tests; `75/75` full suite passing) | **Completed** | [tests/test_hybrid_retriever.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/tests/test_hybrid_retriever.py) |
| Hard clinical evaluation dataset (`12` verified chunk-level queries) | **Completed** | [tests/eval_hard_queries.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/tests/eval_hard_queries.py) |
| 3-way comparative evaluation script (`56` queries × `5` reps) | **Completed** | [scripts/evaluate_hybrid_rrf.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/scripts/evaluate_hybrid_rrf.py) |
| Architecture & benchmark documentation | **Completed** | [docs/hybrid_retrieval_rrf.md](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/docs/hybrid_retrieval_rrf.md) |
| Production `/chat` pipeline integration (`src/rag/chain.py`, `src/main.py`) | **Not implemented** | Deferred to a later integration phase |
| OOD rejection threshold / confidence gating | **Not implemented** | Deferred; kept strictly separate from RRF |

---

## J. Future Improvements (Proposed — Not Implemented)

The following improvements are proposed based on the measured findings above and have **not** been implemented in the current codebase:

1. **Stopword Handling & Tokenizer Refinement:** Filter non-clinical grammatical stopwords (`the`, `and`, `of`, `in`, `is`, `what`, `how`) during BM25 indexing and querying while carefully preserving single-letter/alphanumeric clinical entities (`vitamin c`, `hepatitis c`, `type 2`, `140/90`).
2. **BM25 Score-Aware Candidate Filtering:** Exclude `bm25_score <= 0.0` candidates from entering `bm25_pool` prior to RRF scoring so purely lexicographic tie-filler results cannot earn positive rank credit.
3. **Hybrid Confidence or Relevance Gating (Separate from RRF):** Evaluate a calibrated relevance signal—such as raw BGE cosine similarity thresholds or a lightweight cross-encoder reranker over top-$K$ fused candidates—rather than thresholding RRF scores.
4. **Dedicated OOD Detection:** Introduce an explicit OOD / clinical-intent detector ahead of retrieval or generation so out-of-scope queries (software, hardware, sports) are gracefully declined without hallucinated clinical citations.
5. **Larger & Independently Labelled Evaluation Benchmarks:** Expand chunk-level ground truth beyond `12` hard queries and `257` chunks—including multi-document conflicting guidelines and graded relevance judgments—to better stress-test Hit@1 discrimination where single-query swings currently equal `8.33%`.
