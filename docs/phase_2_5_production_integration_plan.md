# Phase 2.5 — Step 1: Production Hybrid RRF Integration & Architecture Audit

This document presents the **read-only architecture audit and integration plan** for introducing Phase 2.4 Hybrid RRF retrieval (`BGE Small Dense + BM25 Sparse`) into the production Clinical Guidelines Assistant pipeline.

> [!IMPORTANT]
> **Audit & Planning Only:** No production application files, tests, configuration constants, or Chroma/BM25 indexes have been modified yet. Legacy production behavior remains active and untouched.

---

## 1. Current Production Architecture & Execution Path

The live API entrypoint is `POST /chat` in [src/main.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/main.py#L83-L124), which delegates every turn to the compiled LangGraph `StateGraph` in [src/agent/graph.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/agent/graph.py#L168-L196). The standalone Phase 2.4 `HybridRRFRetriever` in [src/rag/hybrid_retriever.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/hybrid_retriever.py) is **not connected** to any production node.

### Exact Production Execution Flow
1. **HTTP Request & Session Lookup ([src/main.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/main.py#L42-L96)):**
   - Validates non-empty `message` and `conversation_id`.
   - Fetches `chat_history` from the in-memory `conversations` dictionary (`Dict[str, List[Dict[str, str]]]`) and invokes `workflow_app.invoke({"query": req.message, "chat_history": chat_history})`.
2. **Safety Router Node (`route_query`, [src/agent/graph.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/agent/graph.py#L55-L76)):**
   - Formats `chat_history` + `query` into `ROUTER_TEMPLATE` and invokes Groq LLM (`ChatGroq(model="openai/gpt-oss-20b", temperature=0.1, max_tokens=512)` from [src/rag/chain.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/chain.py#L17-L21)).
   - Routes to one of three paths (defaulting to `"general-info"` if neither `"emergency"` nor `"out-of-scope"` appears in the LLM output):
     - **`emergency`** $\rightarrow$ `handle_emergency` (`sources: []`) $\rightarrow$ `update_history` $\rightarrow$ `END` (bypasses `reformulate` and retrieval).
     - **`out-of-scope`** $\rightarrow$ `handle_out_of_scope` (`sources: []`) $\rightarrow$ `update_history` $\rightarrow$ `END` (bypasses `reformulate` and retrieval).
     - **`general-info`** $\rightarrow$ `reformulate`.
   - *(Note: [src/agent/router.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/agent/router.py) is a legacy prototype script not imported by FastAPI.)*
3. **Multi-Turn Query Reformulation (`reformulate_query`, [src/agent/graph.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/agent/graph.py#L134-L145)):**
   - If `chat_history` is empty, copies `state["query"]` directly into `reformulated_query`.
   - Otherwise invokes Groq LLM with `REFORMULATE_TEMPLATE` (`temperature=0.1`) to rewrite follow-up turns into a standalone search query.
4. **RAG Chain Invocation (`handle_general_info`, [src/agent/graph.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/agent/graph.py#L147-L151)):**
   - Invokes `get_rag_chain()` $\rightarrow$ `conditional_generate({"question": req_query})` in [src/rag/chain.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/chain.py#L105-L154).
5. **Dense Retrieval & Distance Gate (`retrieve_and_gate`, [src/rag/chain.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/chain.py#L47-L81)):**
   - Calls `get_vector_store()` ([src/rag/vector_store.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/vector_store.py#L42-L61)), which caches `HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")` on CPU and opens Chroma collection `"clinical_guidelines"`.
   - Calls `vectorstore.similarity_search_with_score(query, k=4)`, returning `(Document, squared_l2_distance)` pairs.
   - Evaluates `best_score = docs_and_scores[0][1] if docs_and_scores else float("inf")`. If `best_score > RELEVANCE_THRESHOLD` (`1.2`), returns `{"context": "GATE_REJECTED", "docs": []}` and `conditional_generate()` returns a safe fallback message with `sources: []`.
6. **LLM Generation, Output Guardrail & Response ([src/rag/chain.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/chain.py#L83-L144)):**
   - Joins top `4` chunk contents with `\n\n` into `{context}` inside `PROMPT_TEMPLATE` and invokes Groq LLM.
   - Runs `output_guardrail(raw_response)`, blocking any response matching numeric dosage units (`\d+\.?\d*\s*(mg|mcg|ml|g|units|iu)\b`) or personalized directives (`\b(you should take|your treatment plan|I recommend that you|prescribe)\b`) with `sources: []`.
   - If not blocked and not empty / `"i don't know"`, appends `DISCLAIMER` and deduplicated `sources` (`[{"title": ..., "url": ...}]` via `extract_sources_list()`).
7. **History Retention (`update_history`, [src/agent/graph.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/agent/graph.py#L153-L166)):**
   - Executes on **every** terminal branch (`emergency`, `out-of-scope`, `general-info`), appending `{"role": "user", "content": query}` and `{"role": "assistant", "content": response}` whenever both are non-empty, capped at the last `4` turns (`8` messages).

---

## 2. Existing Production Baseline vs Phase 2.4 Standalone Configuration

| Dimension | Current Production (`/chat`) | Phase 2.4 Standalone (`HybridRRFRetriever`) |
|---|---|---|
| **Retriever Type** | Single-backend Dense (`Chroma.similarity_search_with_score`) | Dual-backend Hybrid (`BGE Dense` + `BM25Okapi` via RRF) |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` (symmetric) | `BAAI/bge-small-en-v1.5` (asymmetric query instruction prefix) |
| **Chroma Collection** | `"clinical_guidelines"` (hardcoded in `src/rag/vector_store.py:56`) | `"clinical_guidelines_v2"` (`DEFAULT_COLLECTION_NAME` in `src/rag/bm25_retriever.py:41`) |
| **Indexed Chunk Count** | **`107` chunks** (legacy 1000-char `RecursiveCharacterTextSplitter`) | **`257` chunks** (`BGE_CHUNKING_VERSION = "2.1.2"`, section-aware $\le 480$ tokens) |
| **Collection Distance Space** | Chroma `metadata=None` (default **squared L2** distance) | Explicit `hnsw:space='cosine'`, `embedding_dimension=384` |
| **BGE Compatibility** | **Incompatible:** `"clinical_guidelines"` holds MiniLM vectors over `107` chunks | **Native:** `"clinical_guidelines_v2"` + `data/bm25/bm25_index.pkl` share identical `257` chunks (SHA-256 `aacd64ba...`) |
| **Relevance Gate** | `RELEVANCE_THRESHOLD = 1.2` on MiniLM squared L2 (`best_score > 1.2` rejects) | **Not implemented** (RRF outputs ordinal rank sums in `[0.0164, 0.0328]`) |
| **Context Passed to LLM** | Top `k=4` chunk `page_content` strings joined by `\n\n` | Returns `top_k` (`5` default) dicts with enriched `Document` objects (`title` and `url` metadata verified present) |
| **Deployment Pre-Caching (`render.yaml`)** | Pre-downloads `all-MiniLM-L6-v2` during build | Not yet in `render.yaml`; relies on `BAAI/bge-small-en-v1.5` + `data/bm25/bm25_index.pkl` |

---

## 3. Target Production Architecture

The target design inserts a single feature-flag dispatch (`RAG_RETRIEVAL_MODE=legacy|hybrid`) and calibrated multi-signal gating inside `src/rag/chain.py`, leaving FastAPI schemas, LangGraph routing, reformulation, LLM prompts, `output_guardrail()`, and history management intact.

```mermaid
flowchart TD
    U["POST /chat (message, conversation_id)"] --> HIST["Load In-Memory chat_history"]
    HIST --> ROUTER["LangGraph Router Node (Safety & Scope Classification via Groq LLM)"]

    ROUTER -->|"emergency"| EMG["handle_emergency (Static Alert, sources = [])"]
    ROUTER -->|"out-of-scope"| OOS["handle_out_of_scope (Personalized Advice Refusal, sources = [])"]
    ROUTER -->|"general-info"| REF["reformulate_query (Standalone Query from Last 4 Turns)"]

    REF --> FLAG{"Feature Flag: RAG_RETRIEVAL_MODE"}

    FLAG -->|"legacy (Default)"| LEG["Legacy Singleton: MiniLM + clinical_guidelines (k=4, L2 Gate <= 1.2)"]
    FLAG -->|"hybrid"| HYB["Hybrid Singleton: BGE + BM25 on clinical_guidelines_v2 (Pool=20 -> Top-K)"]

    HYB --> VAL["Candidate Relevance Validation (Dense Similarity + BM25 Score Quality + Corpus Health)"]
    VAL --> GATE{"Calibrated Confidence & OOD Gate (Uses Dense/BM25 Signals, Never RRF Score)"}

    GATE -->|"Unsupported / OOD / Low Confidence"| FALLBACK["Safe Refusal Fallback (No LLM Grounded Claim, sources = [])"]
    GATE -->|"Supported Clinical Context"| LLM["Groq LLM Generation (Strict Context-Only PROMPT_TEMPLATE)"]
    LEG -->|"Best L2 <= 1.2"| LLM
    LEG -->|"Best L2 > 1.2"| FALLBACK

    LLM --> GUARD["output_guardrail() Regex Check (Dosage Units & Personalized Advice)"]
    GUARD -->|"Blocked or I don't know"| SAFE["Blocked Notice or Safe Fallback (sources = [])"]
    GUARD -->|"Passed"| RESP["Append DISCLAIMER + Deduplicated Sources (title, url)"]

    EMG --> UPD["update_history (Keep Last 4 Turns)"]
    OOS --> UPD
    FALLBACK --> UPD
    SAFE --> UPD
    RESP --> UPD
    UPD --> OUT["ChatResponse JSON"]
```

---

## 4. Relevance Signal Calibration & OOD Strategy

### 1. Separating Signals from `HybridRRFRetriever`
Each candidate returned by `HybridRRFRetriever.retrieve()` exposes:
- **`dense_similarity`:** Cosine similarity (`1.0 - cosine_distance`) from `clinical_guidelines_v2` (or `None` if absent from dense top-20 pool). Measures semantic proximity directly.
- **`bm25_score`:** Raw unbounded BM25Okapi score from `data/bm25/bm25_index.pkl` (or `None` if absent from BM25 top-20 pool).
- **`rrf_score`:** Rank-aggregated sum $\sum w_i / (60 + \text{rank}_i)$.

### 2. Why `rrf_score` Must Never Be Used as a Probability or Confidence Threshold
RRF depends strictly on ordinal rank positions ($1 \dots 20$), discarding absolute score magnitude. With `k = 60` and equal `1.0` weights, the theoretical maximum is $\frac{2}{61} \approx 0.032787$. During Phase 2.4 Step 5 evaluation over `16` non-medical OOD queries, Hybrid RRF still produced `rrf_score` in **`[0.0164, 0.0323]`** (mean `0.0295`, median `0.0306`)—nearly reaching the theoretical maximum (`0.0323` on economics query `irr_15`) purely because both backends returned `20` ordered candidates. Therefore, thresholding `rrf_score` cannot separate valid clinical queries from OOD queries.

### 3. Evaluation-Based Threshold Calibration Procedure (No Invented Values)
Before activating `RAG_RETRIEVAL_MODE=hybrid` in production, run an empirical calibration pass across the `40` clinical queries (`28` standard + `12` hard) versus the `16` OOD queries (already bounded in Step 5 to BGE cosine similarity `[0.4382, 0.5544]` and BM25 `[6.7805, 18.9459]`):
1. **Record Joint Distributions:** Collect `max(dense_similarity)` across top-$K$ fused candidates, top-1 `dense_similarity`, `max(bm25_score)`, and `(dense_rank, bm25_rank)` agreement across all `40` clinical vs `16` OOD queries.
2. **Compute BGE Similarity Overlap Band:** Compare $\min(\text{clinical top-1 dense\_similarity})$ against $\max(\text{OOD top-1 dense\_similarity}) = 0.5544$ (extending the Phase 2.2.1 `scripts/audit_retrieval_and_thresholds.py` overlap methodology to the combined 40-clinical / 16-OOD benchmark).
3. **Select Thresholds via Objective Sweep:** Sweep candidate dense cosine thresholds over the observed boundary to inspect true-positive rate (clinical queries accepted without false rejection) versus true-negative rate (OOD queries rejected). Do **not** hardcode arbitrary constants prior to observing this 40-vs-16 separation sweep; if dense overlap exists, evaluate combining the dense similarity floor with a secondary lexical-support rule or margin check rather than relying on BM25 `score > 0`.

---

## 5. BM25 Candidate Filtering & Disagreement Handling

1. **Zero BM25 Scores (`bm25_score == 0.0`):** `BM25Retriever.search()` ([src/rag/bm25_retriever.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/bm25_retriever.py#L167-L184)) ranks all `257` documents and slices `[:top_k]` even when scores are `0.0` (lexicographically ordered by `chunk_id`). `HybridRRFRetriever` currently awards rank credit to every returned item (`hybrid_retriever.py#L380-L381`). In production gating, any candidate with `bm25_score is None or bm25_score <= 0.0` has **zero lexical evidence** and must not be counted as BM25-supported.
2. **Positive but Incidental BM25 Matches (`score > 0` Is Insufficient):** Step 5's OOD audit proved that all `16/16` OOD queries received positive BM25 top-1 scores (`6.7805–18.9459`) and `0/320` zero-score top-20 entries—driven by unstopped function words (`and`, `of`, `in`, `the`, `to`, `a`) and domain-unrelated homographs (`"c"` from C++ matching `"Hepatitis C"`). Consequently, **`bm25_score > 0` alone is NOT sufficient evidence of clinical relevance** and cannot override a failed dense similarity gate.
3. **Empty BM25 Results (`[]`):** When `tokenize_medical_text()` yields zero alphanumeric tokens (e.g., punctuation-only input), `bm25_retriever.search()` returns `[]` (`bm25_retriever.py#L162-L165`). `HybridRRFRetriever` handles this safely by fusing from `dense_pool` alone (`bm25_score = None`), and production gating should evaluate the remaining `dense_similarity` normally.
4. **Dense / BM25 Candidate Disagreement:** When top-20 pools diverge (e.g., `irr_02` had `0` overlap between Dense and BM25, resolving via lexicographic tie-breaker 4 with `bm25_score = None`; `q01` had BGE Rank 2 rescued to Rank 1 by BM25 Rank 1), keep RRF's union for candidate ordering, then require the **confidence gate** to pass on underlying semantic/evidence criteria (`dense_similarity` threshold), rejecting disjoint low-similarity OOD matches like `irr_02` (`dense_sim = 0.5544`, `bm25_score = None`).

---

## 6. Feature Flag Design & Lifecycle Guarantees

### Single Canonical Flag: `RAG_RETRIEVAL_MODE`
- **Values:** `"legacy"` (default) or `"hybrid"`. Invalid values must raise `ValueError` at initialization (fail-fast, never silent fallback).
- **Backward Compatibility:** With `RAG_RETRIEVAL_MODE=legacy` (or unset), production runs the exact existing `src/rag/vector_store.py` MiniLM + `clinical_guidelines` (`k=4`, `RELEVANCE_THRESHOLD=1.2`) path unchanged.
- **Guaranteeing Inactive Retriever Is Never Initialized:**
  1. Keep two strictly separate lazy singleton getters protected by `threading.RLock()`:
     - `get_vector_store()` (legacy MiniLM + `clinical_guidelines`) — invoked **only** when `RAG_RETRIEVAL_MODE == "legacy"`.
     - `get_hybrid_retriever()` (new singleton in `src/rag/chain.py` caching `HybridRRFRetriever.from_existing_indexes(...)` + Chroma client + `BM25Retriever.load()`) — invoked **only** when `RAG_RETRIEVAL_MODE == "hybrid"`. Note: `HybridRRFRetriever` currently caches `_bge_model_instance` inside `src/rag/bge_embeddings.py#L40`, but does not cache `PersistentClient`, `BM25Retriever.load()`, or `verify_corpus_consistency()` across calls; caching the `HybridRRFRetriever` instance as a singleton avoids per-request reloads.
  2. Update `/test-chroma` in [src/main.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/main.py#L73-L81) to inspect `RAG_RETRIEVAL_MODE` instead of unconditionally calling `get_vector_store()`, preventing an accidental health-check probe from loading MiniLM into memory while `hybrid` mode is active.
  3. Move or share PyTorch runtime thread guards (`torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)`, `torch.set_grad_enabled(False)`) from `src/rag/vector_store.py#L5-L8` to a lightweight shared initialization or `src/main.py` so `hybrid` mode receives identical CPU thread bounds without importing MiniLM's vector store module.
- **Immediate Rollback:** Switch `RAG_RETRIEVAL_MODE=legacy` in `.env` / deployment config and restart the process; both `"clinical_guidelines"` (`107` chunks) and `"clinical_guidelines_v2"` (`257` chunks) + `bm25_index.pkl` remain untouched on disk.

---

## 7. Memory & Deployment Lifecycle Assessment

### Current Initialization & Caching Inspection
- `src/main.py:5-6` sets `OMP_NUM_THREADS=1` and `TOKENIZERS_PARALLELISM=false` before importing `workflow_app`.
- `render.yaml:5` pre-caches only `sentence-transformers/all-MiniLM-L6-v2` during image build and targets a single-worker ~`512 MB` RAM tier (per commit `91cc38f`).
- In `hybrid` mode, memory is shared across: Python/FastAPI/LangChain/LangGraph runtime + `chromadb.PersistentClient` + `SentenceTransformer("BAAI/bge-small-en-v1.5")` + PyTorch CPU tensors + pickled `BM25Retriever` (`257` tokenized chunks and `Document` objects).

> [!WARNING]
> **Unverified Memory Budget:** Whether `BGE + Chroma + BM25` fits safely under Render's `512 MB` resident memory cap **has not yet been measured**. No memory compliance claim may be made until direct profiling is completed.

### Required Pre-Deployment Measurement Procedure
Execute on the target Linux/CPU container configuration (with `OMP_NUM_THREADS=1`, single worker, and `RAG_RETRIEVAL_MODE=hybrid`):
1. **Cold-Start Memory:** Record process RSS (`psutil.Process().memory_info().rss` / `/proc/self/status` `VmRSS`) immediately after Uvicorn/FastAPI startup (before first `/chat` request).
2. **Initialization Time:** Time cold load of `get_hybrid_retriever()` (`chromadb.PersistentClient`, `get_collection("clinical_guidelines_v2")`, `get_bge_embedding_function("cpu")`, `BM25Retriever.load()`, and `verify_corpus_consistency()`).
3. **Peak Resident Memory (`VmHWM`):** Record peak RSS across `3` warm-up queries + `20` sequential and concurrent `/chat` requests spanning standard, hard, and OOD queries; verify comfortable headroom below `512 MB` (accounting for container OS/buffer overhead).
4. **Retrieval & End-to-End Latency:** Measure isolated `retrieve_and_gate()` latency (mean, median, P95 over warmed calls) and full `/chat` latency including Groq calls. If `render.yaml` is deployed in `hybrid` mode, pre-cache `BAAI/bge-small-en-v1.5` during build to avoid cold-start download timeouts/memory spikes.

---

## 8. Safety & Conversation Handling Verification

Direct source audit of [src/agent/graph.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/agent/graph.py) and [src/rag/chain.py](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/chain.py) establishes the following 5 behaviors and required test cases:

| Safety / Conversation Question | Verified Current Behavior in Code | Proposed Phase 2.5 Test Case |
|---|---|---|
| **1. Do rejected turns update conversation history?** | **Yes.** All terminal nodes (`emergency`, `out-of-scope`, `general-info` including `GATE_REJECTED`, `output_guardrail` blocks, and `"I don't know"`) transition to `update_history` (`graph.py#L190-L194`), appending both user query and fallback response (up to `8` messages). | Multi-turn test: Turn 1 is OOD or gated fallback, Turn 2 is a clinical follow-up (or vice versa); assert `chat_history` updates deterministically and does not bleed prior OOD rejections into valid clinical retrieval. |
| **2. Do fallback responses expose retrieved sources?** | **No.** `handle_emergency` (`graph.py:83`), `handle_out_of_scope` (`graph.py:88`), `GATE_REJECTED` (`chain.py:117`), `output_guardrail` blocks (`chain.py:131`), and empty/`"i don't know"` outputs (`chain.py:137`) all return `"sources": []`. | Assert `result["sources"] == []` across all 5 rejection/fallback branches in `hybrid` mode (even when `HybridRRFRetriever` returned `top_k=5` candidates prior to gate rejection). |
| **3. How do output guardrails handle nutritional quantities?** | **Blocks them as dosages.** `output_guardrail()` (`chain.py#L84-L89`) uses `r'\d+\.?\d*\s*(mg|mcg|ml|g|units|iu)\b'`, blocking valid general WHO dietary numbers (e.g., `< 5 g` salt, `3510 mg` potassium from `who_healthy_diet`) if echoed by the LLM. | Dedicated regression test verifying (a) personalized drug dosing (`"take 50mg albuterol"`) remains strictly blocked, and (b) documenting/testing how general nutritional guideline queries (`hard_q08`) interact with `output_guardrail()` without weakening safety rules. |
| **4. Do `emergency` and `out-of-scope` routes bypass retrieval?** | **Yes.** `decide_next_node()` (`graph.py#L73-L76`) routes only `"general-info"` to `"reformulate"` $\rightarrow$ `"general-info"`; `"emergency"` and `"out-of-scope"` bypass both query reformulation and retrieval completely. | Spy/mock test on `get_hybrid_retriever().retrieve()` verifying `call_count == 0` when `route_query()` returns `"emergency"` or `"out-of-scope"`. |
| **5. Can query reformulation alter clinical meaning?** | **Yes.** When `chat_history` is non-empty, `reformulate_query()` (`graph.py#L134-L145`) runs an unconstrained Groq rewrite; prior turns or ambiguous pronouns can alter population qualifiers (pediatric vs adult), acronyms (`TIA`/`PrEP`), or intent. | Multi-turn test asserting `reformulate_query` preserves core clinical entities/qualifiers on follow-ups and passes `reformulated_query` (not raw query) to `HybridRRFRetriever`. |

---

## 9. Measurable Acceptance Criteria

| Dimension | Already Measured (Phase 2.4 Step 5) | Proposed Production Acceptance Target | Pre-Deployment Measurements Required |
|---|---|---|---|
| **Standard Clinical Queries (`28`)** | Hybrid: `96.43%` Source Hit@1, `100.00%` Hit@3/5, `0.9821` MRR@5 | In `hybrid` mode: maintain $\ge 96\%$ Source Hit@1, `100%` Source Hit@5, and `0` false gate rejections across all `28` queries. | Measure gate pass/reject counts on all `28` queries after selecting calibrated similarity threshold. |
| **Hard Clinical Queries (`12`)** | Hybrid: `91.67%` Chunk Hit@1, `100.00%` Hit@3/5, `0.9583` MRR@5; `100%` Source Hit@1 | In `hybrid` mode: maintain `100%` Source Hit@1, `100%` Chunk Hit@5, and `0` false gate rejections across all `12` queries. | Measure gate pass/reject counts + BGE cosine similarity range across all `12` hard queries. |
| **OOD Queries (`16`)** | BGE top-1 sim `[0.4382, 0.5544]` (`0.4961` mean); Hybrid RRF `[0.0164, 0.0323]` (no gate yet) | Calibrated gate rejects OOD queries at high precision (target $\ge 90\%$ OOD rejection with `sources: []` and zero fabricated clinical guidance) without sacrificing clinical recall. | Full Step 2 40-vs-16 threshold sweep report documenting exact FN/FP trade-off. |
| **Multi-Turn & Guardrails** | Existing `route_query` + `output_guardrail()` (`legacy` path only) | `100%` retrieval bypass for `emergency`/`out-of-scope`, `sources == []` on all fallbacks, preserved history behavior, and verified `output_guardrail()` parity. | Execute full unit + mocked LangGraph multi-turn & guardrail test suite in `tests/`. |
| **Latency & Memory Lifecycle** | Retrieval CPU latency: `29.061 ms` mean, `28.890 ms` median, `37.277 ms` P95 (warmed, excluding load) | Warmed retrieval mean $< 50\text{ ms}$ (P95 $< 75\text{ ms}$); inactive retriever confirmed unloaded; peak RSS safely within container limit. | Measure cold-start RSS, peak `VmHWM`, initialization duration, and end-to-end `/chat` latency under `OMP_NUM_THREADS=1`. |
| **Determinism & Compatibility** | `56/56` deterministic across `5` repetitions; `75/75` pytest suite passing | `100%` deterministic top-K `chunk_id` order in `hybrid`; `100%` unchanged `/chat` schema and behavior under default `RAG_RETRIEVAL_MODE=legacy`. | Run full `pytest tests/` suite in both `legacy` (default) and `hybrid` feature-flag states. |

---

## 10. Proposed Phase 2.5 Implementation Sequence & Rollback

1. **Step 2 — Calibrated Threshold & Memory Profiling (Read-Only):** Measure the 40-clinical vs 16-OOD similarity/BM25 distributions and profile `BGE + Chroma + BM25` cold-start & peak RSS memory and initialization latency.
2. **Step 3 — Feature-Flagged Integration (`src/config.py`, `src/rag/chain.py`, `src/main.py`):** Implement `RAG_RETRIEVAL_MODE=legacy|hybrid` (default `legacy`), isolated lazy singleton caching, candidate validation + calibrated gating, and `/test-chroma` mode awareness.
3. **Step 4 — Production Integration & Guardrail Tests (`tests/`):** Add comprehensive pytest coverage for flag isolation, rollback, OOD gating, `sources: []` on fallbacks, `emergency`/`out-of-scope` bypass, multi-turn reformulation, and nutritional-unit guardrail interaction.
4. **Step 5 — Pre-Deployment Verification & Rollback Drill:** Verify `75+` pytest tests pass in both modes, validate Render memory/pre-cache configuration (`render.yaml` only if switching deployment default), and confirm one-variable rollback (`RAG_RETRIEVAL_MODE=legacy`) leaves `clinical_guidelines` (`107` chunks) intact.
