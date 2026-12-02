# Phase 2.5 — Step 3: Production Hybrid RRF Integration

## 1. Architecture & Request Flow

Hybrid RRF retrieval (`HybridRRFRetriever`) and calibrated evidence gating (`EvidenceGate`) are integrated behind a single canonical environment variable: `RAG_RETRIEVAL_MODE`.

```text
POST /chat
  └─ Validate RAG_RETRIEVAL_MODE (fail-fast ValueError -> HTTP 500 on invalid config)
  └─ LangGraph Router (route_query)
       ├─ "emergency"    ─▶ handle_emergency()    (bypasses reformulate & retrieval, sources=[])
       ├─ "out-of-scope" ─▶ handle_out_of_scope() (bypasses reformulate & retrieval, sources=[])
       └─ "general-info" ─▶ reformulate_query()
                              └─ handle_general_info() -> conditional_generate() -> retrieve_and_gate()
                                   ├─ mode == "legacy" (default): MiniLM + clinical_guidelines (k=4, L2 <= 1.2)
                                   └─ mode == "hybrid": HybridRRFRetriever(top_k=5) -> EvidenceGate
                                        ├─ rejected -> GATE_REJECTED fallback (sources=[], no LLM call)
                                        └─ accepted -> ONLY accepted_candidates docs -> Prompt -> LLM -> output_guardrail() -> DISCLAIMER + extract_sources_list()
```

### Key Code Locations
- Feature flag & error taxonomy: [`get_rag_retrieval_mode()`](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/config.py#L75-L107) (`ConfigurationError`, `BackendInitializationError`, `BackendRetrievalError`)
- Cached hybrid/gate singletons & lazy-imported dual-mode dispatch: [`src/rag/chain.py`](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/rag/chain.py)
- Mode-aware `/test-chroma` & classified `/chat` errors: [`src/main.py`](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/main.py)
- Empty/whitespace reformulation fallback: [`reformulate_query()`](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/src/agent/graph.py#L134-L153)
- Integration & guardrail tests: [`tests/test_production_integration.py`](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/tests/test_production_integration.py)
- Subprocess import-isolation tests: [`tests/test_import_isolation.py`](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/tests/test_import_isolation.py)
- Reproducible 24-query + multi-turn benchmark harness: [`scripts/benchmark_hybrid_production.py`](file:///c:/Users/LENOVO/OneDrive/Desktop/Clinical%20Guidelines%20Assistant/scripts/benchmark_hybrid_production.py)

---

## 2. Feature Flag & Lifecycle Guarantees

- **Canonical flag:** `RAG_RETRIEVAL_MODE=legacy|hybrid`
  - **Unset:** defaults to `"legacy"`.
  - **Case/whitespace tolerant:** `"legacy"` and `"hybrid"` are normalized via `.strip().lower()`.
  - **Invalid/empty values (`""`, `"bm25"`, `"unknown"`, etc.):** raise `ValueError("Invalid RAG_RETRIEVAL_MODE=...")` without initializing either embedding model.
- **Zero Simultaneous Loading:**
  - `legacy` mode calls `get_vector_store()` (MiniLM + `clinical_guidelines`) and never initializes `HybridRRFRetriever` or `EvidenceGate`.
  - `hybrid` mode calls `get_hybrid_retriever()` (`BAAI/bge-small-en-v1.5` on `clinical_guidelines_v2` + `BM25Retriever`) and `get_evidence_gate()`, and never initializes `get_vector_store()`.
  - `/test-chroma` inspects `get_rag_retrieval_mode()` so health checks probe only the active backend.
- **Thread-Safe Caching:**
  - Both `get_hybrid_retriever()` and `get_evidence_gate()` use double-checked locking with `threading.RLock()` (`_hybrid_init_lock`), guaranteeing single initialization under concurrent requests.

---

## 3. Safety & Conversation Behavior Notes

Preserved without altering existing safety rules:
1. `emergency` and `out-of-scope` routes bypass query reformulation and all retrieval.
2. Evidence gate rejection (`GATE_REJECTED`), `output_guardrail()` blocks, and `"I don't know"` fallbacks all return `"sources": []`.
3. Only `accepted_candidates` documents enter the prompt context and `extract_sources_list()`.

### Pre-Existing Safety Observations (Preserved / Focused Guard)
1. **Nutritional-unit false positives in `output_guardrail()` (`src/rag/chain.py:216-222`):** The regex `\d+\.?\d*\s*(mg|mcg|ml|g|units|iu)\b` blocks general dietary guidance containing nutrient quantities (e.g., WHO `< 5 g` salt or `3510 mg` potassium). *Proposed focused fix:* keep drug-dosage blocking strict while allowlisting contextual general nutrition phrasing only if verified harmless on regression cases.
2. **Clinical-entity drift in `reformulate_query()` & fragile `route_query()` fallback (`src/agent/graph.py:63-68, 134-153`):** Empty/whitespace LLM rewrites now fall back safely to the original `state["query"]` before retrieval, preventing empty-query retrieval crashes. However, unconstrained LLM rewriting can still drop or alter clinical entities/qualifiers across turns, and `route_query()` still uses substring matching defaulting to `"general-info"`. *Proposed focused fix:* enforce clinical-entity retention / schema checks in a dedicated safety follow-up.

---

## 4. Reproducible Performance & Render Memory Verification Procedure

> [!WARNING]
> **No Render 512 MB Compliance Claim Without Container Measurement:** Local Windows RSS (`WorkingSetSize` / `peak_wset`) **cannot establish Render Linux container memory usage**. Target Render Linux container RSS/cgroup memory under `OMP_NUM_THREADS=1` and live Groq `/chat` latency **remain unmeasured in deployment**. Do not switch Render's production default (`RAG_RETRIEVAL_MODE` unset/`legacy`) until measured on the target container.

Run on the target Linux/CPU environment (single Uvicorn worker, `OMP_NUM_THREADS=1`, `TOKENIZERS_PARALLELISM=false`):

```bash
# 1. Measure baseline legacy memory & warm retrieval latency (24q + multi-turn)
python scripts/benchmark_hybrid_production.py --mode legacy

# 2. Measure hybrid memory & warm retrieval latency (isolated / mocked LLM)
python scripts/benchmark_hybrid_production.py --mode hybrid

# 3. Measure full live /chat latency with Groq API key set
python scripts/benchmark_hybrid_production.py --mode hybrid --live-chat
```

Recorded metrics per run:
1. **Cold-start RSS:** Process RSS immediately after importing `src.main:app` (before retriever initialization).
2. **Retriever initialization time:** Wall-clock load of `HybridRRFRetriever.from_existing_indexes()` + `EvidenceGate()`.
3. **Peak RSS:** Maximum resident memory (`Linux VmRSS / VmHWM` on Linux vs. explicitly labeled `Windows WorkingSetSize / peak_wset` on Windows).
4. **Warm retrieval latency:** Mean, median, and P95 latency of `retrieve_and_gate()` across `24` queries.
5. **End-to-end `/chat` latency:** Single-turn (`24` queries) and multi-turn (reusing shared `conversation_id`), separately labeled for `MOCKED LLM` vs. `LIVE GROQ`.
