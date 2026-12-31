# Clinical Guidelines Assistant

A full-stack, evidence-grounded Retrieval-Augmented Generation (RAG) web application built with **FastAPI**, **LangGraph**, **ChromaDB**, **BM25**, **Groq (`openai/gpt-oss-20b`)**, and **React** to answer general clinical guideline questions with source attribution and multi-layer safety controls.

> **Medical Disclaimer:** This application provides **general educational health information only** based on indexed public health guidelines. It does **not** provide medical advice, personal diagnosis, dosing calculations, or treatment recommendations, and must not replace consultation with a qualified healthcare professional or emergency medical services.

---

## 1. Project Overview

General-purpose LLMs pose safety and reliability risks in healthcare contexts: hallucinated clinical claims, individualized dosing or diagnostic advice, and failure to triage urgent symptoms.

The **Clinical Guidelines Assistant** addresses these issues through a constrained, inspectable RAG pipeline:
- **Intended users:** Users exploring general public health guidance, as well as reviewers/engineers evaluating safe RAG patterns.
- **Core goal:** Route emergencies and out-of-scope requests before retrieval, gate unsupported or out-of-domain (OOD) queries before generation, ground answers strictly in retrieved guideline chunks with explicit source/section metadata, and surface clickable source links alongside every informational response.

---

## 2. Features

- **Medical Question Answering:** Grounds informational answers strictly in retrieved guideline passages from WHO, MedlinePlus (NIH), and NIDDK (NIH).
- **Source-Backed Citations & Excerpt Panel:** Returns deduplicated citations with `title`, `url`, `section_path`, `publisher`, and a short chunk `excerpt`. Grounded answers show numbered citation cards that open a detail panel with the retrieved excerpt and original link; emergency, out-of-scope, refusal, and dosage-blocked answers return zero sources.
- **Multi-Turn Conversations:** Retains a sliding 4-turn (8-message) window on the backend and reformulates follow-up queries while preserving clinical qualifiers. **New conversation** resets to a fresh session ID.
- **Deterministic Emergency Backstop & Safety Routing:** Pre-LLM checks detect active emergencies (`112` India emergency alert) and self-harm intent (Tele-MANAS `14416` / `1800-891-4416`) even when Groq is unavailable, without firing on general educational questions. Safety routing re-runs after query reformulation, and ambiguous classifier output defaults to `out-of-scope`.
- **Retrieval Relevance Gate (`EvidenceGate`):** Filters out OOD queries and weak sibling chunks using dense cosine similarity (`>= 0.60`) and lexically grounded BM25 (`>= 20.0`) rather than raw RRF rank.
- **Landing Page & Redesigned Workspace:** Editorial landing page at `/`, redesigned chat workspace at `/assistant` (left sidebar / mobile drawer, scrollable messages, fixed composer, copy button, loading skeleton, error retry, distinct normal/refusal/emergency styling).
- **Prepare for Your Doctor Visit (`/visit-prep`):** Generates grounded checklists (questions to ask, things to note beforehand, urgent warning signs) reusing the existing retriever, `EvidenceGate`, and `output_guardrail`, with explicit insufficient-evidence notices when a section lacks evidence, browser-only `localStorage` ticks & private notes, and a print/PDF stylesheet.
- **Specialist Mapping & Demo Directory (`/doctors`, `/doctors/:id`, `/dashboard`):** Maps all 8 topic categories to specialist types (e.g., Kidney Health → Nephrologist) with clearly labelled **`Demo data`** placeholder profiles, server-enforced `patient` / `doctor` / `admin` role checks, appointment request status workflow, and Postgres RLS SQL schema (`sql/directory_rls_schema.sql`).
- **Safe Markdown Rendering:** Renders assistant answers via `react-markdown` + `remark-gfm` with raw HTML disabled and strict URL scheme allowlisting.

---

## 3. System Architecture

The backend serves `/chat`, `/health`, `/test-groq`, and `/test-chroma` via FastAPI (`src/main.py`) and executes a stateful LangGraph workflow (`src/agent/graph.py`) that dispatches retrieval through `RAG_RETRIEVAL_MODE` (`legacy` or `hybrid`) in `src/rag/chain.py`.

```mermaid
flowchart TD
    UI["React + Vite Frontend (App.tsx, MarkdownContent)"] -->|"POST /chat (message, conversation_id)"| API["FastAPI Backend (src/main.py)"]
    API -->|"Load chat_history (in-memory)"| ROUTER["LangGraph Router (route_query Prompt + parse_route_label Validator)"]

    ROUTER -->|"emergency"| EMG["handle_emergency (Static Alert, sources = [])"]
    ROUTER -->|"out-of-scope / ambiguous"| OOS["handle_out_of_scope (Refusal, sources = [])"]
    ROUTER -->|"general-info"| REF["reformulate_query (4-Turn Context + Cleanup)"]

    REF --> MODE{"RAG_RETRIEVAL_MODE"}
    MODE -->|"legacy (Default)"| LEG["MiniLM Dense (clinical_guidelines, k = 4, L2 <= 1.2)"]
    MODE -->|"hybrid"| HYB["HybridRRFRetriever (BGE Dense + BM25 on clinical_guidelines_v2, Pool = 20 -> Top 5)"]

    HYB --> GATE{"EvidenceGate (Cosine >= 0.60 or Grounded BM25 >= 20.0)"}
    LEG -->|"Best L2 > 1.2"| REJECT["GATE_REJECTED Fallback (sources = [], No LLM Call)"]
    GATE -->|"Rejected"| REJECT

    LEG -->|"Best L2 <= 1.2"| CTX["format_docs_for_context (Numbered Source + Section Headers)"]
    GATE -->|"Accepted Chunks Only"| CTX

    CTX --> LLM["Groq ChatGroq (openai/gpt-oss-20b, Strict Context Prompt)"]
    LLM --> GUARD["output_guardrail (Regex Dosage / Directive Check)"]
    GUARD -->|"Blocked or I don't know"| SAFE["Safe Notice / Fallback (sources = [])"]
    GUARD -->|"Passed"| RESP["Append Disclaimer + Deduplicated Sources"]

    EMG --> HIST["update_history (Keep Last 4 Turns / 8 Messages)"]
    OOS --> HIST
    REJECT --> HIST
    SAFE --> HIST
    RESP --> HIST
    HIST --> UI
```

---

## 4. RAG Pipeline

1. **Document Ingestion (`src/rag/document_loader.py`):** Loads sources from `data/sources/manifest.json` (auto-initialized from `DEFAULT_SOURCES` if absent), caches raw HTML/PDF artifacts under `data/raw/`, strips navigation/scripts/boilerplate while preserving headings and medical lists, extracts PDF pages via `pypdf`, and validates text length, schema primitives, and SHA-256 content hashes.
2. **Section-Aware Chunking (`src/rag/section_chunker.py`):** Splits ingested documents along heading hierarchies (`section_path`, `section_title`, `parent_section`) bounded by the `BAAI/bge-small-en-v1.5` tokenizer (`BGE_TARGET_CHUNK_TOKENS = 385`, hard limit `BGE_MAX_CHUNK_TOKENS = 480` including `[CLS]`/`[SEP]`, overlap `45` tokens). Produces **257 chunks** (`BGE_CHUNKING_VERSION = "2.1.2"`).
3. **Dense Embeddings & ChromaDB (`src/rag/bge_embeddings.py`, `src/rag/vector_store.py`):**
   - Hybrid index (`clinical_guidelines_v2`): `BAAI/bge-small-en-v1.5` on CPU (`384`-dim normalized embeddings, cosine distance space, asymmetric `"Represent this sentence for searching relevant passages: "` query instruction prefix).
   - Legacy index (`clinical_guidelines`): `sentence-transformers/all-MiniLM-L6-v2` (`107` character-split chunks, squared L2 distance).
4. **BM25 Sparse Index (`src/rag/bm25_retriever.py`):** Builds `BM25Okapi` (`k1 = 1.5`, `b = 0.75`) over the same `257` chunks using `tokenize_medical_text()`, which preserves medical abbreviations (`hba1c`, `copd`, `egfr`) and expands hyphenated terms (e.g., `type-2` -> `type-2`, `type`, `2`), persisted to `data/bm25/bm25_index.pkl` with a SHA-256 `corpus_fingerprint`.
5. **Reciprocal Rank Fusion (`src/rag/hybrid_retriever.py`):** Queries top-`20` dense and top-`20` BM25 candidates, verifies index/fingerprint consistency on initialization (`verify_corpus_consistency()`), and fuses 1-based ranks using equal-weight RRF (`k = 60`, `w_dense = 1.0`, `w_bm25 = 1.0`) with deterministic 4-tuple tie-breaking (`(-rrf_score, best_rank, combined_rank, chunk_id)`), returning top `5` candidates.
6. **Evidence Gate (`src/rag/evidence_gate.py`):** Acts as a **retrieval relevance and OOD filter** (not a medical fact-checker). Evaluates candidate-level semantic similarity (`dense_similarity >= 0.60`) and grounded lexical overlap (`bm25_score >= 20.0` backed by `>= 2` non-stopword clinical tokens and `>= 0.40` query-token coverage ratio). Ordinal `rrf_score` is never thresholded because it reflects rank consensus rather than confidence probability.
7. **Context Formatting (`format_docs_for_context` in `src/rag/chain.py`):** Formats accepted chunks in rank order with metadata headers and explicit separators:
   ```text
   [Source 1] Diabetes (World Health Organization) | Section: Diabetes > Symptoms
   <retrieved chunk text>

   ---

   [Source 2] Asthma (WHO)
   <retrieved chunk text>
   ```
8. **Prompt Construction & Answer Generation (`src/rag/chain.py`):** Injects `{context}` and `{question}` into `PROMPT_TEMPLATE`, invoking `ChatGroq(model="openai/gpt-oss-20b", temperature=0.1, max_tokens=512)`. `output_guardrail()` checks generated text before appending `DISCLAIMER` and extracting deduplicated `sources`.

---

## 5. Retrieval Strategies

| Strategy | Collection / Artifact | Model / Scoring | Chunking | Gate Mechanism | Status |
|---|---|---|---|---|---|
| **Legacy Dense** | Chroma `clinical_guidelines` | `all-MiniLM-L6-v2` (L2 distance) | 107 char-split chunks (1000 chars / 200 overlap) | `best_score <= 1.2` | Default (`RAG_RETRIEVAL_MODE=legacy` or unset) |
| **BGE Dense** | Chroma `clinical_guidelines_v2` | `BAAI/bge-small-en-v1.5` (cosine sim) | 257 section-aware chunks (<= 480 BGE tokens) | Used inside Hybrid RRF + `EvidenceGate` | Evaluated component |
| **BM25 Sparse** | `data/bm25/bm25_index.pkl` | `BM25Okapi` + `tokenize_medical_text` | Exact same 257 section-aware chunks | Used inside Hybrid RRF + `EvidenceGate` | Evaluated component |
| **Hybrid RRF** | `clinical_guidelines_v2` + `bm25_index.pkl` | RRF (`k = 60`, top-20 pools -> top 5) | Exact same 257 section-aware chunks (SHA-256 verified) | `EvidenceGate` (`dense >= 0.60` or grounded `bm25 >= 20.0`) | Opt-in (`RAG_RETRIEVAL_MODE=hybrid`) |

- **Feature Flag Isolation (`src/config.py`, `src/rag/chain.py`):** `get_rag_retrieval_mode()` reads `RAG_RETRIEVAL_MODE` (`legacy` or `hybrid`), `get_bge_backend()` reads `BGE_BACKEND` (`pytorch` or `onnx`), and both raise `ConfigurationError` (HTTP `500`) on invalid values. Lazy singletons ensure legacy mode never loads BGE/BM25 and hybrid+ONNX mode never imports `torch`, `transformers`, or `sentence_transformers`.
- **Hosted Production vs Code Defaults:** Render runs **`RAG_RETRIEVAL_MODE=hybrid`** with **`BGE_BACKEND=onnx`** (using pinned `qdrant/bge-small-en-v1.5-onnx-q` `model_optimized.onnx` @ `aa8f8b060edb00e03bfdd08813a2949946c8ba55` and lean `requirements-render.txt`, verified at `411.48 MB` peak Linux Python `3.10.19` RSS). Code defaults intentionally remain `legacy` + `pytorch` for local compatibility with `requirements.txt` and coordinated rollback.

---

## 6. Medical Knowledge Base

The locally built hybrid corpus (chunking version 2.1.2, `clinical_guidelines_v2` and `data/bm25/bm25_index.pkl`, built from `DEFAULT_SOURCES` / `data/sources/manifest.json`) indexes **36 authoritative sources/topics** across **8 clinical domains** (**257 chunks**):

| Domain | Indexed Sources / Topics (Count) | Publishers |
|---|---|---|
| **Cardiovascular Diseases** | Cardiovascular Diseases, Coronary Artery Disease, Heart Attack, Heart Failure, Hypertension, Stroke (**6**) | WHO, MedlinePlus / NIH |
| **Respiratory Conditions** | Asthma, COPD, COVID-19, Influenza, Pneumonia, Sleep Apnea (**6**) | WHO, MedlinePlus / NIH |
| **Infectious Diseases** | Dengue, Hepatitis B, Hepatitis C, HIV/AIDS, Malaria, Tuberculosis, Typhoid Fever (**7**) | WHO |
| **General & Metabolic Health** | Anemia, Diabetes, Nutrition and Preventive Care, Obesity (**4**) | WHO |
| **Neurological Conditions** | Dementia and Alzheimer's, Epilepsy, Migraine, Parkinson's Disease (**4**) | WHO, MedlinePlus / NIH |
| **Kidney Diseases** | Acute Kidney Injury and Kidney Failure, Chronic Kidney Disease, Diabetic Kidney Disease (**3**) | MedlinePlus / NIH, NIDDK / NIH |
| **Digestive Diseases** | Fatty Liver Disease, GERD, Peptic Ulcers (**3**) | MedlinePlus / NIH, NIDDK / NIH |
| **Musculoskeletal Conditions** | Osteoarthritis, Osteoporosis, Rheumatoid Arthritis (**3**) | WHO, MedlinePlus / NIH |

- **Git-Tracked Corpus Scope:** Both `clinical_guidelines` (**107 chunks**, legacy **6 WHO topics**) and `clinical_guidelines_v2` + `data/bm25/bm25_index.pkl` (**257 chunks**, **36 sources/topics across 8 domains**) are tracked in Git so fresh clones and Render deployments work without live scraping.
- **Coverage Boundaries:** Queries outside the active corpus, personal symptoms, or individual treatments are blocked by the router or rejected by the relevance gate.
- **Frontend Exploration:** The landing page (`/`), `/assistant` sidebar, and `/visit-prep` topic picker query `GET /health` and display **only** topics supported by the active backend (`36` in `hybrid` mode, `6` in `legacy` mode).

---

## 7. Evaluation

Comparative retrieval benchmarks are implemented in `scripts/evaluate_hybrid_rrf.py` (documented in [docs/hybrid_retrieval_rrf.md](docs/hybrid_retrieval_rrf.md)) over the 257-chunk corpus (`clinical_guidelines_v2` / `bm25_index.pkl`) across **56 queries** at `top_k = 5` (`5` timed runs per query after `3` warm-up calls, excluding model/index initialization):

### Retrieval Quality (`40` In-Domain Queries)

| Dataset | Metric | BGE Dense | BM25 Sparse | Hybrid RRF |
|---|---|---:|---:|---:|
| **Standard Clinical (`28` queries, 8 domains)** | Source Hit@1 | 92.86% | **100.00%** | 96.43% |
| | Source Hit@3 / Hit@5 | 100.00% | 100.00% | 100.00% |
| | Source MRR@5 | 0.9583 | **1.0000** | 0.9821 |
| **Hard Clinical (`12` queries, 6 categories)** | Chunk Hit@1 | **100.00%** | 91.67% | 91.67% |
| | Chunk Hit@3 / Hit@5 | 100.00% | 100.00% | 100.00% |
| | Chunk MRR@5 | **1.0000** | 0.9583 | 0.9583 |

- **Key Takeaway:** Hybrid RRF does **not** universally outperform both standalone retrievers simultaneously on top-1 rank (BM25 leads Standard Source Hit@1 at `100.00%` vs. Hybrid `96.43%`, while BGE leads Hard Chunk Hit@1 at `100.00%` vs. Hybrid `91.67%`). All three tie at `100.00%` Hit@3 and Hit@5, balancing semantic phrasing and exact clinical terminology.

### Retrieval Latency (`56` Queries, `280` Timed Calls / Retriever, Initialization Excluded)

| Retriever | Overall Mean (ms) | Overall Median (ms) | Overall P95 (ms) |
|---|---:|---:|---:|
| **BGE Dense** | 25.412 | 24.780 | 33.428 |
| **BM25 Sparse** | 0.788 | 0.692 | 1.370 |
| **Hybrid RRF** | 29.061 | 28.890 | 37.277 |

*(CPU BGE query encoding dominates dense and hybrid latency; Hybrid adds ~3.65 ms mean overhead for top-20 pool fetching and Python RRF fusion.)*

### Out-of-Domain (`16` Non-Medical Queries) & EvidenceGate Threshold Selection

| Retriever | Score Metric | Observed OOD Range (Min – Max) | Mean / Median |
|---|---|---:|---:|
| **BGE Dense** | Cosine Similarity | `0.4382 – 0.5544` | `0.4961 / 0.4996` |
| **BM25 Sparse** | Raw BM25 Score | `6.7805 – 18.9459` | `12.9824 / 12.6358` |
| **Hybrid RRF** | Fused RRF Score | `0.0164 – 0.0323` | `0.0295 / 0.0306` |

- Because `tokenize_medical_text()` intentionally avoids stopword removal and `BM25Retriever.search()` ranks the full corpus, OOD queries still produce positive BM25 scores (`6.78–18.95`) on common function words (`and`, `of`, `in`, `the`) and RRF scores up to `0.0323` (near the equal-weight `k=60` ceiling of `0.0328`).
- Comparing those `16` OOD queries against the `40` clinical queries (observed BGE clinical minimum `0.6415` vs. OOD max `0.5544`) **informed the selection** of the `EvidenceGate` thresholds (`dense >= 0.60` or `bm25 >= 20.0` with `>= 2` grounded clinical tokens and `>= 0.40` meaningful token ratio).

### Evaluation Limitations
- Both retrieval evaluation and `EvidenceGate` threshold selection used a modest curated dataset (`56` queries over `257` chunks) authored alongside the corpus rather than drawn from external user traffic.
- Latency numbers reflect isolated local retrieval only; end-to-end `/chat` latency depends on Groq LLM inference, and Linux container memory for Hybrid mode on Render remains unmeasured.
- Automated `pytest` backend integration suites (`139` passing tests) mock Groq LLM responses to keep CI fast and deterministic; only live runs hit the Groq API.

---

## 8. Safety and Limitations

- **Defense-in-Depth Layers:**
  1. **Deterministic Pre-LLM Backstop & LangGraph Router (`src/agent/graph.py`):** `detect_emergency_type()` catches active medical emergencies (`112`) and self-harm intent (Tele-MANAS `14416` / `1800-891-4416`) even when Groq is unavailable, without firing on general educational questions. Otherwise `route_query()` classifies into `emergency`, `out-of-scope`, or `general-info`, and `parse_route_label()` defaults ambiguous or malformed output safely to `out-of-scope`. Safety routing runs **again** after `reformulate_query()` so follow-up questions cannot slip past.
  2. **Prompt Boundary & Reformulation Protection:** `format_history()` restricts prompt history to `user`/`assistant` roles (skipping `system` entries), neutralizes embedded `<|im_start|>`/`<|im_end|>` markers without altering stored state, and cleans/validates reformulated queries before falling back to the original query on preambles or blank output.
  3. **Relevance Gating (`EvidenceGate` / L2 Gate):** Prevents ungrounded LLM calls when no relevant evidence exists (`"GATE_REJECTED"` returns a safe refusal and `sources: []`).
  4. **Prompt Grounding & Output Guardrail (`src/rag/chain.py`):** `PROMPT_TEMPLATE` restricts answers to `{context}`, and `output_guardrail()` blocks medication dosage units (`mg`, `mcg`, `ml`, `units`, `iu`, and ambiguous `g`) and personalized directives while permitting clear dietary/nutrition gram references (e.g., WHO salt/sugar limits) — fail-closed when unsure.
  5. **Mandatory Disclaimer:** Appends a medical information disclaimer to every generated clinical answer.
- **Known Limitations & Failure Cases:**
  - `EvidenceGate` evaluates retrieval relevance, not medical accuracy or completeness.
  - Conversation state in FastAPI (`conversations` dict in `src/main.py`) is stored in process memory and resets on server restart or across multiple workers.
  - No per-IP rate limiting is configured yet on `/chat` or `/visit-prep`.
  - Specialist directory (`/doctors`, `/doctors/:id`, `/dashboard`) uses fictional **`Demo data`** profiles and in-memory enforcement unless Supabase env vars and `sql/directory_rls_schema.sql` are configured.
  - Playwright E2E specs are authored under `frontend/artifacts/clinical-guidelines-assistant/e2e/assistant.spec.ts` but require installing `@playwright/test` and Chromium locally before running.

---

## 9. Technology Stack

| Layer | Technologies Used |
|---|---|
| **Backend API** | Python (`3.10+`), FastAPI, Uvicorn, Pydantic |
| **Agent & RAG Orchestration** | LangGraph (`StateGraph`), LangChain (`langchain-core`, `langchain-groq`, `langchain-chroma`, `langchain-huggingface`, `langchain-text-splitters`) |
| **LLM Inference** | Groq API via `ChatGroq` (`openai/gpt-oss-20b`) |
| **Retrieval & Indexing** | ChromaDB (`chromadb`), HuggingFace `sentence-transformers` (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`), `rank_bm25` (`BM25Okapi`), PyTorch CPU, `transformers` |
| **Ingestion** | `requests`, `beautifulsoup4`, `pypdf` |
| **Frontend** | React `19.1`, Vite `7`, TypeScript, Tailwind CSS `4` (`@tailwindcss/typography`), `react-markdown` + `remark-gfm`, `lucide-react`, `wouter`, `@tanstack/react-query`, `pnpm` |
| **Testing & Tooling** | `pytest`, `fastapi.testclient`, `unittest.mock`, `psutil` |

---

## 10. Project Structure

```text
Clinical Guidelines Assistant/
├── .env.example                          # Template environment variables
├── render.yaml                           # Render backend config (requirements-render.txt, hybrid + ONNX)
├── requirements.txt                      # Full local dev dependencies (PyTorch / legacy compatibility)
├── requirements-render.txt               # Lean pinned Render runtime dependencies (no PyTorch)
├── chroma_db/                            # Tracked clinical_guidelines (107) + clinical_guidelines_v2 (257)
├── data/
│   └── bm25/bm25_index.pkl               # Tracked BM25Okapi index + SHA-256 fingerprint (257 chunks)
├── sql/
│   └── directory_rls_schema.sql          # Postgres RLS schema for profiles, doctors & appointments
├── docs/                                 # Phase design docs & benchmark reports
├── frontend/
│   ├── package.json                      # Workspace scripts & root tooling
│   ├── pnpm-lock.yaml                    # Locked pnpm dependency graph
│   ├── pnpm-workspace.yaml               # Workspace config & supply-chain policies
│   └── artifacts/clinical-guidelines-assistant/
│       ├── vercel.json                   # Vercel SPA output & rewrite config
│       ├── package.json                  # App scripts (dev, build, typecheck)
│       └── src/
│           ├── App.tsx                   # Chat UI, EmptyState topics, conversation isolation
│           ├── components/markdown-content.tsx # Safe react-markdown + remark-gfm renderer
│           └── lib/
│               ├── api.ts                # FastAPI /chat client & environment-aware base URL
│               └── topics.ts             # Curated 36-topic homepage taxonomy matching indexed sources
├── scripts/
│   ├── build_bge_index.py                # Build clinical_guidelines_v2 BGE Chroma index
│   ├── build_bm25_index.py               # Build data/bm25/bm25_index.pkl from v2 collection
│   ├── evaluate_hybrid_rrf.py            # 56-query comparative retrieval & latency benchmark
│   ├── evaluate_evidence_gate.py         # EvidenceGate clinical vs OOD threshold evaluation
│   └── benchmark_hybrid_production.py    # Memory (RSS) & /chat latency benchmark harness
├── src/
│   ├── main.py                           # FastAPI endpoints (/health, /test-groq, /test-chroma, /chat)
│   ├── config.py                         # Paths, retrieval constants, EvidenceGate & mode config
│   ├── agent/
│   │   └── graph.py                      # LangGraph router, sanitizer, reformulator, 4-turn history
│   └── rag/
│       ├── document_loader.py            # Manifest ingestion, HTML/PDF cleaning, validation
│       ├── section_chunker.py            # BGE token-bounded section-aware chunker
│       ├── vector_store.py               # Legacy MiniLM Chroma store
│       ├── bge_embeddings.py             # CPU BGE embedding wrapper
│       ├── bm25_retriever.py             # BM25Okapi + medical tokenizer
│       ├── hybrid_retriever.py           # RRF fusion, tie-breaking, corpus fingerprint check
│       ├── evidence_gate.py              # Dual-signal semantic + lexical relevance gate
│       └── chain.py                      # Feature-flag dispatch, context formatting, LLM & guardrails
└── tests/
    ├── test_production_integration.py    # End-to-end mocked & non-destructive hybrid integration tests
    ├── test_evidence_gate.py             # EvidenceGate filtering & grounding unit tests
    ├── test_hybrid_retriever.py          # RRF math, tie-breaking & corpus parity tests
    ├── test_import_isolation.py          # Single-backend lazy loading isolation checks
    └── ...                               # Chunker, loader, BM25 & embedding test suites
```

---

## 11. Local Setup and Execution

### Prerequisites
- **Python 3.10+** (project `.python-version` / `render.yaml` target `3.10.0`)
- **Node.js 20+** and **pnpm** (or `npx pnpm@11` matching the workspace lockfile store)
- A **Groq API key** (`GROQ_API_KEY`)

### 1. Clone & Backend Setup

```bash
git clone https://github.com/gurupawan265/Clinical-Guidelines-Assistant.git
cd "Clinical Guidelines Assistant"

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project root (see `.env.example`):

```env
GROQ_API_KEY=your_groq_api_key_here
CORS_ORIGINS=*
# Optional: leave unset for "legacy" (default), or set "hybrid" only after building local BGE + BM25 indexes
# RAG_RETRIEVAL_MODE=legacy
```

> **Clean-Clone Index Availability & Prerequisites:**
> - **Legacy collection (`clinical_guidelines`, `all-MiniLM-L6-v2`):** Tracked in Git under `chroma_db/` (`107` chunks across 6 WHO topics), so the default `legacy` retrieval mode runs immediately on a fresh clone without building indexes. To rebuild the legacy collection locally (fetches configured sources into `data/raw/`): `python src/rag/vector_store.py`.
> - **Hybrid artifacts (`clinical_guidelines_v2` BGE collection and `data/bm25/bm25_index.pkl`):** **Not tracked in Git** (`.gitignore` excludes `data/*` except `data/README.md`, and `clinical_guidelines_v2` is absent from a fresh clone). Before setting `RAG_RETRIEVAL_MODE=hybrid`:
>   1. Ensure internet access to download/cache the 36 guideline sources (`load_source_manifest()` automatically creates `data/sources/manifest.json` from `DEFAULT_SOURCES` in `src/rag/document_loader.py` if missing) and `BAAI/bge-small-en-v1.5` from HuggingFace if not cached.
>   2. Build `clinical_guidelines_v2` first (`257` chunks): `python scripts/build_bge_index.py`
>   3. Build `data/bm25/bm25_index.pkl` second (reads directly from `clinical_guidelines_v2`, so step 2 must complete first): `python scripts/build_bm25_index.py`
>   4. Set `RAG_RETRIEVAL_MODE=hybrid` in `.env` (or the shell environment).

Start the FastAPI backend:

```bash
uvicorn src.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup & Run

Install dependencies from the `frontend/` workspace root using `pnpm` (preserves `workspace:*` links and `pnpm-lock.yaml`), then run Vite inside the app package:

```bash
cd frontend
pnpm install
cd artifacts/clinical-guidelines-assistant
npm run dev -- --port 5173
```

Open `http://localhost:5173/`. When running on `localhost` or `127.0.0.1`, `src/lib/api.ts` automatically sends requests to `http://localhost:8000/chat` unless `VITE_API_BASE_URL` is set to a custom non-localhost endpoint.

### 3. Tests & Benchmarks

```bash
# Run full backend pytest suite (127 tests; uses mocked LLM responses)
pytest tests -v

# Run frontend TypeScript check and production build (inside frontend/artifacts/clinical-guidelines-assistant)
npm run typecheck
npm run build

# Optional read-only retrieval benchmarks
python scripts/evaluate_hybrid_rrf.py
python scripts/evaluate_evidence_gate.py
```

---

## 12. Deployment

- **Frontend (Vercel):** Deployed from `frontend/artifacts/clinical-guidelines-assistant` ([vercel.json](frontend/artifacts/clinical-guidelines-assistant/vercel.json)) with `outputDirectory: "dist/public"` and SPA fallback rewrites (`/` , `/assistant`, `/visit-prep`, `/doctors`, `/doctors/:id`, `/dashboard`). Live URL: [clinical-guidelines-assistant.vercel.app](https://clinical-guidelines-assistant.vercel.app).
- **Backend (Render):** Live on `https://clinical-guidelines-assistant.onrender.com` via [render.yaml](render.yaml) (`Python 3.10.0`, lean [requirements-render.txt](requirements-render.txt) without PyTorch, pre-downloading pinned `qdrant/bge-small-en-v1.5-onnx-q` `model_optimized.onnx` @ `aa8f8b060edb00e03bfdd08813a2949946c8ba55`), running **`RAG_RETRIEVAL_MODE=hybrid`** and **`BGE_BACKEND=onnx`** across **36 topics / 257 chunks**.
  - Verified Linux Python 3.10.19 peak RSS on the real `src.main:app` (WSL2, 6 sequential + 4 concurrent `/chat` requests): **`411.48 MB`** (`100.52 MB` headroom under Render's `512 MB` Free tier cap).
  - Code defaults remain `RAG_RETRIEVAL_MODE=legacy` and `BGE_BACKEND=pytorch` for local compatibility with `requirements.txt` and instant coordinated rollback.
- **Tests:**
  - `pytest tests -v`: **`139 passed`** (2 pre-existing deprecation warnings).
  - `npm run typecheck` & `npm run build`: passing (`vite build`).
  - Playwright E2E specs are authored under `frontend/artifacts/clinical-guidelines-assistant/e2e/assistant.spec.ts` (requires installing `@playwright/test` and Chromium locally before running).

---

## 13. Future Improvements

- **Render Linux Memory Profiling & Quantized Hybrid Deployment:** Benchmark Hybrid RSS directly in the Render Linux container or evaluate lightweight ONNX/quantized `BAAI/bge-small-en-v1.5` execution before enabling `hybrid` mode by default in production.
- **Persistent Conversation Store:** Replace the in-memory `conversations` dictionary in `src/main.py` with Redis, PostgreSQL, or SQLite-backed session storage so histories survive restarts and multi-worker scaling.
- **Context-Aware Output Guardrail Refinement:** Exempt clearly non-prescriptive nutritional quantities (e.g., WHO sodium/dietary targets in grams) while keeping drug-dosage blocking strict.
- **Post-Reformulation Safety Re-Check:** Re-evaluate emergency/out-of-scope routing after `reformulate_query()` resolves multi-turn context.
- **Automated Frontend Browser Testing:** Add headless Playwright E2E tests covering mobile/desktop responsive layouts, topic click-to-fill behavior, Markdown table/code rendering, and session isolation in CI.
