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
- **Source-Backed Answers & Attribution:** Passes numbered source headers (`[Source N] Title (Publisher) | Section: Section Path`) into the prompt context and returns deduplicated reference titles and URLs (`sources`) from the exact accepted document list.
- **Multi-Turn Conversations:** Retains a sliding 4-turn (8-message) window on the backend and reformulates follow-up queries (e.g., *"What about children?"*) into standalone retrieval queries while preserving clinical qualifiers. Frontend session management isolates fresh IDs on **New conversation**.
- **Emergency & Out-of-Scope Routing:** Uses a LangGraph router whose prompt (`ROUTER_TEMPLATE`) instructs the LLM classifier to prioritize active emergency symptoms; `parse_route_label()` validates the classifier's output, defaults any ambiguous or malformed output safely to `out-of-scope`, and bypasses retrieval/LLM generation for non-informational turns.
- **Retrieval Relevance Gate (`EvidenceGate`):** Filters out OOD queries and low-evidence sibling chunks using configured dense cosine similarity and lexically grounded BM25 thresholds rather than raw RRF ranks.
- **Homepage Supported Topics Explorer:** Displays a compact **"Topics you can explore"** directory (12 featured homepage topic entries initially across 4 categories, expandable to all 36 homepage topic entries across 8 categories). These 36 entries correspond to the locally built hybrid corpus (`RAG_RETRIEVAL_MODE=hybrid`); the default legacy backend covers 6 WHO topics. Clicking any topic pre-fills the composer without auto-submitting.
- **Safe Markdown Rendering:** Renders assistant answers via `react-markdown` + `remark-gfm` with raw HTML disabled, `dangerouslySetInnerHTML` avoided, strict URL scheme allowlisting (`http:`, `https:`, `mailto:`, `/`, `#`), and overflow-safe code/table blocks.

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

- **Feature Flag Isolation (`src/config.py`, `src/rag/chain.py`):** `get_rag_retrieval_mode()` reads `RAG_RETRIEVAL_MODE` (`legacy` or `hybrid`) and raises `ConfigurationError` (HTTP `500`) on invalid values. Lazy singletons ensure legacy mode never loads BGE/BM25 and hybrid mode never loads MiniLM.
- **Why Legacy Remains the Default:** `render.yaml` pre-caches only `sentence-transformers/all-MiniLM-L6-v2` and leaves `RAG_RETRIEVAL_MODE` unset (defaulting to `legacy`). Hybrid mode (BGE + PyTorch + Chroma + BM25) recorded an approximately `684.7 MB` peak working set in a local Windows benchmark, while Linux container memory usage and the actual Render service memory limit have not been verified. Because hybrid retrieval has not yet been validated against the hosted Render environment (and its artifacts are not tracked in Git), `legacy` remains the default in production while `hybrid` can be enabled locally once its indexes are built.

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

- **Legacy Production & Fresh-Clone Scope:** The Git-tracked `clinical_guidelines` collection (used by a fresh clone and the hosted Render backend on the `legacy` retrieval path) holds **107 chunks** covering **6 WHO topics** (`Asthma`, `COPD`, `Dengue`, `Diabetes`, `Hypertension`, `Tuberculosis`).
- **Coverage Boundaries:** Currently, only those **6 WHO topics** are answerable in default `legacy` mode and on the hosted Render backend. The broader **36-source, 257-chunk** corpus across 8 domains is available only locally after building `clinical_guidelines_v2` and `data/bm25/bm25_index.pkl` and enabling `RAG_RETRIEVAL_MODE=hybrid`. Queries outside the active corpus, personal symptoms, or individual treatments are blocked by the router or rejected by the relevance gate.
- **Frontend Exploration:** The homepage **"Topics you can explore"** section displays **36 homepage topic entries** matching the 36-source inventory. On the hosted `legacy` backend (or a fresh clone before building hybrid indexes), topics outside the 6 WHO sources are rejected by the relevance gate rather than answered from external sources.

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
- Automated `pytest` backend integration suites (`127` passing tests) mock Groq LLM responses to keep CI fast and deterministic; only live runs hit the Groq API.

---

## 8. Safety and Limitations

- **Defense-in-Depth Layers:**
  1. **LangGraph Router (`src/agent/graph.py`):** `ROUTER_TEMPLATE` instructs the LLM classifier in `route_query()` to classify queries into `emergency`, `out-of-scope`, or `general-info` while prioritizing active emergency symptoms. `parse_route_label()` validates the classifier's output (accepting only standalone labels or single explicit declarations such as `Route:`/`Category:`/`Classification:`/`Label:`), defaulting ambiguous or malformed output safely to `out-of-scope`.
  2. **Prompt Boundary & Reformulation Protection:** `format_history()` restricts prompt history to `user`/`assistant` roles (skipping `system` entries), neutralizes embedded `<|im_start|>`/`<|im_end|>` markers without altering stored state, and cleans/validates reformulated queries before falling back to the original query on preambles or blank output.
  3. **Relevance Gating (`EvidenceGate` / L2 Gate):** Prevents ungrounded LLM calls when no relevant evidence exists (`"GATE_REJECTED"` returns a safe refusal and `sources: []`).
  4. **Prompt Grounding & Output Guardrail (`src/rag/chain.py`):** `PROMPT_TEMPLATE` restricts answers to `{context}`, and `output_guardrail()` scans responses with regex patterns (`\d+\.?\d*\s*(mg|mcg|ml|g|units|iu)\b` and personalized directives like `you should take`) — blocking matches with `sources: []`.
  5. **Mandatory Disclaimer:** Appends a medical information disclaimer to every generated clinical answer.
- **Known Limitations & Failure Cases:**
  - Prompt-based routing and query reformulation remain probabilistic when executed against Groq (`route_query` runs before `reformulate_query` rather than re-routing after pronoun resolution).
  - `EvidenceGate` evaluates retrieval relevance, not medical accuracy or completeness.
  - `output_guardrail()` matches bare `g` (grams), which can trigger false positives on legitimate dietary guidance (e.g., WHO nutrition recommendations such as salt limits in grams).
  - Conversation state in FastAPI (`conversations` dict in `src/main.py`) is stored in process memory and resets on server restart or across multiple workers.
  - Grounded coverage depends on retrieval mode: a fresh clone and the hosted Render backend use the tracked legacy `clinical_guidelines` collection (`107` chunks covering **6 WHO topics**), whereas the **36-source, 257-chunk** corpus across **8 domains** belongs to the locally built hybrid indexes (`clinical_guidelines_v2` and `data/bm25/bm25_index.pkl`). Although the homepage displays **36 topic entries**, topics outside those 6 WHO sources are not currently answerable by the hosted backend.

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
├── render.yaml                           # Render backend service & MiniLM pre-cache config
├── requirements.txt                      # Python backend dependencies
├── chroma_db/                            # Persisted ChromaDB (tracks legacy clinical_guidelines; clinical_guidelines_v2 built locally)
├── data/                                 # Gitignored local artifacts (only data/README.md is tracked)
│   ├── bm25/bm25_index.pkl               # Local BM25Okapi index + SHA-256 fingerprint (built locally)
│   ├── raw/                              # Local cached HTML/PDF source downloads (built locally)
│   └── sources/manifest.json             # Local 36-source manifest across 8 domains (generated from DEFAULT_SOURCES if absent)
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

- **Frontend (Vercel):** Deployed via Vercel Git integration from `frontend/artifacts/clinical-guidelines-assistant` ([vercel.json](frontend/artifacts/clinical-guidelines-assistant/vercel.json)) with `outputDirectory: "dist/public"` and SPA fallback rewrites. Live URL: [clinical-guidelines-assistant.vercel.app](https://clinical-guidelines-assistant.vercel.app). In non-localhost production builds, `frontend/artifacts/clinical-guidelines-assistant/src/lib/api.ts` defaults to `https://clinical-guidelines-assistant.onrender.com` unless `VITE_API_BASE_URL` is set.
- **Backend (Render):** Hosted via [render.yaml](render.yaml) (`clinical-guidelines-api`, Python `3.10.0`, `uvicorn src.main:app --host 0.0.0.0 --port $PORT`, build step pre-caching `sentence-transformers/all-MiniLM-L6-v2`) with `GROQ_API_KEY` and `CORS_ORIGINS` declared as environment variables. Because [render.yaml](render.yaml) leaves `RAG_RETRIEVAL_MODE` unset and hybrid artifacts (`clinical_guidelines_v2`, `data/bm25/bm25_index.pkl`) are not tracked in Git, the hosted Render backend remains on the `legacy` retrieval path. Hybrid retrieval is implemented and tested locally, but has not been enabled or validated in hosted production.

---

## 13. Future Improvements

- **Render Linux Memory Profiling & Quantized Hybrid Deployment:** Benchmark Hybrid RSS directly in the Render Linux container or evaluate lightweight ONNX/quantized `BAAI/bge-small-en-v1.5` execution before enabling `hybrid` mode by default in production.
- **Persistent Conversation Store:** Replace the in-memory `conversations` dictionary in `src/main.py` with Redis, PostgreSQL, or SQLite-backed session storage so histories survive restarts and multi-worker scaling.
- **Context-Aware Output Guardrail Refinement:** Exempt clearly non-prescriptive nutritional quantities (e.g., WHO sodium/dietary targets in grams) while keeping drug-dosage blocking strict.
- **Post-Reformulation Safety Re-Check:** Re-evaluate emergency/out-of-scope routing after `reformulate_query()` resolves multi-turn context.
- **Automated Frontend Browser Testing:** Add headless Playwright E2E tests covering mobile/desktop responsive layouts, topic click-to-fill behavior, Markdown table/code rendering, and session isolation in CI.
