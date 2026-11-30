# BM25 Keyword Retrieval for Clinical Guidelines Assistant

This document describes the design, implementation, tokenization, persistence, and evaluation of the BM25 keyword retrieval system introduced in **Phase 2.3**.

---

## 1. What is BM25?

**BM25 (Best Matching 25)** is a probabilistic information retrieval ranking function that estimates the relevance of a document to a given search query based on the query terms appearing in each document. It is an industry-standard refinement of traditional TF-IDF (Term Frequency–Inverse Document Frequency) algorithms.

In the Okapi BM25 formulation, the score of a document $D$ given a query $Q = \{q_1, q_2, \dots, q_n\}$ is:

$$\text{Score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Where:
- $f(q_i, D)$ is the term frequency of query word $q_i$ in document $D$.
- $|D|$ is the length of document $D$ in words.
- $\text{avgdl}$ is the average document length across the entire corpus.
- $k_1$ (default $1.5$) calibrates term frequency saturation (preventing heavily repeated words from dominating).
- $b$ (default $0.75$) controls document length normalization (penalizing long documents that match by chance).
- $\text{IDF}(q_i) = \ln \left( \frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1 \right)$, giving rare terms higher diagnostic discriminative weight while assigning near-zero weight to common words.

---

## 2. Specialized Medical Tokenization

Medical text contains abbreviations, numerical thresholds, hyphenated nomenclature, and laboratory units that are destroyed by generic whitespace or standard word tokenizers.

The specialized medical tokenizer in `src/rag/bm25_retriever.py` implements the following rules:

1. **Case Normalization:** Converts text to lowercase so `HbA1c`, `HBA1C`, and `hba1c` map to identical tokens.
2. **Alphanumeric Compound Cohesion:** Preserves alphanumeric medical abbreviations and staging terms without splitting them into pieces (e.g. `ckd`, `copd`, `aki`, `hba1c`, `egfr`, `fast`, `stage3a`, `73m2`).
3. **Hyphenated Compound Expansion:** For hyphenated clinical compounds (e.g. `type-2`, `covid-19`, `sars-cov-2`), the tokenizer emits **both** the compound token and the constituent sub-words (`type-2`, `type`, `2`; `covid-19`, `covid`, `19`). This allows user queries written either with or without hyphens to match document passages.
4. **Punctuation Stripping:** Punctuation characters such as slashes (`/`), parentheses, quotes, and brackets are cleanly stripped from surrounding words without corrupting medical abbreviations.
5. **Zero Heavy Dependencies:** Implemented using compiled regular expressions (`re.compile(r"\b[a-z0-9]+(?:[-_][a-z0-9]+)*\b")`), executing in $< 0.1$ ms per query.

### Tokenizer Limitations
- Does not perform stemming or lemmatization (e.g. `hypertensive` vs `hypertension`), preserving exact clinical terminology.
- Does not expand medical synonyms (e.g. `myocardial infarction` $\leftrightarrow$ `heart attack`), leaving semantic synonym mapping to dense retrieval (BGE).

---

## 3. Index Construction and Persistence

### Index Source
The BM25 index is built from the exact **257 section-aware chunks** stored in `clinical_guidelines_v2` (from Phase 2.1.2). Original chunk IDs, document texts, headings, and metadata are 100% preserved.

### Persistence Mechanism
The index is saved to `data/bm25/bm25_index.pkl`:
- **File Structure:** Serialized Python pickle containing the `BM25Okapi` instance, tokenized corpus, chunk ID index, full Document objects, and a cryptographic corpus fingerprint.
- **Corpus Fingerprint:** Computes a SHA-256 hash over sorted `chunk_id::content_hash` pairs to verify corpus parity and detect staleness.
- **Independence:** Operates independently of Chroma DB. Does not modify or mutate any Chroma collections.

---

## 4. How to Use the BM25 Retriever

### Programmatic Usage

```python
from src.rag.bm25_retriever import BM25Retriever

# Load from disk (or build if not present)
retriever = BM25Retriever.load_or_build()

# Search for clinical passages
results = retriever.search("What are the diagnostic criteria and HbA1c threshold for diabetes?", top_k=5)

for r in results:
    print(f"Rank {r['rank']} | Score: {r['score']} | Chunk: {r['chunk_id']}")
    print(f"Section: {r['document'].metadata['section_path']}")
    print(f"Content: {r['document'].page_content[:200]}...\n")
```

### Command-Line Building & Verification

```bash
# Rebuild the BM25 index from Chroma clinical_guidelines_v2
python scripts/build_bm25_index.py

# Run head-to-head evaluation against BGE Small
python scripts/evaluate_bm25_vs_bge.py
```

---

## 5. Evaluation Results

Evaluated on the 28 curated clinical queries across all 8 medical domains:

| Metric | BGE Small Dense | BM25 Keyword | Difference / Impact |
|---|:---:|:---:|---|
| **Hit Rate @ 1 (Target Source)** | 92.9% (26/28) | **100.0%** (28/28) | BM25 excels at exact terminology matching |
| **Hit Rate @ 3 (Target Source)** | 100.0% (28/28) | **100.0%** (28/28) | Both capture the target in top 3 |
| **Hit Rate @ 5 (Target Source)** | 100.0% (28/28) | **100.0%** (28/28) | Both capture the target in top 5 |
| **MRR @ 5 (Target Source)** | 0.9583 | **1.0000** | Perfect reciprocal rank for BM25 |
| **Hit Rate @ 1 (Clinical Evidence)** | 100.0% (28/28) | 100.0% (28/28) | Both retrieve direct clinical evidence at Rank 1 |
| **Average Query Latency** | 22.09 ms | **0.95 ms** | **BM25 is ~23x faster than dense retrieval** |
| **Median Query Latency** | 20.37 ms | **0.89 ms** | Sub-millisecond CPU execution |

---

## 6. Strengths and Limitations in Healthcare RAG

### Strengths
1. **Exact Medical Terminology:** Excels at acronyms (`FAST`, `COPD`, `CKD`, `AKI`), specific medications, and numerical thresholds (`HbA1c >= 6.5%`, `140/90 mmHg`).
2. **Deterministic & Interpretable:** Retrieval scores correspond directly to term frequency and document rarity, making results explainable.
3. **Blazing Speed:** Sub-millisecond retrieval latency without GPU or transformer inference.
4. **No Embedding Truncation:** Does not truncate passages at 512 tokens.

### Limitations
1. **Vocabulary Mismatch (Synonym Gap):** If a user asks *"my heart suddenly stopped beating"*, BM25 cannot match passages that describe *"cardiac arrest"* unless those exact words appear.
2. **Paraphrase Blindness:** Complex clinical clinical questions with conceptual phrasing rather than keyword matching benefit from dense retrieval.
3. **Out-of-Domain Overlap:** Unrelated queries containing common words (e.g. *"What is the difference between..."*) can still receive non-zero scores on medical documents containing those grammatical words.

---

## 7. Foundation for Future Hybrid Retrieval
BM25 and dense retrieval provide complementary advantages:
- **BM25:** Precision on exact acronyms, named entities, dosages, and diagnostic criteria.
- **BGE Small:** Semantic understanding of symptoms, colloquial patient descriptions, and conceptual questions.

This establishes the foundation for hybrid retrieval in subsequent phases without modifying any existing production components.
