# Document Ingestion Pipeline & Metadata Foundation (Phase 1 & Phase 1.5)

This document provides a comprehensive guide to the **Clinical Guidelines Assistant** document ingestion pipeline, updated in Phase 1 (Pipeline Architecture & Metadata) and Phase 1.5 (Knowledge Base Expansion to 36 authoritative sources across 8 health domains).

---

## 1. Pipeline Architecture

The ingestion pipeline converts unstructured clinical guidelines (HTML web pages and PDF files) into normalized, clean, and metadata-rich `Document` objects suitable for downstream chunking, hybrid retrieval, and grounded response synthesis.

```
┌────────────────────────────────────────────────────────┐
│               Source Manifest (JSON)                   │
│         (data/sources/manifest.json)                   │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│               Source Fetcher & Cache Manager           │
│  - Checks local disk cache (data/raw/)                 │
│  - Reuses cached copy if fresh                         │
│  - Downloads via HTTP/HTTPS with User-Agent & timeout  │
│  - Atomic write to cache + updates cache_index.json    │
└────────────┬──────────────────────────────┬────────────┘
             │ HTML file                    │ PDF file
             ▼                              ▼
┌─────────────────────────────┐┌──────────────────────────────┐
│     HTML Normalizer         ││      PDF Normalizer          │
│ - Strips scripts, styles,   ││ - Extracts text page-by-page │
│   nav, header, footer, ads  ││ - Preserves page_number      │
│ - Strips cookie banners     ││ - Flags unextractable/scanned│
│ - Converts headings (#, ##) ││   PDFs where OCR is required │
│ - Preserves clinical lists  │└──────────────┬───────────────┘
│ - Preserves medical units   │               │
└────────────┬────────────────┘               │
             │                                │
             └───────────────┬────────────────┘
                             │
                             ▼
┌────────────────────────────────────────────────────────┐
│             Metadata Assignment Engine                 │
│  Assigns standardized, Chroma-compatible schema:       │
│  (source_id, document_id, topic, title, section_title, │
│   source_url, publisher, dates, page_number, hash)     │
└────────────────────────────┬───────────────────────────┘
                             │
                             ▼
┌────────────────────────────────────────────────────────┐
│               Data Quality Validator                   │
│  - Validates minimum length (> 50 chars)               │
│  - Verifies zero residual HTML tags (<tag>)            │
│  - Validates Chroma primitive types (no dicts/lists)   │
│  - Verifies deterministic content hash (SHA-256)       │
│  - Detects duplicate documents                         │
└────────────────────────────┬───────────────────────────┘
                             │
                             ▼
┌────────────────────────────────────────────────────────┐
│             Clean Document Objects (RAM)               │
│     Ready for downstream Vector/BM25 Indexing          │
└────────────────────────────────────────────────────────┘
```

---

## 2. Expanded Knowledge Base Coverage (Phase 1.5)

The knowledge base covers **36 authoritative sources** across **8 clinical domains**:

| Domain | Topic | Source ID | Publisher | Clean Length |
|---|---|---|---|---|
| **Cardiovascular** | Cardiovascular Diseases (General) | `who_cardiovascular` | WHO | 10,121 chars |
| | Heart Attack | `medlineplus_heart_attack` | MedlinePlus / NIH | 10,028 chars |
| | Stroke | `medlineplus_stroke` | MedlinePlus / NIH | 12,352 chars |
| | Heart Failure | `medlineplus_heart_failure` | MedlinePlus / NIH | 11,743 chars |
| | Coronary Artery Disease | `medlineplus_coronary_artery_disease` | MedlinePlus / NIH | 9,169 chars |
| | Hypertension (Original) | `who_hypertension` | WHO | 9,241 chars |
| **Kidney Diseases** | Chronic Kidney Disease | `niddk_chronic_kidney_disease` | NIDDK / NIH | 3,171 chars |
| | Acute Kidney Injury & Failure | `medlineplus_kidney_failure` | MedlinePlus / NIH | 5,560 chars |
| | Diabetic Kidney Disease | `niddk_diabetic_kidney_disease` | NIDDK / NIH | 7,756 chars |
| **Respiratory** | Asthma (Original) | `who_asthma` | WHO | 7,689 chars |
| | COPD (Original) | `who_copd` | WHO | 8,337 chars |
| | Pneumonia | `who_pneumonia` | WHO | 6,044 chars |
| | Influenza | `who_influenza` | WHO | 9,560 chars |
| | COVID-19 | `who_covid19` | WHO | 11,284 chars |
| | Sleep Apnea | `medlineplus_sleep_apnea` | MedlinePlus / NIH | 4,214 chars |
| **Digestive Diseases** | GERD / Acid Reflux | `niddk_gerd` | NIDDK / NIH | 2,850 chars |
| | Peptic Ulcers | `niddk_peptic_ulcers` | NIDDK / NIH | 2,793 chars |
| | Fatty Liver Disease | `medlineplus_fatty_liver_disease` | MedlinePlus / NIH | 8,013 chars |
| **Neurological** | Migraine | `medlineplus_migraine` | MedlinePlus / NIH | 9,186 chars |
| | Epilepsy | `who_epilepsy` | WHO | 10,082 chars |
| | Dementia & Alzheimer's | `who_dementia` | WHO | 10,872 chars |
| | Parkinson's Disease | `who_parkinsons` | WHO | 5,793 chars |
| **Musculoskeletal** | Osteoarthritis | `who_osteoarthritis` | WHO | 6,328 chars |
| | Rheumatoid Arthritis | `medlineplus_rheumatoid_arthritis` | MedlinePlus / NIH | 9,838 chars |
| | Osteoporosis | `medlineplus_osteoporosis` | MedlinePlus / NIH | 9,495 chars |
| **Infectious Diseases** | Tuberculosis (Original) | `who_tuberculosis` | WHO | 9,276 chars |
| | Dengue (Original) | `who_dengue` | WHO | 11,830 chars |
| | Malaria | `who_malaria` | WHO | 25,436 chars |
| | Typhoid Fever | `who_typhoid` | WHO | 5,705 chars |
| | Hepatitis B | `who_hepatitis_b` | WHO | 11,242 chars |
| | Hepatitis C | `who_hepatitis_c` | WHO | 24,371 chars |
| | HIV/AIDS | `who_hiv` | WHO | 9,249 chars |
| **General Health** | Diabetes (Original) | `who_diabetes` | WHO | 16,658 chars |
| | Anemia | `who_anaemia` | WHO | 8,475 chars |
| | Obesity & Overweight | `who_obesity` | WHO | 13,338 chars |
| | Nutrition & Healthy Diet | `who_healthy_diet` | WHO | 20,172 chars |

---

## 3. Source Selection Rules & Authority Hierarchy

To ensure the clinical reliability of the assistant, source selection follows a strict hierarchy:

1. **World Health Organization (WHO)**: Global primary clinical authority. Preferred for infectious diseases, global health priorities, and comprehensive epidemiological fact sheets.
2. **National Institutes of Health (NIH) & MedlinePlus**: National Library of Medicine patient health and clinical guidance. Selected for condition overviews where WHO lacks server-rendered fact sheets (e.g. stroke, heart failure, arthritis, migraine).
3. **National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK)**: Specialized clinical agency for renal, digestive, and metabolic disorders.
4. **Centers for Disease Control and Prevention (CDC)** / **National Health Service (NHS)**: Official national public health agencies (used as fallback when WHO/NIH fact sheets are unavailable).
5. **Specialist Clinical Associations**: Guideline publishing bodies (e.g., American Heart Association, GOLD for COPD, GINA for Asthma).

### Disqualification & Quality Rules
- **No commercial or advertising-driven websites** (e.g. Healthline, WebMD, generic health blogs).
- **No client-rendered empty pages**: Sources must have substantial server-rendered HTML. (e.g., WHO's stroke page was inspected and found to yield only 44 characters due to client-side JS rendering; MedlinePlus Stroke was selected instead, yielding 12,352 characters of clinical detail).
- **Anti-bot resilience**: CDC pages behind Akamai bot-protection that return HTTP 403 to automated clients are replaced with higher-priority WHO/NIH alternatives.
- **No fabricated metadata**: When publication dates are unlisted by the publisher, `"unavailable"` is recorded explicitly.

---

## 4. Source Manifest Structure

Sources are registered centrally in `data/sources/manifest.json`.

### Manifest Schema Example
```json
[
  {
    "source_id": "medlineplus_heart_attack",
    "title": "Heart Attack",
    "topic": "Heart Attack",
    "source_url": "https://medlineplus.gov/heartattack.html",
    "source_type": "html",
    "publisher": "MedlinePlus / National Library of Medicine",
    "publication_date": "unavailable",
    "last_updated": "unavailable",
    "retrieval_date": "",
    "document_status": "active"
  }
]
```

---

## 5. Caching Behavior & Offline Operation

### Two Modes of Operation:
1. **Offline / Cache-First Mode (Default)**:
   * When `fetch_source(source, refresh=False)` is executed, it checks if `data/raw/html/<source_id>.html` exists on disk and is non-empty.
   * If present, it reuses the local cached copy directly, calculates its SHA-256 hash, and performs **zero network calls**.
   * Re-running ingestion over all 36 cached documents executes in under 2 seconds.
2. **Explicit Refresh Mode (`--refresh`)**:
   * Forces re-download from authoritative web endpoints, verifies HTTP 200, updates cache files atomically, and re-computes content hashes.
   * Reports failed downloads without corrupting existing cache files.

---

## 6. How to Add a New Source

To expand the knowledge base with an additional topic:

1. **Verify the Source**:
   * Ensure it is from an authoritative publisher (WHO, NIH, CDC, NHS, NIDDK).
   * Check that the URL is live and returns HTTP 200 with server-rendered HTML (>1,000 characters).
2. **Add Entry to `data/sources/manifest.json`**:
   ```json
   {
     "source_id": "who_cholera",
     "title": "Cholera",
     "topic": "Cholera",
     "source_url": "https://www.who.int/news-room/fact-sheets/detail/cholera",
     "source_type": "html",
     "publisher": "World Health Organization",
     "publication_date": "2024-03-15",
     "last_updated": "2024-03-15",
     "retrieval_date": "",
     "document_status": "active"
   }
   ```
3. **Run Ingestion**:
   ```bash
   python src/rag/document_loader.py
   ```
   The fetcher will automatically detect that `who_cholera` is uncached, download it, clean the HTML, validate the output document, and update `data/raw/html/` and `data/raw/cache_index.json`.

---

## 7. How to Interpret Ingestion Reports

Running `python src/rag/document_loader.py` prints an ingestion summary:

```text
==================================================
        DOCUMENT INGESTION & QUALITY REPORT
==================================================
Sources Configured    : 36
Sources Cached/Reused : 36
Sources Downloaded    : 0
Sources Failed        : 0
--------------------------------------------------
Total Documents       : 36
Valid Documents       : 36
Invalid Documents     : 0
Duplicates Detected   : 0
--------------------------------------------------
Topic Breakdown:
  - Diabetes: 1 document(s)
  - Hypertension: 1 document(s)
  ...
==================================================
```

- **Sources Configured**: Total entries in `manifest.json`.
- **Sources Cached/Reused**: Number of sources loaded from `data/raw/` without network requests.
- **Sources Downloaded**: Number of new sources fetched over HTTP.
- **Sources Failed**: Any sources that failed HTTP fetch or file parsing.
- **Valid vs Invalid Documents**: Verified against minimum length, HTML tag residue, and metadata integrity.
- **Duplicates Detected**: Documents with identical SHA-256 content hashes.

---

## 8. Running Ingestion Tests

The test suite runs 100% offline using mocked network requests:
```bash
pytest tests/test_document_loader.py -v
```

All 14 unit tests verify:
1. Navigation & script removal
2. Heading & list preservation
3. Page metadata tracking
4. Empty document rejection
5. Missing metadata detection
6. Deterministic SHA-256 hashing
7. Duplicate detection
8. Cache reuse without network calls
9. Refresh mode cache overwrite
10. Failed download error handling
11. Backward compatibility exports (`SOURCES`, `ingest_documents`)
12. Existing six WHO sources preservation in manifest
13. Unique and non-empty source IDs
14. Manifest schema adherence and clinical domain coverage

---

## 9. Known Limitations

* **OCR Not Implemented**: Pure raster/scanned image PDFs without a text layer cannot be parsed without Tesseract / OCR.
* **Client-Side Rendered Single Page Apps**: Guidelines served purely via JavaScript frameworks without server-side rendering yield empty content to simple HTTP fetchers. Such topics must use alternative authoritative publishers with server-rendered HTML (e.g. MedlinePlus).
* **Downstream Indexing Scope**: Phase 1 and 1.5 strictly focus on source discovery, manifest management, clean extraction, and validation. The vector database (`chroma_db/`) retains its existing 107 chunks until Phase 2 is initiated.
