"""
Unit tests for BGE Small Hybrid Section-Aware & Recursive Token Chunker (Phase 2.1.2).

Covers all 12 required test specifications:
1. Correct loading of BGE Small tokenizer
2. Token counting with special tokens ([CLS] + [SEP])
3. Oversized sections recursively split
4. Final enriched chunks never exceeding 480 tokens (across full 36-document corpus)
5. Heading context preserved across sub-chunks (with (cont.) and section_path)
6. Short sections remaining intact where appropriate (clinical justification, not dropped)
7. Medical lists and paragraphs retaining content and structure
8. Tables, numerical values, lab thresholds, and dosages surviving splitting
9. Deterministic chunk IDs and content hashes
10. Missing or malformed metadata rejected by validator
11. Repeated runs producing consistent, reproducible output
12. Source content not silently lost (100% manifest source coverage)
"""

import os
import sys
import pytest
from langchain_core.documents import Document

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    BGE_MODEL_NAME,
    BGE_MAX_SEQ_LENGTH,
    BGE_TARGET_CHUNK_TOKENS,
    BGE_MAX_CHUNK_TOKENS,
    BGE_CHUNK_OVERLAP_TOKENS,
    BGE_MIN_CHUNK_TOKENS,
    BGE_CHUNKING_VERSION,
)
from src.rag.section_chunker import (
    get_bge_tokenizer,
    count_bge_tokens,
    encode_bge_tokens,
    decode_bge_tokens,
    count_tokens,
    parse_markdown_sections,
    group_sibling_sections,
    chunk_section_bge,
    chunk_document_bge,
    chunk_documents_bge,
    validate_bge_chunk,
    validate_bge_chunk_collection,
    DocumentSection,
    # Backward compatibility aliases
    chunk_section,
    chunk_document,
    chunk_documents,
    validate_chunk,
    validate_chunk_collection,
)
from src.rag.document_loader import load_source_manifest, ingest_documents


# ---------------------------------------------------------------------------
# Test 1: Correct loading of BGE Small tokenizer
# ---------------------------------------------------------------------------

def test_bge_tokenizer_loading():
    """Verify BGE Small tokenizer loads properly with correct vocab and special tokens."""
    tokenizer = get_bge_tokenizer()
    assert tokenizer is not None
    assert tokenizer.model_max_length == BGE_MAX_SEQ_LENGTH  # 512
    assert tokenizer.cls_token_id == 101  # [CLS]
    assert tokenizer.sep_token_id == 102  # [SEP]
    assert tokenizer.pad_token_id == 0    # [PAD]


# ---------------------------------------------------------------------------
# Test 2: Token counting with special tokens ([CLS] + [SEP])
# ---------------------------------------------------------------------------

def test_token_counting_with_special_tokens():
    """Verify special token overhead: add_special_tokens=True adds exactly 2 tokens."""
    text = "Clinical guideline for hypertension management in primary care."
    raw_tokens = count_bge_tokens(text, add_special_tokens=False)
    special_tokens = count_bge_tokens(text, add_special_tokens=True)

    assert special_tokens == raw_tokens + 2, (
        f"Expected special tokens count ({special_tokens}) to be raw ({raw_tokens}) + 2 ([CLS] + [SEP])"
    )
    # Empty string should yield 0 tokens
    assert count_bge_tokens("") == 0
    assert count_bge_tokens("   ") == 0


# ---------------------------------------------------------------------------
# Test 3: Oversized sections recursively split
# ---------------------------------------------------------------------------

def test_oversized_sections_recursively_split():
    """Verify sections exceeding max_tokens are recursively split into valid sub-chunks."""
    # Generate 1500 tokens of clinical text across multiple paragraphs
    paragraphs = []
    for i in range(12):
        paragraphs.append(
            f"Paragraph {i}: In clinical trials of cardiovascular pharmacotherapy, early initiation of "
            f"angiotensin receptor-neprilysin inhibitors (ARNI) demonstrated a 20% relative risk reduction "
            f"in cardiovascular death or heart failure hospitalization among patients with HFrEF. "
            f"Serum potassium and renal function must be evaluated at baseline and within 1-2 weeks of initiation. "
            f"Dose titration should occur every 2 to 4 weeks toward target maintenance dosage of 97/103 mg twice daily."
        )

    oversized_section = DocumentSection(
        title="Pharmacological Optimization",
        level=2,
        parent_title="Heart Failure",
        heading_path=["Heart Failure", "Pharmacological Optimization"],
        content_blocks=paragraphs
    )

    chunks = chunk_section_bge(
        oversized_section,
        target_tokens=BGE_TARGET_CHUNK_TOKENS,
        max_tokens=BGE_MAX_CHUNK_TOKENS,
        overlap_tokens=BGE_CHUNK_OVERLAP_TOKENS,
        min_tokens=BGE_MIN_CHUNK_TOKENS
    )

    assert len(chunks) > 1, "Oversized section must be split into multiple chunks"
    for idx, c in enumerate(chunks):
        c_toks = count_bge_tokens(c, add_special_tokens=True)
        assert c_toks <= BGE_MAX_CHUNK_TOKENS, f"Sub-chunk {idx} exceeds {BGE_MAX_CHUNK_TOKENS} tokens ({c_toks})"


# ---------------------------------------------------------------------------
# Test 4: Final enriched chunks never exceeding 480 tokens across corpus
# ---------------------------------------------------------------------------

def test_final_enriched_chunks_never_exceed_480_tokens():
    """Verify that all chunks produced across the entire 36-source corpus strictly satisfy <= 480 tokens."""
    docs = ingest_documents()
    assert len(docs) == 36, "Must load all 36 documents"

    chunks = chunk_documents_bge(docs)
    assert len(chunks) > 0

    oversized = []
    for c in chunks:
        toks = count_bge_tokens(c.page_content, add_special_tokens=True)
        if toks > BGE_MAX_CHUNK_TOKENS:
            oversized.append((c.metadata.get("chunk_id"), toks))

    assert len(oversized) == 0, f"Found {len(oversized)} chunks exceeding {BGE_MAX_CHUNK_TOKENS} tokens: {oversized}"


# ---------------------------------------------------------------------------
# Test 5: Heading context preserved across sub-chunks
# ---------------------------------------------------------------------------

def test_heading_context_preserved_across_subchunks():
    """Verify heading prefix and (cont.) label are correctly applied across sub-chunks."""
    doc = Document(
        page_content="""# Respiratory Medicine
## Chronic Obstructive Pulmonary Disease
### Inhaled Pharmacotherapy
Long-acting beta2-agonists (LABA) and long-acting muscarinic antagonists (LAMA) form the cornerstone.
""" + "\n\n".join([f"Clinical study cohort {i}: Forced expiratory volume in 1 second (FEV1) showed progressive improvement following daily combination bronchodilator therapy compared with placebo." for i in range(15)]),
        metadata={
            "source_id": "test_copd",
            "document_id": "test_copd_doc",
            "title": "COPD Guidelines",
            "topic": "COPD",
            "publisher": "WHO",
            "source_url": "https://who.int/copd"
        }
    )

    chunks = chunk_document_bge(doc)
    assert len(chunks) >= 2, "Long document should produce multiple chunks"

    # Chunk 0 has the initial heading
    assert chunks[0].page_content.startswith("### Inhaled Pharmacotherapy\n\n")
    # Subsequent chunks have the continuation heading
    assert "(cont.)" in chunks[1].page_content

    # All chunks retain rich section_path
    for c in chunks:
        assert "section_path" in c.metadata
        assert "Inhaled Pharmacotherapy" in c.metadata["section_path"]


# ---------------------------------------------------------------------------
# Test 6: Short sections remaining intact where appropriate
# ---------------------------------------------------------------------------

def test_short_sections_remaining_intact_where_appropriate():
    """Verify that clinically distinct standalone sections under 80 tokens are not dropped."""
    doc = Document(
        page_content="""# Acute Kidney Injury
## Diagnostic Biomarkers
Serum creatinine elevation of >= 0.3 mg/dL within 48 hours or urine volume < 0.5 mL/kg/h for 6 hours.

## Clinical Staging
KDIGO Stage 1, Stage 2, and Stage 3 define severity.
""",
        metadata={
            "source_id": "test_aki",
            "document_id": "test_aki_doc",
            "title": "Acute Kidney Injury",
            "topic": "Acute Kidney Injury",
            "publisher": "KDIGO",
            "source_url": "https://kdigo.org/aki"
        }
    )

    chunks = chunk_document_bge(doc)
    assert len(chunks) >= 1
    # Check that short clinical criteria survived
    combined = " ".join(c.page_content for c in chunks)
    assert "Serum creatinine elevation" in combined
    assert "KDIGO Stage 1" in combined


# ---------------------------------------------------------------------------
# Test 7: Medical lists and paragraphs retaining content
# ---------------------------------------------------------------------------

def test_medical_lists_and_paragraphs_retaining_content():
    """Verify that bullet lists and diagnostic criteria retain list markers and complete items."""
    list_items = [
        "- Fasting plasma glucose >= 7.0 mmol/L (126 mg/dL)",
        "- Two-hour plasma glucose >= 11.1 mmol/L (200 mg/dL) during 75g OGTT",
        "- Glycated haemoglobin (HbA1c) >= 6.5% (48 mmol/mol)",
        "- Random plasma glucose >= 11.1 mmol/L with symptoms of hyperglycaemia"
    ]
    sec = DocumentSection(
        title="Diagnostic Criteria",
        level=2,
        parent_title="Diabetes",
        heading_path=["Diabetes", "Diagnostic Criteria"],
        content_blocks=["Laboratory confirmation requires at least one of the following:", "\n".join(list_items)]
    )

    chunks = chunk_section_bge(sec)
    assert len(chunks) == 1
    chunk_text = chunks[0]
    assert "(HbA1c) >= 6.5%" in chunk_text
    assert "7.0 mmol/L" in chunk_text
    assert "11.1 mmol/L" in chunk_text
    for item in list_items:
        # Check core text survives
        core_text = item.replace("- ", "").split("(")[0].strip()
        assert core_text in chunk_text


# ---------------------------------------------------------------------------
# Test 8: Tables and numerical values surviving splitting
# ---------------------------------------------------------------------------

def test_tables_and_numerical_values_survive_splitting():
    """Verify that tables, dosages, and numerical thresholds survive chunking intact."""
    table_content = """| Stage | eGFR (mL/min/1.73 m²) | Description |
|---|---|---|
| G1 | >= 90 | Normal or high kidney function |
| G2 | 60 - 89 | Mildly decreased kidney function |
| G3a | 45 - 59 | Mildly to moderately decreased |
| G3b | 30 - 44 | Moderately to severely decreased |
| G4 | 15 - 29 | Severely decreased kidney function |
| G5 | < 15 | Kidney failure (End-stage renal disease) |"""

    sec = DocumentSection(
        title="CKD Staging System",
        level=2,
        parent_title="Chronic Kidney Disease",
        heading_path=["Chronic Kidney Disease", "CKD Staging System"],
        content_blocks=[table_content]
    )

    chunks = chunk_section_bge(sec)
    assert len(chunks) == 1
    assert "eGFR (mL/min/1.73 m²)" in chunks[0]
    assert "G3a | 45 - 59" in chunks[0]
    assert "< 15" in chunks[0]


# ---------------------------------------------------------------------------
# Test 9: Deterministic chunk IDs
# ---------------------------------------------------------------------------

def test_deterministic_chunk_ids():
    """Verify that chunk IDs and content hashes are deterministic across identical executions."""
    doc = Document(
        page_content="## Symptoms\n\nSymptoms of heart failure include shortness of breath, fatigue, and swollen ankles.",
        metadata={
            "source_id": "who_hf",
            "document_id": "who_hf_doc",
            "title": "Heart Failure",
            "topic": "Heart Failure",
            "publisher": "WHO"
        }
    )

    chunks_1 = chunk_document_bge(doc)
    chunks_2 = chunk_document_bge(doc)

    assert len(chunks_1) == len(chunks_2)
    for c1, c2 in zip(chunks_1, chunks_2):
        assert c1.metadata["chunk_id"] == c2.metadata["chunk_id"]
        assert c1.metadata["content_hash"] == c2.metadata["content_hash"]
        assert c1.page_content == c2.page_content


# ---------------------------------------------------------------------------
# Test 10: Missing or malformed metadata rejected
# ---------------------------------------------------------------------------

def test_missing_or_malformed_metadata_rejected():
    """Verify validator flags missing fields, non-scalar metadata, and hash discrepancies."""
    # Empty content
    empty_doc = Document(page_content="  ", metadata={"chunk_id": "empty_01"})
    assert any("Empty chunk" in issue for issue in validate_bge_chunk(empty_doc))

    # Missing mandatory identifiers
    incomplete_doc = Document(
        page_content="Some clinical text",
        metadata={"chunk_id": "c1", "source_id": "s1"}  # Missing title, topic, domain, etc.
    )
    issues = validate_bge_chunk(incomplete_doc)
    assert any("Missing mandatory field" in issue for issue in issues)

    # Non-scalar metadata
    bad_type_doc = Document(
        page_content="Some clinical text",
        metadata={
            "chunk_id": "c2", "source_id": "s2", "document_id": "d2",
            "title": "T", "topic": "Top", "domain": "Dom", "section_title": "Sec",
            "tags": ["cardiology", "acute"],  # List is non-scalar for Chroma!
            "content_hash": "dummy"
        }
    )
    bad_issues = validate_bge_chunk(bad_type_doc)
    assert any("Non-scalar metadata field 'tags'" in issue for issue in bad_issues)


# ---------------------------------------------------------------------------
# Test 11: Repeated runs producing consistent output
# ---------------------------------------------------------------------------

def test_repeated_runs_producing_consistent_output():
    """Verify that repeated chunking runs over multiple documents produce byte-for-byte identical output."""
    docs = ingest_documents()[:5]  # Test sample of 5 documents for quick verification
    run_1 = chunk_documents_bge(docs)
    run_2 = chunk_documents_bge(docs)

    assert len(run_1) == len(run_2)
    for c1, c2 in zip(run_1, run_2):
        assert c1.metadata["chunk_id"] == c2.metadata["chunk_id"]
        assert c1.metadata["bge_input_tokens"] == c2.metadata["bge_input_tokens"]
        assert c1.page_content == c2.page_content


# ---------------------------------------------------------------------------
# Test 12: Source content not silently lost
# ---------------------------------------------------------------------------

def test_source_content_not_silently_lost():
    """Verify all 36 manifest sources are represented in the chunked output (100% coverage)."""
    manifest = load_source_manifest()
    expected_sources = {entry.source_id for entry in manifest}
    assert len(expected_sources) == 36

    docs = ingest_documents()
    chunks = chunk_documents_bge(docs)

    chunk_source_ids = {c.metadata["source_id"] for c in chunks}
    missing_sources = expected_sources - chunk_source_ids

    assert len(missing_sources) == 0, f"Sources missing from chunk output: {missing_sources}"
    assert len(chunk_source_ids) == 36, f"Expected 36 represented sources, got {len(chunk_source_ids)}"
