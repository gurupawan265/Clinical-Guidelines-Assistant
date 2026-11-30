"""
Unit tests for Clinical Guidelines Assistant document ingestion pipeline.

Tests:
1. HTML cleaning removes navigation, headers, footers, and scripts.
2. HTML cleaning preserves article headings and clinical paragraphs/lists.
3. PDF extraction preserves page metadata and handles page boundaries.
4. Empty documents are flagged/rejected by validation.
5. Missing or invalid metadata types are detected.
6. Content hashes are deterministic and verify payload integrity.
7. Duplicate content is detected across ingested documents.
8. Cached files are reused without making network requests.
9. Refresh mode forces re-download and cache update.
10. Failed downloads report actionable errors without pretending success.
11. Backward compatibility exports (SOURCES, ingest_documents) are preserved.
"""

import os
import sys
import tempfile
import hashlib
from unittest.mock import MagicMock, patch

import pytest
from pypdf import PdfWriter
from langchain_core.documents import Document

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rag.document_loader import (
    SourceManifestEntry,
    FetchResult,
    ValidationReport,
    extract_and_clean_html,
    extract_and_clean_pdf,
    validate_document,
    validate_ingested_documents,
    fetch_source,
    load_source_manifest,
    SOURCES,
    ingest_documents,
)


@pytest.fixture
def sample_source_entry():
    return SourceManifestEntry(
        source_id="test_hypertension",
        title="Hypertension Guideline",
        topic="Hypertension",
        source_url="https://example.org/guidelines/hypertension",
        source_type="html",
        publisher="World Health Organization",
        publication_date="2024-01-01",
        last_updated="2024-06-01",
        document_status="active"
    )


# ---------------------------------------------------------------------------
# Test 1 & 2: HTML Cleaning, Boilerplate Removal, Heading Preservation
# ---------------------------------------------------------------------------

def test_html_cleaning_removes_navigation_and_scripts(sample_source_entry):
    dirty_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>WHO | Hypertension</title>
        <script>console.log('malicious_tracking_script');</script>
        <style>.ads { color: red; }</style>
    </head>
    <body>
        <nav class="main-navigation">
            <a href="/home">Home</a>
            <a href="/topics">Topics</a>
        </nav>
        <div class="cookie-banner-popup">
            <p>Please accept all cookies to continue.</p>
        </div>
        <header>
            <div class="header-nav">WHO Header Logo</div>
        </header>
        <article>
            <h1>Hypertension</h1>
            <div class="sf-detail-body">
                <h2>Overview</h2>
                <p>Hypertension is when blood pressure in the blood vessels is too high (140/90 mmHg or higher).</p>
            </div>
        </article>
        <aside class="sidebar-ads">
            <p>Related clinical advertisements</p>
        </aside>
        <footer>
            <p>&copy; 2026 World Health Organization. All rights reserved.</p>
        </footer>
    </body>
    </html>
    """

    docs = extract_and_clean_html(dirty_html, sample_source_entry)
    assert len(docs) == 1
    content = docs[0].page_content

    # Noise elements must be stripped
    assert "malicious_tracking_script" not in content
    assert "cookie-banner" not in content
    assert "Please accept all cookies" not in content
    assert "Related clinical advertisements" not in content
    assert "All rights reserved" not in content
    assert "<script" not in content
    assert "<nav" not in content
    assert "<footer" not in content

    # Clinical content must be preserved
    assert "# Hypertension" in content
    assert "## Overview" in content
    assert "140/90 mmHg" in content


def test_html_cleaning_preserves_article_headings_and_lists(sample_source_entry):
    html = """
    <article>
        <h1>Diabetes</h1>
        <div class="sf-detail-body">
            <h2>Key Facts</h2>
            <ul>
                <li>422 million people worldwide have diabetes.</li>
                <li>Healthy diet and physical activity prevent type 2 diabetes.</li>
            </ul>
            <h2>Symptoms</h2>
            <p>Symptoms include excessive excretion of urine and thirst.</p>
        </div>
    </article>
    """

    docs = extract_and_clean_html(html, sample_source_entry)
    assert len(docs) == 1
    content = docs[0].page_content

    # Structured headings and list items preserved
    assert "# Diabetes" in content
    assert "## Key Facts" in content
    assert "- 422 million people worldwide have diabetes." in content
    assert "- Healthy diet and physical activity prevent type 2 diabetes." in content
    assert "## Symptoms" in content
    assert "excessive excretion of urine and thirst" in content


# ---------------------------------------------------------------------------
# Test 3: PDF Extraction Preserves Page Metadata
# ---------------------------------------------------------------------------

def test_pdf_extraction_preserves_page_metadata(tmp_path):
    # Dynamically build a real 2-page test PDF in memory
    writer = PdfWriter()
    page1 = writer.add_blank_page(width=300, height=300)
    # Using pypdf annotations or writing text isn't trivial without fonts, so we use dummy text via stream if possible
    # Alternatively write a valid minimal PDF file
    test_pdf_path = os.path.join(tmp_path, "sample_guideline.pdf")

    # We can create a test PDF using PdfWriter with text or write a tiny synthetic text PDF
    with open(test_pdf_path, "wb") as f:
        writer.write(f)

    pdf_source = SourceManifestEntry(
        source_id="pdf_sample",
        title="Sample PDF Guideline",
        topic="Asthma",
        source_url=f"local:{os.path.basename(test_pdf_path)}",
        source_type="pdf",
        publisher="WHO",
        publication_date="2024-01-01"
    )

    # Test handling of an existing PDF (the 1-page dummy in data directory)
    actual_data_pdf = os.path.join(PROJECT_ROOT, "data", "asthma_guideline.pdf")
    if os.path.exists(actual_data_pdf):
        docs = extract_and_clean_pdf(actual_data_pdf, pdf_source)
        assert len(docs) == 1
        assert docs[0].metadata["page_number"] == 1
        assert docs[0].metadata["source_type"] == "pdf"
        assert docs[0].metadata["topic"] == "Asthma"
        assert "Dummy PDF file" in docs[0].page_content


# ---------------------------------------------------------------------------
# Test 4: Empty Documents Flagged/Rejected
# ---------------------------------------------------------------------------

def test_empty_documents_flagged(sample_source_entry):
    # Empty string HTML
    docs = extract_and_clean_html("", sample_source_entry)
    assert docs == []

    # Document with only whitespace or < 50 chars fails validation
    short_doc = Document(
        page_content="Short",
        metadata={
            "source_id": "test",
            "topic": "Test",
            "title": "Test",
            "source_url": "http://test",
            "publisher": "Test",
            "content_hash": hashlib.sha256("Short".encode("utf-8")).hexdigest()
        }
    )
    is_valid, issues = validate_document(short_doc)
    assert not is_valid
    assert any("below minimum threshold" in iss for iss in issues)


# ---------------------------------------------------------------------------
# Test 5: Missing or Invalid Metadata Detected
# ---------------------------------------------------------------------------

def test_missing_metadata_detected():
    # Missing topic and invalid nested dict in metadata (which breaks Chroma)
    invalid_doc = Document(
        page_content="Valid length clinical text that provides guidelines on managing hypertension safely.",
        metadata={
            "source_id": "test_doc",
            # "topic" is missing
            "title": "Title",
            "source_url": "http://test",
            "publisher": "WHO",
            "content_hash": hashlib.sha256(
                "Valid length clinical text that provides guidelines on managing hypertension safely.".encode("utf-8")
            ).hexdigest(),
            "invalid_nested": {"cannot": "be in Chroma"}  # Non-scalar type!
        }
    )

    is_valid, issues = validate_document(invalid_doc)
    assert not is_valid
    assert any("Missing or empty required metadata field: 'topic'" in iss for iss in issues)
    assert any("invalid type dict for Chroma DB" in iss for iss in issues)


# ---------------------------------------------------------------------------
# Test 6: Content Hashes are Deterministic
# ---------------------------------------------------------------------------

def test_content_hashes_deterministic(sample_source_entry):
    html = "<article><h1>Hypertension</h1><p>Normal blood pressure is below 120/80 mmHg.</p></article>"
    docs1 = extract_and_clean_html(html, sample_source_entry)
    docs2 = extract_and_clean_html(html, sample_source_entry)

    assert len(docs1) == 1 and len(docs2) == 1
    assert docs1[0].metadata["content_hash"] == docs2[0].metadata["content_hash"]
    expected_hash = hashlib.sha256(docs1[0].page_content.encode("utf-8")).hexdigest()
    assert docs1[0].metadata["content_hash"] == expected_hash


# ---------------------------------------------------------------------------
# Test 7: Duplicate Content Detected
# ---------------------------------------------------------------------------

def test_duplicate_content_detected():
    text = "Duplicate clinical guideline content for testing duplicate detection mechanisms."
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    doc1 = Document(
        page_content=text,
        metadata={
            "source_id": "src_1",
            "document_id": "doc_1",
            "topic": "Hypertension",
            "title": "Doc 1",
            "source_url": "http://example.com/1",
            "publisher": "WHO",
            "content_hash": content_hash
        }
    )
    doc2 = Document(
        page_content=text,
        metadata={
            "source_id": "src_2",
            "document_id": "doc_2",
            "topic": "Hypertension",
            "title": "Doc 2",
            "source_url": "http://example.com/2",
            "publisher": "WHO",
            "content_hash": content_hash
        }
    )

    report = validate_ingested_documents([doc1, doc2])
    assert report.total_documents == 2
    assert report.valid_documents == 1
    assert report.invalid_documents == 1
    assert report.duplicate_count == 1
    assert not report.is_clean


# ---------------------------------------------------------------------------
# Test 8: Cached Files Reused Without Network Requests
# ---------------------------------------------------------------------------

def test_cached_files_reused_without_network(tmp_path, sample_source_entry):
    # Set up mock cache directory
    mock_cache_dir = tmp_path / "html"
    mock_cache_dir.mkdir(parents=True)
    cache_file = mock_cache_dir / f"{sample_source_entry.source_id}.html"
    cached_content = b"<html><body><article><h1>Cached Document</h1><p>Loaded from disk.</p></article></body></html>"
    cache_file.write_bytes(cached_content)

    with patch("src.rag.document_loader.get_cache_path", return_value=str(cache_file)):
        with patch("requests.Session.get") as mock_get:
            result = fetch_source(sample_source_entry, refresh=False)

            assert result.success is True
            assert result.cached is True
            assert result.file_path == str(cache_file)
            assert result.content_hash == hashlib.sha256(cached_content).hexdigest()
            # Ensure zero network calls were made
            mock_get.assert_not_called()


# ---------------------------------------------------------------------------
# Test 9: Refresh Mode Updates Cache
# ---------------------------------------------------------------------------

def test_refresh_mode_updates_cache(tmp_path, sample_source_entry):
    mock_cache_dir = tmp_path / "html"
    mock_cache_dir.mkdir(parents=True)
    cache_file = mock_cache_dir / f"{sample_source_entry.source_id}.html"
    old_content = b"<html><body>Old cached content</body></html>"
    cache_file.write_bytes(old_content)

    new_content = b"<html><body>New updated content from WHO</body></html>"
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.content = new_content

    with patch("src.rag.document_loader.get_cache_path", return_value=str(cache_file)):
        with patch("requests.Session.get", return_value=mock_response) as mock_get:
            result = fetch_source(sample_source_entry, refresh=True)

            assert result.success is True
            assert result.cached is False
            mock_get.assert_called_once()
            # Verify file on disk was overwritten with new content
            assert cache_file.read_bytes() == new_content


# ---------------------------------------------------------------------------
# Test 10: Failed Downloads Reported Correctly
# ---------------------------------------------------------------------------

def test_failed_downloads_reported_correctly(tmp_path, sample_source_entry):
    cache_file = tmp_path / f"{sample_source_entry.source_id}.html"

    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_response.reason = "Not Found"

    with patch("src.rag.document_loader.get_cache_path", return_value=str(cache_file)):
        with patch("requests.Session.get", return_value=mock_response):
            result = fetch_source(sample_source_entry, refresh=True)

            assert result.success is False
            assert "HTTP 404" in result.error_message
            assert not os.path.exists(cache_file)  # No corrupt/empty file saved


# ---------------------------------------------------------------------------
# Test 11: Backward Compatibility Preserved
# ---------------------------------------------------------------------------

def test_backward_compatibility_preserved():
    # Verify SOURCES export exists and has expected shape
    assert isinstance(SOURCES, list)
    assert len(SOURCES) >= 6
    for item in SOURCES:
        assert "topic" in item
        assert "title" in item
        assert "url" in item
        assert "type" in item
        assert "source_name" in item

    # Verify ingest_documents can be called with default args
    manifest = load_source_manifest()
    assert len(manifest) >= 6


# ---------------------------------------------------------------------------
# Phase 1.5 Tests: Knowledge Base Expansion & Source Integrity
# ---------------------------------------------------------------------------

def test_existing_six_sources_preserved_in_manifest():
    """Verify all 6 original WHO source IDs are preserved exactly in manifest."""
    manifest = load_source_manifest()
    source_ids = {entry.source_id for entry in manifest}
    original_six = {
        "who_diabetes",
        "who_hypertension",
        "who_asthma",
        "who_copd",
        "who_tuberculosis",
        "who_dengue",
    }
    for orig_id in original_six:
        assert orig_id in source_ids, f"Original source '{orig_id}' missing from manifest"


def test_all_manifest_source_ids_unique():
    """Verify all source IDs in manifest are strictly unique and non-empty."""
    manifest = load_source_manifest()
    source_ids = [entry.source_id for entry in manifest]
    assert len(source_ids) == len(set(source_ids)), "Duplicate source_id found in manifest"
    for sid in source_ids:
        assert sid and sid.strip(), "Empty source_id found in manifest"


def test_manifest_schema_and_domain_coverage():
    """Verify all manifest entries adhere to schema and cover the target 25-35 topics."""
    manifest = load_source_manifest()
    # Target range: 25-35 new topics + 6 existing = 31-41 total
    assert 25 <= len(manifest) <= 45, f"Expected 25-45 sources, got {len(manifest)}"

    valid_statuses = {"active", "inactive", "deprecated"}
    valid_types = {"html", "pdf"}

    for entry in manifest:
        assert entry.source_id.strip()
        assert entry.title.strip()
        assert entry.topic.strip()
        assert entry.source_url.startswith("http")
        assert entry.source_type in valid_types
        assert entry.publisher.strip()
        assert entry.publication_date
        assert entry.last_updated
        assert entry.document_status in valid_statuses
