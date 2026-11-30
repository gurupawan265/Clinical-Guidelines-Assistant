"""
Modular Document Ingestion Pipeline for Clinical Guidelines Assistant.

Provides:
- Centralized source manifest loading
- Local caching of raw HTML and PDF sources with offline reuse
- Explicit cache refresh behavior
- Noise-free HTML cleaning preserving medical headings and list structure
- PDF text extraction with page metadata tracking
- Strict, Chroma-compatible metadata schema
- Data quality validation (content integrity, HTML tag stripping, duplicate detection)
- Backward-compatible `ingest_documents` entry point
"""

import os
import sys
import re
import json
import hashlib
import logging
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple, Any

# Ensure project root is in sys.path when script is invoked directly
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from langchain_core.documents import Document

from src.config import (
    DATA_DIR,
    SOURCES_DIR,
    RAW_DATA_DIR,
    HTML_CACHE_DIR,
    PDF_CACHE_DIR,
    MANIFEST_PATH,
    CACHE_INDEX_PATH,
    PROCESSING_VERSION,
    DEFAULT_USER_AGENT,
    REQUEST_TIMEOUT_SECONDS,
    DEFAULT_MIN_DOC_LENGTH,
)

logger = logging.getLogger("document_loader")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(levelname)s] %(asctime)s - %(name)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Data Models / Manifest Schema
# ---------------------------------------------------------------------------

@dataclass
class SourceManifestEntry:
    """Represents a single registered clinical guideline source."""
    source_id: str
    title: str
    topic: str
    source_url: str
    source_type: str  # 'html' or 'pdf'
    publisher: str
    publication_date: str = "unavailable"
    last_updated: str = "unavailable"
    retrieval_date: str = ""
    document_status: str = "active"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FetchResult:
    """Outcome of fetching or retrieving a source from cache."""
    source_id: str
    success: bool
    cached: bool
    file_path: str
    content_hash: str
    error_message: str = ""


@dataclass
class ValidationReport:
    """Summary of data quality validation for ingested documents."""
    total_documents: int
    valid_documents: int
    invalid_documents: int
    duplicate_count: int
    topic_counts: Dict[str, int]
    issues: List[Dict[str, Any]]

    @property
    def is_clean(self) -> bool:
        return self.invalid_documents == 0 and self.duplicate_count == 0


# Default fallback source definitions (preserving original WHO sources)
DEFAULT_SOURCES: List[Dict[str, Any]] = [
    {
        "source_id": "who_diabetes",
        "title": "Diabetes",
        "topic": "Diabetes",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-04-05",
        "last_updated": "2024-11-13",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_hypertension",
        "title": "Hypertension",
        "topic": "Hypertension",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/hypertension",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-03-16",
        "last_updated": "2024-03-15",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_asthma",
        "title": "Asthma",
        "topic": "Asthma",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/asthma",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-05-04",
        "last_updated": "2024-05-08",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_copd",
        "title": "Chronic obstructive pulmonary disease (COPD)",
        "topic": "COPD",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/chronic-obstructive-pulmonary-disease-(copd)",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-03-16",
        "last_updated": "2024-05-24",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_tuberculosis",
        "title": "Tuberculosis",
        "topic": "Tuberculosis",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/tuberculosis",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-11-07",
        "last_updated": "2024-10-29",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_dengue",
        "title": "Dengue and severe dengue",
        "topic": "Dengue",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-03-17",
        "last_updated": "2024-04-23",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_cardiovascular",
        "title": "Cardiovascular diseases (CVDs)",
        "topic": "Cardiovascular Diseases",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2021-06-11",
        "last_updated": "2024-05-30",
        "retrieval_date": "",
        "document_status": "active"
    },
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
    },
    {
        "source_id": "medlineplus_stroke",
        "title": "Stroke",
        "topic": "Stroke",
        "source_url": "https://medlineplus.gov/stroke.html",
        "source_type": "html",
        "publisher": "MedlinePlus / National Library of Medicine",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "medlineplus_heart_failure",
        "title": "Heart Failure",
        "topic": "Heart Failure",
        "source_url": "https://medlineplus.gov/heartfailure.html",
        "source_type": "html",
        "publisher": "MedlinePlus / National Library of Medicine",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "medlineplus_coronary_artery_disease",
        "title": "Coronary Artery Disease",
        "topic": "Coronary Artery Disease",
        "source_url": "https://medlineplus.gov/coronaryarterydisease.html",
        "source_type": "html",
        "publisher": "MedlinePlus / National Library of Medicine",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "niddk_chronic_kidney_disease",
        "title": "Chronic Kidney Disease (CKD)",
        "topic": "Chronic Kidney Disease",
        "source_url": "https://www.niddk.nih.gov/health-information/kidney-disease/chronic-kidney-disease-ckd",
        "source_type": "html",
        "publisher": "National Institute of Diabetes and Digestive and Kidney Diseases",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "medlineplus_kidney_failure",
        "title": "Kidney Failure",
        "topic": "Acute Kidney Injury and Kidney Failure",
        "source_url": "https://medlineplus.gov/kidneyfailure.html",
        "source_type": "html",
        "publisher": "MedlinePlus / National Library of Medicine",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "niddk_diabetic_kidney_disease",
        "title": "Diabetic Kidney Disease",
        "topic": "Diabetic Kidney Disease",
        "source_url": "https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-problems/diabetic-kidney-disease",
        "source_type": "html",
        "publisher": "National Institute of Diabetes and Digestive and Kidney Diseases",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_pneumonia",
        "title": "Pneumonia",
        "topic": "Pneumonia",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/pneumonia",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2022-11-11",
        "last_updated": "2024-03-22",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_influenza",
        "title": "Influenza (Seasonal)",
        "topic": "Influenza",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/influenza-(seasonal)",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-10-03",
        "last_updated": "2024-03-26",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_covid19",
        "title": "Coronavirus disease (COVID-19)",
        "topic": "COVID-19",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/coronavirus-disease-(covid-19)",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-08-09",
        "last_updated": "2024-04-18",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "medlineplus_sleep_apnea",
        "title": "Sleep Apnea",
        "topic": "Sleep Apnea",
        "source_url": "https://medlineplus.gov/sleepapnea.html",
        "source_type": "html",
        "publisher": "MedlinePlus / National Library of Medicine",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "niddk_gerd",
        "title": "Acid Reflux (GER & GERD) in Adults",
        "topic": "GERD",
        "source_url": "https://www.niddk.nih.gov/health-information/digestive-diseases/acid-reflux-ger-gerd-adults",
        "source_type": "html",
        "publisher": "National Institute of Diabetes and Digestive and Kidney Diseases",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "niddk_peptic_ulcers",
        "title": "Peptic Ulcers (Stomach Ulcers)",
        "topic": "Peptic Ulcers",
        "source_url": "https://www.niddk.nih.gov/health-information/digestive-diseases/peptic-ulcers-stomach-ulcers",
        "source_type": "html",
        "publisher": "National Institute of Diabetes and Digestive and Kidney Diseases",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "medlineplus_fatty_liver_disease",
        "title": "Fatty Liver Disease",
        "topic": "Fatty Liver Disease",
        "source_url": "https://medlineplus.gov/fattyliverdisease.html",
        "source_type": "html",
        "publisher": "MedlinePlus / National Library of Medicine",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "medlineplus_migraine",
        "title": "Migraine",
        "topic": "Migraine",
        "source_url": "https://medlineplus.gov/migraine.html",
        "source_type": "html",
        "publisher": "MedlinePlus / National Library of Medicine",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_epilepsy",
        "title": "Epilepsy",
        "topic": "Epilepsy",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/epilepsy",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-02-09",
        "last_updated": "2024-02-07",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_dementia",
        "title": "Dementia",
        "topic": "Dementia and Alzheimer's",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/dementia",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-03-15",
        "last_updated": "2024-03-21",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_parkinsons",
        "title": "Parkinson disease",
        "topic": "Parkinson's Disease",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/parkinson-disease",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-08-09",
        "last_updated": "2024-04-18",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_osteoarthritis",
        "title": "Osteoarthritis",
        "topic": "Osteoarthritis",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/osteoarthritis",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-07-14",
        "last_updated": "2024-04-09",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "medlineplus_rheumatoid_arthritis",
        "title": "Rheumatoid Arthritis",
        "topic": "Rheumatoid Arthritis",
        "source_url": "https://medlineplus.gov/rheumatoidarthritis.html",
        "source_type": "html",
        "publisher": "MedlinePlus / National Library of Medicine",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "medlineplus_osteoporosis",
        "title": "Osteoporosis",
        "topic": "Osteoporosis",
        "source_url": "https://medlineplus.gov/osteoporosis.html",
        "source_type": "html",
        "publisher": "MedlinePlus / National Library of Medicine",
        "publication_date": "unavailable",
        "last_updated": "unavailable",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_malaria",
        "title": "Malaria",
        "topic": "Malaria",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/malaria",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-12-04",
        "last_updated": "2024-03-27",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_typhoid",
        "title": "Typhoid",
        "topic": "Typhoid Fever",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/typhoid",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-01-30",
        "last_updated": "2023-03-30",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_hepatitis_b",
        "title": "Hepatitis B",
        "topic": "Hepatitis B",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/hepatitis-b",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-07-28",
        "last_updated": "2024-04-09",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_hepatitis_c",
        "title": "Hepatitis C",
        "topic": "Hepatitis C",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/hepatitis-c",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-07-18",
        "last_updated": "2024-04-09",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_hiv",
        "title": "HIV and AIDS",
        "topic": "HIV/AIDS",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/hiv-aids",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-07-13",
        "last_updated": "2024-07-22",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_anaemia",
        "title": "Anaemia",
        "topic": "Anemia",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/anaemia",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2023-05-02",
        "last_updated": "2024-03-27",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_obesity",
        "title": "Obesity and overweight",
        "topic": "Obesity",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2024-03-01",
        "last_updated": "2024-03-01",
        "retrieval_date": "",
        "document_status": "active"
    },
    {
        "source_id": "who_healthy_diet",
        "title": "Healthy diet",
        "topic": "Nutrition and Preventive Care",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
        "source_type": "html",
        "publisher": "World Health Organization",
        "publication_date": "2020-04-29",
        "last_updated": "2024-01-15",
        "retrieval_date": "",
        "document_status": "active"
    }
]

# Backward compatibility alias for legacy code importing SOURCES directly
SOURCES = [
    {
        "topic": s["topic"],
        "title": s["title"],
        "url": s["source_url"],
        "type": s["source_type"],
        "source_name": s["publisher"]
    }
    for s in DEFAULT_SOURCES
]


# ---------------------------------------------------------------------------
# Source Manifest Functions
# ---------------------------------------------------------------------------

def load_source_manifest(manifest_path: Optional[str] = None) -> List[SourceManifestEntry]:
    """
    Loads source definitions from the manifest JSON file.
    Creates default manifest on disk if not found.
    """
    path = manifest_path or MANIFEST_PATH
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            entries = [SourceManifestEntry(**item) for item in data]
            logger.info("Loaded %d source entries from manifest: %s", len(entries), path)
            return entries
        except Exception as e:
            logger.warning("Failed to parse manifest at %s (%s). Falling back to defaults.", path, e)

    # Initialize default manifest on disk
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(DEFAULT_SOURCES, f, indent=2)
    logger.info("Created default source manifest at %s", path)
    return [SourceManifestEntry(**item) for item in DEFAULT_SOURCES]


# ---------------------------------------------------------------------------
# Cache Index Management
# ---------------------------------------------------------------------------

def load_cache_index() -> Dict[str, Any]:
    """Loads cache index recording cached files, hashes, and retrieval dates."""
    if os.path.exists(CACHE_INDEX_PATH):
        try:
            with open(CACHE_INDEX_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Failed to read cache index: %s. Rebuilding index.", e)
    return {}


def update_cache_index(entry: Dict[str, Any]) -> None:
    """Updates the cache index on disk atomically."""
    index = load_cache_index()
    source_id = entry.get("source_id")
    if source_id:
        index[source_id] = entry
        os.makedirs(os.path.dirname(CACHE_INDEX_PATH), exist_ok=True)
        temp_path = f"{CACHE_INDEX_PATH}.tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)
        os.replace(temp_path, CACHE_INDEX_PATH)


# ---------------------------------------------------------------------------
# Source Fetching & Caching
# ---------------------------------------------------------------------------

def get_cache_path(source: SourceManifestEntry) -> str:
    """Computes the deterministic local cache file path for a source."""
    if source.source_type == "html":
        return os.path.join(HTML_CACHE_DIR, f"{source.source_id}.html")
    elif source.source_type == "pdf":
        return os.path.join(PDF_CACHE_DIR, f"{source.source_id}.pdf")
    else:
        return os.path.join(RAW_DATA_DIR, f"{source.source_id}.bin")


def fetch_source(
    source: SourceManifestEntry,
    refresh: bool = False,
    session: Optional[requests.Session] = None
) -> FetchResult:
    """
    Fetches raw source content, caching it locally for offline reuse.

    If `refresh` is False and a cached file exists, reuses local cache.
    If `refresh` is True or no cached copy exists, downloads from source_url.
    Never pretends a failed download succeeded.
    """
    cache_path = get_cache_path(source)
    cache_index = load_cache_index()

    # Reuse local cache if available and refresh is not requested
    if not refresh and os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        try:
            with open(cache_path, "rb") as f:
                content_bytes = f.read()
            content_hash = hashlib.sha256(content_bytes).hexdigest()
            logger.info("Reusing cached copy of '%s' from %s", source.source_id, cache_path)
            return FetchResult(
                source_id=source.source_id,
                success=True,
                cached=True,
                file_path=cache_path,
                content_hash=content_hash
            )
        except Exception as e:
            logger.warning("Error reading cached file %s: %s. Fetching afresh.", cache_path, e)

    # Local file reference handling (e.g. source_url starts with "local:")
    if source.source_url.startswith("local:"):
        local_rel = source.source_url.split(":", 1)[1]
        local_abs = os.path.join(DATA_DIR, local_rel)
        if os.path.exists(local_abs):
            with open(local_abs, "rb") as f:
                content_bytes = f.read()
            content_hash = hashlib.sha256(content_bytes).hexdigest()
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "wb") as f:
                f.write(content_bytes)
            return FetchResult(
                source_id=source.source_id,
                success=True,
                cached=False,
                file_path=cache_path,
                content_hash=content_hash
            )
        else:
            err = f"Local source file not found: {local_abs}"
            logger.error(err)
            return FetchResult(
                source_id=source.source_id,
                success=False,
                cached=False,
                file_path="",
                content_hash="",
                error_message=err
            )

    # Remote HTTP/HTTPS download
    req_session = session or requests.Session()
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    logger.info("Fetching '%s' from %s...", source.source_id, source.source_url)

    try:
        response = req_session.get(source.source_url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
        if response.status_code != 200:
            err = f"HTTP {response.status_code}: {response.reason} for {source.source_url}"
            logger.error("Download failed for %s: %s", source.source_id, err)
            return FetchResult(
                source_id=source.source_id,
                success=False,
                cached=False,
                file_path="",
                content_hash="",
                error_message=err
            )

        content_bytes = response.content
        if not content_bytes:
            err = f"Received empty payload for {source.source_url}"
            logger.error(err)
            return FetchResult(
                source_id=source.source_id,
                success=False,
                cached=False,
                file_path="",
                content_hash="",
                error_message=err
            )

        content_hash = hashlib.sha256(content_bytes).hexdigest()
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            f.write(content_bytes)

        # Update cache index record
        retrieval_time = datetime.now(timezone.utc).isoformat()
        update_cache_index({
            "source_id": source.source_id,
            "file_path": cache_path,
            "source_url": source.source_url,
            "retrieval_date": retrieval_time,
            "content_hash": content_hash,
            "content_length": len(content_bytes)
        })

        logger.info("Successfully fetched and cached '%s' (%d bytes)", source.source_id, len(content_bytes))
        return FetchResult(
            source_id=source.source_id,
            success=True,
            cached=False,
            file_path=cache_path,
            content_hash=content_hash
        )

    except requests.RequestException as e:
        err = f"Network error fetching {source.source_url}: {str(e)}"
        logger.error(err)
        return FetchResult(
            source_id=source.source_id,
            success=False,
            cached=False,
            file_path="",
            content_hash="",
            error_message=err
        )


# ---------------------------------------------------------------------------
# Cleaning & Structure Preservation
# ---------------------------------------------------------------------------

def extract_and_clean_html(
    raw_html: str,
    source: SourceManifestEntry,
    retrieval_date: str = ""
) -> List[Document]:
    """
    Cleans raw HTML into normalized, structure-preserving markdown text.

    Removes:
    - Navigation headers, footers, scripts, styles, iframes, and forms
    - Cookie banners, breadcrumbs, search bars, and social share widgets

    Preserves:
    - Medical headings hierarchy (# Title, ## Section, ### Sub-section)
    - Paragraph text without altering clinical terminology
    - Bulleted and numbered clinical lists
    - Accurate document provenance metadata
    """
    if not raw_html or not raw_html.strip():
        logger.warning("Empty HTML input for source '%s'", source.source_id)
        return []

    soup = BeautifulSoup(raw_html, "html.parser")

    # 1. Strip script, style, nav, footer, header, form, svg, iframe
    unwanted_tags = [
        "script", "style", "nav", "header", "footer", "aside",
        "form", "button", "svg", "noscript", "iframe", "select", "input"
    ]
    for tag in soup(unwanted_tags):
        tag.decompose()

    # 2. Strip boilerplate elements by class / ID substrings
    boilerplate_keywords = [
        "cookie", "social", "share", "breadcrumb", "search-box",
        "header-nav", "hero-header", "sidebar", "banner-alert", "modal"
    ]
    for el in soup.find_all(lambda tag: any(
        kw in " ".join(tag.get("class") or []).lower() or kw in (tag.get("id") or "").lower()
        for kw in boilerplate_keywords
    )):
        el.decompose()

    # 3. Locate primary clinical article container
    article_container = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", class_=lambda c: c and "detail-body" in c)
        or soup.find("div", class_=lambda c: c and "content" in c)
        or soup.body
        or soup
    )

    # Determine document title
    h1 = article_container.find("h1") or soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else source.title

    # Focus on main content div if available inside article
    content_area = article_container.find(class_=lambda c: c and "detail-body" in c) or article_container

    # 4. Extract structured blocks
    blocks: List[str] = [f"# {title}\n"]

    for el in content_area.find_all(["h1", "h2", "h3", "h4", "p", "ul", "ol"], recursive=True):
        # Prevent nested list repetition
        if el.find_parent(["ul", "ol"]) and el.name in ["p", "ul", "ol"]:
            continue

        if el.name in ["h1", "h2", "h3", "h4"]:
            level = int(el.name[1])
            heading_text = el.get_text(" ", strip=True)
            if heading_text:
                prefix = "#" * level
                blocks.append(f"\n{prefix} {heading_text}\n")
        elif el.name in ["ul", "ol"]:
            list_items = []
            for li in el.find_all("li", recursive=False):
                li_text = li.get_text(" ", strip=True)
                if li_text:
                    list_items.append(f"- {li_text}")
            if list_items:
                blocks.append("\n".join(list_items) + "\n")
        elif el.name == "p":
            p_text = el.get_text(" ", strip=True)
            if p_text:
                blocks.append(p_text + "\n")

    full_text = "\n".join(blocks)
    # Normalize whitespace: clean trailing line whitespace, collapse 3+ newlines to 2
    full_text = re.sub(r"[ \t]+", " ", full_text)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text).strip()

    if not full_text:
        logger.warning("No usable clinical content extracted for source '%s'", source.source_id)
        return []

    content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    doc_id = f"{source.source_id}_doc_{content_hash[:8]}"

    # Metadata matching Goal 4 specification with backward compatibility aliases
    metadata: Dict[str, Any] = {
        "source_id": source.source_id,
        "document_id": doc_id,
        "topic": source.topic,
        "title": title,
        "section_title": "Full Document",
        "source_url": source.source_url,
        "url": source.source_url,  # Backward compatibility alias for chain.py
        "publisher": source.publisher,
        "source_name": source.publisher,  # Backward compatibility alias
        "source_type": "html",
        "content_type": "html",  # Backward compatibility alias
        "publication_date": source.publication_date or "unavailable",
        "last_updated": source.last_updated or "unavailable",
        "retrieval_date": retrieval_date or datetime.now(timezone.utc).isoformat(),
        "page_number": 0,
        "content_hash": content_hash,
        "processing_version": PROCESSING_VERSION,
    }

    return [Document(page_content=full_text, metadata=metadata)]


def extract_and_clean_pdf(
    pdf_path: str,
    source: SourceManifestEntry,
    retrieval_date: str = ""
) -> List[Document]:
    """
    Extracts and normalizes text from a PDF file page by page.

    Preserves page boundaries in metadata.
    Explicitly flags unextractable/scanned documents where OCR is needed.
    """
    if not os.path.exists(pdf_path):
        logger.error("PDF file does not exist: %s", pdf_path)
        return []

    try:
        reader = PdfReader(pdf_path)
    except Exception as e:
        logger.error("Failed to parse PDF %s: %s", pdf_path, e)
        return []

    total_pages = len(reader.pages)
    if total_pages == 0:
        logger.warning("PDF has 0 pages: %s", pdf_path)
        return []

    documents: List[Document] = []
    total_extracted_chars = 0

    for idx, page in enumerate(reader.pages):
        page_num = idx + 1
        page_text = page.extract_text() or ""
        # Normalize spaces and newlines
        clean_page_text = re.sub(r"[ \t]+", " ", page_text)
        clean_page_text = re.sub(r"\n{3,}", "\n\n", clean_page_text).strip()

        if not clean_page_text:
            continue

        total_extracted_chars += len(clean_page_text)
        content_hash = hashlib.sha256(clean_page_text.encode("utf-8")).hexdigest()
        doc_id = f"{source.source_id}_p{page_num}_{content_hash[:8]}"

        metadata: Dict[str, Any] = {
            "source_id": source.source_id,
            "document_id": doc_id,
            "topic": source.topic,
            "title": f"{source.title} (Page {page_num})",
            "section_title": f"Page {page_num}",
            "source_url": source.source_url,
            "url": source.source_url,
            "publisher": source.publisher,
            "source_name": source.publisher,
            "source_type": "pdf",
            "content_type": "pdf",
            "publication_date": source.publication_date or "unavailable",
            "last_updated": source.last_updated or "unavailable",
            "retrieval_date": retrieval_date or datetime.now(timezone.utc).isoformat(),
            "page_number": page_num,
            "content_hash": content_hash,
            "processing_version": PROCESSING_VERSION,
        }

        documents.append(Document(page_content=clean_page_text, metadata=metadata))

    if total_extracted_chars == 0:
        logger.warning(
            "PDF '%s' produced 0 extractable characters across %d pages (may be a scanned image requiring OCR).",
            source.source_id, total_pages
        )

    logger.info("Extracted %d page documents from PDF '%s'", len(documents), source.source_id)
    return documents


# ---------------------------------------------------------------------------
# Data Quality Validation
# ---------------------------------------------------------------------------

def validate_document(doc: Document) -> Tuple[bool, List[str]]:
    """
    Validates a single processed Document for pipeline quality.

    Verifies:
    - Text is not empty and exceeds minimum threshold
    - No raw unparsed HTML markup remains
    - Required metadata fields exist and are non-empty
    - All metadata values are valid Chroma-compatible primitives (str, int, float, bool)
    - Content hash matches SHA256 of text
    """
    issues = []

    # 1. Text length check
    content = doc.page_content.strip()
    if len(content) < DEFAULT_MIN_DOC_LENGTH:
        issues.append(f"Content length {len(content)} is below minimum threshold ({DEFAULT_MIN_DOC_LENGTH} chars)")

    # 2. Raw HTML tags check
    raw_html_match = re.search(r"<[a-zA-Z/][^>]*>", content)
    if raw_html_match:
        issues.append(f"Found unparsed HTML tag: {raw_html_match.group(0)}")

    # 3. Required metadata keys
    required_keys = ["source_id", "topic", "title", "source_url", "content_hash", "publisher"]
    for key in required_keys:
        val = doc.metadata.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            issues.append(f"Missing or empty required metadata field: '{key}'")

    # 4. Chroma type safety (only primitive scalar types permitted)
    for k, v in doc.metadata.items():
        if not isinstance(v, (str, int, float, bool)):
            issues.append(f"Metadata field '{k}' has invalid type {type(v).__name__} for Chroma DB")

    # 5. Content hash verification
    expected_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    actual_hash = doc.metadata.get("content_hash")
    if actual_hash != expected_hash:
        issues.append(f"Content hash mismatch: metadata={actual_hash}, calculated={expected_hash}")

    is_valid = len(issues) == 0
    return is_valid, issues


def validate_ingested_documents(docs: List[Document]) -> ValidationReport:
    """
    Aggregates validation across all processed documents.
    Detects duplicate content and reports topic distribution.
    """
    total = len(docs)
    valid_count = 0
    invalid_count = 0
    seen_hashes: Dict[str, str] = {}
    duplicates = 0
    topic_counts: Dict[str, int] = {}
    issue_records = []

    for idx, doc in enumerate(docs):
        topic = doc.metadata.get("topic", "Unknown")
        topic_counts[topic] = topic_counts.get(topic, 0) + 1

        is_valid, doc_issues = validate_document(doc)
        content_hash = doc.metadata.get("content_hash", "")

        # Duplicate detection
        if content_hash in seen_hashes:
            duplicates += 1
            doc_issues.append(f"Duplicate content detected: identical to document '{seen_hashes[content_hash]}'")
            is_valid = False
        else:
            seen_hashes[content_hash] = doc.metadata.get("document_id", f"doc_{idx}")

        if is_valid:
            valid_count += 1
        else:
            invalid_count += 1
            issue_records.append({
                "document_id": doc.metadata.get("document_id", f"index_{idx}"),
                "topic": topic,
                "issues": doc_issues
            })

    return ValidationReport(
        total_documents=total,
        valid_documents=valid_count,
        invalid_documents=invalid_count,
        duplicate_count=duplicates,
        topic_counts=topic_counts,
        issues=issue_records
    )


# ---------------------------------------------------------------------------
# Master Ingestion Workflow
# ---------------------------------------------------------------------------

def download_pdf(url: str, filename: str) -> str:
    """
    Backward-compatibility helper: downloads a PDF to DATA_DIR if missing.
    """
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        response = requests.get(url, stream=True, headers={"User-Agent": DEFAULT_USER_AGENT}, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        with open(filepath, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    return filepath


def ingest_documents(
    manifest_path: Optional[str] = None,
    refresh: bool = False
) -> List[Document]:
    """
    Main ingestion entry point.

    Orchestrates:
    1. Loading the source manifest
    2. Fetching/reusing cached source files
    3. Cleaning and extracting text
    4. Attaching comprehensive metadata
    5. Validating document quality
    6. Logging structured summary metrics

    Returns clean List[Document] ready for chunking and vector indexing.
    """
    logger.info("Starting document ingestion (refresh=%s)...", refresh)
    manifest = load_source_manifest(manifest_path)
    logger.info("Configured sources: %d", len(manifest))

    all_docs: List[Document] = []
    fetch_stats = {"total": len(manifest), "cached_reused": 0, "downloaded": 0, "failed": 0}
    session = requests.Session()

    for source in manifest:
        if source.document_status != "active":
            logger.info("Skipping inactive source: %s", source.source_id)
            continue

        fetch_res = fetch_source(source, refresh=refresh, session=session)

        if not fetch_res.success:
            fetch_stats["failed"] += 1
            logger.error("Skipping '%s' due to fetch failure: %s", source.source_id, fetch_res.error_message)
            continue

        if fetch_res.cached:
            fetch_stats["cached_reused"] += 1
        else:
            fetch_stats["downloaded"] += 1

        # Extract text based on source type
        retrieval_date = datetime.now(timezone.utc).isoformat()
        if source.source_type == "html":
            try:
                with open(fetch_res.file_path, "r", encoding="utf-8", errors="replace") as f:
                    raw_html = f.read()
                docs = extract_and_clean_html(raw_html, source, retrieval_date=retrieval_date)
                all_docs.extend(docs)
                logger.info("Extracted %d document(s) from '%s'", len(docs), source.source_id)
            except Exception as e:
                logger.error("Extraction error on '%s': %s", source.source_id, e)

        elif source.source_type == "pdf":
            try:
                docs = extract_and_clean_pdf(fetch_res.file_path, source, retrieval_date=retrieval_date)
                all_docs.extend(docs)
                logger.info("Extracted %d page document(s) from '%s'", len(docs), source.source_id)
            except Exception as e:
                logger.error("PDF extraction error on '%s': %s", source.source_id, e)

    # Validate output documents
    report = validate_ingested_documents(all_docs)

    # Print Ingestion & Validation Summary
    print("\n" + "=" * 50)
    print("        DOCUMENT INGESTION & QUALITY REPORT       ")
    print("=" * 50)
    print(f"Sources Configured    : {fetch_stats['total']}")
    print(f"Sources Cached/Reused : {fetch_stats['cached_reused']}")
    print(f"Sources Downloaded    : {fetch_stats['downloaded']}")
    print(f"Sources Failed        : {fetch_stats['failed']}")
    print("-" * 50)
    print(f"Total Documents       : {report.total_documents}")
    print(f"Valid Documents       : {report.valid_documents}")
    print(f"Invalid Documents     : {report.invalid_documents}")
    print(f"Duplicates Detected   : {report.duplicate_count}")
    print("-" * 50)
    print("Topic Breakdown:")
    for topic, count in report.topic_counts.items():
        print(f"  - {topic}: {count} document(s)")
    if report.issues:
        print("-" * 50)
        print("Validation Issues:")
        for iss in report.issues:
            print(f"  - [{iss['topic']}] {iss['document_id']}: {', '.join(iss['issues'])}")
    print("=" * 50 + "\n")

    return all_docs


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Clinical Guidelines Assistant - Document Ingestion")
    parser.add_argument("--refresh", action="store_true", help="Force re-download of all sources even if cached")
    parser.add_argument("--manifest", type=str, default=None, help="Path to alternate source manifest JSON")
    args = parser.parse_args()

    ingest_documents(manifest_path=args.manifest, refresh=args.refresh)
