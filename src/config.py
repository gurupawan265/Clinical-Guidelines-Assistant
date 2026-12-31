"""
Centralized configuration for Clinical Guidelines Assistant.
Defines directory paths, model configurations, schema constants, and default settings.
"""

import os

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directories
DATA_DIR = os.path.join(BASE_DIR, "data")
SOURCES_DIR = os.path.join(DATA_DIR, "sources")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
HTML_CACHE_DIR = os.path.join(RAW_DATA_DIR, "html")
PDF_CACHE_DIR = os.path.join(RAW_DATA_DIR, "pdf")

# Manifest and cache index paths
MANIFEST_PATH = os.path.join(SOURCES_DIR, "manifest.json")
CACHE_INDEX_PATH = os.path.join(RAW_DATA_DIR, "cache_index.json")

# Vector store directory
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")
CHROMA_COLLECTION_NAME = "clinical_guidelines"

# Embedding model settings
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_NORMALIZE = True

# Ingestion pipeline settings
PROCESSING_VERSION = "1.0.0"
CHUNKING_VERSION = "2.1.0"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 ClinicalGuidelinesAssistant/1.0"
)
REQUEST_TIMEOUT_SECONDS = 15
DEFAULT_MIN_DOC_LENGTH = 50

# Section-aware chunking settings (Phase 2.1 - Legacy/General)
TARGET_CHUNK_TOKENS = 600
CHUNK_OVERLAP_TOKENS = 90
MAX_CHUNK_TOKENS = 800
MIN_CHUNK_TOKENS = 80
TOKENIZER_ENCODING = "cl100k_base"

# BGE Small Chunking & Embedding Settings (Phase 2.1.2)
BGE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
BGE_EMBEDDING_DIM = 384
BGE_NORMALIZE_EMBEDDINGS = True
BGE_MAX_SEQ_LENGTH = 512
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
BGE_TARGET_CHUNK_TOKENS = 385  # Target 350-420 BGE tokens
BGE_MAX_CHUNK_TOKENS = 480     # Hard maximum final input tokens (including context & special tokens)
BGE_CHUNK_OVERLAP_TOKENS = 45  # Overlap 40-50 BGE tokens
BGE_MIN_CHUNK_TOKENS = 80      # Normal chunk threshold
BGE_CHUNKING_VERSION = "2.1.2"

# BGE Embedding Runtime Backend Settings
BGE_BACKEND_ENV_VAR = "BGE_BACKEND"
DEFAULT_BGE_BACKEND = "pytorch"
VALID_BGE_BACKENDS = ("pytorch", "onnx")

# Pinned ONNX BGE model (Qdrant optimized ONNX export; weight inspection showed
# no QuantizeLinear/MatMulInteger/DynamicQuantizeLinear/DequantizeLinear ops)
BGE_ONNX_REPO_ID = "qdrant/bge-small-en-v1.5-onnx-q"
BGE_ONNX_REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
BGE_ONNX_FILENAME = "model_optimized.onnx"
BGE_ONNX_TOKENIZER_FILENAME = "tokenizer.json"

# Hybrid RRF Retrieval Settings (Phase 2.4)
RRF_K_CONSTANT = 60
HYBRID_CANDIDATE_POOL_SIZE = 20
HYBRID_DENSE_WEIGHT = 1.0
HYBRID_BM25_WEIGHT = 1.0

# Hybrid Evidence Gate Settings (Phase 2.5 - Step 2)
# Empirically derived on 40 clinical vs 16 OOD queries (clinical_guidelines_v2):
#   - Observed BGE cosine sim gap: OOD max=0.5544 vs Clinical min=0.6415 -> midpoint 0.60
#   - Observed OOD max BM25 score=18.9459 -> conservative lexical floor 20.0 (with token grounding)
EVIDENCE_GATE_DENSE_MIN_SIMILARITY = 0.60
EVIDENCE_GATE_BM25_LEXICAL_FLOOR = 20.0
EVIDENCE_GATE_MIN_MEANINGFUL_TOKENS = 2
EVIDENCE_GATE_MIN_MEANINGFUL_RATIO = 0.40

# Production Retrieval Mode Feature Flag (Phase 2.5 - Step 3)
RAG_RETRIEVAL_MODE_ENV_VAR = "RAG_RETRIEVAL_MODE"
DEFAULT_RAG_RETRIEVAL_MODE = "legacy"
VALID_RAG_RETRIEVAL_MODES = ("legacy", "hybrid")


class ConfigurationError(ValueError):
    """Raised when production retrieval configuration is invalid."""


class BackendInitializationError(Exception):
    """Raised when the selected retrieval backend or index fails to initialize."""


class BackendRetrievalError(Exception):
    """Raised when a retrieval backend fails during query execution."""


def get_rag_retrieval_mode() -> str:
    """
    Resolves and validates `RAG_RETRIEVAL_MODE` (`legacy` or `hybrid`).
    Defaults to `'legacy'` only when unset; raises `ConfigurationError` on invalid values.
    """
    raw_value = os.environ.get(RAG_RETRIEVAL_MODE_ENV_VAR)
    if raw_value is None:
        return DEFAULT_RAG_RETRIEVAL_MODE
    normalized = raw_value.strip().lower()
    if normalized not in VALID_RAG_RETRIEVAL_MODES:
        raise ConfigurationError(
            f"Invalid {RAG_RETRIEVAL_MODE_ENV_VAR}={raw_value!r}. "
            f"Must be one of {VALID_RAG_RETRIEVAL_MODES}."
        )
    return normalized


def get_bge_backend() -> str:
    """
    Resolves and validates `BGE_BACKEND` (`pytorch` or `onnx`).
    Defaults to `'pytorch'` when unset; raises `ConfigurationError` on invalid values.
    """
    raw_value = os.environ.get(BGE_BACKEND_ENV_VAR)
    if raw_value is None:
        return DEFAULT_BGE_BACKEND
    normalized = raw_value.strip().lower()
    if normalized not in VALID_BGE_BACKENDS:
        raise ConfigurationError(
            f"Invalid {BGE_BACKEND_ENV_VAR}={raw_value!r}. "
            f"Must be one of {VALID_BGE_BACKENDS}."
        )
    return normalized

# Canonical topic-to-domain mapping (8 clinical domains)
TOPIC_TO_DOMAIN_MAP = {
    # Cardiovascular diseases
    "Cardiovascular Diseases": "Cardiovascular Diseases",
    "Heart Attack": "Cardiovascular Diseases",
    "Stroke": "Cardiovascular Diseases",
    "Heart Failure": "Cardiovascular Diseases",
    "Coronary Artery Disease": "Cardiovascular Diseases",
    "Hypertension": "Cardiovascular Diseases",
    # Kidney diseases
    "Chronic Kidney Disease": "Kidney Diseases",
    "Acute Kidney Injury and Kidney Failure": "Kidney Diseases",
    "Diabetic Kidney Disease": "Kidney Diseases",
    # Respiratory conditions
    "Asthma": "Respiratory Conditions",
    "COPD": "Respiratory Conditions",
    "Pneumonia": "Respiratory Conditions",
    "Influenza": "Respiratory Conditions",
    "COVID-19": "Respiratory Conditions",
    "Sleep Apnea": "Respiratory Conditions",
    # Digestive diseases
    "GERD": "Digestive Diseases",
    "Peptic Ulcers": "Digestive Diseases",
    "Fatty Liver Disease": "Digestive Diseases",
    # Neurological conditions
    "Migraine": "Neurological Conditions",
    "Epilepsy": "Neurological Conditions",
    "Dementia and Alzheimer's": "Neurological Conditions",
    "Parkinson's Disease": "Neurological Conditions",
    # Musculoskeletal conditions
    "Osteoarthritis": "Musculoskeletal Conditions",
    "Rheumatoid Arthritis": "Musculoskeletal Conditions",
    "Osteoporosis": "Musculoskeletal Conditions",
    # Infectious diseases
    "Tuberculosis": "Infectious Diseases",
    "Dengue": "Infectious Diseases",
    "Malaria": "Infectious Diseases",
    "Typhoid Fever": "Infectious Diseases",
    "Hepatitis B": "Infectious Diseases",
    "Hepatitis C": "Infectious Diseases",
    "HIV/AIDS": "Infectious Diseases",
    # General health
    "Diabetes": "General Health",
    "Anemia": "General Health",
    "Obesity": "General Health",
    "Nutrition and Preventive Care": "General Health",
}

# Ensure essential directories exist when config is imported
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SOURCES_DIR, exist_ok=True)
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(HTML_CACHE_DIR, exist_ok=True)
os.makedirs(PDF_CACHE_DIR, exist_ok=True)
