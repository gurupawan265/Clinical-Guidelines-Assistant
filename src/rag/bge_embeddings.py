"""
Independent BGE Small Embedding Implementation for Healthcare Guidelines Assistant (Phase 2.2).

Features:
- Model: BAAI/bge-small-en-v1.5 (384 dimensions)
- Explicit embedding normalization (L2 norm = 1.0)
- Asymmetric query instruction prefix:
    'Represent this sentence for searching relevant passages: '
- Document embedding without instruction prefix (enriched chunk text preserved intact)
- CPU-compatible, thread-safe cached model initialization (no redundant reloads)
- Full compatibility with LangChain Embeddings interface and Chroma embedding function interface
- Graceful and deterministic handling of empty / invalid inputs
"""

import os
import sys
import logging
import threading
from typing import List, Union, Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    BGE_MODEL_NAME,
    BGE_EMBEDDING_DIM,
    BGE_NORMALIZE_EMBEDDINGS,
    BGE_QUERY_INSTRUCTION,
)

logger = logging.getLogger("bge_embeddings")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s: %(message)s")

_bge_model_instance: Optional[SentenceTransformer] = None
_bge_lock = threading.RLock()


def get_raw_bge_model(device: str = "cpu") -> SentenceTransformer:
    """
    Returns the thread-safe, cached SentenceTransformer instance for BGE Small.
    Avoids redundant disk reads and weight allocations across queries.
    """
    global _bge_model_instance
    if _bge_model_instance is None:
        with _bge_lock:
            if _bge_model_instance is None:
                logger.info("Initializing BGE Small embedding model '%s' on %s...", BGE_MODEL_NAME, device)
                try:
                    model = SentenceTransformer(BGE_MODEL_NAME, device=device)
                    # Verify model dimension
                    dim_fn = getattr(model, "get_embedding_dimension", getattr(model, "get_sentence_embedding_dimension", None))
                    dim = dim_fn() if dim_fn else BGE_EMBEDDING_DIM
                    if dim != BGE_EMBEDDING_DIM:
                        raise ValueError(f"Expected embedding dimension {BGE_EMBEDDING_DIM}, but model returned {dim}")
                    _bge_model_instance = model
                    logger.info("BGE Small model successfully initialized (dimension=%d).", dim)
                except Exception as e:
                    logger.error("Failed to load BGE Small model '%s': %s", BGE_MODEL_NAME, e)
                    raise
    return _bge_model_instance


class BGEEmbeddings(Embeddings):
    """
    LangChain & Chroma compatible embedding interface for BAAI/bge-small-en-v1.5.

    Implements:
    - embed_documents: embeds passages without instruction prefix.
    - embed_query: prepends BGE_QUERY_INSTRUCTION prefix to queries.
    - __call__: Chroma-native embedding function support.
    """

    def __init__(
        self,
        model_name: str = BGE_MODEL_NAME,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
        normalize_embeddings: bool = BGE_NORMALIZE_EMBEDDINGS,
        device: str = "cpu",
        batch_size: int = 32
    ):
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self.batch_size = batch_size
        self._model = get_raw_bge_model(device=self.device)

    def prepare_query_text(self, text: str) -> str:
        """
        Formats a user query by prepending the required BGE retrieval instruction prefix.
        Does not double-prepend if already present.
        Raises ValueError if query is empty or whitespace-only.
        Raises TypeError if query is not a string.
        """
        if not isinstance(text, str):
            raise TypeError(f"Query text must be a string, got {type(text).__name__}")
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Query text cannot be empty or whitespace-only")
        if clean_text.startswith(self.query_instruction):
            return clean_text
        return f"{self.query_instruction}{clean_text}"

    def prepare_document_text(self, text: str, index: Optional[int] = None) -> str:
        """
        Formats a document passage. Never prepends the query instruction prefix.
        Raises ValueError if document text is empty or whitespace-only.
        Raises TypeError if document text is not a string.
        """
        loc = f" at index {index}" if index is not None else ""
        if not isinstance(text, str):
            raise TypeError(f"Document text must be a string{loc}, got {type(text).__name__}")
        clean_text = text.strip()
        if not clean_text:
            raise ValueError(f"Document text cannot be empty or whitespace-only{loc}")
        return clean_text

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embeds a list of document passages without query instruction prefix.
        Returns a list of 384-dimensional float lists.
        Raises ValueError if any document passage is empty or whitespace-only.
        Raises TypeError if input is not a list or elements are not strings.
        """
        if not isinstance(texts, list):
            raise TypeError(f"Expected a list of strings, got {type(texts).__name__}")
        if not texts:
            return []

        prepared_texts: List[str] = []
        for idx, t in enumerate(texts):
            prepared_texts.append(self.prepare_document_text(t, index=idx))

        try:
            embeddings_np = self._model.encode(
                prepared_texts,
                normalize_embeddings=self.normalize_embeddings,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )
        except Exception as e:
            logger.error("Error during BGE document embedding: %s", e)
            raise

        return [vec.tolist() for vec in embeddings_np]

    def embed_query(self, text: str) -> List[float]:
        """
        Embeds a user search query with the required BGE query instruction prefix.
        Returns a 384-dimensional float list.
        Raises ValueError if query is empty or whitespace-only.
        Raises TypeError if query is not a string.
        """
        prepared_query = self.prepare_query_text(text)

        try:
            vec = self._model.encode(
                prepared_query,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            return vec.tolist()
        except Exception as e:
            logger.error("Error during BGE query embedding: %s", e)
            raise

    def __call__(self, input: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Chroma-compatible embedding function callable interface.
        If input is a single string, returns a single embedding.
        If input is a list of strings, returns a list of embeddings.
        Raises TypeError or ValueError on invalid inputs.
        """
        if isinstance(input, str):
            return self.embed_documents([input])[0]
        elif isinstance(input, list):
            return self.embed_documents(input)
        raise TypeError(f"Input to embedding function must be a string or list of strings, got {type(input).__name__}")


def get_bge_embedding_function(device: str = "cpu") -> BGEEmbeddings:
    """Convenience factory returning the configured BGEEmbeddings instance."""
    return BGEEmbeddings(device=device)
