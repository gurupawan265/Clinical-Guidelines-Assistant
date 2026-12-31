"""
BGE Small Embedding Implementation for Healthcare Guidelines Assistant (Phase 2.2 + ONNX Runtime).

Supports two selectable runtime backends via `BGE_BACKEND` (`pytorch` | `onnx`):
- `pytorch` (default): `BAAI/bge-small-en-v1.5` via `sentence-transformers` (lazy-imported so
  `onnx` mode never imports `torch`, `transformers`, or `sentence_transformers`).
- `onnx`: Pinned Qdrant optimized ONNX export (`qdrant/bge-small-en-v1.5-onnx-q`,
  `model_optimized.onnx` @ `aa8f8b060edb00e03bfdd08813a2949946c8ba55`) executed on CPU with
  `onnxruntime` + `tokenizers`.

Guarantees for both backends:
- 384-dimensional embeddings with explicit L2 normalization (norm = 1.0)
- Asymmetric query instruction prefix applied once:
    'Represent this sentence for searching relevant passages: '
- Document embeddings never receive the query instruction prefix
- Thread-safe cached model/session initialization
- Full compatibility with LangChain `Embeddings` and Chroma callable interfaces
- Strict rejection of empty/invalid inputs (no silent zero vectors)
"""

import logging
import os
import sys
import threading
from typing import Any, List, Optional, Tuple, Union

import numpy as np
from langchain_core.embeddings import Embeddings

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    BGE_EMBEDDING_DIM,
    BGE_MAX_SEQ_LENGTH,
    BGE_MODEL_NAME,
    BGE_NORMALIZE_EMBEDDINGS,
    BGE_ONNX_FILENAME,
    BGE_ONNX_REPO_ID,
    BGE_ONNX_REVISION,
    BGE_ONNX_TOKENIZER_FILENAME,
    BGE_QUERY_INSTRUCTION,
    ConfigurationError,
    VALID_BGE_BACKENDS,
    get_bge_backend,
)

logger = logging.getLogger("bge_embeddings")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s: %(message)s")

_bge_model_instance: Optional[Any] = None
_bge_lock = threading.RLock()

_onnx_bundle: Optional[Tuple[Any, Any, set]] = None
_onnx_lock = threading.RLock()


def prepare_bge_query_text(text: str, query_instruction: str = BGE_QUERY_INSTRUCTION) -> str:
    """
    Formats a user query by prepending the required BGE retrieval instruction prefix.
    Does not double-prepend if already present.
    """
    if not isinstance(text, str):
        raise TypeError(f"Query text must be a string, got {type(text).__name__}")
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Query text cannot be empty or whitespace-only")
    if clean_text.startswith(query_instruction):
        return clean_text
    return f"{query_instruction}{clean_text}"


def prepare_bge_document_text(text: str, index: Optional[int] = None) -> str:
    """
    Formats a document passage. Never prepends the query instruction prefix.
    """
    loc = f" at index {index}" if index is not None else ""
    if not isinstance(text, str):
        raise TypeError(f"Document text must be a string{loc}, got {type(text).__name__}")
    clean_text = text.strip()
    if not clean_text:
        raise ValueError(f"Document text cannot be empty or whitespace-only{loc}")
    return clean_text


def get_raw_bge_model(device: str = "cpu") -> Any:
    """
    Returns the thread-safe, cached SentenceTransformer instance for BGE Small.
    Lazily imports `sentence_transformers` so ONNX mode never imports PyTorch.
    """
    global _bge_model_instance
    if _bge_model_instance is None:
        with _bge_lock:
            if _bge_model_instance is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Initializing BGE Small embedding model '%s' on %s...", BGE_MODEL_NAME, device)
                try:
                    model = SentenceTransformer(BGE_MODEL_NAME, device=device)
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


def get_onnx_bge_session(
    repo_id: str = BGE_ONNX_REPO_ID,
    revision: str = BGE_ONNX_REVISION,
    onnx_filename: str = BGE_ONNX_FILENAME,
    tokenizer_filename: str = BGE_ONNX_TOKENIZER_FILENAME,
) -> Tuple[Any, Any, set]:
    """
    Returns the thread-safe cached `(InferenceSession, Tokenizer, input_names)` tuple
    for the pinned Qdrant optimized ONNX BGE model on CPU.
    """
    global _onnx_bundle
    if _onnx_bundle is None:
        with _onnx_lock:
            if _onnx_bundle is None:
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download
                from tokenizers import Tokenizer

                logger.info(
                    "Initializing ONNX BGE model '%s/%s' (revision=%s)...",
                    repo_id,
                    onnx_filename,
                    revision,
                )
                model_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=onnx_filename,
                    revision=revision,
                )
                tokenizer_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=tokenizer_filename,
                    revision=revision,
                )

                tokenizer = Tokenizer.from_file(tokenizer_path)
                tokenizer.enable_truncation(max_length=BGE_MAX_SEQ_LENGTH)
                tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    model_path,
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                input_names = {inp.name for inp in session.get_inputs()}
                _onnx_bundle = (session, tokenizer, input_names)
                logger.info("ONNX BGE session initialized successfully.")
    return _onnx_bundle


class BGEEmbeddings(Embeddings):
    """
    PyTorch (`sentence-transformers`) LangChain & Chroma embedding interface for
    `BAAI/bge-small-en-v1.5`.
    """

    def __init__(
        self,
        model_name: str = BGE_MODEL_NAME,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
        normalize_embeddings: bool = BGE_NORMALIZE_EMBEDDINGS,
        device: str = "cpu",
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self.batch_size = batch_size
        self._model = get_raw_bge_model(device=self.device)

    def prepare_query_text(self, text: str) -> str:
        return prepare_bge_query_text(text, query_instruction=self.query_instruction)

    def prepare_document_text(self, text: str, index: Optional[int] = None) -> str:
        return prepare_bge_document_text(text, index=index)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not isinstance(texts, list):
            raise TypeError(f"Expected a list of strings, got {type(texts).__name__}")
        if not texts:
            return []

        prepared_texts = [self.prepare_document_text(t, index=idx) for idx, t in enumerate(texts)]
        try:
            embeddings_np = self._model.encode(
                prepared_texts,
                normalize_embeddings=self.normalize_embeddings,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as e:
            logger.error("Error during BGE document embedding: %s", e)
            raise

        return [vec.tolist() for vec in embeddings_np]

    def embed_query(self, text: str) -> List[float]:
        prepared_query = self.prepare_query_text(text)
        try:
            vec = self._model.encode(
                prepared_query,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return vec.tolist()
        except Exception as e:
            logger.error("Error during BGE query embedding: %s", e)
            raise

    def __call__(self, input: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        if isinstance(input, str):
            return self.embed_documents([input])[0]
        if isinstance(input, list):
            return self.embed_documents(input)
        raise TypeError(f"Input to embedding function must be a string or list of strings, got {type(input).__name__}")


class ONNXBGEEmbeddings(Embeddings):
    """
    ONNX Runtime LangChain & Chroma embedding interface for the pinned Qdrant
    optimized ONNX export of `BAAI/bge-small-en-v1.5` (no PyTorch dependency).
    """

    def __init__(
        self,
        repo_id: str = BGE_ONNX_REPO_ID,
        revision: str = BGE_ONNX_REVISION,
        onnx_filename: str = BGE_ONNX_FILENAME,
        tokenizer_filename: str = BGE_ONNX_TOKENIZER_FILENAME,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
        normalize_embeddings: bool = BGE_NORMALIZE_EMBEDDINGS,
        batch_size: int = 32,
    ):
        self.repo_id = repo_id
        self.revision = revision
        self.onnx_filename = onnx_filename
        self.tokenizer_filename = tokenizer_filename
        self.query_instruction = query_instruction
        self.normalize_embeddings = normalize_embeddings
        self.batch_size = batch_size
        self._session, self._tokenizer, self._input_names = get_onnx_bge_session(
            repo_id=repo_id,
            revision=revision,
            onnx_filename=onnx_filename,
            tokenizer_filename=tokenizer_filename,
        )

    def prepare_query_text(self, text: str) -> str:
        return prepare_bge_query_text(text, query_instruction=self.query_instruction)

    def prepare_document_text(self, text: str, index: Optional[int] = None) -> str:
        return prepare_bge_document_text(text, index=index)

    def _encode_batch(self, texts: List[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        input_ids = np.array([enc.ids[:BGE_MAX_SEQ_LENGTH] for enc in encodings], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask[:BGE_MAX_SEQ_LENGTH] for enc in encodings], dtype=np.int64)
        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.array(
                [enc.type_ids[:BGE_MAX_SEQ_LENGTH] for enc in encodings],
                dtype=np.int64,
            )

        outputs = self._session.run(None, feed)
        # CLS pooling (standard BGE representation)
        vectors = outputs[0][:, 0, :].astype(np.float32)
        if vectors.shape[1] != BGE_EMBEDDING_DIM:
            raise ValueError(f"Expected embedding dimension {BGE_EMBEDDING_DIM}, got {vectors.shape[1]}")

        if self.normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            vectors = vectors / norms
        return vectors

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not isinstance(texts, list):
            raise TypeError(f"Expected a list of strings, got {type(texts).__name__}")
        if not texts:
            return []

        prepared_texts = [self.prepare_document_text(t, index=idx) for idx, t in enumerate(texts)]
        results: List[List[float]] = []
        for start in range(0, len(prepared_texts), self.batch_size):
            batch = prepared_texts[start : start + self.batch_size]
            vecs = self._encode_batch(batch)
            results.extend(vec.tolist() for vec in vecs)
        return results

    def embed_query(self, text: str) -> List[float]:
        prepared_query = self.prepare_query_text(text)
        return self._encode_batch([prepared_query])[0].tolist()

    def __call__(self, input: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        if isinstance(input, str):
            return self.embed_documents([input])[0]
        if isinstance(input, list):
            return self.embed_documents(input)
        raise TypeError(f"Input to embedding function must be a string or list of strings, got {type(input).__name__}")


def get_bge_embedding_function(
    device: str = "cpu",
    backend: Optional[str] = None,
) -> Embeddings:
    """
    Factory returning the configured BGE embedding implementation (`pytorch` or `onnx`).
    """
    resolved_backend = backend.strip().lower() if backend is not None else get_bge_backend()
    if resolved_backend not in VALID_BGE_BACKENDS:
        raise ConfigurationError(
            f"Invalid BGE backend={resolved_backend!r}. Must be one of {VALID_BGE_BACKENDS}."
        )
    if resolved_backend == "onnx":
        return ONNXBGEEmbeddings()
    return BGEEmbeddings(device=device)
