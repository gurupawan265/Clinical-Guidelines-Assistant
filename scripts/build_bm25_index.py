"""
Build and Persist BM25 Index for Healthcare Guidelines Assistant (Phase 2.3).

Constructs the BM25Okapi index over the 257 chunks from `clinical_guidelines_v2`
using the medical tokenizer, computes a deterministic corpus fingerprint,
and persists the index to `data/bm25/bm25_index.pkl`.
"""

import os
import sys
import time
import logging

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rag.bm25_retriever import (
    BM25Retriever,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_COLLECTION_NAME,
    CHROMA_DB_DIR,
)

logger = logging.getLogger("build_bm25_index")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s: %(message)s")


def build_and_save_bm25_index(
    collection_name: str = DEFAULT_COLLECTION_NAME,
    index_path: str = DEFAULT_BM25_INDEX_PATH,
    force_rebuild: bool = True
) -> BM25Retriever:
    t0 = time.perf_counter()
    logger.info("Starting BM25 index build from collection '%s'...", collection_name)

    retriever = BM25Retriever.load_or_build(
        collection_name=collection_name,
        persist_directory=CHROMA_DB_DIR,
        index_path=index_path,
        force_rebuild=force_rebuild
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    file_size_kb = os.path.getsize(index_path) / 1024.0

    print("\n" + "=" * 65)
    print("            BM25 INDEX BUILD REPORT (Phase 2.3)            ")
    print("=" * 65)
    print(f"Source Collection     : {collection_name}")
    print(f"Total Indexed Chunks  : {len(retriever.documents)}")
    print(f"Corpus Fingerprint    : {retriever.corpus_fingerprint}")
    print(f"Index Filepath        : {index_path}")
    print(f"Index File Size       : {file_size_kb:.2f} KB")
    print(f"Total Build Time      : {elapsed_ms:.2f} ms")
    print("=" * 65 + "\n")

    return retriever


if __name__ == "__main__":
    build_and_save_bm25_index()
