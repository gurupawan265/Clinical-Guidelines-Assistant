"""
Idempotent BGE Small Index Builder for Healthcare Guidelines Assistant (Phase 2.2).

Creates and maintains the isolated evaluation collection:
    `clinical_guidelines_v2`

Guarantees:
1. Ingests all 36 documents and splits into 257 finalized Phase 2.1.2 chunks.
2. Validates chunk metadata, non-empty text, scalar Chroma types, and <= 480 BGE token ceiling.
3. Generates 384-dimensional normalized embeddings via BAAI/bge-small-en-v1.5 without query prefix.
4. Uses cosine distance ("hnsw:space": "cosine") and stores explicit collection metadata.
5. Idempotent execution: checks existing records by chunk_id and content_hash.
   - New records -> inserted
   - Modified records -> updated
   - Unchanged records -> skipped
6. Verifies collection configuration before modifying to prevent mixing embedding spaces.
7. Leaves the production `clinical_guidelines` collection (107 records) completely untouched.
"""

import os
import sys
import time
import logging
import hashlib
from typing import List, Dict, Any, Tuple, Optional

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    BGE_MODEL_NAME,
    BGE_EMBEDDING_DIM,
    BGE_NORMALIZE_EMBEDDINGS,
    BGE_MAX_CHUNK_TOKENS,
    BGE_MAX_SEQ_LENGTH,
    BGE_CHUNKING_VERSION,
)
from src.rag.document_loader import ingest_documents
from src.rag.section_chunker import (
    chunk_documents_bge,
    count_bge_tokens,
    validate_bge_chunk,
)
from src.rag.bge_embeddings import get_bge_embedding_function

logger = logging.getLogger("build_bge_index")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s: %(message)s")

CHROMA_DB_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
COLLECTION_NAME_V2 = "clinical_guidelines_v2"
INDEX_VERSION = "2.2.0"

EXPECTED_COLLECTION_METADATA = {
    "embedding_model": BGE_MODEL_NAME,
    "embedding_dimension": BGE_EMBEDDING_DIM,
    "distance_metric": "cosine",
    "hnsw:space": "cosine",
    "chunking_version": BGE_CHUNKING_VERSION,
    "index_version": INDEX_VERSION,
}


def get_or_create_bge_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    """
    Retrieves or creates the clinical_guidelines_v2 collection with safety checks.
    Halts if an existing collection belongs to an incompatible embedding model.
    """
    existing_collections = [c.name for c in client.list_collections()]

    if COLLECTION_NAME_V2 in existing_collections:
        col = client.get_collection(name=COLLECTION_NAME_V2)
        meta = col.metadata or {}
        logger.info("Found existing collection '%s'. Metadata: %s", COLLECTION_NAME_V2, meta)

        # Safety Check: ensure collection was built with BGE Small
        model_in_meta = meta.get("embedding_model")
        if model_in_meta and model_in_meta != BGE_MODEL_NAME:
            raise ValueError(
                f"Collection '{COLLECTION_NAME_V2}' has conflicting embedding_model '{model_in_meta}'. "
                f"Expected '{BGE_MODEL_NAME}'. Aborting to prevent vector space corruption."
            )
        dim_in_meta = meta.get("embedding_dimension")
        if dim_in_meta and int(dim_in_meta) != BGE_EMBEDDING_DIM:
            raise ValueError(
                f"Collection '{COLLECTION_NAME_V2}' has conflicting embedding_dimension '{dim_in_meta}'. "
                f"Expected '{BGE_EMBEDDING_DIM}'. Aborting."
            )
        return col

    logger.info("Creating new Chroma collection '%s' with cosine metric...", COLLECTION_NAME_V2)
    return client.create_collection(
        name=COLLECTION_NAME_V2,
        metadata=EXPECTED_COLLECTION_METADATA
    )


def validate_chunks_for_indexing(chunks: List[Document]) -> Tuple[List[Document], List[str]]:
    """
    Validates all chunks before indexing:
    - Non-empty content
    - BGE token length <= 480
    - All required metadata present
    - All metadata values are Chroma-compatible scalars
    """
    valid_chunks: List[Document] = []
    errors: List[str] = []

    for idx, c in enumerate(chunks):
        cid = c.metadata.get("chunk_id", f"chunk_{idx}")
        issues = validate_bge_chunk(c, max_tokens=BGE_MAX_CHUNK_TOKENS)
        if issues:
            errors.append(f"Chunk '{cid}': {', '.join(issues)}")
        else:
            valid_chunks.append(c)

    return valid_chunks, errors


def build_bge_index(batch_size: int = 32) -> Dict[str, Any]:
    """
    Main indexing pipeline for clinical_guidelines_v2.
    Returns detailed execution statistics and verification results.
    """
    t_start = time.time()
    logger.info("Starting BGE Small dense index build for '%s'...", COLLECTION_NAME_V2)

    # 1. Load documents and generate finalized chunks
    logger.info("Step 1: Ingesting documents...")
    docs = ingest_documents()
    logger.info("Ingested %d source documents.", len(docs))

    logger.info("Step 2: Generating section-aware BGE chunks...")
    chunks = chunk_documents_bge(docs)
    logger.info("Generated %d chunks from %d documents.", len(chunks), len(docs))

    # 2. Validate chunks
    logger.info("Step 3: Validating chunks...")
    valid_chunks, validation_errors = validate_chunks_for_indexing(chunks)
    if validation_errors:
        logger.error("Validation failed with %d error(s):", len(validation_errors))
        for err in validation_errors[:10]:
            logger.error("  - %s", err)
        raise ValueError(f"Aborting indexing due to {len(validation_errors)} validation error(s).")

    # 3. Connect to Chroma DB
    logger.info("Step 4: Connecting to Chroma DB at '%s'...", CHROMA_DB_DIR)
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    collection = get_or_create_bge_collection(client)

    # 4. Determine existing records for idempotency
    existing_records = collection.get(include=["metadatas"])
    existing_id_to_hash: Dict[str, str] = {}
    if existing_records and existing_records.get("ids"):
        for eid, emeta in zip(existing_records["ids"], existing_records["metadatas"]):
            existing_id_to_hash[eid] = (emeta or {}).get("content_hash", "")
    logger.info("Found %d existing records in '%s'.", len(existing_id_to_hash), COLLECTION_NAME_V2)

    # 5. Classify chunks: inserted, updated, skipped
    to_upsert: List[Document] = []
    inserted_count = 0
    updated_count = 0
    skipped_count = 0

    for c in valid_chunks:
        cid = c.metadata["chunk_id"]
        chash = c.metadata.get("content_hash", "")

        if cid in existing_id_to_hash:
            if existing_id_to_hash[cid] == chash:
                skipped_count += 1
            else:
                updated_count += 1
                to_upsert.append(c)
        else:
            inserted_count += 1
            to_upsert.append(c)

    logger.info("Idempotency analysis: %d to insert, %d to update, %d unchanged (skipped).",
                inserted_count, updated_count, skipped_count)

    # 6. Embed and Upsert new or changed chunks in batches
    failed_count = 0
    if to_upsert:
        embedder = get_bge_embedding_function(device="cpu")
        logger.info("Generating embeddings and upserting %d chunk(s) in batches of %d...",
                    len(to_upsert), batch_size)

        for b_start in range(0, len(to_upsert), batch_size):
            b_end = min(b_start + batch_size, len(to_upsert))
            batch = to_upsert[b_start:b_end]

            b_ids = [c.metadata["chunk_id"] for c in batch]
            b_docs = [c.page_content for c in batch]
            b_metas = [c.metadata for c in batch]

            try:
                # Embed without query prefix
                b_embeddings = embedder.embed_documents(b_docs)
                collection.upsert(
                    ids=b_ids,
                    documents=b_docs,
                    metadatas=b_metas,
                    embeddings=b_embeddings
                )
                logger.info("Upserted batch [%d-%d / %d]", b_start + 1, b_end, len(to_upsert))
            except Exception as e:
                logger.error("Failed to upsert batch [%d-%d]: %s", b_start, b_end, e)
                failed_count += len(batch)
                raise

    t_elapsed = time.time() - t_start
    final_count = collection.count()
    logger.info("Indexing completed in %.2f seconds. Total collection records: %d", t_elapsed, final_count)

    # 7. Comprehensive Verification
    logger.info("Step 5: Running comprehensive collection integrity verification...")
    verification = verify_collection_integrity(collection, valid_chunks, docs)

    return {
        "status": "success" if failed_count == 0 and verification["passed"] else "failure",
        "collection_name": COLLECTION_NAME_V2,
        "elapsed_seconds": round(t_elapsed, 2),
        "total_source_docs": len(docs),
        "total_input_chunks": len(valid_chunks),
        "inserted": inserted_count,
        "updated": updated_count,
        "skipped": skipped_count,
        "failed": failed_count,
        "final_collection_count": final_count,
        "verification": verification,
    }


def verify_collection_integrity(
    collection: chromadb.Collection,
    source_chunks: List[Document],
    source_docs: List[Document]
) -> Dict[str, Any]:
    """
    Executes all 10 integrity checks required by Phase 2.2:
    - Source documents == 36
    - Input chunks == 257
    - Collection records == 257
    - Unique IDs == 257
    - Embedding dimensions == 384
    - Empty documents == 0
    - Missing source IDs == 0
    - Missing section metadata == 0
    - Duplicate chunk IDs == 0
    - Invalid token counts == 0
    - Exact match between stored IDs and source chunk IDs
    - Exact match between stored text/hashes and source chunk data
    """
    # Fetch all records with documents, metadatas, and embeddings
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    s_ids = stored.get("ids", [])
    s_docs = stored.get("documents", [])
    s_metas = stored.get("metadatas", [])
    s_embeddings = stored.get("embeddings", [])

    total_records = len(s_ids)
    unique_ids = len(set(s_ids))
    duplicate_ids = total_records - unique_ids

    # Embedding dimension check (sample first record or all)
    sample_dim = len(s_embeddings[0]) if s_embeddings is not None and len(s_embeddings) > 0 else 0

    empty_docs_count = sum(1 for d in s_docs if not d or not d.strip())
    missing_source_ids = sum(1 for m in s_metas if not (m or {}).get("source_id"))
    missing_section_meta = sum(1 for m in s_metas if not (m or {}).get("section_title") or not (m or {}).get("section_path"))

    # Token counts check
    invalid_token_counts = 0
    for d in s_docs:
        tok_len = count_bge_tokens(d, add_special_tokens=True)
        if tok_len > BGE_MAX_CHUNK_TOKENS or tok_len > BGE_MAX_SEQ_LENGTH:
            invalid_token_counts += 1

    # Exact ID and hash parity check against source chunks
    source_chunk_map = {c.metadata["chunk_id"]: c for c in source_chunks}
    id_mismatches = 0
    hash_mismatches = 0
    for sid, sdoc, smeta in zip(s_ids, s_docs, s_metas):
        if sid not in source_chunk_map:
            id_mismatches += 1
        else:
            orig = source_chunk_map[sid]
            if orig.metadata.get("content_hash") != (smeta or {}).get("content_hash"):
                hash_mismatches += 1
            if orig.page_content != sdoc:
                hash_mismatches += 1

    # Source ID coverage
    stored_source_ids = {m.get("source_id") for m in s_metas if m}

    checklist = [
        {"check": "Source documents", "expected": 36, "actual": len(source_docs), "pass": len(source_docs) == 36},
        {"check": "Input chunks", "expected": 257, "actual": len(source_chunks), "pass": len(source_chunks) == 257},
        {"check": "Collection records", "expected": 257, "actual": total_records, "pass": total_records == 257},
        {"check": "Unique IDs", "expected": 257, "actual": unique_ids, "pass": unique_ids == 257},
        {"check": "Embedding dimensions", "expected": 384, "actual": sample_dim, "pass": sample_dim == 384},
        {"check": "Empty documents", "expected": 0, "actual": empty_docs_count, "pass": empty_docs_count == 0},
        {"check": "Missing source IDs", "expected": 0, "actual": missing_source_ids, "pass": missing_source_ids == 0},
        {"check": "Missing section metadata", "expected": 0, "actual": missing_section_meta, "pass": missing_section_meta == 0},
        {"check": "Duplicate chunk IDs", "expected": 0, "actual": duplicate_ids, "pass": duplicate_ids == 0},
        {"check": "Invalid token counts (>480)", "expected": 0, "actual": invalid_token_counts, "pass": invalid_token_counts == 0},
        {"check": "ID mismatches against source", "expected": 0, "actual": id_mismatches, "pass": id_mismatches == 0},
        {"check": "Hash/text mismatches against source", "expected": 0, "actual": hash_mismatches, "pass": hash_mismatches == 0},
        {"check": "Source coverage in collection", "expected": 36, "actual": len(stored_source_ids), "pass": len(stored_source_ids) == 36},
    ]

    all_passed = all(item["pass"] for item in checklist)
    return {
        "passed": all_passed,
        "checklist": checklist
    }


def print_index_report(result: Dict[str, Any]) -> None:
    """Prints a structured summary of the indexing execution and integrity table."""
    print("\n" + "=" * 70)
    print("         BGE SMALL DENSE INDEX BUILD REPORT (Phase 2.2)         ")
    print("=" * 70)
    print(f"Target Collection     : {result['collection_name']}")
    print(f"Build Status          : {result['status'].upper()}")
    print(f"Execution Time        : {result['elapsed_seconds']} seconds")
    print(f"Total Source Docs     : {result['total_source_docs']}")
    print(f"Total Input Chunks    : {result['total_input_chunks']}")
    print("-" * 70)
    print(f"Inserted Records      : {result['inserted']}")
    print(f"Updated Records       : {result['updated']}")
    print(f"Skipped (Unchanged)   : {result['skipped']}")
    print(f"Failed Records        : {result['failed']}")
    print(f"Final Record Count    : {result['final_collection_count']}")
    print("-" * 70)
    print("COLLECTION INTEGRITY VERIFICATION:")
    print(f"{'Check':<36} | {'Expected':<10} | {'Actual':<10} | {'Status':<6}")
    print("-" * 70)
    for row in result["verification"]["checklist"]:
        st = "PASS" if row["pass"] else "FAIL"
        print(f"{row['check']:<36} | {str(row['expected']):<10} | {str(row['actual']):<10} | {st:<6}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    res = build_bge_index(batch_size=32)
    print_index_report(res)
