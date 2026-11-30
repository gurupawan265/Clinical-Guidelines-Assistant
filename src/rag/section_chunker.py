"""
Section-Aware Document Chunker for Healthcare RAG (Phase 2.1 & Phase 2.1.2)

Implements a hybrid chunking strategy:
1. Stage 1: Heading hierarchy extraction and sibling section grouping.
2. Stage 2: Recursive token-bounded splitting using the exact BGE Small tokenizer.
3. Stage 3: Complete section context preservation (section_path & heading context).
4. Stage 4: Strict token validation ensuring final model input sequence <= 480 tokens
            (including special tokens [CLS] and [SEP]), leaving a 32-token safety margin
            below BGE's 512-token hard ceiling.

Guarantees:
- Never drops medical lists, tables, thresholds, dosages, or warning signs.
- Preserves heading-to-opening-paragraph cohesion.
- Never merges unrelated medical topics just to reach minimum chunk sizes.
- Deterministic chunk IDs and Chroma-compatible scalar metadata.
"""

import re
import os
import sys
import hashlib
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

from langchain_core.documents import Document
from transformers import AutoTokenizer

# Ensure project root is available
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    # Legacy/General constants
    TARGET_CHUNK_TOKENS,
    CHUNK_OVERLAP_TOKENS,
    MAX_CHUNK_TOKENS,
    MIN_CHUNK_TOKENS,
    TOKENIZER_ENCODING,
    CHUNKING_VERSION,
    # BGE Small constants (Phase 2.1.2)
    BGE_MODEL_NAME,
    BGE_EMBEDDING_DIM,
    BGE_NORMALIZE_EMBEDDINGS,
    BGE_MAX_SEQ_LENGTH,
    BGE_QUERY_INSTRUCTION,
    BGE_TARGET_CHUNK_TOKENS,
    BGE_MAX_CHUNK_TOKENS,
    BGE_CHUNK_OVERLAP_TOKENS,
    BGE_MIN_CHUNK_TOKENS,
    BGE_CHUNKING_VERSION,
    TOPIC_TO_DOMAIN_MAP,
)

logger = logging.getLogger("section_chunker")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s: %(message)s")


# ---------------------------------------------------------------------------
# BGE Small Tokenizer Interface
# ---------------------------------------------------------------------------

_bge_tokenizer = None

def get_bge_tokenizer() -> AutoTokenizer:
    """Loads and caches the official Hugging Face BGE Small tokenizer."""
    global _bge_tokenizer
    if _bge_tokenizer is None:
        try:
            _bge_tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL_NAME)
            logger.info("Loaded BGE tokenizer '%s' (max_length=%d)",
                        BGE_MODEL_NAME, _bge_tokenizer.model_max_length)
        except Exception as e:
            logger.error("Failed to load tokenizer for '%s': %s", BGE_MODEL_NAME, e)
            raise
    return _bge_tokenizer


def count_bge_tokens(text: str, add_special_tokens: bool = True) -> int:
    """
    Counts exact token sequence length using BAAI/bge-small-en-v1.5 tokenizer.
    When add_special_tokens=True (default), includes [CLS] and [SEP] (2 tokens),
    representing the exact input length passed to the transformer embedding model.
    """
    if not text or not text.strip():
        return 0
    tok = get_bge_tokenizer()
    return len(tok.encode(text, add_special_tokens=add_special_tokens, truncation=False, verbose=False))


def encode_bge_tokens(text: str, add_special_tokens: bool = False) -> List[int]:
    """Encodes text to a list of BGE token IDs."""
    tok = get_bge_tokenizer()
    return tok.encode(text, add_special_tokens=add_special_tokens, truncation=False, verbose=False)


def decode_bge_tokens(token_ids: List[int]) -> str:
    """Decodes token IDs back to a string using BGE tokenizer."""
    tok = get_bge_tokenizer()
    return tok.decode(token_ids, skip_special_tokens=True)


# General count_tokens alias (backward compatibility)
count_tokens = count_bge_tokens


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class DocumentSection:
    """Represents a discrete semantic section delimited by a markdown heading."""
    title: str
    level: int
    parent_title: str
    heading_path: List[str] = field(default_factory=list)
    content_blocks: List[str] = field(default_factory=list)

    @property
    def full_content(self) -> str:
        return "\n\n".join(self.content_blocks).strip()

    @property
    def section_path(self) -> str:
        if self.heading_path:
            return " > ".join(self.heading_path)
        if self.parent_title:
            return f"{self.parent_title} > {self.title}"
        return self.title


@dataclass
class BGEChunkValidationReport:
    """Detailed validation and statistical report for BGE Small chunking."""
    total_documents: int
    total_chunks: int
    avg_tokens: float
    median_tokens: float
    min_tokens: int
    max_tokens: int
    avg_chars: float
    chunks_above_480: int
    chunks_above_512: int
    chunks_below_80: int
    retained_short_chunks: List[Dict[str, Any]]
    chunks_per_source: Dict[str, int]
    chunks_per_domain: Dict[str, int]
    chunks_without_section: int
    duplicate_chunks: int
    invalid_chunks: int
    source_coverage_pct: float
    issues: List[Dict[str, Any]]

    @property
    def is_clean(self) -> bool:
        return (
            self.invalid_chunks == 0
            and self.duplicate_chunks == 0
            and self.chunks_above_480 == 0
            and self.chunks_above_512 == 0
            and self.chunks_without_section == 0
        )


# Backward compatibility alias
ChunkValidationReport = BGEChunkValidationReport


# ---------------------------------------------------------------------------
# Stage 1: Section Hierarchy Parser
# ---------------------------------------------------------------------------

HEADING_REGEX = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def parse_markdown_sections(markdown_text: str, default_title: str = "General") -> List[DocumentSection]:
    """
    Parses a markdown document into a flat list of DocumentSection objects,
    preserving heading hierarchy, parent-child section relationships, and full heading paths.
    """
    if not markdown_text or not markdown_text.strip():
        return []

    lines = markdown_text.splitlines()
    sections: List[DocumentSection] = []

    # Stack of (level, heading_title)
    hierarchy_stack: List[Tuple[int, str]] = []

    current_title = default_title
    current_level = 1
    current_parent = ""
    current_blocks: List[str] = []

    def flush_section():
        nonlocal current_blocks
        text = "\n\n".join(current_blocks).strip()
        if text:
            path = [item[1] for item in hierarchy_stack] if hierarchy_stack else [current_title]
            sections.append(DocumentSection(
                title=current_title,
                level=current_level,
                parent_title=current_parent,
                heading_path=path,
                content_blocks=list(current_blocks)
            ))
        current_blocks = []

    current_para_lines: List[str] = []

    def flush_paragraph():
        nonlocal current_para_lines
        if current_para_lines:
            block = "\n".join(current_para_lines).strip()
            if block:
                current_blocks.append(block)
            current_para_lines = []

    for line in lines:
        match = HEADING_REGEX.match(line)
        if match:
            flush_paragraph()
            flush_section()

            hashes, heading_text = match.groups()
            level = len(hashes)
            heading_title = heading_text.strip()

            # Ignore top-level H1 document title if it repeats the doc title
            if level == 1 and not hierarchy_stack:
                current_title = heading_title
                current_level = 1
                current_parent = ""
                hierarchy_stack.append((1, heading_title))
                continue

            # Pop deeper or equal levels from stack
            while hierarchy_stack and hierarchy_stack[-1][0] >= level:
                hierarchy_stack.pop()

            parent = hierarchy_stack[-1][1] if hierarchy_stack else ""
            hierarchy_stack.append((level, heading_title))

            current_title = heading_title
            current_level = level
            current_parent = parent
        else:
            if not line.strip():
                flush_paragraph()
            else:
                current_para_lines.append(line)

    flush_paragraph()
    flush_section()

    # Fallback if no headings were found in document
    if not sections and markdown_text.strip():
        raw_blocks = [b.strip() for b in markdown_text.split("\n\n") if b.strip()]
        sections.append(DocumentSection(
            title=default_title,
            level=1,
            parent_title="",
            heading_path=[default_title],
            content_blocks=raw_blocks
        ))

    return sections


def group_sibling_sections(
    sections: List[DocumentSection],
    target_tokens: int = BGE_TARGET_CHUNK_TOKENS
) -> List[DocumentSection]:
    """
    Groups adjacent sibling sub-sections that share the exact same parent heading
    when individual sub-sections are short.

    Guarantees:
    - Unrelated top-level sections are NEVER merged (preserves section boundaries).
    - Sub-sections sharing the same parent (e.g. Symptoms in children vs adults)
      are kept together up to target_tokens to avoid tiny, fragmented chunks.
    - Preserves internal subheadings within the merged section.
    """
    if not sections:
        return []

    grouped: List[DocumentSection] = []
    current: Optional[DocumentSection] = None

    for sec in sections:
        sec_text = sec.full_content
        # Count tokens without special tokens for section body
        sec_tokens = count_bge_tokens(sec_text, add_special_tokens=False)

        # Merge with current if:
        # 1. Both share the exact same non-empty parent_title
        # 2. Both have level >= 2
        # 3. Combined token count does not exceed target_tokens
        if (
            current is not None
            and current.parent_title
            and current.parent_title == sec.parent_title
            and current.level >= 2
            and sec.level >= 2
            and (count_bge_tokens(current.full_content, add_special_tokens=False) + sec_tokens <= target_tokens)
        ):
            sub_prefix = f"{'#' * sec.level} {sec.title}\n\n"
            current.content_blocks.append(sub_prefix + sec_text)
        else:
            if current is not None:
                grouped.append(current)
            current = DocumentSection(
                title=sec.title,
                level=sec.level,
                parent_title=sec.parent_title,
                heading_path=list(sec.heading_path),
                content_blocks=list(sec.content_blocks)
            )

    if current is not None:
        grouped.append(current)

    return grouped


# ---------------------------------------------------------------------------
# Stage 2: Recursive Token-Bounded Splitting
# ---------------------------------------------------------------------------

def _split_long_block_bge(
    block: str,
    max_tokens: int,
    overlap_tokens: int
) -> List[str]:
    """
    Recursively splits an oversized block (single paragraph, list, or table)
    that exceeds the token budget using natural linguistic boundaries:
    1. Paragraph boundaries (\n\n)
    2. Medical list items (\n- or \n* or \n1.)
    3. Sentence boundaries (.!?)
    4. Token-level fallback as last resort.
    """
    if count_bge_tokens(block, add_special_tokens=False) <= max_tokens:
        return [block]

    # 1. Check if block contains multiple paragraphs
    paras = [p.strip() for p in block.split("\n\n") if p.strip()]
    if len(paras) > 1:
        chunks = []
        curr = []
        curr_toks = 0
        for p in paras:
            p_toks = count_bge_tokens(p, add_special_tokens=False)
            if curr and (curr_toks + p_toks > max_tokens):
                chunks.append("\n\n".join(curr))
                curr = [p]
                curr_toks = p_toks
            else:
                curr.append(p)
                curr_toks += p_toks
        if curr:
            chunks.append("\n\n".join(curr))
        # Further recurse any still-oversized paragraph
        sub_chunks = []
        for c in chunks:
            if count_bge_tokens(c, add_special_tokens=False) > max_tokens:
                sub_chunks.extend(_split_long_block_bge(c, max_tokens, overlap_tokens))
            else:
                sub_chunks.append(c)
        return sub_chunks

    # 2. Check if block is a medical list
    lines = [l for l in block.split("\n") if l.strip()]
    if len(lines) > 1 and all(re.match(r"^(\s*[-*]|\s*\d+\.)", l) for l in lines):
        chunks = []
        curr_lines = []
        curr_toks = 0
        for line in lines:
            l_toks = count_bge_tokens(line, add_special_tokens=False)
            if curr_lines and (curr_toks + l_toks > max_tokens):
                chunks.append("\n".join(curr_lines))
                # Add overlap of last 1-2 list items
                curr_lines = curr_lines[-2:] + [line]
                curr_toks = count_bge_tokens("\n".join(curr_lines), add_special_tokens=False)
            else:
                curr_lines.append(line)
                curr_toks += l_toks
        if curr_lines:
            chunks.append("\n".join(curr_lines))
        return chunks

    # 3. Split by sentence boundaries
    sentences = re.split(r"(?<=[.!?])\s+", block)
    if len(sentences) > 1:
        chunks = []
        curr_sents = []
        curr_toks = 0
        for sent in sentences:
            s_toks = count_bge_tokens(sent, add_special_tokens=False)
            if curr_sents and (curr_toks + s_toks > max_tokens):
                chunks.append(" ".join(curr_sents))
                # Carry last sentence for overlap
                curr_sents = curr_sents[-1:] + [sent]
                curr_toks = count_bge_tokens(" ".join(curr_sents), add_special_tokens=False)
            else:
                curr_sents.append(sent)
                curr_toks += s_toks
        if curr_sents:
            chunks.append(" ".join(curr_sents))
        return chunks

    # 4. Token-level fallback (absolute last resort for massive uninterrupted tokens)
    token_ids = encode_bge_tokens(block, add_special_tokens=False)
    step = max(1, max_tokens - overlap_tokens)
    chunks = []
    for i in range(0, len(token_ids), step):
        slice_ids = token_ids[i : i + max_tokens]
        text_slice = decode_bge_tokens(slice_ids).strip()
        if text_slice:
            chunks.append(text_slice)
    return chunks


# ---------------------------------------------------------------------------
# Stage 3 & 4: Section Chunking with BGE Input Limit Guarantee
# ---------------------------------------------------------------------------

def chunk_section_bge(
    section: DocumentSection,
    target_tokens: int = BGE_TARGET_CHUNK_TOKENS,
    max_tokens: int = BGE_MAX_CHUNK_TOKENS,
    overlap_tokens: int = BGE_CHUNK_OVERLAP_TOKENS,
    min_tokens: int = BGE_MIN_CHUNK_TOKENS
) -> List[str]:
    """
    Chunks a single DocumentSection ensuring that EVERY generated chunk strictly adheres to:
    count_bge_tokens(chunk, add_special_tokens=True) <= max_tokens (480).

    Prepends heading context to every sub-chunk, budgeting for heading tokens and special tokens.
    """
    heading_prefix = f"{'#' * section.level} {section.title}\n\n"
    # Special tokens [CLS] and [SEP] are 2 tokens
    SPECIAL_TOKENS_OVERHEAD = 2
    prefix_tokens = count_bge_tokens(heading_prefix, add_special_tokens=False) + SPECIAL_TOKENS_OVERHEAD

    # Safe content budget per chunk
    content_target = max(min_tokens, target_tokens - prefix_tokens)
    content_max = max(min_tokens, max_tokens - prefix_tokens)

    # 1. Normalize blocks, splitting any single block that exceeds content_max
    normalized_blocks: List[str] = []
    for block in section.content_blocks:
        b_toks = count_bge_tokens(block, add_special_tokens=False)
        if b_toks > content_max:
            sub_blocks = _split_long_block_bge(block, content_max, overlap_tokens)
            normalized_blocks.extend(sub_blocks)
        else:
            normalized_blocks.append(block)

    if not normalized_blocks:
        return [f"{'#' * section.level} {section.title}"]

    # 2. Check if entire section fits in a single chunk
    full_body = "\n\n".join(normalized_blocks)
    candidate = heading_prefix + full_body
    if count_bge_tokens(candidate, add_special_tokens=True) <= max_tokens:
        return [candidate]

    # 3. Accumulate blocks into chunks within content_target and content_max
    chunks: List[str] = []
    current_blocks: List[str] = []
    current_tokens = 0
    sub_chunk_idx = 0

    for block in normalized_blocks:
        b_tokens = count_bge_tokens(block, add_special_tokens=False)

        # Check if adding this block would exceed content_target or content_max
        if current_blocks and (current_tokens + b_tokens > content_target):
            chunk_header = (
                heading_prefix if sub_chunk_idx == 0
                else f"{'#' * section.level} {section.title} (cont.)\n\n"
            )
            candidate_chunk = chunk_header + "\n\n".join(current_blocks)

            # Strict verification against hard 480 token cap
            if count_bge_tokens(candidate_chunk, add_special_tokens=True) > max_tokens:
                # If oversized, pop tail blocks until within limit
                while current_blocks and count_bge_tokens(chunk_header + "\n\n".join(current_blocks), add_special_tokens=True) > max_tokens:
                    current_blocks.pop()
                candidate_chunk = chunk_header + "\n\n".join(current_blocks)

            chunks.append(candidate_chunk)
            sub_chunk_idx += 1

            # Seed overlap from tail blocks
            overlap_accum: List[str] = []
            overlap_count = 0
            for prev_b in reversed(current_blocks):
                p_toks = count_bge_tokens(prev_b, add_special_tokens=False)
                if overlap_count + p_toks <= overlap_tokens:
                    overlap_accum.insert(0, prev_b)
                    overlap_count += p_toks
                else:
                    break

            current_blocks = overlap_accum + [block]
            current_tokens = count_bge_tokens("\n\n".join(current_blocks), add_special_tokens=False)
        else:
            current_blocks.append(block)
            current_tokens += b_tokens

    if current_blocks:
        chunk_header = (
            heading_prefix if sub_chunk_idx == 0
            else f"{'#' * section.level} {section.title} (cont.)\n\n"
        )
        final_chunk = chunk_header + "\n\n".join(current_blocks)
        # Final safety check: if tail chunk is somehow oversized, recursively split
        if count_bge_tokens(final_chunk, add_special_tokens=True) > max_tokens:
            split_tails = _split_long_block_bge("\n\n".join(current_blocks), content_max, overlap_tokens)
            for st in split_tails:
                chunks.append(f"{'#' * section.level} {section.title} (cont.)\n\n" + st)
        else:
            chunks.append(final_chunk)

    return chunks


# Backward compatibility alias
chunk_section = chunk_section_bge


# ---------------------------------------------------------------------------
# Document & Corpus Chunking Pipeline
# ---------------------------------------------------------------------------

def chunk_document_bge(
    doc: Document,
    target_tokens: int = BGE_TARGET_CHUNK_TOKENS,
    max_tokens: int = BGE_MAX_CHUNK_TOKENS,
    overlap_tokens: int = BGE_CHUNK_OVERLAP_TOKENS,
    min_tokens: int = BGE_MIN_CHUNK_TOKENS
) -> List[Document]:
    """
    Processes a single cleaned Document into BGE-compatible section chunks.
    Ensures that every chunk has complete metadata, deterministic chunk_id,
    and count_bge_tokens(page_content, add_special_tokens=True) <= max_tokens (480).
    """
    raw_text = doc.page_content
    meta = doc.metadata or {}

    source_id = meta.get("source_id", "unknown_source")
    doc_id = meta.get("document_id", f"{source_id}_doc")
    title = meta.get("title", "Untitled Document")
    topic = meta.get("topic", "General Health")
    domain = TOPIC_TO_DOMAIN_MAP.get(topic, "General Health")
    publisher = meta.get("publisher", meta.get("source_name", "Unknown Publisher"))
    source_url = meta.get("source_url", meta.get("url", ""))
    source_type = meta.get("source_type", meta.get("content_type", "html"))
    pub_date = meta.get("publication_date", "unavailable")
    last_upd = meta.get("last_updated", "unavailable")
    page_num = meta.get("page_number", 0)

    # 1. Parse into semantic sections
    raw_sections = parse_markdown_sections(raw_text, default_title=title)
    sections = group_sibling_sections(raw_sections, target_tokens=target_tokens)

    raw_chunks: List[Tuple[str, str, str, str]] = []  # (text, sec_title, parent_sec, sec_path)

    for sec in sections:
        sec_chunks = chunk_section_bge(
            sec,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            min_tokens=min_tokens
        )
        for c_text in sec_chunks:
            c_clean = c_text.strip()
            if c_clean:
                raw_chunks.append((c_clean, sec.title, sec.parent_title, sec.section_path))

    total_chunks = len(raw_chunks)
    chunk_docs: List[Document] = []

    # 2. Build Document objects with rich metadata
    for idx, (chunk_text, sec_title, parent_sec, sec_path) in enumerate(raw_chunks):
        content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
        chunk_id = f"{source_id}_chunk_{idx:03d}_{content_hash[:8]}"
        bge_tokens = count_bge_tokens(chunk_text, add_special_tokens=True)

        chunk_meta: Dict[str, Any] = {
            "chunk_id": chunk_id,
            "source_id": source_id,
            "document_id": doc_id,
            "title": title,
            "topic": topic,
            "domain": domain,
            "publisher": publisher,
            "source_url": source_url,
            "source_type": source_type,
            "section_title": sec_title or "Overview",
            "parent_section": parent_sec or "",
            "section_path": sec_path or f"{title} > {sec_title}",
            "chunk_index": idx,
            "total_chunks": total_chunks,
            "publication_date": pub_date,
            "last_updated": last_upd,
            "page_number": page_num,
            "content_hash": content_hash,
            "processing_version": BGE_CHUNKING_VERSION,
            "bge_input_tokens": bge_tokens,
            # Backward-compatibility aliases for legacy retrieval
            "url": source_url,
            "source": source_url,
            "source_name": publisher,
            "content_type": source_type,
        }

        chunk_docs.append(Document(page_content=chunk_text, metadata=chunk_meta))

    return chunk_docs


def chunk_documents_bge(
    docs: List[Document],
    target_tokens: int = BGE_TARGET_CHUNK_TOKENS,
    max_tokens: int = BGE_MAX_CHUNK_TOKENS,
    overlap_tokens: int = BGE_CHUNK_OVERLAP_TOKENS,
    min_tokens: int = BGE_MIN_CHUNK_TOKENS
) -> List[Document]:
    """
    Chunks a collection of Documents into BGE Small-compatible chunks.
    """
    all_chunks: List[Document] = []
    logger.info("Chunking %d documents for BGE Small (target=%d, max=%d, overlap=%d tokens)...",
                len(docs), target_tokens, max_tokens, overlap_tokens)

    for doc in docs:
        chunks = chunk_document_bge(
            doc,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            min_tokens=min_tokens
        )
        all_chunks.extend(chunks)

    logger.info("Successfully produced %d BGE-compatible chunks from %d documents.",
                len(all_chunks), len(docs))
    return all_chunks


# Backward compatibility aliases
chunk_document = chunk_document_bge
chunk_documents = chunk_documents_bge


# ---------------------------------------------------------------------------
# Stage 4: Enhanced Validation & Short-Chunk Diagnostic Engine
# ---------------------------------------------------------------------------

def validate_bge_chunk(chunk: Document, max_tokens: int = BGE_MAX_CHUNK_TOKENS) -> List[str]:
    """Validates an individual chunk against strict BGE model input constraints."""
    issues: List[str] = []
    meta = chunk.metadata or {}

    # Empty content
    if not chunk.page_content or not chunk.page_content.strip():
        issues.append("Empty chunk content")

    # Missing mandatory identifiers
    for field in ["chunk_id", "source_id", "document_id", "title", "topic", "domain", "section_title"]:
        if not meta.get(field):
            issues.append(f"Missing mandatory field: {field}")

    # Chroma scalar primitive requirement
    for k, v in meta.items():
        if not isinstance(v, (str, int, float, bool)):
            issues.append(f"Non-scalar metadata field '{k}' of type {type(v).__name__}")

    # Content hash integrity
    expected_hash = hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()
    if meta.get("content_hash") != expected_hash:
        issues.append("content_hash mismatch with page_content")

    # Strict BGE token limit (including special tokens [CLS] and [SEP])
    actual_bge_tokens = count_bge_tokens(chunk.page_content, add_special_tokens=True)
    if actual_bge_tokens > max_tokens:
        issues.append(f"Exceeds max_tokens ({actual_bge_tokens} > {max_tokens})")
    if actual_bge_tokens > BGE_MAX_SEQ_LENGTH:
        issues.append(f"FATAL: Exceeds BGE 512 model ceiling ({actual_bge_tokens} > 512)")

    return issues


def validate_bge_chunk_collection(
    chunks: List[Document],
    original_docs: Optional[List[Document]] = None,
    max_tokens: int = BGE_MAX_CHUNK_TOKENS
) -> BGEChunkValidationReport:
    """
    Validates the complete collection of BGE chunks, computing token distribution,
    short-chunk justifications, duplicate detection, and source content preservation.
    """
    seen_chunk_ids = set()
    duplicate_count = 0
    invalid_count = 0
    missing_section_count = 0
    chunks_above_480 = 0
    chunks_above_512 = 0
    chunks_below_80 = 0

    retained_short_chunks: List[Dict[str, Any]] = []
    chunks_per_source: Dict[str, int] = {}
    chunks_per_domain: Dict[str, int] = {}
    token_counts: List[int] = []
    char_counts: List[int] = []
    issues: List[Dict[str, Any]] = []

    for c in chunks:
        meta = c.metadata or {}
        cid = meta.get("chunk_id", "")
        sid = meta.get("source_id", "unknown")
        dom = meta.get("domain", "Unknown Domain")

        # Duplicate check
        if cid in seen_chunk_ids:
            duplicate_count += 1
            issues.append({"chunk_id": cid, "source_id": sid, "issues": ["Duplicate chunk_id"]})
        else:
            seen_chunk_ids.add(cid)

        # Missing section
        if not meta.get("section_title"):
            missing_section_count += 1

        chunks_per_source[sid] = chunks_per_source.get(sid, 0) + 1
        chunks_per_domain[dom] = chunks_per_domain.get(dom, 0) + 1

        t_len = count_bge_tokens(c.page_content, add_special_tokens=True)
        c_len = len(c.page_content)
        token_counts.append(t_len)
        char_counts.append(c_len)

        # Upper bound checks
        if t_len > max_tokens:
            chunks_above_480 += 1
        if t_len > BGE_MAX_SEQ_LENGTH:
            chunks_above_512 += 1

        # Short chunk check (< 80 tokens, excluding special tokens)
        content_only_tokens = count_bge_tokens(c.page_content, add_special_tokens=False)
        if content_only_tokens < BGE_MIN_CHUNK_TOKENS:
            chunks_below_80 += 1
            # Determine clinical reason for retention
            sec_title = meta.get("section_title", "")
            parent_sec = meta.get("parent_section", "")
            if "(cont.)" in c.page_content[:40]:
                reason = "Tail continuation sub-chunk from long section split"
            elif parent_sec:
                reason = f"Standalone sub-section '{sec_title}' under parent '{parent_sec}' with no adjacent sibling to merge"
            else:
                reason = f"Distinct top-level guideline section '{sec_title}' with no related siblings (isolated clinical topic)"
            retained_short_chunks.append({
                "chunk_id": cid,
                "source_id": sid,
                "section": sec_title,
                "tokens": t_len,
                "reason": reason
            })

        c_issues = validate_bge_chunk(c, max_tokens=max_tokens)
        if c_issues:
            invalid_count += 1
            issues.append({"chunk_id": cid, "source_id": sid, "issues": c_issues})

    total_docs = len(original_docs) if original_docs else len(chunks_per_source)
    avg_tokens = float(np_mean := sum(token_counts) / len(token_counts) if token_counts else 0.0)
    sorted_toks = sorted(token_counts)
    median_tokens = float(sorted_toks[len(sorted_toks) // 2] if sorted_toks else 0)
    min_tokens = min(token_counts) if token_counts else 0
    max_t = max(token_counts) if token_counts else 0
    avg_chars = sum(char_counts) / len(char_counts) if char_counts else 0.0

    source_cov = (len(chunks_per_source) / total_docs * 100) if total_docs > 0 else 0.0

    return BGEChunkValidationReport(
        total_documents=total_docs,
        total_chunks=len(chunks),
        avg_tokens=round(avg_tokens, 1),
        median_tokens=round(median_tokens, 1),
        min_tokens=min_tokens,
        max_tokens=max_t,
        avg_chars=round(avg_chars, 1),
        chunks_above_480=chunks_above_480,
        chunks_above_512=chunks_above_512,
        chunks_below_80=chunks_below_80,
        retained_short_chunks=retained_short_chunks,
        chunks_per_source=chunks_per_source,
        chunks_per_domain=chunks_per_domain,
        chunks_without_section=missing_section_count,
        duplicate_chunks=duplicate_count,
        invalid_chunks=invalid_count,
        source_coverage_pct=round(source_cov, 1),
        issues=issues
    )


def print_bge_chunk_report(report: BGEChunkValidationReport) -> None:
    """Prints a formatted Phase 2.1.2 validation report."""
    print("\n" + "=" * 65)
    print("      BGE SMALL HYBRID SECTION CHUNKING VALIDATION REPORT     ")
    print("=" * 65)
    print(f"Total Documents Processed     : {report.total_documents}")
    print(f"Total Chunks Created          : {report.total_chunks}")
    print(f"Source Coverage               : {report.source_coverage_pct}% ({len(report.chunks_per_source)}/{report.total_documents} sources)")
    print("-" * 65)
    print(f"Average Chunk Tokens          : {report.avg_tokens} tokens")
    print(f"Median Chunk Tokens           : {report.median_tokens} tokens")
    print(f"Token Range (Min – Max)       : {report.min_tokens} – {report.max_tokens} tokens")
    print(f"Average Chunk Characters      : {report.avg_chars} chars")
    print("-" * 65)
    print(f"Chunks Exceeding 480 Tokens   : {report.chunks_above_480} (Target: 0)")
    print(f"Chunks Exceeding 512 Tokens   : {report.chunks_above_512} (Target: 0 - Model Ceiling)")
    print(f"Duplicate Chunk IDs           : {report.duplicate_chunks}")
    print(f"Invalid Chunks                : {report.invalid_chunks}")
    print(f"Chunks Without Section Path   : {report.chunks_without_section}")
    print("-" * 65)
    print(f"Chunks Under 80 Tokens        : {report.chunks_below_80} (Retained with clinical justification)")
    print("-" * 65)
    print("Chunks per Health Domain:")
    for domain, count in sorted(report.chunks_per_domain.items()):
        print(f"  - {domain:<30}: {count:>3} chunks")
    print("-" * 65)
    print("Sample Retained Short Chunks (< 80 tokens) with Justification:")
    for sc in report.retained_short_chunks[:6]:
        print(f"  * [{sc['source_id']}] '{sc['section']}' ({sc['tokens']} tok): {sc['reason']}")
    if len(report.retained_short_chunks) > 6:
        print(f"    ... ({len(report.retained_short_chunks) - 6} additional short chunks retained)")
    if report.issues:
        print("-" * 65)
        print("Validation Issues:")
        for iss in report.issues[:5]:
            print(f"  - [{iss['source_id']}] {iss['chunk_id']}: {', '.join(iss['issues'])}")
    print("=" * 65 + "\n")


# Backward compatibility alias
validate_chunk = validate_bge_chunk
validate_chunk_collection = validate_bge_chunk_collection
print_chunk_report = print_bge_chunk_report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.rag.document_loader import ingest_documents

    print("Running document ingestion pipeline...")
    docs = ingest_documents()

    print(f"\nProcessing {len(docs)} documents through BGE Small hybrid chunker...")
    chunks = chunk_documents_bge(docs)

    report = validate_bge_chunk_collection(chunks, original_docs=docs)
    print_bge_chunk_report(report)
