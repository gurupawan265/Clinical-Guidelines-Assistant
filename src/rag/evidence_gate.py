"""
Evidence Quality Gate for Hybrid RRF Retrieval (Phase 2.5 - Step 2.1).

Evaluates whether candidates returned by `HybridRRFRetriever` provide sufficient
semantic or grounded lexical evidence to justify LLM generation, without
treating ordinal `rrf_score` values or uncalibrated `bm25_score > 0` matches
as relevance confidence.

Design Principles:
- Separates BGE cosine similarity (`dense_similarity`), raw BM25 lexical score
  (`bm25_score`), and ordinal fusion rank (`rrf_score`).
- Never thresholds `rrf_score`.
- Performs candidate-level evidence filtering in both semantic and lexical
  branches so weak-dense, zero-BM25, and incidental-BM25 siblings are moved
  to `rejected_candidates` while preserving original Hybrid RRF order.
- Uses dedicated deterministic clinical grounding tokenization that preserves
  identifiers (`B`, `C`, `HbA1c`, `eGFR`, `MDR-TB`, `Vitamin A`, `Hepatitis A`),
  treats hyphenated compounds as single query terms, and prevents generic list
  numbering from satisfying lexical grounding.
- Represents malformed candidates strictly in `signals["malformed_candidates"]`
  and `signals["malformed_reasons"]` (never placing corrupted or non-dict items
  into `accepted_candidates` or `rejected_candidates`), and never lets one
  malformed entry reject valid siblings.
- Preserves input candidates without mutating dictionaries or rankings.
"""

import logging
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from src.config import (
    EVIDENCE_GATE_BM25_LEXICAL_FLOOR,
    EVIDENCE_GATE_DENSE_MIN_SIMILARITY,
    EVIDENCE_GATE_MIN_MEANINGFUL_RATIO,
    EVIDENCE_GATE_MIN_MEANINGFUL_TOKENS,
)

logger = logging.getLogger("evidence_gate")

# Grammatical / interrogative stopwords excluded when measuring meaningful query term overlap.
# Note: bare 'a' is excluded as an indefinite article EXCEPT when paired with a known
# clinical entity prefix below (e.g., 'Vitamin A', 'Hepatitis A', 'Influenza A').
# Single letters 'b' and 'c' are intentionally NOT excluded so 'Hepatitis B/C' and
# 'Vitamin B/C' remain distinguishable.
_NON_CLINICAL_STOPWORDS: FrozenSet[str] = frozenset({
    "a", "about", "across", "after", "all", "also", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "between", "both",
    "but", "by", "can", "could", "did", "do", "does", "doing", "done", "during",
    "each", "either", "for", "from", "had", "has", "have", "having", "he",
    "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "like", "may", "me", "might", "more", "most", "much",
    "must", "my", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "out", "over", "own", "same", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "you", "your",
})

# Prefixes where a following standalone 'a' is clinically meaningful rather than an article.
_LETTER_A_CLINICAL_PREFIXES: FrozenSet[str] = frozenset({
    "vitamin", "hepatitis", "influenza", "hemophilia", "haemophilia", "group",
    "factor", "type", "class",
})

# Dedicated grounding pattern: keeps hyphenated terms ('mdr-tb', 'covid-19'),
# ratio values ('140/90'), and decimal values ('6.5') as single unified tokens.
_GROUNDING_TOKEN_PATTERN = re.compile(r"\b[a-z0-9]+(?:[./_-][a-z0-9]+)*\b")

# Gate decision reason codes
REASON_NO_CANDIDATES = "NO_CANDIDATES"
REASON_MALFORMED_METADATA = "MALFORMED_METADATA"
REASON_STRONG_SEMANTIC = "ACCEPTED_STRONG_SEMANTIC_EVIDENCE"
REASON_STRONG_LEXICAL = "ACCEPTED_STRONG_LEXICAL_EVIDENCE"
REASON_REJECTED_ZERO_OR_INCIDENTAL_BM25 = "REJECTED_ZERO_OR_INCIDENTAL_BM25"
REASON_REJECTED_LOW_EVIDENCE = "REJECTED_INSUFFICIENT_EVIDENCE"


@dataclass(frozen=True)
class EvidenceGateResult:
    """
    Structured decision returned by `EvidenceGate.evaluate()`.

    Note on malformed candidates:
    Malformed items (non-dict entries, invalid scores, missing text) are never placed
    in `accepted_candidates` or `rejected_candidates`; they are tracked exclusively in
    `signals["malformed_candidates"]` and `signals["malformed_reasons"]`.
    """
    accepted: bool
    reason: str
    accepted_candidates: List[Dict[str, Any]]
    rejected_candidates: List[Dict[str, Any]]
    signals: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _validate_finite_float(name: str, value: Any, minimum: Optional[float] = None) -> float:
    """Validates threshold parameters, rejecting booleans, NaN, and infinity."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"'{name}' must be a float or int, got {type(value).__name__} ({value!r})")
    if not math.isfinite(value):
        raise ValueError(f"'{name}' must be finite, got {value}")
    fval = float(value)
    if minimum is not None and fval < minimum:
        raise ValueError(f"'{name}' must be >= {minimum}, got {fval}")
    return fval


def _validate_positive_int(name: str, value: Any) -> int:
    """Validates strictly positive integer parameters, explicitly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"'{name}' must be an int, got {type(value).__name__} ({value!r})")
    if value <= 0:
        raise ValueError(f"'{name}' must be > 0, got {value}")
    return value


def _parse_optional_finite_number(value: Any) -> Tuple[Optional[float], bool]:
    """
    Safely parses an optional score/similarity field from candidate metadata.
    Returns `(parsed_float_or_None, is_malformed)`.
    """
    if value is None:
        return None, False
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, True
    if not math.isfinite(value):
        return None, True
    return float(value), False


def _is_bare_integer(token: str) -> bool:
    """Returns True for standalone digit strings (e.g. list numbers '1', '2', '3')."""
    return token.isdigit()


def _has_alpha(token: str) -> bool:
    """Returns True when token contains at least one ASCII letter."""
    return any("a" <= ch <= "z" for ch in token)


def _tokenize_grounding_units(text: str) -> List[str]:
    """
    Deterministic clinical grounding tokenizer (independent of BM25 index tokenizer).

    Invariants:
    - Lowercases text and extracts word-boundary tokens preserving hyphens ('mdr-tb'),
      slashes ('140/90'), and decimals ('6.5') as single unified tokens (never expanding
      one hyphenated compound into multiple independent counts).
    - Collapses clinical '<prefix> a' phrases (e.g. 'Vitamin A' -> 'vitamin_a',
      'Hepatitis A' -> 'hepatitis_a') into a single clinical entity token so bare
      indefinite article 'a' cannot match unrelated text while 'Vitamin A' / 'Hepatitis A'
      are preserved intact.
    - Preserves single clinical letters ('b', 'c') and alphanumeric abbreviations ('hba1c', 'egfr').
    - Excludes grammatical stopwords and standalone bare integers ('1', '2', '3', ...)
      so list numbering cannot inflate lexical grounding matches.

    Known Ambiguity:
    - Lowercasing removes uppercase clues for 'A' outside recognized prefixes;
      standalone uppercase 'A' not preceded by a known clinical prefix is still
      treated as an indefinite article to avoid matching ~86% of corpus chunks.
    """
    if not isinstance(text, str):
        return []
    clean = text.lower().strip()
    if not clean:
        return []

    raw_tokens = _GROUNDING_TOKEN_PATTERN.findall(clean)
    units: List[str] = []
    idx = 0
    while idx < len(raw_tokens):
        tok = raw_tokens[idx]

        # Collapse recognized clinical '<prefix> a' bigram (e.g. 'vitamin a', 'hepatitis a')
        if (
            tok in _LETTER_A_CLINICAL_PREFIXES
            and idx + 1 < len(raw_tokens)
            and raw_tokens[idx + 1] == "a"
        ):
            units.append(f"{tok}_a")
            idx += 2
            continue

        # Skip grammatical stopwords and standalone bare integers (e.g. list numbers '1', '2')
        if tok in _NON_CLINICAL_STOPWORDS or _is_bare_integer(tok):
            idx += 1
            continue

        units.append(tok)
        idx += 1

    return units


def extract_meaningful_query_tokens(query: str) -> List[str]:
    """
    Extracts deduplicated meaningful clinical grounding tokens from a query.
    Preserves order of first appearance.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    units = _tokenize_grounding_units(query)
    seen = set()
    meaningful: List[str] = []
    for tok in units:
        if tok not in seen:
            seen.add(tok)
            meaningful.append(tok)
    return meaningful


def _extract_candidate_text(candidate: Dict[str, Any]) -> Optional[str]:
    """Safely extracts page_content string from a candidate's Document."""
    doc = candidate.get("document")
    if doc is not None:
        content = getattr(doc, "page_content", None)
        if isinstance(content, str) and content.strip():
            return content
    return None


class EvidenceGate:
    """
    Evaluates retrieval evidence from Hybrid RRF candidates using independent
    dense semantic and grounded lexical signals.
    """

    def __init__(
        self,
        dense_min_similarity: float = EVIDENCE_GATE_DENSE_MIN_SIMILARITY,
        bm25_lexical_floor: float = EVIDENCE_GATE_BM25_LEXICAL_FLOOR,
        min_meaningful_tokens: int = EVIDENCE_GATE_MIN_MEANINGFUL_TOKENS,
        min_meaningful_ratio: float = EVIDENCE_GATE_MIN_MEANINGFUL_RATIO,
    ):
        self.dense_min_similarity = _validate_finite_float(
            "dense_min_similarity", dense_min_similarity, minimum=-1.0
        )
        if self.dense_min_similarity > 1.0:
            raise ValueError(f"'dense_min_similarity' must be <= 1.0, got {self.dense_min_similarity}")
        self.bm25_lexical_floor = _validate_finite_float(
            "bm25_lexical_floor", bm25_lexical_floor, minimum=0.0
        )
        self.min_meaningful_tokens = _validate_positive_int(
            "min_meaningful_tokens", min_meaningful_tokens
        )
        self.min_meaningful_ratio = _validate_finite_float(
            "min_meaningful_ratio", min_meaningful_ratio, minimum=0.0
        )
        if self.min_meaningful_ratio > 1.0:
            raise ValueError(f"'min_meaningful_ratio' must be <= 1.0, got {self.min_meaningful_ratio}")

    def _inspect_candidate(
        self,
        index: int,
        candidate: Any,
        meaningful_query_tokens: List[str],
    ) -> Dict[str, Any]:
        """Inspects one candidate without mutating it, returning signal diagnostics."""
        if not isinstance(candidate, dict):
            return {"valid": False, "malformed": True, "malformed_reason": f"Candidate[{index}]: not a dict"}

        chunk_id = candidate.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            return {"valid": False, "malformed": True, "malformed_reason": f"Candidate[{index}]: missing or empty chunk_id"}

        content = _extract_candidate_text(candidate)
        if content is None:
            return {"valid": False, "malformed": True, "malformed_reason": f"Candidate[{index}] ({chunk_id}): missing or empty document text"}

        dense_sim, dense_malformed = _parse_optional_finite_number(candidate.get("dense_similarity"))
        bm25_score, bm25_malformed = _parse_optional_finite_number(candidate.get("bm25_score"))
        rrf_score, rrf_malformed = _parse_optional_finite_number(candidate.get("rrf_score"))

        if dense_malformed or bm25_malformed or rrf_malformed:
            return {"valid": False, "malformed": True, "malformed_reason": f"Candidate[{index}] ({chunk_id}): non-finite or boolean score"}

        # Require at least one underlying retrieval signal (dense_similarity or bm25_score)
        if dense_sim is None and bm25_score is None:
            return {"valid": False, "malformed": True, "malformed_reason": f"Candidate[{index}] ({chunk_id}): both dense_similarity and bm25_score are None"}

        doc_tokens = set(_tokenize_grounding_units(content))
        matched_tokens = [tok for tok in meaningful_query_tokens if tok in doc_tokens]
        match_count = len(matched_tokens)
        alpha_match_count = sum(1 for tok in matched_tokens if _has_alpha(tok))
        match_ratio = (
            match_count / len(meaningful_query_tokens) if meaningful_query_tokens else 0.0
        )

        strong_semantic = dense_sim is not None and dense_sim >= self.dense_min_similarity
        strong_lexical = (
            bm25_score is not None
            and bm25_score > 0.0
            and bm25_score >= self.bm25_lexical_floor
            and alpha_match_count >= 1
            and match_count >= self.min_meaningful_tokens
            and match_ratio >= self.min_meaningful_ratio
        )
        zero_bm25 = bm25_score is not None and bm25_score <= 0.0
        incidental_bm25 = bm25_score is not None and bm25_score > 0.0 and not strong_lexical

        return {
            "valid": True,
            "malformed": False,
            "candidate": candidate,
            "chunk_id": chunk_id,
            "dense_similarity": dense_sim,
            "bm25_score": bm25_score,
            "rrf_score": rrf_score,
            "matched_meaningful_tokens": matched_tokens,
            "meaningful_match_count": match_count,
            "alpha_match_count": alpha_match_count,
            "meaningful_match_ratio": round(match_ratio, 4),
            "strong_semantic": strong_semantic,
            "strong_lexical": strong_lexical,
            "zero_bm25": zero_bm25,
            "incidental_bm25": incidental_bm25,
            "dense_only": dense_sim is not None and bm25_score is None,
            "bm25_only": dense_sim is None and bm25_score is not None,
        }

    def evaluate(self, query: str, candidates: Optional[List[Dict[str, Any]]]) -> EvidenceGateResult:
        """
        Deterministically evaluates retrieved candidates and returns an `EvidenceGateResult`.

        Args:
            query: Search query string evaluated against candidate chunks.
            candidates: Ordered list of candidate dicts from `HybridRRFRetriever.retrieve()`.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if candidates is None or not isinstance(candidates, list) or len(candidates) == 0:
            return EvidenceGateResult(
                accepted=False,
                reason=REASON_NO_CANDIDATES,
                accepted_candidates=[],
                rejected_candidates=[],
                signals={
                    "total_candidates": 0,
                    "valid_candidates": 0,
                    "malformed_candidates": 0,
                    "malformed_reasons": [],
                    "meaningful_query_tokens": extract_meaningful_query_tokens(query),
                    "max_dense_similarity": None,
                    "max_bm25_score": None,
                    "max_meaningful_match_count": 0,
                    "max_meaningful_match_ratio": 0.0,
                    "dense_bm25_disagreement": False,
                    "zero_bm25_candidate_count": 0,
                    "incidental_bm25_candidate_count": 0,
                },
            )

        meaningful_tokens = extract_meaningful_query_tokens(query)
        inspected = [self._inspect_candidate(idx, c, meaningful_tokens) for idx, c in enumerate(candidates)]
        valid_items = [x for x in inspected if x["valid"]]
        malformed_reasons = [x["malformed_reason"] for x in inspected if x["malformed"]]
        malformed_count = len(malformed_reasons)

        if not valid_items:
            return EvidenceGateResult(
                accepted=False,
                reason=REASON_MALFORMED_METADATA,
                accepted_candidates=[],
                rejected_candidates=[],
                signals={
                    "total_candidates": len(candidates),
                    "valid_candidates": 0,
                    "malformed_candidates": malformed_count,
                    "malformed_reasons": malformed_reasons,
                    "meaningful_query_tokens": meaningful_tokens,
                    "max_dense_similarity": None,
                    "max_bm25_score": None,
                    "max_meaningful_match_count": 0,
                    "max_meaningful_match_ratio": 0.0,
                    "dense_bm25_disagreement": False,
                    "zero_bm25_candidate_count": 0,
                    "incidental_bm25_candidate_count": 0,
                },
            )

        dense_vals = [x["dense_similarity"] for x in valid_items if x["dense_similarity"] is not None]
        bm25_vals = [x["bm25_score"] for x in valid_items if x["bm25_score"] is not None]
        max_dense = max(dense_vals) if dense_vals else None
        max_bm25 = max(bm25_vals) if bm25_vals else None
        max_match_cnt = max(x["meaningful_match_count"] for x in valid_items)
        max_match_ratio = max(x["meaningful_match_ratio"] for x in valid_items)

        zero_bm25_count = sum(1 for x in valid_items if x["zero_bm25"])
        incidental_bm25_count = sum(1 for x in valid_items if x["incidental_bm25"])
        has_dense_only = any(x["dense_only"] for x in valid_items)
        has_bm25_only = any(x["bm25_only"] for x in valid_items)
        has_disagreement = has_dense_only or has_bm25_only

        strong_semantic_items = [x for x in valid_items if x["strong_semantic"]]
        strong_lexical_items = [x for x in valid_items if x["strong_lexical"]]

        base_signals = {
            "total_candidates": len(candidates),
            "valid_candidates": len(valid_items),
            "malformed_candidates": malformed_count,
            "malformed_reasons": malformed_reasons,
            "meaningful_query_tokens": meaningful_tokens,
            "max_dense_similarity": max_dense,
            "max_bm25_score": max_bm25,
            "max_meaningful_match_count": max_match_cnt,
            "max_meaningful_match_ratio": max_match_ratio,
            "dense_bm25_disagreement": has_disagreement,
            "zero_bm25_candidate_count": zero_bm25_count,
            "incidental_bm25_candidate_count": incidental_bm25_count,
        }

        if strong_semantic_items:
            # Candidate-level filtering: keep ONLY candidates individually satisfying strong_semantic or strong_lexical
            kept = [x["candidate"] for x in valid_items if (x["strong_semantic"] or x["strong_lexical"])]
            dropped = [x["candidate"] for x in valid_items if not (x["strong_semantic"] or x["strong_lexical"])]
            return EvidenceGateResult(
                accepted=True,
                reason=REASON_STRONG_SEMANTIC,
                accepted_candidates=kept,
                rejected_candidates=dropped,
                signals=base_signals,
            )

        if strong_lexical_items:
            kept = [x["candidate"] for x in valid_items if x["strong_lexical"]]
            dropped = [x["candidate"] for x in valid_items if not x["strong_lexical"]]
            return EvidenceGateResult(
                accepted=True,
                reason=REASON_STRONG_LEXICAL,
                accepted_candidates=kept,
                rejected_candidates=dropped,
                signals=base_signals,
            )

        # Neither strong semantic nor grounded lexical evidence is present
        all_candidates = [x["candidate"] for x in valid_items]
        reason = (
            REASON_REJECTED_ZERO_OR_INCIDENTAL_BM25
            if (zero_bm25_count > 0 or incidental_bm25_count > 0)
            else REASON_REJECTED_LOW_EVIDENCE
        )
        return EvidenceGateResult(
            accepted=False,
            reason=reason,
            accepted_candidates=[],
            rejected_candidates=all_candidates,
            signals=base_signals,
        )
