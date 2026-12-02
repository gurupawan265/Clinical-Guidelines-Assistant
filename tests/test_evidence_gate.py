"""
Focused Pytest Suite for Evidence Quality Gate (Phase 2.5 - Step 2).

Covers:
1. Zero BM25 score handling
2. Incidental positive BM25 scores (common-word overlap rejected)
3. Empty BM25 results
4. Dense-only relevant evidence
5. BM25-only candidates (grounded lexical acceptance vs insufficient lexical rejection)
6. Dense/BM25 disagreement (disjoint OOD rejected vs strong-dense accepted)
7. No retrieved candidates
8. OOD rejection behavior
9. Deterministic gate decisions
10. Missing or malformed retrieval metadata
11. Input preservation & parameter validation
"""

import copy
import os
import sys
import pytest
from langchain_core.documents import Document

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rag.evidence_gate import (
    EvidenceGate,
    REASON_MALFORMED_METADATA,
    REASON_NO_CANDIDATES,
    REASON_REJECTED_LOW_EVIDENCE,
    REASON_REJECTED_ZERO_OR_INCIDENTAL_BM25,
    REASON_STRONG_LEXICAL,
    REASON_STRONG_SEMANTIC,
    extract_meaningful_query_tokens,
)


def _make_cand(
    chunk_id: str,
    content: str,
    dense_sim=None,
    bm25_score=None,
    rrf_score: float = 0.02,
    dense_rank=None,
    bm25_rank=None,
    source_id: str = "who_hypertension",
):
    return {
        "rank": 1,
        "chunk_id": chunk_id,
        "rrf_score": rrf_score,
        "dense_rank": dense_rank,
        "bm25_rank": bm25_rank,
        "dense_similarity": dense_sim,
        "bm25_score": bm25_score,
        "document": Document(page_content=content, metadata={"chunk_id": chunk_id, "source_id": source_id}),
    }


def test_no_candidates_rejected():
    """Empty candidate list or None must be cleanly rejected with NO_CANDIDATES."""
    gate = EvidenceGate()
    res_empty = gate.evaluate("What causes asthma?", [])
    res_none = gate.evaluate("What causes asthma?", None)

    assert res_empty.accepted is False
    assert res_empty.reason == REASON_NO_CANDIDATES
    assert res_empty.accepted_candidates == []
    assert res_none.accepted is False
    assert res_none.reason == REASON_NO_CANDIDATES


def test_zero_bm25_score_rejected_without_strong_dense():
    """Zero BM25 scores (e.g. lexicographic fillers) with weak or missing dense evidence are rejected."""
    gate = EvidenceGate()
    candidates = [
        _make_cand("c_zero_only", "Hypertension is high blood pressure.", dense_sim=None, bm25_score=0.0, bm25_rank=1),
        _make_cand("c_zero_weak_dense", "Asthma affects the lungs.", dense_sim=0.45, bm25_score=0.0, dense_rank=1, bm25_rank=2),
    ]
    res = gate.evaluate("completely unrelated tokens xyz", candidates)

    assert res.accepted is False
    assert res.reason == REASON_REJECTED_ZERO_OR_INCIDENTAL_BM25
    assert res.accepted_candidates == []
    assert res.signals["zero_bm25_candidate_count"] == 2


def test_zero_bm25_filler_dropped_when_strong_dense_present():
    """When strong dense evidence passes, pure zero-score BM25-only fillers are excluded from accepted_candidates."""
    gate = EvidenceGate()
    strong_doc = _make_cand(
        "c_strong",
        "Hypertension is diagnosed at systolic >=140 mmHg or diastolic >=90 mmHg.",
        dense_sim=0.76,
        bm25_score=0.0,
        dense_rank=1,
        bm25_rank=10,
    )
    zero_filler = _make_cand(
        "c_zero_filler",
        "Coronary artery disease overview.",
        dense_sim=None,
        bm25_score=0.0,
        bm25_rank=1,
    )
    res = gate.evaluate("high blood pressure threshold", [zero_filler, strong_doc])

    assert res.accepted is True
    assert res.reason == REASON_STRONG_SEMANTIC
    assert [c["chunk_id"] for c in res.accepted_candidates] == ["c_strong"]
    assert [c["chunk_id"] for c in res.rejected_candidates] == ["c_zero_filler"]


def test_incidental_positive_bm25_common_words_rejected():
    """Positive BM25 score driven by common grammatical words and weak dense similarity is rejected."""
    gate = EvidenceGate()
    # Mirrors real OOD pattern like irr_15 / irr_09: positive BM25 (~17-19), common words only, dense < 0.56
    candidates = [
        _make_cand(
            "who_cardio_007",
            "What is the difference between open operations in central health systems and market plans?",
            dense_sim=0.5185,
            bm25_score=18.9459,
            rrf_score=0.032266,  # High RRF score must NOT fool the gate!
            dense_rank=1,
            bm25_rank=1,
            source_id="who_cardiovascular",
        )
    ]
    res = gate.evaluate(
        "What is the difference between open market operations and reserve requirements in central banking?",
        candidates,
    )

    assert res.accepted is False
    assert res.reason == REASON_REJECTED_ZERO_OR_INCIDENTAL_BM25
    assert res.accepted_candidates == []


def test_empty_bm25_results_handled_via_dense():
    """When BM25 returns nothing (bm25_score=None), strong semantic accepts and weak semantic rejects."""
    gate = EvidenceGate()
    strong_dense = _make_cand(
        "c_dense_good",
        "Steatotic liver disease was formerly known as fatty liver disease.",
        dense_sim=0.78,
        bm25_score=None,
        dense_rank=1,
    )
    weak_dense = _make_cand(
        "c_dense_weak",
        "General dietary tips.",
        dense_sim=0.49,
        bm25_score=None,
        dense_rank=1,
    )

    ok_res = gate.evaluate("updated term for fatty liver disease", [strong_dense])
    bad_res = gate.evaluate("python async coroutines vs threads", [weak_dense])

    assert ok_res.accepted is True
    assert ok_res.reason == REASON_STRONG_SEMANTIC
    assert len(ok_res.accepted_candidates) == 1

    assert bad_res.accepted is False
    assert bad_res.reason == REASON_REJECTED_LOW_EVIDENCE
    assert bad_res.accepted_candidates == []


def test_dense_only_relevant_evidence_accepted():
    """Strong dense similarity accepts synonymous queries even with zero BM25 overlap."""
    gate = EvidenceGate()
    cand = _make_cand(
        "niddk_gerd_000",
        "Gastroesophageal reflux disease causes repeated heartburn and acid regurgitation.",
        dense_sim=0.6983,
        bm25_score=None,
        dense_rank=1,
        source_id="niddk_gerd",
    )
    res = gate.evaluate("How does severe pyrosis affect the esophagus?", [cand])

    assert res.accepted is True
    assert res.reason == REASON_STRONG_SEMANTIC
    assert res.signals["dense_bm25_disagreement"] is True


def test_bm25_only_candidates_accepted_only_with_grounded_terms():
    """
    BM25-only candidate is accepted ONLY when BM25 score meets lexical floor AND
    meaningful non-stopword query terms genuinely match inside the chunk.
    """
    gate = EvidenceGate()

    # Accepted BM25-only case: exact drug/disease terminology with >= 2 meaningful tokens & high ratio
    grounded_bm25 = _make_cand(
        "who_tb_005",
        "MDR-TB is caused by bacteria resistant to rifampicin and isoniazid.",
        dense_sim=None,
        bm25_score=34.5,
        bm25_rank=1,
        source_id="who_tuberculosis",
    )
    res_accept = gate.evaluate("MDR-TB rifampicin isoniazid resistance", [grounded_bm25])
    assert res_accept.accepted is True
    assert res_accept.reason == REASON_STRONG_LEXICAL
    assert len(res_accept.accepted_candidates) == 1

    # Rejected BM25-only case 1: High score inflated by repetition of only 1 non-stopword token
    single_term_bm25 = _make_cand(
        "who_hep_c",
        "Hepatitis C Hepatitis C Hepatitis C virus information.",
        dense_sim=None,
        bm25_score=28.0,
        bm25_rank=1,
    )
    res_rej_single = gate.evaluate("recursive binary search tree in modern C++", [single_term_bm25])
    assert res_rej_single.accepted is False
    assert res_rej_single.reason == REASON_REJECTED_ZERO_OR_INCIDENTAL_BM25

    # Rejected BM25-only case 2: Below lexical floor despite overlapping terms
    low_bm25 = _make_cand(
        "who_cardio",
        "Heart disease prevention and diet.",
        dense_sim=None,
        bm25_score=12.0,
        bm25_rank=1,
    )
    res_rej_low = gate.evaluate("heart disease prevention diet", [low_bm25])
    assert res_rej_low.accepted is False


def test_dense_bm25_disagreement_and_ood_rejection():
    """
    Verifies irr_02-style disjoint pool OOD rejection vs valid clinical disagreement acceptance.
    """
    gate = EvidenceGate()

    # Disjoint OOD (irr_02 pattern): Dense top-1=0.5544 (bm25=None), BM25 top-1=11.09 (dense=None)
    ood_cands = [
        _make_cand("who_covid19_007", "COVID-19 pandemic preparedness guidance.", dense_sim=0.5544, bm25_score=None, rrf_score=0.016393, dense_rank=1),
        _make_cand("who_dengue_006", "Dengue risk factors and urbanization.", dense_sim=None, bm25_score=11.0934, rrf_score=0.016393, bm25_rank=1),
    ]
    ood_res = gate.evaluate("What is the difference between asynchronous coroutines and threads in Python?", ood_cands)
    assert ood_res.accepted is False
    assert ood_res.signals["dense_bm25_disagreement"] is True

    # Valid clinical disagreement: Dense Rank 1 strong (0.78), BM25 Rank 1 missed dense pool (14.2)
    clin_cands = [
        _make_cand("medline_ha_001", "Heart attack warning signs include chest pain.", dense_sim=0.78, bm25_score=None, dense_rank=1),
        _make_cand("who_cardio_002", "Cardiovascular attack risk factors.", dense_sim=None, bm25_score=14.2, bm25_rank=1),
    ]
    clin_res = gate.evaluate("What are warning signs of a heart attack?", clin_cands)
    assert clin_res.accepted is True
    assert clin_res.reason == REASON_STRONG_SEMANTIC
    assert clin_res.signals["dense_bm25_disagreement"] is True


def test_deterministic_gate_decisions():
    """Repeated evaluations on identical inputs return bit-for-bit identical decisions and signals."""
    gate = EvidenceGate()
    cands = [
        _make_cand("c1", "Hypertension blood pressure 140/90 mmHg diagnosis.", dense_sim=0.75, bm25_score=31.2, dense_rank=1, bm25_rank=1),
        _make_cand("c2", "High blood pressure risk factors.", dense_sim=0.66, bm25_score=19.1, dense_rank=2, bm25_rank=2),
    ]
    first = gate.evaluate("What blood pressure diagnoses hypertension?", cands)
    for _ in range(5):
        nxt = gate.evaluate("What blood pressure diagnoses hypertension?", cands)
        assert nxt.accepted == first.accepted
        assert nxt.reason == first.reason
        assert [c["chunk_id"] for c in nxt.accepted_candidates] == [c["chunk_id"] for c in first.accepted_candidates]
        assert nxt.signals == first.signals


def test_malformed_and_missing_metadata_rejected_cleanly():
    """Non-dict candidates, NaN/inf/bool scores, and missing Documents reject safely without crashing."""
    gate = EvidenceGate()

    malformed_cases = [
        ["not_a_dict"],
        [{"chunk_id": "", "dense_similarity": 0.9, "document": Document(page_content="text")}],
        [{"chunk_id": "c1", "dense_similarity": float("nan"), "bm25_score": 10.0, "document": Document(page_content="text")}],
        [{"chunk_id": "c1", "dense_similarity": True, "bm25_score": None, "document": Document(page_content="text")}],
        [{"chunk_id": "c1", "dense_similarity": None, "bm25_score": float("inf"), "document": Document(page_content="text")}],
        [{"chunk_id": "c1", "dense_similarity": 0.85, "bm25_score": 25.0, "document": None}],
        [{"chunk_id": "c1", "dense_similarity": None, "bm25_score": None, "document": Document(page_content="text")}],
    ]

    for bad_list in malformed_cases:
        res = gate.evaluate("valid clinical query", bad_list)
        assert res.accepted is False
        assert res.reason == REASON_MALFORMED_METADATA
        assert res.signals["malformed_candidates"] >= 1


def test_stopword_extraction_preserves_clinical_letters_and_thresholds():
    """Grammatical stopwords are removed while clinical single letters ('b', 'c') and numbers stay intact."""
    toks = extract_meaningful_query_tokens("How is chronic hepatitis B and hepatitis C diagnosed with HbA1c 6.5?")
    assert "how" not in toks
    assert "is" not in toks
    assert "and" not in toks
    assert "b" in toks
    assert "c" in toks
    assert "hba1c" in toks
    assert "6.5" in toks
    assert "6" not in toks
    assert "5" not in toks


def test_candidate_level_filtering_rejects_weak_incidental_and_zero_siblings_in_order():
    """
    When strong_semantic passes, ONLY candidates with strong_semantic or strong_lexical
    remain in accepted_candidates; weak-dense, incidental-BM25, and zero-BM25 siblings
    move to rejected_candidates while preserving original Hybrid RRF order.
    """
    gate = EvidenceGate()
    c_weak_dense = _make_cand(
        "c_weak_dense",
        "Unrelated digestive wellness guide.",
        dense_sim=0.52,
        bm25_score=None,
        dense_rank=3,
    )
    c_strong_sem_1 = _make_cand(
        "c_strong_sem_1",
        "Hypertension is diagnosed at >=140/90 mmHg.",
        dense_sim=0.77,
        bm25_score=14.0,
        dense_rank=1,
        bm25_rank=4,
    )
    c_incidental_bm25 = _make_cand(
        "c_incidental_bm25",
        "General guidance for clinic operations.",
        dense_sim=0.48,
        bm25_score=18.5,
        dense_rank=5,
        bm25_rank=2,
    )
    c_zero_bm25 = _make_cand(
        "c_zero_bm25",
        "TB transmission overview.",
        dense_sim=None,
        bm25_score=0.0,
        bm25_rank=10,
    )
    c_strong_lex_2 = _make_cand(
        "c_strong_lex_2",
        "Hypertension blood pressure diagnosis and management.",
        dense_sim=None,
        bm25_score=26.4,
        bm25_rank=1,
    )

    candidates = [c_weak_dense, c_strong_sem_1, c_incidental_bm25, c_zero_bm25, c_strong_lex_2]
    res = gate.evaluate("hypertension blood pressure diagnosis", candidates)

    assert res.accepted is True
    assert res.reason == REASON_STRONG_SEMANTIC
    assert [c["chunk_id"] for c in res.accepted_candidates] == ["c_strong_sem_1", "c_strong_lex_2"]
    assert [c["chunk_id"] for c in res.rejected_candidates] == [
        "c_weak_dense",
        "c_incidental_bm25",
        "c_zero_bm25",
    ]


def test_lexical_rescue_rejects_unqualified_siblings_and_preserves_order():
    """
    In lexical-rescue mode, only candidates individually passing bm25_lexical_floor +
    meaningful term grounding are accepted; unqualified siblings move to rejected_candidates
    in original Hybrid RRF order.
    """
    gate = EvidenceGate()
    c_below_floor = _make_cand(
        "c_below_floor",
        "MDR-TB rifampicin resistance surveillance.",
        dense_sim=0.40,
        bm25_score=16.0,
        dense_rank=2,
        bm25_rank=3,
    )
    c_lex_pass_1 = _make_cand(
        "c_lex_pass_1",
        "MDR-TB resistance to rifampicin and isoniazid requires second-line regimens.",
        dense_sim=None,
        bm25_score=31.0,
        bm25_rank=1,
    )
    c_ungrounded_high_bm25 = _make_cand(
        "c_ungrounded_high_bm25",
        "Rifampicin rifampicin rifampicin dosing table.",
        dense_sim=None,
        bm25_score=29.0,
        bm25_rank=2,
    )
    c_lex_pass_2 = _make_cand(
        "c_lex_pass_2",
        "Rifampicin resistance confirms MDR-TB management pathway.",
        dense_sim=0.51,
        bm25_score=24.5,
        dense_rank=1,
        bm25_rank=4,
    )

    candidates = [c_below_floor, c_lex_pass_1, c_ungrounded_high_bm25, c_lex_pass_2]
    res = gate.evaluate("MDR-TB rifampicin resistance", candidates)

    assert res.accepted is True
    assert res.reason == REASON_STRONG_LEXICAL
    assert [c["chunk_id"] for c in res.accepted_candidates] == ["c_lex_pass_1", "c_lex_pass_2"]
    assert [c["chunk_id"] for c in res.rejected_candidates] == [
        "c_below_floor",
        "c_ungrounded_high_bm25",
    ]


def test_malformed_sibling_tracked_exclusively_in_signals_while_valid_accepted():
    """
    Malformed siblings are excluded from accepted_candidates and rejected_candidates,
    tracked strictly in signals['malformed_candidates'] and signals['malformed_reasons'],
    and never cause valid siblings to be rejected.
    """
    gate = EvidenceGate()
    c_bad_type = "corrupt_entry"
    c_bad_nan = {
        "chunk_id": "c_bad_nan",
        "dense_similarity": float("nan"),
        "bm25_score": 15.0,
        "document": Document(page_content="Corrupt NaN score."),
    }
    c_valid_strong = _make_cand(
        "c_valid_strong",
        "Hypertension systolic >=140 mmHg diagnosis.",
        dense_sim=0.79,
        bm25_score=21.0,
        dense_rank=1,
        bm25_rank=1,
    )
    c_valid_weak = _make_cand(
        "c_valid_weak",
        "Unrelated nutrition article.",
        dense_sim=0.45,
        bm25_score=None,
        dense_rank=2,
    )

    res = gate.evaluate(
        "hypertension diagnosis",
        [c_bad_type, c_valid_strong, c_bad_nan, c_valid_weak],
    )

    assert res.accepted is True
    assert res.reason == REASON_STRONG_SEMANTIC
    assert [c["chunk_id"] for c in res.accepted_candidates] == ["c_valid_strong"]
    assert [c["chunk_id"] for c in res.rejected_candidates] == ["c_valid_weak"]
    assert res.signals["malformed_candidates"] == 2
    assert res.signals["malformed_reasons"] == [
        "Candidate[0]: not a dict",
        "Candidate[2] (c_bad_nan): non-finite or boolean score",
    ]


def test_input_immutability_guaranteed():
    """Gate evaluation must not mutate input list order or candidate dictionaries."""
    gate = EvidenceGate()
    candidates = [
        _make_cand("c1", "Hypertension guidelines.", dense_sim=0.75, bm25_score=22.0, dense_rank=1, bm25_rank=1),
        _make_cand("c2", "Asthma notes.", dense_sim=0.40, bm25_score=0.0, dense_rank=2, bm25_rank=2),
    ]
    snapshot = copy.deepcopy(candidates)

    res = gate.evaluate("hypertension guidelines", candidates)

    assert res.accepted is True
    assert candidates == snapshot
    assert [c["chunk_id"] for c in res.accepted_candidates] == ["c1"]
    assert [c["chunk_id"] for c in res.rejected_candidates] == ["c2"]
    assert res.accepted_candidates[0] == snapshot[0]
    assert res.rejected_candidates[0] == snapshot[1]


def test_clinical_tokenization_vitamin_a_hepatitis_a_and_abbreviations():
    """
    Clinical entities 'Vitamin A' and 'Hepatitis A' collapse into entity tokens, bare article 'a'
    is dropped, and clinical abbreviations B, C, HbA1c, eGFR, MDR-TB stay intact.
    """
    vit_toks = extract_meaningful_query_tokens("Vitamin A deficiency vs Hepatitis A prevention")
    assert "vitamin_a" in vit_toks
    assert "hepatitis_a" in vit_toks
    assert "a" not in vit_toks

    article_toks = extract_meaningful_query_tokens("A stroke is a sudden condition")
    assert "a" not in article_toks
    assert article_toks == ["stroke", "sudden", "condition"]

    abbr_toks = extract_meaningful_query_tokens("Hepatitis B, Hepatitis C, HbA1c, eGFR, MDR-TB")
    assert abbr_toks == ["hepatitis", "b", "c", "hba1c", "egfr", "mdr-tb"]

    # Verify lexical grounding distinguishes Vitamin A vs unrelated article 'a'
    gate = EvidenceGate()
    unrelated = _make_cand(
        "c_unrelated",
        "A clinic has a doctor with a deficiency in staffing.",
        dense_sim=None,
        bm25_score=25.0,
        bm25_rank=1,
    )
    res_rej = gate.evaluate("Vitamin A deficiency", [unrelated])
    assert res_rej.accepted is False
    assert res_rej.accepted_candidates == []

    related = _make_cand(
        "c_related",
        "Vitamin A deficiency increases risk of severe measles complications.",
        dense_sim=None,
        bm25_score=28.0,
        bm25_rank=1,
    )
    res_acc = gate.evaluate("Vitamin A deficiency", [related, unrelated])
    assert res_acc.accepted is True
    assert res_acc.reason == REASON_STRONG_LEXICAL
    assert [c["chunk_id"] for c in res_acc.accepted_candidates] == ["c_related"]
    assert [c["chunk_id"] for c in res_acc.rejected_candidates] == ["c_unrelated"]


def test_single_hyphenated_compound_cannot_satisfy_min_two_tokens():
    """A single hyphenated compound ('MDR-TB') counts as 1 token and cannot satisfy min_meaningful_tokens=2."""
    toks = extract_meaningful_query_tokens("What is MDR-TB?")
    assert toks == ["mdr-tb"]

    gate = EvidenceGate()
    cand = _make_cand(
        "who_tb_001",
        "MDR-TB MDR-TB MDR-TB treatment guideline.",
        dense_sim=None,
        bm25_score=32.0,
        bm25_rank=1,
    )
    res = gate.evaluate("What is MDR-TB?", [cand])
    assert res.accepted is False
    assert res.reason == REASON_REJECTED_ZERO_OR_INCIDENTAL_BM25
    assert res.accepted_candidates == []
    assert [c["chunk_id"] for c in res.rejected_candidates] == ["who_tb_001"]


def test_generic_list_numbering_and_stopwords_rejected():
    """Generic list numbering (1., 2., 3.) and stopword-only queries cannot satisfy lexical grounding."""
    assert extract_meaningful_query_tokens("1. 2. 3. 10.") == []
    assert extract_meaningful_query_tokens("What is the and or of?") == []

    gate = EvidenceGate()
    numbered_cand = _make_cand(
        "c_numbered",
        "1. First step 2. Second step 3. Third step for diabetes.",
        dense_sim=None,
        bm25_score=26.0,
        bm25_rank=1,
    )
    res_numbers = gate.evaluate("1. 2. 3. diabetes hypertension", [numbered_cand])
    assert res_numbers.accepted is False
    assert res_numbers.accepted_candidates == []
    assert [c["chunk_id"] for c in res_numbers.rejected_candidates] == ["c_numbered"]

    res_stopwords = gate.evaluate("What is the and of in?", [numbered_cand])
    assert res_stopwords.accepted is False
    assert res_stopwords.reason == REASON_REJECTED_ZERO_OR_INCIDENTAL_BM25
    assert res_stopwords.accepted_candidates == []
    assert [c["chunk_id"] for c in res_stopwords.rejected_candidates] == ["c_numbered"]


def test_input_and_parameter_validation():
    """Gate constructor and evaluate() validate query and numeric parameters strictly."""
    with pytest.raises(TypeError):
        EvidenceGate(dense_min_similarity=True)
    with pytest.raises(ValueError):
        EvidenceGate(dense_min_similarity=float("nan"))
    with pytest.raises(ValueError):
        EvidenceGate(dense_min_similarity=1.5)
    with pytest.raises(TypeError):
        EvidenceGate(min_meaningful_tokens=True)
    with pytest.raises(ValueError):
        EvidenceGate(min_meaningful_tokens=0)

    gate = EvidenceGate()
    with pytest.raises(ValueError, match="non-empty string"):
        gate.evaluate("   ", [])
    with pytest.raises(ValueError, match="non-empty string"):
        gate.evaluate(None, [])
