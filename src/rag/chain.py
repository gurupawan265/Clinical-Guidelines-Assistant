"""
Basic retrieval-augmented generation (RAG) chain.
"""
import os
import re
import threading
import time
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_groq import ChatGroq

from src.config import (
    BackendInitializationError,
    BackendRetrievalError,
    get_rag_retrieval_mode,
)

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.1,
    max_tokens=512,
)

# 2. Define the strict prompt template with instructions for citations
PROMPT_TEMPLATE = """<|im_start|>system
You are a clinical guidelines assistant. 
Your primary task is to answer the user's question based strictly on the provided Context.

RULES:
1. Use ONLY the provided Context. Do not rely on your general knowledge.
2. If the Context does not contain enough information to fully answer the question, say "I don't know".
3. Never fabricate or hallucinate medical facts, treatments, or statistics.
4. Be concise and direct. Do not get cut off.
5. If the Context is completely irrelevant, you MUST output exactly "I don't know." and nothing else.
<|im_end|>
<|im_start|>user
Context:
{context}

Question:
{question}<|im_end|>
<|im_start|>assistant
"""

prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

# 3. Retrieval Gate Component
RELEVANCE_THRESHOLD = 1.2  # L2 distance: lower is better.
DISCLAIMER = "\n\n**Medical information disclaimer:** This response is for general informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment."

HYBRID_RETRIEVAL_TOP_K = 5

_hybrid_retriever: Optional[Any] = None
_evidence_gate: Optional[Any] = None
_hybrid_init_lock = threading.RLock()
_torch_configured = False
_torch_config_lock = threading.Lock()


def _ensure_torch_runtime_bounds() -> None:
    """Applies PyTorch single-thread CPU limits before loading any PyTorch embedding model."""
    global _torch_configured
    if _torch_configured:
        return
    from src.config import get_bge_backend

    if get_bge_backend() == "onnx":
        _torch_configured = True
        return
    with _torch_config_lock:
        if _torch_configured:
            return
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.set_grad_enabled(False)
        _torch_configured = True


def get_hybrid_retriever():
    """Returns the cached, thread-safe HybridRRFRetriever singleton for hybrid mode."""
    global _hybrid_retriever
    if _hybrid_retriever is None:
        with _hybrid_init_lock:
            if _hybrid_retriever is None:
                _ensure_torch_runtime_bounds()
                from src.rag.hybrid_retriever import HybridRRFRetriever

                print("[RAG] Initializing HybridRRFRetriever (BGE + BM25)...")
                t0 = time.time()
                try:
                    _hybrid_retriever = HybridRRFRetriever.from_existing_indexes()
                except Exception as e:
                    raise BackendInitializationError(
                        f"Failed to initialize HybridRRFRetriever: {e}"
                    ) from e
                print(f"[RAG] HybridRRFRetriever initialized in {time.time() - t0:.2f} seconds")
    return _hybrid_retriever


def get_evidence_gate():
    """Returns the cached, thread-safe EvidenceGate singleton for hybrid mode."""
    global _evidence_gate
    if _evidence_gate is None:
        with _hybrid_init_lock:
            if _evidence_gate is None:
                from src.rag.evidence_gate import EvidenceGate

                try:
                    _evidence_gate = EvidenceGate()
                except Exception as e:
                    raise BackendInitializationError(
                        f"Failed to initialize EvidenceGate: {e}"
                    ) from e
    return _evidence_gate


def format_docs_for_context(docs) -> str:
    """
    Formats retrieved LangChain Documents with numbered source and section headers
    so the LLM can distinguish chunk boundaries and attribute statements cleanly.
    """
    if not docs:
        return ""

    formatted_chunks = []
    for idx, doc in enumerate(docs, start=1):
        raw_meta = getattr(doc, "metadata", None)
        meta = raw_meta if isinstance(raw_meta, dict) else {}

        title = str(meta.get("title") or "").strip() or str(meta.get("topic") or "").strip() or "Clinical Guideline"
        publisher = str(meta.get("publisher") or "").strip() or str(meta.get("source_name") or "").strip()
        section = str(meta.get("section_path") or "").strip() or str(meta.get("section_title") or "").strip()

        header = f"[Source {idx}] {title} ({publisher})" if publisher else f"[Source {idx}] {title}"
        if section:
            header = f"{header} | Section: {section}"

        content = (getattr(doc, "page_content", None) or "").strip()
        formatted_chunks.append(f"{header}\n{content}" if content else header)

    return "\n\n---\n\n".join(formatted_chunks)


def _retrieve_and_gate_legacy(query: str) -> dict:
    """
    Legacy MiniLM similarity search with L2 relevance threshold.
    Preserves existing baseline behavior unchanged.
    """
    from src.rag.vector_store import get_vector_store

    t_open_start = time.time()
    try:
        vectorstore = get_vector_store()
    except Exception as e:
        raise BackendInitializationError(
            f"Failed to initialize legacy vector store: {e}"
        ) from e
    t_open_end = time.time()
    print(f"[RAG] Vectorstore retrieved/opened in {t_open_end - t_open_start:.2f} seconds")

    t_ret_start = time.time()
    try:
        docs_and_scores = vectorstore.similarity_search_with_score(query, k=4)
    except Exception as e:
        raise BackendRetrievalError(
            f"Legacy vector store retrieval failed: {e}"
        ) from e
    t_ret_end = time.time()
    print(f"[RAG] Retrieval completed in {t_ret_end - t_ret_start:.2f} seconds")

    print(f"\n[Gate] Scores for '{query}':")
    for doc, score in docs_and_scores:
        print(f"  -> Score: {score:.4f} | {doc.page_content[:40].replace(chr(10), ' ')}...")

    best_score = docs_and_scores[0][1] if docs_and_scores else float('inf')
    if best_score > RELEVANCE_THRESHOLD:
        print(f"[Gate] Best score {best_score:.4f} exceeds threshold {RELEVANCE_THRESHOLD}. Rejecting.")
        return {"context": "GATE_REJECTED", "docs": []}

    legacy_docs = [doc for doc, _ in docs_and_scores]
    return {"context": format_docs_for_context(legacy_docs), "docs": legacy_docs}


def _retrieve_and_gate_hybrid(query: str) -> dict:
    """
    Hybrid RRF retrieval (BGE Dense + BM25 Sparse) followed by calibrated EvidenceGate.
    Only documents from `accepted_candidates` reach generation and source extraction.
    """
    t_open_start = time.time()
    retriever = get_hybrid_retriever()
    gate = get_evidence_gate()
    t_open_end = time.time()
    print(f"[RAG] Hybrid retriever retrieved/ready in {t_open_end - t_open_start:.2f} seconds")

    t_ret_start = time.time()
    try:
        candidates = retriever.retrieve(query, top_k=HYBRID_RETRIEVAL_TOP_K)
    except Exception as e:
        raise BackendRetrievalError(
            f"Hybrid retrieval failed: {e}"
        ) from e
    gate_result = gate.evaluate(query, candidates)
    t_ret_end = time.time()
    print(f"[RAG] Hybrid retrieval + gate completed in {t_ret_end - t_ret_start:.2f} seconds")

    sig = gate_result.signals
    print(
        f"\n[Gate:hybrid] Query='{query}' accepted={gate_result.accepted} "
        f"reason={gate_result.reason} max_dense={sig.get('max_dense_similarity')} "
        f"max_bm25={sig.get('max_bm25_score')} accepted={len(gate_result.accepted_candidates)} "
        f"rejected={len(gate_result.rejected_candidates)} malformed={sig.get('malformed_candidates')}"
    )

    if not gate_result.accepted or not gate_result.accepted_candidates:
        print(f"[Gate:hybrid] Rejecting query ({gate_result.reason}).")
        return {"context": "GATE_REJECTED", "docs": []}

    accepted_docs = [cand["document"] for cand in gate_result.accepted_candidates]
    return {"context": format_docs_for_context(accepted_docs), "docs": accepted_docs}


def retrieve_and_gate(query: str) -> dict:
    """
    Dispatches retrieval and evidence gating based on `RAG_RETRIEVAL_MODE` (`legacy` | `hybrid`).
    Defaults to `legacy`; rejects invalid values with `ValueError`.
    """
    mode = get_rag_retrieval_mode()
    if mode == "hybrid":
        return _retrieve_and_gate_hybrid(query)
    return _retrieve_and_gate_legacy(query)

_STRICT_DOSAGE_RE = re.compile(r"\d+\.?\d*\s*(?:mg|mcg|ml|units|iu)\b", re.IGNORECASE)
_GRAM_AMOUNT_RE = re.compile(r"\d+\.?\d*\s*g\b", re.IGNORECASE)
_PERSONALIZED_DIRECTIVE_RE = re.compile(
    r"\b(?:you should take|your treatment plan|I recommend that you|prescribe)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?:(?<!\d)\.(?!\d)|[!?;\n])+")
_MEDICATION_GRAM_CONTEXT_RE = re.compile(
    r"(?:"
    r"\b(?:medication|medicine|medicines|drug|drugs|antibiotic|antibiotics|paracetamol|acetaminophen|"
    r"ibuprofen|amoxicillin|metformin|insulin|aspirin|statin|statins|steroid|steroids|inhaler|"
    r"bronchodilator|tablet|tablets|pill|pills|capsule|capsules|cream|ointment|gel|lotion|"
    r"suppository|syrup|suspension|powder|vial|injection|dose|doses|dosage|dosing|prescribed|"
    r"prescription|regimen|oral|orally|topical|intravenous|iv)\b"
    r"|\b(?:take|taking|administer|inject|apply|swallow|infuse|give|use)\s+"
    r"(?:up\s+to\s+|about\s+|at\s+least\s+)?\d+\.?\d*\s*g\b"
    r")",
    re.IGNORECASE,
)
_DIETARY_GRAM_CONTEXT_RE = re.compile(
    r"\b(?:salt|sodium|sugars?|free\s+sugars?|added\s+sugars?|saturated\s+fats?|trans\s+fats?|"
    r"total\s+fats?|dietary\s+fats?|fats?|fib(?:er|re)|dietary\s+fib(?:er|re)|carbohydrates?|"
    r"carbs|protein|fruits?|vegetables?|whole\s+grains?|diet|dietary|nutrition|nutritional|"
    r"eating|foods?|calorie|calories|kcal|teaspoons?)\b",
    re.IGNORECASE,
)
_GUARDRAIL_BLOCK_MESSAGE = (
    "This response has been blocked because it contains specific medication dosages "
    "or personalized treatment recommendations, which this assistant is not authorized to provide."
)


def _is_safe_dietary_gram_sentence(sentence: str) -> bool:
    """
    Allows gram mentions ('<number> g') ONLY when clearly inside dietary/nutrition
    guidance with no medication or dosing terms in the same sentence. Fail-closed otherwise.
    """
    if _MEDICATION_GRAM_CONTEXT_RE.search(sentence):
        return False
    return bool(_DIETARY_GRAM_CONTEXT_RE.search(sentence))


def output_guardrail(text: str) -> str:
    if _STRICT_DOSAGE_RE.search(text) or _PERSONALIZED_DIRECTIVE_RE.search(text):
        return _GUARDRAIL_BLOCK_MESSAGE

    if _GRAM_AMOUNT_RE.search(text):
        for sentence in _SENTENCE_SPLIT_RE.split(text):
            if _GRAM_AMOUNT_RE.search(sentence) and not _is_safe_dietary_gram_sentence(sentence):
                return _GUARDRAIL_BLOCK_MESSAGE

    return text

def _infer_publisher_from_url(url: str) -> str:
    lowered = (url or "").lower()
    if "who.int" in lowered:
        return "World Health Organization (WHO)"
    if "medlineplus.gov" in lowered:
        return "MedlinePlus (NIH)"
    if "niddk.nih.gov" in lowered:
        return "NIDDK (NIH)"
    return ""


def _build_chunk_excerpt(text: str, max_chars: int = 260) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    truncated = cleaned[: max_chars - 3].rsplit(" ", 1)[0].strip()
    return f"{truncated or cleaned[: max_chars - 3]}..."


def extract_sources_list(docs) -> list:
    if not docs:
        return []
    sources_dict = {}
    for doc in docs:
        meta = getattr(doc, "metadata", None)
        meta = meta if isinstance(meta, dict) else {}
        title = meta.get("title", meta.get("topic", "Unknown Source"))
        url = meta.get("url", "")
        section_path = str(meta.get("section_path") or meta.get("section_title") or "").strip()
        publisher = str(meta.get("publisher") or meta.get("source_name") or "").strip()
        if not publisher and url:
            publisher = _infer_publisher_from_url(url)
        excerpt = _build_chunk_excerpt(getattr(doc, "page_content", "") or "")

        # Use URL as key to deduplicate
        key = url if url else title
        if key not in sources_dict:
            sources_dict[key] = {
                "title": title,
                "url": url,
                "section_path": section_path,
                "publisher": publisher,
                "excerpt": excerpt,
            }

    return list(sources_dict.values())

def conditional_generate(inputs: dict) -> dict:
    """
    Checks if the gate rejected the query. If so, returns fallback.
    Otherwise, formats the prompt, calls the LLM, checks output guardrails, and adds disclaimer + sources.
    Returns a dictionary with 'response' and 'sources' list.
    """
    query = inputs["question"]
    retrieval = retrieve_and_gate(query)
    
    if retrieval["context"] == "GATE_REJECTED":
        return {
            "response": "I don't have enough relevant information in my clinical guideline sources to answer that reliably. Please consult a qualified healthcare professional for guidance specific to your situation.",
            "sources": []
        }
    
    prompt_val = prompt.invoke({"context": retrieval["context"], "question": query})
    t_groq_start = time.time()
    raw_response = llm.invoke(prompt_val).content
    t_groq_end = time.time()
    print(f"[RAG] Groq generation completed in {t_groq_end - t_groq_start:.2f} seconds")
    
    safe_response = output_guardrail(raw_response).strip()
    
    if "blocked because it contains specific medication dosages" in safe_response:
        return {
            "response": safe_response,
            "sources": []
        }
        
    if not safe_response or "i don't know" in safe_response.lower():
        return {
            "response": "I don't have enough relevant information in my clinical guideline sources to answer that reliably. Please consult a qualified healthcare professional for guidance specific to your situation.",
            "sources": []
        }
    
    final_response = safe_response + DISCLAIMER
    return {
        "response": final_response,
        "sources": extract_sources_list(retrieval["docs"])
    }

def get_rag_chain():
    """
    Builds the simple chain with a relevance gate.
    """
    rag_chain = (
        {"question": RunnablePassthrough()}
        | RunnableLambda(conditional_generate)
    )
    return rag_chain
