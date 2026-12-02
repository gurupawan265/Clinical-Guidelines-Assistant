"""
Subprocess Import-Isolation & Backend Lifecycle Tests (Phase 2.5 - Step 3.1).

Verifies in fresh Python interpreter processes:
1. Importing `src.main` does not import backend modules or instantiate MiniLM/BGE.
2. Importing `src.rag.chain` does not import backend modules or instantiate MiniLM/BGE.
3. Executing Hybrid mode (`RAG_RETRIEVAL_MODE=hybrid`) does not import or initialize legacy MiniLM.
4. Executing Legacy mode (`RAG_RETRIEVAL_MODE=legacy`) does not import or initialize BGE or BM25.
"""

import json
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_isolated(code: str, env_overrides=None) -> dict:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    last_line = proc.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


def test_importing_src_main_does_not_load_models_or_backend_modules():
    code = """
import json, sys
import src.main  # noqa: F401
import src.rag.chain as c
print(json.dumps({
    "vector_store_imported": "src.rag.vector_store" in sys.modules,
    "hybrid_imported": "src.rag.hybrid_retriever" in sys.modules,
    "bge_imported": "src.rag.bge_embeddings" in sys.modules,
    "bm25_imported": "src.rag.bm25_retriever" in sys.modules,
    "hybrid_singleton": c._hybrid_retriever is not None,
    "gate_singleton": c._evidence_gate is not None,
}))
"""
    state = _run_isolated(code)
    assert state == {
        "vector_store_imported": False,
        "hybrid_imported": False,
        "bge_imported": False,
        "bm25_imported": False,
        "hybrid_singleton": False,
        "gate_singleton": False,
    }


def test_importing_src_rag_chain_does_not_load_models_or_backend_modules():
    code = """
import json, sys
import src.rag.chain as c
print(json.dumps({
    "vector_store_imported": "src.rag.vector_store" in sys.modules,
    "hybrid_imported": "src.rag.hybrid_retriever" in sys.modules,
    "bge_imported": "src.rag.bge_embeddings" in sys.modules,
    "bm25_imported": "src.rag.bm25_retriever" in sys.modules,
    "hybrid_singleton": c._hybrid_retriever is not None,
    "gate_singleton": c._evidence_gate is not None,
}))
"""
    state = _run_isolated(code)
    assert state == {
        "vector_store_imported": False,
        "hybrid_imported": False,
        "bge_imported": False,
        "bm25_imported": False,
        "hybrid_singleton": False,
        "gate_singleton": False,
    }


def test_hybrid_mode_never_imports_or_initializes_legacy_minilm():
    code = """
import json, sys
import src.rag.chain as c
res = c.retrieve_and_gate("What are common symptoms of asthma?")
import src.rag.bge_embeddings as bge
print(json.dumps({
    "docs_count": len(res["docs"]),
    "vector_store_imported": "src.rag.vector_store" in sys.modules,
    "bge_initialized": bge._bge_model_instance is not None,
    "hybrid_initialized": c._hybrid_retriever is not None,
    "gate_initialized": c._evidence_gate is not None,
}))
"""
    state = _run_isolated(code, env_overrides={"RAG_RETRIEVAL_MODE": "hybrid"})
    assert state["docs_count"] >= 1
    assert state["vector_store_imported"] is False
    assert state["bge_initialized"] is True
    assert state["hybrid_initialized"] is True
    assert state["gate_initialized"] is True


def test_legacy_mode_never_imports_or_initializes_bge_or_bm25():
    code = """
import json, sys
import src.rag.chain as c
res = c.retrieve_and_gate("What are common symptoms of asthma?")
import src.rag.vector_store as vs
print(json.dumps({
    "docs_count": len(res["docs"]),
    "hybrid_imported": "src.rag.hybrid_retriever" in sys.modules,
    "bge_imported": "src.rag.bge_embeddings" in sys.modules,
    "bm25_imported": "src.rag.bm25_retriever" in sys.modules,
    "minilm_initialized": vs._embeddings_model is not None,
    "vectorstore_initialized": vs._vectorstore is not None,
    "hybrid_singleton": c._hybrid_retriever is not None,
}))
"""
    state = _run_isolated(code, env_overrides={"RAG_RETRIEVAL_MODE": "legacy"})
    assert state["docs_count"] >= 1
    assert state["hybrid_imported"] is False
    assert state["bge_imported"] is False
    assert state["bm25_imported"] is False
    assert state["minilm_initialized"] is True
    assert state["vectorstore_initialized"] is True
    assert state["hybrid_singleton"] is False
