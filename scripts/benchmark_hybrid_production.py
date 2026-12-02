"""
Reproducible Memory & Latency Benchmark Script for Production Retrieval Modes (Phase 2.5 - Step 3.1).

Measures:
  1. Cold-start RSS (immediately after FastAPI app import, before retriever initialization)
  2. Retriever initialization time (lazy singleton load)
  3. Post-init RSS and Peak RSS (Windows peak_wset / Linux VmHWM, kept strictly platform-labeled)
  4. Warm `retrieve_and_gate()` latency over 24 clinical + OOD queries (mean, median, P95 ms)
  5. Single-turn and Multi-turn (shared conversation_id) `/chat` latency
     (mocked LLM by default, or `--live-chat` with GROQ_API_KEY, always reported separately)

NOTE: Local Windows WorkingSetSize / peak_wset CANNOT establish Render Linux container
memory compliance (512 MB limit). Profile on the target Linux container directly.

Usage:
  python scripts/benchmark_hybrid_production.py --mode hybrid
  python scripts/benchmark_hybrid_production.py --mode legacy
  python scripts/benchmark_hybrid_production.py --mode hybrid --live-chat
"""

import argparse
import os
import statistics
import sys
import time
from typing import Dict, List
from unittest.mock import patch

# Mirror src/main.py threading bounds prior to ML imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import psutil

# 24 benchmark queries (18 clinical across domains + 6 OOD) for reliable P95 latency estimation
BENCHMARK_QUERIES: List[str] = [
    "What are the common symptoms of asthma?",
    "How is hypertension diagnosed according to WHO?",
    "How is chronic hepatitis B transmitted?",
    "What HbA1c level indicates diabetes?",
    "What causes MDR-TB drug resistance?",
    "How is GERD treated and prevented?",
    "What are warning signs of a heart attack?",
    "What is the difference between chronic kidney disease and acute kidney injury?",
    "How does stroke present clinically and what is the FAST assessment?",
    "What are the primary risk factors for COPD?",
    "How is community-acquired pneumonia diagnosed?",
    "What is the updated terminology for fatty liver disease?",
    "What are common symptoms of iron deficiency anemia?",
    "How is osteoporosis diagnosed using bone mineral density?",
    "What distinguishes rheumatoid arthritis from osteoarthritis?",
    "How is dengue fever transmitted and what are warning signs?",
    "What triggers migraine headaches and how are they managed?",
    "What are warning signs of peptic ulcer disease?",
    "What is the difference between async coroutines and threads in Python?",
    "How do central banks conduct open market operations?",
    "What causes turbocharger lag in internal combustion engines?",
    "How does an OLED display panel differ from mini-LED?",
    "What is the offside rule in association football?",
    "How do you temper dark chocolate for pastry work?",
]

# Multi-turn sequences reusing a single conversation_id per conversation
MULTI_TURN_CONVERSATIONS: List[List[str]] = [
    [
        "What are the common symptoms of asthma?",
        "What about children?",
        "What are common triggers?",
        "How does GERD relate to asthma triggers?",
    ],
    [
        "How is hypertension diagnosed according to WHO?",
        "What blood pressure thresholds are used?",
        "How can lifestyle modifications help?",
        "What about chronic kidney disease risk?",
    ],
]


def _get_rss_mb(proc: psutil.Process) -> float:
    return proc.memory_info().rss / (1024 * 1024)


def _get_peak_rss_info(proc: psutil.Process, tracked_max_mb: float) -> Dict[str, object]:
    """
    Returns peak RSS labeled clearly with OS-specific semantics:
      - Windows: PeakWorkingSetSize (`peak_wset`)
      - Linux: `/proc/self/status` `VmHWM`
    """
    info = proc.memory_info()
    if sys.platform == "win32":
        peak_wset = getattr(info, "peak_wset", None)
        val = max(tracked_max_mb, peak_wset / (1024 * 1024)) if peak_wset is not None else tracked_max_mb
        return {"metric_label": "Windows WorkingSetSize / peak_wset (non-Linux)", "peak_mb": val}

    linux_hwm = tracked_max_mb
    if os.path.exists("/proc/self/status"):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        kb = int(line.split()[1])
                        linux_hwm = max(linux_hwm, kb / 1024.0)
                        break
        except Exception:
            pass
    return {"metric_label": "Linux VmRSS / VmHWM", "peak_mb": linux_hwm}


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def run_benchmark(mode: str, live_chat: bool = False) -> Dict[str, object]:
    os.environ["RAG_RETRIEVAL_MODE"] = mode
    proc = psutil.Process(os.getpid())

    # 1. Import FastAPI app before retriever initialization -> Cold-start RSS
    import src.main as main_mod
    import src.rag.chain as chain_mod
    import src.agent.graph as graph_mod

    cold_start_rss_mb = _get_rss_mb(proc)
    tracked_peak_mb = cold_start_rss_mb

    # 2. Initialize selected backend singleton
    t_init_0 = time.perf_counter()
    if mode == "hybrid":
        chain_mod.get_hybrid_retriever()
        chain_mod.get_evidence_gate()
    else:
        from src.rag.vector_store import get_vector_store
        get_vector_store()
    retriever_init_s = time.perf_counter() - t_init_0

    post_init_rss_mb = _get_rss_mb(proc)
    tracked_peak_mb = max(tracked_peak_mb, post_init_rss_mb)

    # 3. Warm-up retrieval calls (excluded from steady-state stats)
    for warmup_q in BENCHMARK_QUERIES[:2]:
        chain_mod.retrieve_and_gate(warmup_q)
        tracked_peak_mb = max(tracked_peak_mb, _get_rss_mb(proc))

    # 4. Warm isolated retrieve_and_gate() timings (N >= 20)
    retrieval_latencies_ms: List[float] = []
    for query in BENCHMARK_QUERIES:
        t0 = time.perf_counter()
        chain_mod.retrieve_and_gate(query)
        retrieval_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        tracked_peak_mb = max(tracked_peak_mb, _get_rss_mb(proc))

    # 5. End-to-end single-turn & multi-turn /chat timings
    from fastapi.testclient import TestClient
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    client = TestClient(main_mod.app)
    single_turn_latencies_ms: List[float] = []
    multi_turn_latencies_ms: List[float] = []

    def _run_chat_batches():
        for idx, query in enumerate(BENCHMARK_QUERIES):
            t0 = time.perf_counter()
            resp = client.post("/chat", json={"message": query, "conversation_id": f"bench-single-{idx}"})
            resp.raise_for_status()
            single_turn_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for conv_idx, turns in enumerate(MULTI_TURN_CONVERSATIONS):
            conv_id = f"bench-multi-{conv_idx}"
            for turn_query in turns:
                t0 = time.perf_counter()
                resp = client.post("/chat", json={"message": turn_query, "conversation_id": conv_id})
                resp.raise_for_status()
                multi_turn_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    if live_chat:
        _run_chat_batches()
    else:
        def _mock_graph_router_or_reform(prompt_val):
            prompt_text = str(prompt_val)
            if "clinical routing assistant" in prompt_text.lower():
                return AIMessage(content="general-info")
            return AIMessage(content="What are common clinical guideline recommendations for asthma and hypertension?")

        fake_graph_llm = RunnableLambda(_mock_graph_router_or_reform)
        fake_chain_llm = RunnableLambda(lambda _in: AIMessage(content="Clinical guideline summary."))
        with (
            patch.object(graph_mod, "llm", fake_graph_llm),
            patch.object(chain_mod, "llm", fake_chain_llm),
        ):
            _run_chat_batches()

    tracked_peak_mb = max(tracked_peak_mb, _get_rss_mb(proc))
    peak_info = _get_peak_rss_info(proc, tracked_peak_mb)

    return {
        "mode": mode,
        "platform": sys.platform,
        "rss_metric_label": peak_info["metric_label"],
        "live_chat": live_chat,
        "retrieval_query_count": len(BENCHMARK_QUERIES),
        "multi_turn_call_count": len(multi_turn_latencies_ms),
        "cold_start_rss_mb": round(cold_start_rss_mb, 2),
        "post_init_rss_mb": round(post_init_rss_mb, 2),
        "peak_rss_mb": round(float(peak_info["peak_mb"]), 2),
        "retriever_init_seconds": round(retriever_init_s, 3),
        "warm_retrieval_mean_ms": round(statistics.mean(retrieval_latencies_ms), 2),
        "warm_retrieval_median_ms": round(statistics.median(retrieval_latencies_ms), 2),
        "warm_retrieval_p95_ms": round(_percentile(retrieval_latencies_ms, 95), 2),
        "single_chat_mean_ms": round(statistics.mean(single_turn_latencies_ms), 2),
        "single_chat_median_ms": round(statistics.median(single_turn_latencies_ms), 2),
        "single_chat_p95_ms": round(_percentile(single_turn_latencies_ms, 95), 2),
        "multi_chat_mean_ms": round(statistics.mean(multi_turn_latencies_ms), 2),
        "multi_chat_median_ms": round(statistics.median(multi_turn_latencies_ms), 2),
        "multi_chat_p95_ms": round(_percentile(multi_turn_latencies_ms, 95), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark legacy vs hybrid production retrieval lifecycle.")
    parser.add_argument("--mode", choices=("legacy", "hybrid"), default="hybrid")
    parser.add_argument("--live-chat", action="store_true", help="Call live Groq LLM instead of mocked LLM.")
    args = parser.parse_args()

    res = run_benchmark(mode=args.mode, live_chat=args.live_chat)
    sep = "=" * 84
    print(f"\n{sep}")
    print(f"  PRODUCTION LIFECYCLE BENCHMARK ({res['mode'].upper()} | platform={res['platform']})")
    print(sep)
    print(f"Memory Metric Semantics         : {res['rss_metric_label']}")
    print(f"Cold-start RSS (app imported)   : {res['cold_start_rss_mb']} MB")
    print(f"Post-init RSS                   : {res['post_init_rss_mb']} MB")
    print(f"Peak RSS / High-Water Mark      : {res['peak_rss_mb']} MB")
    print(f"Retriever Initialization Time   : {res['retriever_init_seconds']} s")
    print(
        f"Warm Retrieval ({res['retrieval_query_count']}q, ms)      : mean={res['warm_retrieval_mean_ms']}, "
        f"median={res['warm_retrieval_median_ms']}, p95={res['warm_retrieval_p95_ms']}"
    )
    chat_kind = "LIVE GROQ" if res["live_chat"] else "MOCKED LLM"
    print(
        f"/chat Single-Turn ({chat_kind}, {res['retrieval_query_count']}q, ms): "
        f"mean={res['single_chat_mean_ms']}, median={res['single_chat_median_ms']}, p95={res['single_chat_p95_ms']}"
    )
    print(
        f"/chat Multi-Turn  ({chat_kind}, {res['multi_turn_call_count']}q, ms): "
        f"mean={res['multi_chat_mean_ms']}, median={res['multi_chat_median_ms']}, p95={res['multi_chat_p95_ms']}"
    )
    print(
        "\nIMPORTANT: Local Windows RSS cannot establish Render Linux container memory usage\n"
        "(512 MB cap). Run on the target Linux container with single worker & OMP_NUM_THREADS=1\n"
        "and inspect container cgroup peak memory alongside VmHWM before enabling hybrid mode."
    )
    print(sep + "\n")


if __name__ == "__main__":
    main()
