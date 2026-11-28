"""Measure whether parallelism helps on THIS machine (results differ by CPU/RAM/Ollama settings).

    python scripts/benchmark_concurrency.py                 # retrieval batches (deterministic mode)
    python scripts/benchmark_concurrency.py --llm qwen3:4b  # also concurrent Ollama calls

Uses the current library (load the sample documents first). Prints mean wall times only;
nothing is written to the database except normal research runs.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import get_settings  # noqa: E402
from app.models.schemas import ResearchRequest  # noqa: E402
from app.services import llm, research  # noqa: E402

QUERY = "Compare Northwind, Aurora and Cobalt financial performance, risks and strategy"


def research_stage_seconds(rid: str) -> float:
    ts = [datetime.fromisoformat(e["ts"]) for e in research.events(rid) if e["agent"].startswith("researcher:")]
    return (max(ts) - min(ts)).total_seconds() if ts else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batches", default="1,4,9")
    ap.add_argument("--llm", default=None, help="Ollama model to test concurrent calls with")
    a = ap.parse_args()
    s = get_settings()
    research.run_sync(ResearchRequest(query=QUERY, mode="deterministic"), origin="evaluation")   # warm-up
    for b in (int(x) for x in a.batches.split(",")):
        s.max_parallel_researchers = b
        vals = [research_stage_seconds(research.run_sync(ResearchRequest(query=QUERY, mode="deterministic"),
                                                         origin="evaluation")) for _ in range(a.repeats)]
        print(f"retrieval batch size {b}: research stage mean {statistics.mean(vals):.2f}s  {['%.2f' % v for v in vals]}")
    if a.llm:
        p = llm.OllamaProvider(a.llm, "", s.llm_base_url, 600, 64, num_ctx=4096, temperature=0.0, think=False)
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
        ask = lambda q: p.complete_json('Return JSON {"answer": <short>}.', q, None, schema=schema)  # noqa: E731
        ask("warm up")
        for n in (1, 2, 4):
            s.max_concurrent_llm_calls = n
            t0 = time.perf_counter()
            th = [threading.Thread(target=ask, args=(f"Name one risk a logistics company faces ({i})",)) for i in range(4)]
            [t.start() for t in th]
            [t.join() for t in th]
            print(f"MAX_CONCURRENT_LLM_CALLS={n}: 4 calls in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
