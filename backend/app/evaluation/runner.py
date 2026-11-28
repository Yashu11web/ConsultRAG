"""Evaluation lab: compares retrieval strategies and the full multi-agent pipeline
on a labelled question set. Every number is measured on the current library.

Gold labels are (document file name, page) pairs, so they survive re-chunking.

Metrics and where they come from
  recall_at_k        share of gold pages found in the top-K passages            (gold labels)
  mrr                1 / rank of the first gold passage, averaged                (gold labels)
  latency_ms         wall-clock time of retrieval (or of the whole run)          (measured)
  citation_accuracy  share of report claims citing ≥1 gold page                  (gold labels; pipeline only)
  gold_fact_accuracy share of hand-labelled answer facts the report states correctly   (INDEPENDENT; pipeline only)
  verifier_pass_rate share of claims the system's own verifier accepted          (SELF-CHECK; pipeline only)
  tokens             LLM tokens actually used (0 in extractive mode)             (provider usage; pipeline only)

The verifier pass rate is the system grading itself against the passages it retrieved;
it can be 100% while the answer is incomplete or answers a different question. Only
gold_fact_accuracy compares the final report with independently written answers.
"""
from __future__ import annotations

import json
import statistics
import time
import uuid
from app.config import PROJECT_DIR
from app.database import db
from app.models.schemas import ResearchRequest
from app.retrieval.hybrid import retrieve

DATASET_DIR = PROJECT_DIR / "evaluation" / "datasets"
RESULTS_DIR = PROJECT_DIR / "evaluation" / "results"
STRATEGIES = ["dense", "bm25", "hybrid", "hybrid_rerank"]


def list_datasets() -> list[str]:
    return sorted(p.name for p in DATASET_DIR.glob("*.json"))


def load_dataset(name: str) -> list[dict]:
    path = (DATASET_DIR / name).resolve()
    if path.parent != DATASET_DIR.resolve() or not path.exists():
        raise FileNotFoundError(name)
    return json.loads(path.read_text())["questions"]


def _doc_ids_by_name() -> dict[str, str]:
    return {r["name"]: r["id"] for r in db.rows("SELECT id, name FROM documents WHERE status='indexed'")}


def _gold(q: dict, names: dict[str, str]) -> set[tuple[str, int]]:
    return {(names[g["document"]], g["page"]) for g in q["relevant"] if g["document"] in names}


def _rank_metrics(pages: list[tuple[str, int]], gold: set) -> tuple[float, float]:
    found = {p for p in pages if p in gold}
    recall = len(found) / len(gold) if gold else 0.0
    rr = next((1 / i for i, p in enumerate(pages, 1) if p in gold), 0.0)
    return recall, rr


def _norm_text(t: str) -> str:
    return " ".join(t.lower().replace(",", "").split())


def score_gold_facts(report: dict, facts: list[dict]) -> dict:
    """Compare a report with hand-labelled facts. Metric facts are matched against the verified
    metrics table (company, metric, year → value); text facts against verified claim text."""
    metrics = report.get("metrics_table", [])
    claims = [c["text"] for items in report.get("findings", {}).values() for c in items]
    out = {"correct": 0, "contradicted": 0, "absent": 0, "details": []}
    for f in facts:
        if f["type"] == "metric":
            hits = [m for m in metrics if (m.get("company") or "").lower() == f["company"].lower()
                    and m["metric"].lower() == f["metric"].lower() and m["financial_year"] == f["financial_year"]]
            if not hits:
                status = "absent"
            elif any(abs(m["value"] - f["value"]) <= 0.05 for m in hits):
                status = "correct"
            else:
                status = "contradicted"
        else:
            status = "correct" if any(_norm_text(f["contains"]) in _norm_text(c) for c in claims) else "absent"
        out[status] += 1
        out["details"].append({**f, "status": status})
    return out


def _summ(vals):
    return round(statistics.mean(vals), 4) if vals else None


def _p95(vals):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 1)


def run_evaluation(dataset: str = "consultrag_eval.json", top_k: int = 3, include_pipeline: bool = True) -> dict:
    questions = load_dataset(dataset)
    names = _doc_ids_by_name()
    usable = [q for q in questions if _gold(q, names)]
    if not usable:
        raise ValueError("None of the dataset's gold documents are in the library. "
                         "Load the sample documents first.")

    per_question: list[dict] = []
    agg: dict[str, dict] = {}
    for strat in STRATEGIES:
        retrieve(usable[0]["query"], top_k, strat)          # warm-up: exclude model loading from latency
        rec, rrs, lat = [], [], []
        for q in usable:
            gold = _gold(q, names)
            hits, ms = retrieve(q["query"], top_k, strat)
            pages = [(h.chunk["document_id"], h.chunk["page_number"]) for h in hits]
            r, rr = _rank_metrics(pages, gold)
            rec.append(r); rrs.append(rr); lat.append(ms)
            per_question.append({"id": q["id"], "strategy": strat, "recall": round(r, 3), "rr": round(rr, 3),
                                 "latency_ms": round(ms, 1)})
        agg[strat] = {"recall_at_k": _summ(rec), "mrr": _summ(rrs), "latency_ms": _summ(lat),
                      "latency_p95_ms": _p95(lat), "citation_accuracy": None, "verifier_pass_rate": None,
                      "gold_fact_accuracy": None, "tokens": None, "n": len(usable)}

    if include_pipeline:
        from app.services import research
        rec, rrs, lat, cit, faith, tok = [], [], [], [], [], []
        gold_correct = gold_total = gold_contra = 0
        mode = research.current_mode()
        for q in usable:
            gold = _gold(q, names)
            t0 = time.perf_counter()
            run_id = research.run_sync(ResearchRequest(query=q["query"], top_k=top_k, retrieval="hybrid_rerank"),
                                       origin="evaluation")
            ms = (time.perf_counter() - t0) * 1000
            run = research.get_run(run_id)
            if run["status"] != "completed":
                per_question.append({"id": q["id"], "strategy": "multi_agent", "error": run.get("error")})
                continue
            rep = run["report"]
            ev = rep["evidence"]
            pages = list(dict.fromkeys((e["document_id"], e["page_number"]) for e in ev))
            ev_page = {e["evidence_id"]: (e["document_id"], e["page_number"]) for e in ev}
            r, rr = _rank_metrics(pages, gold)
            claims = [c for items in rep["findings"].values() for c in items]
            ca = (sum(any(ev_page.get(i) in gold for i in c["evidence_ids"]) for c in claims) / len(claims)
                  if claims else 0.0)
            v = rep["verification"]
            fa = v["supported"] / v["checked"] if v["checked"] else 0.0
            rec.append(r); rrs.append(rr); lat.append(ms); cit.append(ca); faith.append(fa)
            tok.append(rep["stats"]["tokens"]["total"])
            row = {"id": q["id"], "strategy": "multi_agent", "recall": round(r, 3),
                   "rr": round(rr, 3), "latency_ms": round(ms, 1), "citation_accuracy": round(ca, 3),
                   "verifier_pass_rate": round(fa, 3), "run_id": run_id}
            if q.get("gold_facts"):
                g = score_gold_facts(rep, q["gold_facts"])
                gold_correct += g["correct"]; gold_contra += g["contradicted"]; gold_total += len(q["gold_facts"])
                row["gold_facts"] = g["details"]
            per_question.append(row)
        agg["multi_agent"] = {"recall_at_k": _summ(rec), "mrr": _summ(rrs), "latency_ms": _summ(lat),
                              "latency_p95_ms": _p95(lat), "citation_accuracy": _summ(cit),
                              "verifier_pass_rate": _summ(faith),
                              "gold_fact_accuracy": round(gold_correct / gold_total, 4) if gold_total else None,
                              "gold_facts": {"total": gold_total, "correct": gold_correct,
                                             "contradicted": gold_contra,
                                             "absent": gold_total - gold_correct - gold_contra},
                              "tokens": _summ(tok), "n": len(rec), "mode": mode}

    result = {
        "id": "eval_" + uuid.uuid4().hex[:8],
        "created_at": db.now_iso(),
        "dataset": dataset,
        "top_k": top_k,
        "questions": len(usable),
        "summary": agg,
        "per_question": per_question,
        "notes": {
            "recall_at_k": "Gold-labelled pages found in top-K (multi-agent: union of all tasks' evidence).",
            "mrr": "Mean reciprocal rank of the first gold page.",
            "citation_accuracy": "Share of report claims citing at least one gold page.",
            "gold_fact_accuracy": "INDEPENDENT: share of hand-labelled answer facts (values written from the "
                                  "source documents, not by the system) that the verified report states correctly.",
            "verifier_pass_rate": "SELF-CHECK: share of claims the system's own verifier accepted against the "
                                  "passages it retrieved. Not a measure of factual correctness or completeness.",
            "tokens": "LLM tokens reported by the provider; 0 in extractive mode.",
        },
        "metric_kind": {"recall_at_k": "independent", "mrr": "independent", "citation_accuracy": "independent",
                        "gold_fact_accuracy": "independent", "verifier_pass_rate": "self_check",
                        "latency_ms": "measured", "tokens": "measured"},
    }
    db.execute("INSERT INTO eval_runs (id, created_at, dataset, results) VALUES (?,?,?,?)",
               (result["id"], result["created_at"], dataset, json.dumps(result)))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{result['id']}.json").write_text(json.dumps(result, indent=2))
    return result


def list_results() -> list[dict]:
    out = []
    for r in db.rows("SELECT results FROM eval_runs ORDER BY created_at DESC LIMIT 20"):
        out.append(json.loads(r["results"]))
    return out
