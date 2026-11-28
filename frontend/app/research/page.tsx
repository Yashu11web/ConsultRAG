"use client";
import { Suspense, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { Bot, Cog, Play, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import type { DocumentRow, LibraryYears, LLMStatus } from "@/lib/types";
import { RunView } from "@/components/run-view";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input, Label, Select, Textarea } from "@/components/ui/input";
import { ErrorBox, PageHeader, Spinner } from "@/components/ui/misc";

const EXAMPLES = [
  "Compare Northwind and Aurora financial performance and risks over the last three years.",
  "What are Cobalt Energy's principal risks and how does its strategy address them?",
  "Which company grew revenue fastest, and what drove it?",
  "What sector trends affect logistics margins, and how exposed is Aurora?",
];

function Studio() {
  const router = useRouter();
  const params = useSearchParams();
  const runId = params.get("run");
  const [docs, setDocs] = useState<DocumentRow[]>([]);
  const [query, setQuery] = useState("");
  const [selectedDocs, setSelectedDocs] = useState<string[]>([]);
  const [companies, setCompanies] = useState<string[]>([]);
  const [years, setYears] = useState<LibraryYears>({ report_years: [], fiscal_years: [] });
  const [fiscalYears, setFiscalYears] = useState<string[]>([]);
  const [reportYears, setReportYears] = useState<string[]>([]);
  const [retrieval, setRetrieval] = useState("hybrid_rerank");
  const [llm, setLlm] = useState<LLMStatus | null>(null);
  const [mode, setMode] = useState<"deterministic" | "llm" | null>(null);
  const [topK, setTopK] = useState(6);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.documents().then((d) => setDocs(d.filter((x) => x.status === "indexed"))).catch((e) => setErr(e.message));
    api.libraryYears().then(setYears).catch(() => undefined);
    api.llmStatus().then((s) => {
      setLlm(s);
      setMode(s.llm_configured && s.llm_available ? "llm" : "deterministic");
    }).catch(() => setMode("deterministic"));
  }, []);
  const allCompanies = [...new Set(docs.map((d) => d.company).filter(Boolean))] as string[];

  const toggle = (list: string[], set: (v: string[]) => void, v: string) =>
    set(list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (query.trim().length < 3) return setErr("Enter a research question.");
    setBusy(true);
    setErr(null);
    try {
      const { run_id } = await api.startResearch({
        query: query.trim(),
        document_ids: selectedDocs.length ? selectedDocs : undefined,
        companies: companies.length ? companies : undefined,
        financial_years: fiscalYears.length ? fiscalYears : undefined,
        report_years: reportYears.length ? reportYears : undefined,
        retrieval,
        mode: mode ?? undefined,
        top_k: topK,
      });
      router.push(`/research?run=${run_id}`);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader title="Research Studio" description="Ask a business question. Planner, researchers, analyst, verifier and reporter agents answer it from your documents with page-level citations." />
      <Card className="mb-6">
        <CardContent className="pt-5">
          <form onSubmit={submit} className="space-y-4">
            <Textarea value={query} onChange={(e) => setQuery(e.target.value)} placeholder="e.g. Compare the financial performance, risks and strategy of Northwind and Aurora over the last three years." aria-label="Research question" />
            <div className="flex flex-wrap gap-2">
              {EXAMPLES.map((q) => (
                <button type="button" key={q} onClick={() => setQuery(q)} className="flex items-center gap-1 rounded-full border px-2.5 py-1 text-xs text-muted-foreground hover:bg-muted hover:text-foreground">
                  <Sparkles className="size-3" /> {q.length > 60 ? q.slice(0, 58) + "…" : q}
                </button>
              ))}
            </div>
            <div className="grid gap-2 sm:grid-cols-2" role="radiogroup" aria-label="Execution mode">
              {([
                { id: "deterministic", icon: Cog, title: "Deterministic mode",
                  desc: "Rule-based planner, extraction and template report. No model calls; seconds per run." },
                { id: "llm", icon: Bot, title: `Local LLM mode${llm?.model ? ` · ${llm.model}` : ""}`,
                  desc: "LLM planner, research review, analysis, critique and report — checked by deterministic verification. Minutes per run on a laptop CPU." },
              ] as const).map((m) => {
                const unavailable = m.id === "llm" && !(llm?.llm_configured && llm.llm_available);
                const reason = !llm?.llm_configured ? "No LLM provider configured" : llm?.health?.error ?? "Model unavailable";
                return (
                  <button
                    type="button"
                    key={m.id}
                    role="radio"
                    aria-checked={mode === m.id}
                    disabled={unavailable}
                    onClick={() => setMode(m.id)}
                    className={`rounded-lg border p-3 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-60 ${mode === m.id ? "border-primary bg-primary/10 ring-2 ring-primary/40" : "hover:bg-muted/50"}`}
                  >
                    <div className="flex items-center gap-2 text-sm font-medium"><m.icon className="size-4" /> {m.title}</div>
                    <p className="mt-1 text-xs text-muted-foreground">{unavailable ? reason : m.desc}</p>
                  </button>
                );
              })}
            </div>
            <details className="rounded-md border p-3 text-sm">
              <summary className="cursor-pointer text-sm font-medium">Filters & retrieval settings</summary>
              <div className="mt-3 grid gap-4 md:grid-cols-2">
                <div className="space-y-1">
                  <Label>Retrieval method</Label>
                  <Select value={retrieval} onChange={(e) => setRetrieval(e.target.value)}>
                    <option value="hybrid_rerank">Hybrid (BM25 + dense, RRF) + cross-encoder rerank</option>
                    <option value="hybrid">Hybrid (BM25 + dense, RRF)</option>
                    <option value="dense">Dense vectors only</option>
                    <option value="bm25">BM25 keyword only</option>
                  </Select>
                </div>
                <div className="space-y-1">
                  <Label>Passages per research task (top-K)</Label>
                  <Input type="number" min={1} max={30} value={topK} onChange={(e) => setTopK(Number(e.target.value) || 6)} />
                </div>
                <div className="space-y-1">
                  <Label>Financial years of figures</Label>
                  {years.fiscal_years.length ? (
                    <div className="flex flex-wrap gap-1.5" role="group" aria-label="Financial years of figures">
                      {years.fiscal_years.map((y) => (
                        <button
                          type="button"
                          key={y}
                          aria-pressed={fiscalYears.includes(y)}
                          onClick={() => toggle(fiscalYears, setFiscalYears, y)}
                          className={`rounded-full border px-2.5 py-0.5 text-xs ${fiscalYears.includes(y) ? "border-primary bg-primary/10 text-primary" : "text-muted-foreground hover:bg-muted"}`}
                        >
                          {y}
                        </button>
                      ))}
                    </div>
                  ) : <p className="text-xs text-muted-foreground">No years found in the library yet.</p>}
                  <p className="text-[11px] text-muted-foreground">
                    Figures are analysed only for these years. Overrides years written in the question; none selected = years from the question, else all.
                  </p>
                </div>
                <div className="space-y-1">
                  <Label>Report year of documents</Label>
                  {years.report_years.length ? (
                    <div className="flex flex-wrap gap-1.5" role="group" aria-label="Report year of documents">
                      {years.report_years.map((y) => (
                        <button
                          type="button"
                          key={y}
                          aria-pressed={reportYears.includes(y)}
                          onClick={() => toggle(reportYears, setReportYears, y)}
                          className={`rounded-full border px-2.5 py-0.5 text-xs ${reportYears.includes(y) ? "border-primary bg-primary/10 text-primary" : "text-muted-foreground hover:bg-muted"}`}
                        >
                          {y} report
                        </button>
                      ))}
                    </div>
                  ) : <p className="text-xs text-muted-foreground">No report years tagged.</p>}
                  <p className="text-[11px] text-muted-foreground">
                    Limits which documents are searched. An FY2025 report also contains FY2023–FY2024 comparatives, so this is not a figure-year filter.
                  </p>
                </div>
                {allCompanies.length > 0 && (
                  <div className="space-y-1">
                    <Label>Restrict to companies</Label>
                    <div className="flex flex-wrap gap-2">
                      {allCompanies.map((c) => (
                        <label key={c} className="flex items-center gap-1.5 text-xs">
                          <input type="checkbox" checked={companies.includes(c)} onChange={() => toggle(companies, setCompanies, c)} /> {c}
                        </label>
                      ))}
                    </div>
                  </div>
                )}
                {docs.length > 0 && (
                  <div className="space-y-1">
                    <Label>Restrict to documents</Label>
                    <div className="flex max-h-28 flex-col gap-1 overflow-y-auto">
                      {docs.map((d) => (
                        <label key={d.id} className="flex items-center gap-1.5 text-xs">
                          <input type="checkbox" checked={selectedDocs.includes(d.id)} onChange={() => toggle(selectedDocs, setSelectedDocs, d.id)} /> {d.name}
                        </label>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </details>
            {err && <ErrorBox message={err} />}
            <div className="flex items-center justify-between gap-3">
              <p className="text-xs text-muted-foreground">{docs.length} indexed document(s) available</p>
              <Button type="submit" disabled={busy || !docs.length}>{busy ? <Spinner /> : <Play />} Run research</Button>
            </div>
          </form>
        </CardContent>
      </Card>
      {runId && <RunView runId={runId} />}
    </>
  );
}

export default function ResearchPage() {
  return (
    <Suspense fallback={<Spinner />}>
      <Studio />
    </Suspense>
  );
}
