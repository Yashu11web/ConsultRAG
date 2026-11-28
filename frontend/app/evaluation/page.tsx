"use client";
import { useEffect, useState } from "react";
import { FlaskConical, Play } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "@/lib/api";
import type { EvalResult } from "@/lib/types";
import { fmtDate, fmtMs, fmtPct } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input, Label } from "@/components/ui/input";
import { EmptyState, ErrorBox, PageHeader, Skeleton, Spinner } from "@/components/ui/misc";
import { Table, TBody, TD, TH, THead, TR } from "@/components/ui/table";

const LABEL: Record<string, string> = {
  dense: "Basic vector RAG",
  bm25: "BM25 keyword",
  hybrid: "Hybrid (RRF)",
  hybrid_rerank: "Hybrid + rerank",
  multi_agent: "Multi-agent pipeline",
};
const tooltip = { background: "hsl(var(--card))", border: "1px solid hsl(var(--border))", fontSize: 12 };

export default function EvaluationPage() {
  const [results, setResults] = useState<EvalResult[] | null>(null);
  const [sel, setSel] = useState(0);
  const [topK, setTopK] = useState(3);
  const [pipeline, setPipeline] = useState(true);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.evalResults().then(setResults).catch((e) => setErr(e.message));
  }, []);

  const run = async () => {
    setBusy(true);
    setErr(null);
    try {
      const r = await api.runEval({ top_k: topK, include_pipeline: pipeline });
      setResults((prev) => [r, ...(prev ?? [])]);
      setSel(0);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const res = results?.[sel];
  const rows = res ? Object.entries(res.summary) : [];
  const chart = rows.map(([k, v]) => ({ name: LABEL[k] ?? k, "Recall@K": v.recall_at_k, MRR: v.mrr }));

  return (
    <>
      <PageHeader title="Evaluation Lab" description="Compare retrieval strategies and the full agent pipeline on a hand-labelled question set. Every number is measured live on your current library.">
        <div className="flex items-end gap-2">
          <div className="space-y-1"><Label htmlFor="k">K</Label><Input id="k" type="number" min={1} max={20} value={topK} onChange={(e) => setTopK(Number(e.target.value) || 3)} className="h-9 w-16" /></div>
          <label className="flex h-9 items-center gap-1.5 text-xs"><input type="checkbox" checked={pipeline} onChange={(e) => setPipeline(e.target.checked)} /> include multi-agent</label>
          <Button onClick={run} disabled={busy}>{busy ? <Spinner /> : <Play />} Run evaluation</Button>
        </div>
      </PageHeader>
      {err && <div className="mb-4"><ErrorBox message={err} /></div>}
      {busy && <p className="mb-4 flex items-center gap-2 text-sm text-muted-foreground"><Spinner /> Running every question through each strategy{pipeline ? " and the full agent pipeline" : ""}…</p>}
      {!results && !err && <Skeleton className="h-64" />}
      {results && results.length === 0 && !busy && (
        <EmptyState icon={FlaskConical} title="No evaluations yet">
          Load the sample documents, then click <b>Run evaluation</b>. The dataset lives in <code className="rounded bg-muted px-1">evaluation/datasets/consultrag_eval.json</code>.
        </EmptyState>
      )}
      {res && (
        <div className="space-y-4">
          {results!.length > 1 && (
            <div className="flex flex-wrap gap-2">
              {results!.map((r, i) => (
                <button key={r.id} onClick={() => setSel(i)} className={`rounded-full border px-2.5 py-1 text-xs ${i === sel ? "border-primary bg-primary/10 text-primary" : "text-muted-foreground"}`}>
                  {fmtDate(r.created_at)} · K={r.top_k}
                </button>
              ))}
            </div>
          )}
          <Card>
            <CardHeader>
              <CardTitle>Results · {res.questions} questions · K = {res.top_k}</CardTitle>
              <CardDescription>{res.dataset} · {fmtDate(res.created_at)}</CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              <Table>
                <THead>
                  <TR>
                    <TH>Strategy</TH><TH className="text-right">Recall@K</TH><TH className="text-right">MRR</TH>
                    <TH className="text-right">Latency (mean)</TH><TH className="text-right">Latency (p95)</TH>
                    <TH className="text-right">Citation acc.</TH>
                    <TH className="text-right" title="Independent: compared with hand-labelled answers">Gold-fact acc. <span className="font-normal">(independent)</span></TH>
                    <TH className="text-right" title="The system's own verifier grading its claims">Verifier pass <span className="font-normal">(self-check)</span></TH>
                    <TH className="text-right">Tokens/run</TH>
                  </TR>
                </THead>
                <TBody>
                  {rows.map(([k, v]) => (
                    <TR key={k}>
                      <TD className="font-medium">{LABEL[k] ?? k}{v.mode && <Badge variant="outline" className="ml-2">{v.mode}</Badge>}</TD>
                      <TD className="text-right tabular-nums">{fmtPct(v.recall_at_k, 1)}</TD>
                      <TD className="text-right tabular-nums">{v.mrr?.toFixed(3) ?? "—"}</TD>
                      <TD className="text-right tabular-nums">{fmtMs(v.latency_ms)}</TD>
                      <TD className="text-right tabular-nums">{fmtMs(v.latency_p95_ms)}</TD>
                      <TD className="text-right tabular-nums">{fmtPct(v.citation_accuracy, 1)}</TD>
                      <TD className="text-right tabular-nums" title={v.gold_facts ? `${v.gold_facts.correct} correct · ${v.gold_facts.contradicted} contradicted · ${v.gold_facts.absent} absent of ${v.gold_facts.total}` : undefined}>
                        {fmtPct(v.gold_fact_accuracy, 1)}
                        {v.gold_facts && <span className="block text-[10px] text-muted-foreground">{v.gold_facts.correct}/{v.gold_facts.total} facts</span>}
                      </TD>
                      <TD className="text-right tabular-nums text-muted-foreground">{fmtPct(v.verifier_pass_rate ?? v.faithfulness, 1)}</TD>
                      <TD className="text-right tabular-nums">{v.tokens == null ? "—" : Math.round(v.tokens).toLocaleString()}</TD>
                    </TR>
                  ))}
                </TBody>
              </Table>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chart}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} stroke="hsl(var(--muted-foreground))" />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} stroke="hsl(var(--muted-foreground))" width={35} />
                    <Tooltip contentStyle={tooltip} formatter={(v: number) => v?.toFixed(3)} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="Recall@K" fill="hsl(226 71% 50%)" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="MRR" fill="hsl(16 80% 55%)" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle>How each metric is measured</CardTitle>
              <CardDescription>
                <b>Independent</b> metrics compare against hand-written labels. The <b>verifier pass rate</b> is the system checking
                its own claims against the passages it retrieved — it can be 100% for an incomplete answer, so it is not a correctness score.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <dl className="grid gap-2 text-sm sm:grid-cols-2">
                {Object.entries(res.notes).map(([k, v]) => (
                  <div key={k}>
                    <dt className="flex items-center gap-1.5 font-mono text-xs font-medium">
                      {k}
                      {res.metric_kind?.[k] && (
                        <Badge variant={res.metric_kind[k] === "self_check" ? "warning" : res.metric_kind[k] === "independent" ? "success" : "outline"}>
                          {res.metric_kind[k].replace("_", "-")}
                        </Badge>
                      )}
                    </dt>
                    <dd className="text-muted-foreground">{v}</dd>
                  </div>
                ))}
              </dl>
            </CardContent>
          </Card>
        </div>
      )}
    </>
  );
}
