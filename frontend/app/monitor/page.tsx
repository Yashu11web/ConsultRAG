"use client";
import { useEffect, useState } from "react";
import { Activity } from "lucide-react";
import { api } from "@/lib/api";
import type { HistoryRow } from "@/lib/types";
import { useRun } from "@/lib/use-run";
import { cn, fmtDate, fmtMs } from "@/lib/utils";
import { AgentPipeline, EventLog } from "@/components/agent-timeline";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState, ErrorBox, PageHeader, Skeleton } from "@/components/ui/misc";

function RunTrace({ runId }: { runId: string }) {
  const { run, events, error } = useRun(runId);
  if (error) return <ErrorBox message={error} />;
  if (!run) return <Skeleton className="h-64" />;
  const tasks = (events.find((e) => e.agent === "planner" && e.status === "completed")?.data?.tasks ?? []) as {
    task_id: string; company: string | null; topic: string; query: string;
  }[];
  const verifierEvents = events.filter((e) => e.agent === "verifier" && e.status !== "running");
  const planData = events.find((e) => e.agent === "planner" && e.status === "completed")?.data ?? {};
  const skipped = (planData.skipped_tasks ?? []) as { company: string | null; topic: string; reason: string }[];
  const fyears = (planData.financial_years ?? []) as string[];
  const ryears = (planData.report_years ?? []) as string[];
  const batches = events.filter((e) => e.agent === "dispatcher");
  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="leading-snug">{run.query}</CardTitle>
          <CardDescription>
            {run.mode === "llm" ? "LLM mode" : "Extractive demo mode"} · {run.config.retrieval} · top-{run.config.top_k}
            {run.latency_ms != null && ` · ${fmtMs(run.latency_ms)}`}
          </CardDescription>
        </CardHeader>
        <CardContent><AgentPipeline events={events} status={run.status} /></CardContent>
      </Card>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Planner decomposition</CardTitle>
            <CardDescription>
              {batches.length ? `Dispatched in ${batches.length} batch(es) of parallel researchers` : "Tasks dispatched in parallel"}
              {fyears.length > 0 && ` · figure years ${fyears.join(", ")} (${String(planData.year_source)})`}
              {ryears.length > 0 && ` · reports ${ryears.join(", ")}`}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {tasks.length ? (
              <ul className="space-y-2 text-sm">
                {tasks.map((t) => {
                  const done = events.filter((e) => e.agent === `researcher:${t.task_id}` && e.status === "completed");
                  return (
                    <li key={t.task_id} className="rounded-md border p-2">
                      <div className="flex items-center gap-2">
                        <Badge variant="outline">{t.task_id}</Badge>
                        <span className="font-medium">{t.company ?? "All companies"}</span>
                        <span className="text-muted-foreground">· {t.topic}</span>
                        {done.length > 1 && <Badge variant="warning" className="ml-auto">retried</Badge>}
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-muted-foreground">{t.query}</div>
                      {done.map((d) => <div key={d.id} className="mt-1 text-xs">{d.message}</div>)}
                    </li>
                  );
                })}
              </ul>
            ) : <p className="text-sm text-muted-foreground">Planning…</p>}
            {skipped.length > 0 && (
              <div className="rounded-md border border-warning/40 bg-warning/5 p-2 text-xs">
                <div className="mb-1 font-medium text-warning">Not researched ({skipped.length})</div>
                {skipped.map((s, i) => <div key={i}>{s.company ?? "All companies"} — {s.topic}: <span className="text-muted-foreground">{s.reason}</span></div>)}
              </div>
            )}
          </CardContent>
        </Card>
        <Card>
          <CardHeader><CardTitle>Verifier decisions</CardTitle><CardDescription>Claims checked against cited evidence</CardDescription></CardHeader>
          <CardContent className="space-y-3">
            {verifierEvents.length ? verifierEvents.map((e) => {
              const flagged = ((e.data?.flagged ?? []) as { claim_id: string; reason: string; method: string }[]);
              return (
                <div key={e.id} className="rounded-md border p-2 text-sm">
                  <div className="font-medium">{e.message}</div>
                  {flagged.map((f) => <div key={f.claim_id} className="mt-1 text-xs text-muted-foreground"><Badge variant="warning" className="mr-1">{f.claim_id}</Badge>{f.method}: {f.reason}</div>)}
                </div>
              );
            }) : <p className="text-sm text-muted-foreground">Not reached yet.</p>}
          </CardContent>
        </Card>
      </div>
      <Card>
        <CardHeader><CardTitle>Event timeline</CardTitle><CardDescription>Actions and outcomes only — no hidden reasoning is recorded or shown.</CardDescription></CardHeader>
        <CardContent><EventLog events={events} /></CardContent>
      </Card>
    </div>
  );
}

export default function MonitorPage() {
  const [runs, setRuns] = useState<HistoryRow[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    const load = () => api.history().then((r) => {
      setRuns(r);
      setSel((s) => s ?? r[0]?.id ?? null);
    }).catch((e) => setErr(e.message));
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, []);

  return (
    <>
      <PageHeader title="Agent Monitor" description="Trace how each run was planned, researched, verified and reported." />
      {err && <ErrorBox message={err} />}
      {!runs && !err && <Skeleton className="h-64" />}
      {runs && runs.length === 0 && <EmptyState icon={Activity} title="No runs yet">Start a run in the Research Studio to see agent activity here.</EmptyState>}
      {runs && runs.length > 0 && (
        <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
          <Card className="h-fit max-h-[75vh] overflow-y-auto">
            <ul className="divide-y">
              {runs.map((r) => (
                <li key={r.id}>
                  <button onClick={() => setSel(r.id)} className={cn("w-full px-3 py-2.5 text-left hover:bg-muted/60", sel === r.id && "bg-accent")}>
                    <div className="line-clamp-2 text-sm">{r.query}</div>
                    <div className="mt-1 flex items-center gap-1.5 text-[11px] text-muted-foreground">
                      <Badge variant={r.status === "failed" ? "destructive" : r.status === "running" ? "default" : r.verdict === "PASS" ? "success" : "warning"}>
                        {r.status === "completed" ? r.verdict : r.status}
                      </Badge>
                      {fmtDate(r.created_at)}
                    </div>
                  </button>
                </li>
              ))}
            </ul>
          </Card>
          {sel && <RunTrace key={sel} runId={sel} />}
        </div>
      )}
    </>
  );
}
