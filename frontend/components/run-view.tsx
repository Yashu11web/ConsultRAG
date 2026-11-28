"use client";
import { useEffect, useMemo, useState } from "react";
import { Clock, Coins, Download, FileSearch } from "lucide-react";
import { exportUrl } from "@/lib/api";
import { useRun } from "@/lib/use-run";
import { modeLabel, type Evidence, type Execution, type StageSource } from "@/lib/types";
import { fmtMs } from "@/lib/utils";
import { AgentPipeline, EventLog } from "@/components/agent-timeline";
import { EvidenceList, EvidenceViewer } from "@/components/evidence-panel";
import { ReportView } from "@/components/report-view";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorBox, Skeleton, Spinner } from "@/components/ui/misc";

const STAGE_STYLE: Record<StageSource, { label: string; variant: "success" | "secondary" | "warning" | "default" }> = {
  llm: { label: "LLM", variant: "success" },
  "rule+llm": { label: "rules + LLM critique", variant: "success" },
  rule: { label: "rule-based", variant: "secondary" },
  rule_fallback: { label: "LLM failed → rule-based", variant: "warning" },
  partial: { label: "LLM on some tasks", variant: "warning" },
};

/** Which stages actually used the LLM in this run (recorded by the backend, never assumed). */
export function ExecutionSummary({ ex }: { ex: Execution }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-xs">
      <span className="text-muted-foreground">Stages:</span>
      {(["planner", "researcher", "analyst", "verifier", "reporter"] as const).map((k) => {
        const st = STAGE_STYLE[ex.stages[k]] ?? STAGE_STYLE.rule;
        return (
          <Badge key={k} variant={st.variant} title={k === "researcher" ? `LLM review on ${ex.research_tasks_with_llm} tasks` : undefined}>
            <span className="capitalize">{k}</span>: {st.label}
          </Badge>
        );
      })}
      {ex.llm_unavailable_reason && <span className="text-destructive">LLM became unreachable mid-run</span>}
    </div>
  );
}

function Elapsed({ since }: { since: string }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  const s = Math.max(0, Math.round((now - new Date(since).getTime()) / 1000));
  return <>{Math.floor(s / 60)}m {String(s % 60).padStart(2, "0")}s</>;
}

export function RunView({ runId }: { runId: string }) {
  const { run, events, error } = useRun(runId);
  const [active, setActive] = useState<Evidence | null>(null);
  const [tab, setTab] = useState<"report" | "evidence" | "activity">("report");
  const evidence = useMemo(() => run?.report?.evidence ?? [], [run]);
  const byId = useMemo(() => new Map(evidence.map((e) => [e.evidence_id, e])), [evidence]);

  if (error) return <ErrorBox message={error} />;
  if (!run) return <Skeleton className="h-40 w-full" />;

  const report = run.report;
  const onCite = (id: string) => {
    const e = byId.get(id);
    if (e) setActive(e);
  };

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="pb-2">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="text-xs text-muted-foreground">Research question</div>
              <CardTitle className="mt-1 text-base leading-snug">{run.query}</CardTitle>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant={run.mode === "llm" ? "success" : "warning"} title="Execution mode recorded when this run started">
                {modeLabel(run.mode, run.config.llm?.model)}
              </Badge>
              {run.status === "running" && <Badge><Spinner className="size-3" /> Running · <Elapsed since={run.created_at} /></Badge>}
              {run.status === "failed" && <Badge variant="destructive">Failed</Badge>}
              {run.status === "completed" && report && (
                <>
                  <Badge variant="outline"><Clock className="size-3" /> {fmtMs(report.stats.latency_ms)}</Badge>
                  <Badge variant="outline"><FileSearch className="size-3" /> {report.stats.evidence_count} passages</Badge>
                  <Badge variant="outline" title="LLM tokens reported by the provider">
                    <Coins className="size-3" /> {report.stats.tokens.total.toLocaleString()} tokens
                  </Badge>
                  <Button asChild variant="outline" size="sm"><a href={exportUrl(run.id, "md")}><Download /> Markdown</a></Button>
                  <Button asChild size="sm"><a href={exportUrl(run.id, "pdf")}><Download /> PDF</a></Button>
                </>
              )}
            </div>
          </div>
        </CardHeader>
        <CardContent>
          <AgentPipeline events={events} status={run.status} />
          {report?.execution && <div className="mt-3"><ExecutionSummary ex={report.execution} /></div>}
          {run.status === "running" && run.mode === "llm" && (
            <p className="mt-3 text-xs text-muted-foreground">
              Local LLM runs take several minutes on a laptop CPU (one model call at a time). Progress below is live.
            </p>
          )}
        </CardContent>
      </Card>

      {run.status === "failed" && <ErrorBox message={run.error ?? "Run failed"} />}

      {run.status === "running" && (
        <Card>
          <CardHeader><CardTitle>Agent activity</CardTitle></CardHeader>
          <CardContent><EventLog events={events} /></CardContent>
        </Card>
      )}

      {report && (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_440px]">
          <div className="min-w-0">
            <div className="mb-3 flex gap-1 rounded-lg bg-muted p-1 text-sm" role="tablist">
              {(["report", "evidence", "activity"] as const).map((t) => (
                <button
                  key={t}
                  role="tab"
                  aria-selected={tab === t}
                  onClick={() => setTab(t)}
                  className={`flex-1 rounded-md px-3 py-1.5 capitalize ${tab === t ? "bg-card font-medium shadow-sm" : "text-muted-foreground"}`}
                >
                  {t === "evidence" ? `Evidence (${evidence.length})` : t === "activity" ? "Agent activity" : "Report"}
                </button>
              ))}
            </div>
            {tab === "report" && <ReportView report={report} onCite={onCite} />}
            {tab === "evidence" && (
              <Card><EvidenceList evidence={evidence} activeId={active?.evidence_id} onSelect={setActive} /></Card>
            )}
            {tab === "activity" && (
              <Card><CardContent className="pt-5"><EventLog events={events} /></CardContent></Card>
            )}
          </div>
          <div className="xl:sticky xl:top-6 xl:h-[calc(100vh-3rem)]">
            {active ? (
              <EvidenceViewer evidence={active} onClose={() => setActive(null)} />
            ) : (
              <div className="flex h-48 items-center justify-center rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground xl:h-full">
                Click any citation like <span className="mx-1 rounded bg-primary/10 px-1 font-mono text-[10px] text-primary">T1.1</span> to open the source passage and PDF page here.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
