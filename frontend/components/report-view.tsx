"use client";
import { AlertTriangle, Calculator, CalendarRange, FileCheck2, Lightbulb, ListChecks, Quote, ShieldAlert } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { CoverageRow, DataIssue, MetricRow, NarrativeSection, Report, ReportClaim } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TBody, TD, TH, THead, TR } from "@/components/ui/table";

const KIND_STYLE: Record<ReportClaim["kind"], { variant: "secondary" | "default" | "warning"; icon: typeof Quote }> = {
  fact: { variant: "secondary", icon: Quote },
  computed: { variant: "default", icon: Calculator },
  interpretation: { variant: "warning", icon: Lightbulb },
};

export function Cite({ id, onCite }: { id: string; onCite: (id: string) => void }) {
  return (
    <button
      onClick={() => onCite(id)}
      className="mx-0.5 rounded bg-primary/10 px-1 font-mono text-[10px] font-medium text-primary hover:bg-primary/20"
      title="Show source passage"
    >
      {id}
    </button>
  );
}

function ClaimItem({ c, onCite }: { c: ReportClaim; onCite: (id: string) => void }) {
  const s = KIND_STYLE[c.kind];
  return (
    <li className="flex gap-2.5 py-2">
      <s.icon className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />
      <div className="min-w-0 text-sm leading-relaxed">
        <Badge variant={s.variant} className="mr-1.5 align-middle">{c.kind_label}</Badge>
        {c.origin === "llm" && <Badge variant="outline" className="mr-1.5 align-middle" title="Written by the LLM, then verified">LLM-written</Badge>}
        {c.company && <span className="mr-1 text-xs text-muted-foreground">[{c.company}]</span>}
        {c.text}
        {c.evidence_ids.map((id) => <Cite key={id} id={id} onCite={onCite} />)}
        {c.verification && (
          <div className="mt-0.5 text-[11px] text-muted-foreground" title={c.verification.reason}>
            ✓ verified by {c.verification.method}
            {c.verification.score != null && c.verification.method === "semantic" && ` (${c.verification.score.toFixed(2)})`}
            {c.verification.llm_verdict && ` · LLM critique: ${c.verification.llm_verdict}`}
          </div>
        )}
      </div>
    </li>
  );
}

const COLORS = ["hsl(226 71% 50%)", "hsl(16 80% 55%)", "hsl(152 55% 40%)", "hsl(280 55% 55%)"];

function MetricChart({ rows }: { rows: MetricRow[] }) {
  // Chart one comparable group only: same metric name, basis and unit (never mixes currencies/scales).
  const byMetric = new Map<string, MetricRow[]>();
  rows.forEach((r) => {
    const k = `${r.metric}|${r.basis ?? ""}|${r.unit}`;
    byMetric.set(k, [...(byMetric.get(k) ?? []), r]);
  });
  const score = ([name, pts]: [string, MetricRow[]]) => pts.length + (/revenue|sales/i.test(name) ? 100 : 0);
  const [key, pts] = [...byMetric.entries()].sort((a, b) => score(b) - score(a))[0] ?? [];
  if (!key || pts.length < 2) return null;
  const metric = pts[0].metric + (pts[0].basis ? ` (${pts[0].basis})` : "");
  const companies = [...new Set(pts.map((p) => p.company ?? "—"))];
  const years = [...new Set(pts.map((p) => p.financial_year))].sort();
  const data = years.map((y) => ({
    year: y,
    ...Object.fromEntries(companies.map((c) => [c, pts.find((p) => p.financial_year === y && (p.company ?? "—") === c)?.value])),
  }));
  return (
    <div className="h-60">
      <div className="mb-1 text-xs text-muted-foreground">{metric} ({pts[0].unit}) — values as reported in cited evidence</div>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ left: 0, right: 8, top: 8, bottom: 16 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
          <XAxis dataKey="year" tick={{ fontSize: 11 }} stroke="hsl(var(--muted-foreground))" />
          <YAxis tick={{ fontSize: 11 }} stroke="hsl(var(--muted-foreground))" width={50} />
          <Tooltip contentStyle={{ background: "hsl(var(--card))", border: "1px solid hsl(var(--border))", fontSize: 12 }} />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          {companies.map((c, i) => (
            <Bar key={c} dataKey={c} fill={COLORS[i % COLORS.length]} radius={[3, 3, 0, 0]} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function MetricTable({ rows, onCite }: { rows: MetricRow[]; onCite: (id: string) => void }) {
  const years = [...new Set(rows.map((r) => r.financial_year))].sort();
  const keyOf = (r: MetricRow) => `${r.company ?? "—"}|${r.metric}|${r.basis ?? ""}|${r.unit}`;
  const groups = new Map<string, MetricRow[]>();
  rows.forEach((r) => groups.set(keyOf(r), [...(groups.get(keyOf(r)) ?? []), r]));
  return (
    <Table>
      <THead>
        <TR>
          <TH>Company</TH><TH>Metric</TH><TH>Basis</TH>
          {years.map((y) => <TH key={y} className="text-right">{y}</TH>)}
          <TH>Source</TH>
        </TR>
      </THead>
      <TBody>
        {[...groups.entries()].map(([k, pts]) => (
          <TR key={k}>
            <TD className="whitespace-nowrap">{pts[0].company ?? "—"}</TD>
            <TD>{pts[0].metric} <span className="text-xs text-muted-foreground">({pts[0].unit || "value"})</span></TD>
            <TD className="text-xs text-muted-foreground">{pts[0].basis ?? "—"}</TD>
            {years.map((y) => {
              const p = pts.find((x) => x.financial_year === y);
              return <TD key={y} className="text-right tabular-nums">{p ? p.value.toLocaleString(undefined, { maximumFractionDigits: 1 }) : "—"}</TD>;
            })}
            <TD className="whitespace-nowrap">
              {[...new Map(pts.map((p) => [p.evidence_id, p])).values()].map((p) => (
                <span key={p.evidence_id} className="inline-flex items-center">
                  <Cite id={p.evidence_id} onCite={onCite} />
                  {p.page_number != null && <span className="text-[10px] text-muted-foreground">p.{p.page_number}</span>}
                </span>
              ))}
            </TD>
          </TR>
        ))}
      </TBody>
    </Table>
  );
}

const STATUS_VARIANT: Record<CoverageRow["status"], "success" | "warning" | "destructive"> = {
  researched: "success",
  no_evidence: "warning",
  skipped: "destructive",
  failed: "destructive",
};

function CoverageCard({ rows, limit }: { rows: CoverageRow[]; limit?: number | null }) {
  const incomplete = rows.filter((r) => r.status !== "researched").length;
  return (
    <Card className={incomplete ? "border-warning/40" : undefined}>
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><ListChecks className="size-4" /> Research coverage</CardTitle>
        <CardDescription>
          {incomplete
            ? `${incomplete} of ${rows.length} requested company/topic tasks were not fully researched.`
            : `All ${rows.length} requested company/topic tasks were researched.`}
          {limit ? ` Task limit: ${limit}.` : ""}
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ul className="grid gap-1.5 text-sm sm:grid-cols-2">
          {rows.map((r, i) => (
            <li key={i} className="flex items-start gap-2">
              <Badge variant={STATUS_VARIANT[r.status]}>{r.status.replace("_", " ")}</Badge>
              <span className="min-w-0">
                {r.company ?? "All companies"} — {r.topic}
                {r.detail && <span className="block text-[11px] text-muted-foreground">{r.detail}</span>}
              </span>
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  );
}

const ISSUE_LABEL: Record<DataIssue["kind"], string> = {
  missing_year: "Missing year",
  no_figures: "No figures",
  conflict: "Conflicting values",
  incompatible_units: "Incompatible units",
  not_comparable: "Not comparable",
  no_evidence: "Unsupported metric",
  skipped_task: "Skipped task",
  unknown_company: "Unknown company",
};

function DataIssuesCard({ issues, onCite }: { issues: DataIssue[]; onCite: (id: string) => void }) {
  return (
    <Card className="border-warning/40">
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><AlertTriangle className="size-4 text-warning" /> Missing or conflicting evidence</CardTitle>
        <CardDescription>Gaps are reported, never filled in. Conflicting years are excluded from calculations.</CardDescription>
      </CardHeader>
      <CardContent>
        <ul className="space-y-2 text-sm">
          {issues.map((i, n) => (
            <li key={n} className="flex flex-wrap items-baseline gap-1.5">
              <Badge variant={i.kind === "conflict" || i.kind === "incompatible_units" ? "destructive" : "warning"}>{ISSUE_LABEL[i.kind] ?? i.kind}</Badge>
              <span className="font-medium">{[i.company, i.metric, i.financial_year].filter(Boolean).join(" · ")}</span>
              <span className="text-muted-foreground">{i.detail}</span>
              {i.evidence_ids.map((id) => <Cite key={id} id={id} onCite={onCite} />)}
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  );
}

function SourceBadge({ source }: { source: "llm" | "template" }) {
  return source === "llm" ? (
    <Badge variant="success" title="Written by the LLM from verified claims; every number checked against them">LLM-written · checked</Badge>
  ) : (
    <Badge variant="secondary" title="Assembled deterministically from verified claims">template</Badge>
  );
}

function NarrativeCard({ report, onCite }: { report: Report; onCite: (id: string) => void }) {
  const n = report.narrative;
  if (!n) return null;
  const sec = n.sections;
  const blocks: [string, NarrativeSection[]][] = [
    ["Company-wise comparison", sec.company_comparison ?? []],
    ["Revenue and profitability", sec.revenue_profitability ? [sec.revenue_profitability] : []],
    ["Risk analysis", sec.risk_analysis ? [sec.risk_analysis] : []],
    ["Growth strategies", sec.growth_strategies ? [sec.growth_strategies] : []],
    ["Key insights", sec.key_insights ?? []],
  ];
  if (!blocks.some(([, items]) => items.length)) return null;
  return (
    <Card>
      <CardHeader>
        <CardTitle>Analysis</CardTitle>
        <CardDescription>
          {n.source === "llm" ? "Sections written by the LLM from verified claims only; a section that cited nothing verified or used an unverified number was replaced by its template."
            : n.source === "template_fallback" ? `LLM report writing failed — template sections shown. ${n.note}`
            : "Sections assembled deterministically from verified claims."}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {blocks.filter(([, items]) => items.length).map(([title, items]) => (
          <div key={title}>
            <h4 className="mb-1.5 text-sm font-semibold">{title}</h4>
            <ul className="space-y-2">
              {items.map((s, i) => (
                <li key={i} className="text-sm leading-relaxed">
                  {s.company && <span className="mr-1 font-medium">{s.company}:</span>}
                  {s.text}
                  {s.evidence_ids.map((id) => <Cite key={id} id={id} onCite={onCite} />)}
                  <span className="ml-1.5 align-middle"><SourceBadge source={s.source} /></span>
                </li>
              ))}
            </ul>
          </div>
        ))}
        {n.rejected.length > 0 && (
          <div className="rounded-md border border-warning/40 bg-warning/5 p-2 text-xs">
            <div className="mb-1 font-medium text-warning">LLM sections rejected by the citation/number guard</div>
            {n.rejected.map((r, i) => <div key={i}>{r.section}: <span className="text-muted-foreground">{r.reason}</span></div>)}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

export function ReportView({ report, onCite }: { report: Report; onCite: (id: string) => void }) {
  const v = report.verification;
  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant={v.verdict === "PASS" ? "success" : "warning"}>
              <FileCheck2 className="size-3" /> Verification {v.verdict} · {v.supported}/{v.checked} claims supported
            </Badge>
            <Badge variant={report.mode === "llm" ? "success" : "warning"}>
              {report.mode === "llm" ? "LLM mode" : "Deterministic mode"}
            </Badge>
            <Badge variant="outline">{report.methodology.retrieval}</Badge>
            <Badge variant="outline">{report.methodology.verification_attempts} verification pass(es)</Badge>
          </div>
          <CardTitle className="pt-2 text-base">Executive summary</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="text-sm leading-relaxed">
            {report.executive_summary}
            {report.narrative?.sections.executive_summary.evidence_ids.map((id) => <Cite key={id} id={id} onCite={onCite} />)}
            {report.narrative && <span className="ml-1.5 align-middle"><SourceBadge source={report.narrative.sections.executive_summary.source} /></span>}
          </p>
          {report.methodology.year_scope && (
            <div className="flex items-start gap-2 rounded-md bg-muted px-3 py-2 text-xs text-muted-foreground">
              <CalendarRange className="mt-0.5 size-3.5 shrink-0" />
              <span>{report.methodology.year_scope.note}</span>
            </div>
          )}
        </CardContent>
      </Card>

      <NarrativeCard report={report} onCite={onCite} />
      {report.coverage && report.coverage.length > 0 && <CoverageCard rows={report.coverage} limit={report.methodology.task_limit} />}
      {report.data_issues && report.data_issues.length > 0 && <DataIssuesCard issues={report.data_issues} onCite={onCite} />}

      {report.metrics_table.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Key metrics</CardTitle>
            <CardDescription>Extracted from cited passages; click a source to see it.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <MetricChart rows={report.metrics_table} />
            <MetricTable rows={report.metrics_table} onCite={onCite} />
          </CardContent>
        </Card>
      )}

      {Object.entries(report.findings).map(([topic, claims]) => (
        <Card key={topic}>
          <CardHeader><CardTitle className="capitalize">{topic}</CardTitle></CardHeader>
          <CardContent>
            <ul className="divide-y">{claims.map((c) => <ClaimItem key={c.claim_id} c={c} onCite={onCite} />)}</ul>
          </CardContent>
        </Card>
      ))}

      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2"><Lightbulb className="size-4" /> Recommendations</CardTitle>
            <CardDescription>
              {report.recommendations.source === "llm"
                ? "Written by the LLM from verified claims only; each cites the claims it relies on."
                : "Rule-based templates over verified findings."}
            </CardDescription>
          </CardHeader>
          <CardContent>
            {report.narrative?.sections.recommendations.length ? (
              <ul className="list-disc space-y-1.5 pl-4 text-sm">
                {report.narrative.sections.recommendations.map((r, i) => (
                  <li key={i}>
                    {r.text}
                    {r.evidence_ids.map((id) => <Cite key={id} id={id} onCite={onCite} />)}
                    <span className="ml-1.5 align-middle"><SourceBadge source={r.source} /></span>
                  </li>
                ))}
              </ul>
            ) : report.recommendations.items.length ? (
              <ul className="list-disc space-y-1.5 pl-4 text-sm">
                {report.recommendations.items.map((r, i) => <li key={i}>{r.text}</li>)}
              </ul>
            ) : <p className="text-sm text-muted-foreground">No recommendations — not enough verified findings.</p>}
          </CardContent>
        </Card>
        <Card>
          <CardHeader><CardTitle className="flex items-center gap-2"><AlertTriangle className="size-4" /> Limitations</CardTitle></CardHeader>
          <CardContent>
            <ul className="list-disc space-y-1.5 pl-4 text-sm text-muted-foreground">
              {report.limitations.map((l, i) => <li key={i}>{l}</li>)}
            </ul>
          </CardContent>
        </Card>
      </div>

      {report.flagged_claims.length > 0 && (
        <Card className="border-warning/40">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-warning"><ShieldAlert className="size-4" /> Flagged claims</CardTitle>
            <CardDescription>These failed verification and are excluded from the findings above.</CardDescription>
          </CardHeader>
          <CardContent>
            <ul className="space-y-2 text-sm">
              {report.flagged_claims.map((c) => (
                <li key={c.claim_id} className={cn("rounded-md bg-warning/5 p-2")}>
                  <span className="line-through decoration-warning/60">{c.text}</span>
                  <div className="mt-0.5 text-xs text-muted-foreground">{c.verification?.reason}</div>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader><CardTitle>Methodology & references</CardTitle></CardHeader>
        <CardContent className="space-y-3 text-sm">
          <p className="text-muted-foreground">{report.methodology.description}</p>
          <ul className="space-y-1 text-xs">
            {report.methodology.tasks.map((t) => (
              <li key={t.task_id}><Badge variant="outline" className="mr-1.5">{t.task_id}</Badge>{t.company ?? "All companies"} — {t.topic}</li>
            ))}
          </ul>
          <ul className="space-y-1 border-t pt-3 text-xs">
            {report.references.map((r) => (
              <li key={r.evidence_id}><Cite id={r.evidence_id} onCite={onCite} /> {r.document_name}, page {r.page_number}</li>
            ))}
          </ul>
        </CardContent>
      </Card>
    </div>
  );
}
