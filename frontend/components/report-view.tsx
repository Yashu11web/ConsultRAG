"use client";
import { AlertTriangle, Calculator, FileCheck2, Lightbulb, Quote, ShieldAlert } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { MetricRow, Report, ReportClaim } from "@/lib/types";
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
        {c.company && <span className="mr-1 text-xs text-muted-foreground">[{c.company}]</span>}
        {c.text}
        {c.evidence_ids.map((id) => <Cite key={id} id={id} onCite={onCite} />)}
        {c.verification && (
          <div className="mt-0.5 text-[11px] text-muted-foreground" title={c.verification.reason}>
            ✓ verified by {c.verification.method}
            {c.verification.score != null && c.verification.method === "semantic" && ` (${c.verification.score.toFixed(2)})`}
          </div>
        )}
      </div>
    </li>
  );
}

const COLORS = ["hsl(226 71% 50%)", "hsl(16 80% 55%)", "hsl(152 55% 40%)", "hsl(280 55% 55%)"];

function MetricChart({ rows }: { rows: MetricRow[] }) {
  // Chart the first currency-like metric that several company/year points share.
  const byMetric = new Map<string, MetricRow[]>();
  rows.forEach((r) => byMetric.set(r.metric, [...(byMetric.get(r.metric) ?? []), r]));
  const score = ([name, pts]: [string, MetricRow[]]) => pts.length + (/revenue|sales/i.test(name) ? 100 : 0);
  const [metric, pts] = [...byMetric.entries()].sort((a, b) => score(b) - score(a))[0] ?? [];
  if (!metric || pts.length < 2) return null;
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
  const keyOf = (r: MetricRow) => `${r.company ?? "—"}|${r.metric}|${r.unit}`;
  const groups = new Map<string, MetricRow[]>();
  rows.forEach((r) => groups.set(keyOf(r), [...(groups.get(keyOf(r)) ?? []), r]));
  return (
    <Table>
      <THead>
        <TR>
          <TH>Company</TH><TH>Metric</TH>
          {years.map((y) => <TH key={y} className="text-right">{y}</TH>)}
          <TH>Source</TH>
        </TR>
      </THead>
      <TBody>
        {[...groups.entries()].map(([k, pts]) => (
          <TR key={k}>
            <TD className="whitespace-nowrap">{pts[0].company ?? "—"}</TD>
            <TD>{pts[0].metric} <span className="text-xs text-muted-foreground">({pts[0].unit || "value"})</span></TD>
            {years.map((y) => {
              const p = pts.find((x) => x.financial_year === y);
              return <TD key={y} className="text-right tabular-nums">{p ? p.value.toLocaleString(undefined, { maximumFractionDigits: 1 }) : "—"}</TD>;
            })}
            <TD>{[...new Set(pts.map((p) => p.evidence_id))].map((id) => <Cite key={id} id={id} onCite={onCite} />)}</TD>
          </TR>
        ))}
      </TBody>
    </Table>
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
              {report.mode === "llm" ? "LLM mode" : "Extractive demo mode"}
            </Badge>
            <Badge variant="outline">{report.methodology.retrieval}</Badge>
            <Badge variant="outline">{report.methodology.verification_attempts} verification pass(es)</Badge>
          </div>
          <CardTitle className="pt-2 text-base">Executive summary</CardTitle>
        </CardHeader>
        <CardContent>
          <p className="text-sm leading-relaxed">{report.executive_summary}</p>
        </CardContent>
      </Card>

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
                ? "Generated by the LLM from verified findings only."
                : "Rule-based templates over verified findings (no LLM configured)."}
            </CardDescription>
          </CardHeader>
          <CardContent>
            {report.recommendations.items.length ? (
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
