"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { Activity, ArrowRight, Clock, Coins, FileText, Layers, ShieldCheck } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "@/lib/api";
import type { Stats } from "@/lib/types";
import { fmtDate, fmtMs, fmtPct } from "@/lib/utils";
import { ModeBadge } from "@/components/sidebar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState, ErrorBox, PageHeader, Skeleton, Stat } from "@/components/ui/misc";

const tooltip = { background: "hsl(var(--card))", border: "1px solid hsl(var(--border))", fontSize: 12 };

export default function Overview() {
  const [s, setS] = useState<Stats | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api.stats().then(setS).catch((e) => setErr(e.message));
  }, []);

  return (
    <>
      <PageHeader title="Overview" description="Live statistics from your document library and research runs.">
        {s && <ModeBadge mode={s.mode} />}
        <Button asChild><Link href="/research">New research <ArrowRight /></Link></Button>
      </PageHeader>
      {err && <ErrorBox message={err} />}
      {!s && !err && <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-24" />)}</div>}
      {s && (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Indexed documents" value={s.documents} hint={`${s.pages} pages · ${s.companies} companies`} icon={FileText} />
            <Stat label="Chunks / vectors" value={s.chunks} hint={s.vectors != null ? `${s.vectors} vectors in Qdrant` : "vector store unavailable"} icon={Layers} />
            <Stat label="Research runs" value={s.runs} hint={`${s.runs_completed} completed · ${s.runs_failed} failed`} icon={Activity} />
            <Stat label="Claim support rate" value={fmtPct(s.support_rate)} hint={`${s.claims_supported}/${s.claims_checked} claims verified`} icon={ShieldCheck} />
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <Stat label="Average run latency" value={fmtMs(s.avg_latency_ms)} icon={Clock} />
            <Stat label="LLM tokens used" value={s.tokens.toLocaleString()} hint={s.mode === "extractive" ? "0 in extractive demo mode" : "as reported by the provider"} icon={Coins} />
          </div>

          {s.documents === 0 ? (
            <EmptyState icon={FileText} title="No documents yet">
              Upload annual reports on the <Link className="text-primary underline" href="/documents">Documents</Link> page, or run{" "}
              <code className="rounded bg-muted px-1">python scripts/load_sample_documents.py</code> to load the fictional sample library.
            </EmptyState>
          ) : (
            <div className="grid gap-4 lg:grid-cols-2">
              <Card>
                <CardHeader><CardTitle>Chunks by company</CardTitle><CardDescription>Indexed passages per company tag</CardDescription></CardHeader>
                <CardContent className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={s.by_company} layout="vertical" margin={{ left: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 11 }} stroke="hsl(var(--muted-foreground))" allowDecimals={false} />
                      <YAxis type="category" dataKey="company" tick={{ fontSize: 11 }} width={140} stroke="hsl(var(--muted-foreground))" />
                      <Tooltip contentStyle={tooltip} />
                      <Bar dataKey="chunks" fill="hsl(226 71% 50%)" radius={[0, 3, 3, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
              <Card>
                <CardHeader><CardTitle>Research runs per day</CardTitle><CardDescription>Last 14 active days</CardDescription></CardHeader>
                <CardContent className="h-64">
                  {s.runs_per_day.length ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={s.runs_per_day}>
                        <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                        <XAxis dataKey="day" tick={{ fontSize: 11 }} stroke="hsl(var(--muted-foreground))" />
                        <YAxis tick={{ fontSize: 11 }} allowDecimals={false} stroke="hsl(var(--muted-foreground))" width={30} />
                        <Tooltip contentStyle={tooltip} />
                        <Bar dataKey="runs" fill="hsl(152 55% 40%)" radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : <p className="text-sm text-muted-foreground">No runs yet.</p>}
                </CardContent>
              </Card>
            </div>
          )}

          <Card>
            <CardHeader><CardTitle>Recent research</CardTitle></CardHeader>
            <CardContent>
              {s.recent_runs.length ? (
                <ul className="divide-y">
                  {s.recent_runs.map((r) => (
                    <li key={r.id}>
                      <Link href={`/research/${r.id}`} className="flex flex-wrap items-center gap-2 py-2.5 hover:text-primary">
                        <span className="min-w-0 flex-1 truncate text-sm">{r.query}</span>
                        {r.verdict && <Badge variant={r.verdict === "PASS" ? "success" : "warning"}>{r.verdict} {r.supported}/{r.checked}</Badge>}
                        {r.status !== "completed" && <Badge variant={r.status === "failed" ? "destructive" : "default"}>{r.status}</Badge>}
                        <span className="text-xs text-muted-foreground">{fmtDate(r.created_at)}</span>
                      </Link>
                    </li>
                  ))}
                </ul>
              ) : <p className="text-sm text-muted-foreground">Nothing yet — start in the Research Studio.</p>}
            </CardContent>
          </Card>
        </div>
      )}
    </>
  );
}
