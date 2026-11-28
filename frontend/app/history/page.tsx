"use client";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { Download, History, Trash2 } from "lucide-react";
import { api, exportUrl } from "@/lib/api";
import type { HistoryRow } from "@/lib/types";
import { fmtDate, fmtMs } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { EmptyState, ErrorBox, PageHeader, Skeleton } from "@/components/ui/misc";
import { Table, TBody, TD, TH, THead, TR } from "@/components/ui/table";

export default function HistoryPage() {
  const [rows, setRows] = useState<HistoryRow[] | null>(null);
  const [q, setQ] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const load = useCallback(() => {
    api.history().then(setRows).catch((e) => setErr(e.message));
  }, []);
  useEffect(load, [load]);

  const del = async (id: string) => {
    if (!window.confirm("Delete this run and its report?")) return;
    try {
      await api.deleteRun(id);
      load();
    } catch (e) {
      setErr((e as Error).message);
    }
  };
  const shown = rows?.filter((r) => r.query.toLowerCase().includes(q.toLowerCase()));

  return (
    <>
      <PageHeader title="History" description="Every research run with its verification outcome.">
        <Input placeholder="Search questions…" value={q} onChange={(e) => setQ(e.target.value)} className="w-64" />
      </PageHeader>
      {err && <ErrorBox message={err} />}
      {!rows && !err && <Skeleton className="h-64" />}
      {rows && rows.length === 0 && <EmptyState icon={History} title="No research runs yet" />}
      {shown && shown.length > 0 && (
        <Card>
          <Table>
            <THead><TR><TH>Question</TH><TH>Status</TH><TH>Verification</TH><TH>Mode</TH><TH className="text-right">Latency</TH><TH className="text-right">Tokens</TH><TH>Created</TH><TH /></TR></THead>
            <TBody>
              {shown.map((r) => (
                <TR key={r.id}>
                  <TD className="max-w-[360px]"><Link href={`/research/${r.id}`} className="line-clamp-2 hover:text-primary hover:underline">{r.query}</Link>
                    {r.error && <div className="text-xs text-destructive">{r.error}</div>}</TD>
                  <TD><Badge variant={r.status === "completed" ? "success" : r.status === "failed" ? "destructive" : "default"}>{r.status}</Badge></TD>
                  <TD>{r.verdict ? <Badge variant={r.verdict === "PASS" ? "success" : "warning"}>{r.verdict} {r.supported}/{r.checked}</Badge> : "—"}</TD>
                  <TD className="text-xs">{r.mode === "llm" ? "Local LLM" : "Deterministic"}</TD>
                  <TD className="text-right tabular-nums">{fmtMs(r.latency_ms)}</TD>
                  <TD className="text-right tabular-nums">{r.tokens ?? 0}</TD>
                  <TD className="whitespace-nowrap text-xs text-muted-foreground">{fmtDate(r.created_at)}</TD>
                  <TD>
                    <div className="flex justify-end gap-1">
                      {r.status === "completed" && (
                        <Button asChild size="icon" variant="ghost" title="Download PDF"><a href={exportUrl(r.id, "pdf")}><Download /></a></Button>
                      )}
                      <Button size="icon" variant="ghost" onClick={() => del(r.id)} aria-label="Delete run"><Trash2 className="text-destructive" /></Button>
                    </div>
                  </TD>
                </TR>
              ))}
            </TBody>
          </Table>
        </Card>
      )}
    </>
  );
}
