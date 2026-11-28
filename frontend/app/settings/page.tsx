"use client";
import { useEffect, useState } from "react";
import { CheckCircle2, CircleHelp, KeyRound, RefreshCw, XCircle } from "lucide-react";
import { api } from "@/lib/api";
import type { LLMStatus, SettingsView } from "@/lib/types";
import { ModeBadge } from "@/components/sidebar";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorBox, PageHeader, Skeleton, Spinner } from "@/components/ui/misc";

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-4 border-b py-2 text-sm last:border-0">
      <span className="text-muted-foreground">{k}</span>
      <span className="text-right font-mono text-xs">{v}</span>
    </div>
  );
}

function Check({ ok, label }: { ok: boolean | null | undefined; label: string }) {
  const Icon = ok === true ? CheckCircle2 : ok === false ? XCircle : CircleHelp;
  const cls = ok === true ? "text-success" : ok === false ? "text-destructive" : "text-muted-foreground";
  return (
    <div className="flex items-center gap-2 text-sm">
      <Icon className={`size-4 ${cls}`} />
      <span>{label}</span>
      <span className="text-xs text-muted-foreground">{ok === true ? "yes" : ok === false ? "no" : "not checked"}</span>
    </div>
  );
}

function HealthCard({ status, onRefresh, busy }: { status: LLMStatus; onRefresh: () => void; busy: boolean }) {
  const h = status.health;
  return (
    <Card className="lg:col-span-2">
      <CardHeader>
        <div className="flex items-center justify-between gap-2">
          <CardTitle>LLM provider health</CardTitle>
          <Button variant="outline" size="sm" onClick={onRefresh} disabled={busy}>{busy ? <Spinner /> : <RefreshCw />} Check again</Button>
        </div>
        <CardDescription>
          Live check of the configured model. If it is unusable, LLM-mode runs fail immediately with the reason — they never
          silently become deterministic runs. At most {status.max_concurrent_llm_calls} LLM call(s) run at once.
        </CardDescription>
      </CardHeader>
      <CardContent>
        {!status.llm_configured || !h ? (
          <p className="text-sm text-muted-foreground">No LLM provider configured — only deterministic mode is available.</p>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <Row k="Provider" v={status.provider ?? "—"} />
              <Row k="Model" v={status.model ?? "—"} />
              <Row k="Endpoint" v={h.base_url ?? "provider default"} />
              {h.version && <Row k="Server version" v={h.version} />}
              {h.latency_ms != null && <Row k="Health-check latency" v={`${Math.round(h.latency_ms)} ms`} />}
            </div>
            <div className="space-y-2">
              <Check ok={h.configured} label="Configured" />
              <Check ok={h.checked ? h.reachable : null} label="Server reachable" />
              <Check ok={h.checked ? h.model_available : null} label="Model available" />
              {!h.checked && h.configured && (
                <p className="text-xs text-muted-foreground">Hosted providers are not called by the health check (it would need the key and cost money).</p>
              )}
              {h.error && <ErrorBox message={h.error} />}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

export default function SettingsPage() {
  const [s, setS] = useState<SettingsView | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [status, setStatus] = useState<LLMStatus | null>(null);
  const [checking, setChecking] = useState(false);
  const refresh = () => {
    setChecking(true);
    api.llmStatus().then(setStatus).catch((e) => setErr(e.message)).finally(() => setChecking(false));
  };
  useEffect(() => {
    api.settings().then(setS).catch((e) => setErr(e.message));
    refresh();
  }, []);

  return (
    <>
      <PageHeader title="Settings" description="Read-only view of the backend configuration. Change values in the backend .env file and restart." />
      {err && <ErrorBox message={err} />}
      {!s && !err && <Skeleton className="h-64" />}
      {s && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card className="lg:col-span-2">
            <CardHeader>
              <div className="flex flex-wrap items-center gap-2">
                <CardTitle>Execution mode</CardTitle><ModeBadge mode={s.mode} model={status?.model} />
                <span className="text-xs text-muted-foreground">default for new runs · available: {(s.modes_available ?? ["deterministic"]).join(", ")}</span>
              </div>
              <CardDescription>{s.mode_description}</CardDescription>
            </CardHeader>
            <CardContent className="text-sm text-muted-foreground">
              <div className="flex items-start gap-2 rounded-md bg-muted p-3">
                <KeyRound className="mt-0.5 size-4 shrink-0" />
                <p>
                  Local LLM mode: set <code>LLM_PROVIDER=ollama</code> and <code>LLM_MODEL=qwen3:4b</code> in the backend <code>.env</code> (no key).
                  Hosted providers (<code>anthropic</code>, <code>openai</code>) also need <code>LLM_API_KEY</code>, which stays on the server — this page
                  only shows whether one is set. Each research run can still choose deterministic mode in the Research Studio.
                </p>
              </div>
            </CardContent>
          </Card>
          {status && <HealthCard status={status} onRefresh={refresh} busy={checking} />}
          <Card>
            <CardHeader><CardTitle>Models</CardTitle></CardHeader>
            <CardContent>
              <Row k="LLM provider" v={s.llm_provider ?? "—"} />
              <Row k="LLM model" v={s.llm_model ?? "—"} />
              <Row k="API key configured" v={s.llm_key_configured ? "yes" : "no"} />
              <Row k="Embedding model" v={s.embedding_model} />
              <Row k="Reranker" v={s.reranker_model} />
              {s.llm_num_ctx != null && <Row k="LLM context window / thinking" v={`${s.llm_num_ctx} tokens / ${s.llm_think ? "on" : "off"}`} />}
              {s.llm_timeout_s != null && <Row k="LLM call / run timeout" v={`${s.llm_timeout_s}s / ${s.research_timeout_s}s`} />}
              {s.max_concurrent_llm_calls != null && <Row k="Concurrent LLM calls" v={s.max_concurrent_llm_calls} />}
              {s.researcher_llm_rounds != null && <Row k="Researcher LLM review rounds" v={s.researcher_llm_rounds} />}
              {s.verifier_llm_scope && <Row k="LLM critique scope" v={s.verifier_llm_scope} />}
            </CardContent>
          </Card>
          <Card>
            <CardHeader><CardTitle>Retrieval & agents</CardTitle></CardHeader>
            <CardContent>
              <Row k="Vector store" v={s.vector_store} />
              <Row k="Chunk size / overlap (words)" v={`${s.chunk_size_words} / ${s.chunk_overlap_words}`} />
              <Row k="Default top-K" v={s.default_top_k} />
              <Row k="RRF k" v={s.rrf_k} />
              <Row k="Max research tasks per run" v={s.max_research_tasks} />
              <Row k="Parallel researchers (batch size)" v={s.max_parallel_researchers} />
              <Row k="Max verification retries" v={s.max_verification_retries} />
              <Row k="Semantic support threshold" v={s.verifier_support_threshold} />
              <Row k="Max upload size" v={`${s.max_upload_mb} MB`} />
            </CardContent>
          </Card>
        </div>
      )}
    </>
  );
}
