"use client";
import { useEffect, useState } from "react";
import { KeyRound } from "lucide-react";
import { api } from "@/lib/api";
import type { SettingsView } from "@/lib/types";
import { ModeBadge } from "@/components/sidebar";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorBox, PageHeader, Skeleton } from "@/components/ui/misc";

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-4 border-b py-2 text-sm last:border-0">
      <span className="text-muted-foreground">{k}</span>
      <span className="text-right font-mono text-xs">{v}</span>
    </div>
  );
}

export default function SettingsPage() {
  const [s, setS] = useState<SettingsView | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api.settings().then(setS).catch((e) => setErr(e.message));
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
              <div className="flex items-center gap-2"><CardTitle>Execution mode</CardTitle><ModeBadge mode={s.mode} /></div>
              <CardDescription>{s.mode_description}</CardDescription>
            </CardHeader>
            <CardContent className="text-sm text-muted-foreground">
              <div className="flex items-start gap-2 rounded-md bg-muted p-3">
                <KeyRound className="mt-0.5 size-4 shrink-0" />
                <p>
                  To enable LLM mode set <code>LLM_PROVIDER</code> (anthropic or openai), <code>LLM_MODEL</code> and <code>LLM_API_KEY</code> in the
                  backend <code>.env</code>. The key stays on the server; this page only shows whether one is configured.
                </p>
              </div>
            </CardContent>
          </Card>
          <Card>
            <CardHeader><CardTitle>Models</CardTitle></CardHeader>
            <CardContent>
              <Row k="LLM provider" v={s.llm_provider ?? "—"} />
              <Row k="LLM model" v={s.llm_model ?? "—"} />
              <Row k="API key configured" v={s.llm_key_configured ? "yes" : "no"} />
              <Row k="Embedding model" v={s.embedding_model} />
              <Row k="Reranker" v={s.reranker_model} />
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
