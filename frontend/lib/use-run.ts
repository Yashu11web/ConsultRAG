"use client";
import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Run, RunEvent } from "./types";

/** Live run state: streams agent events over SSE and falls back to polling. */
export function useRun(runId: string | null) {
  const [run, setRun] = useState<Run | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const seen = useRef<Set<number>>(new Set());

  useEffect(() => {
    if (!runId) return;
    let cancelled = false;
    let poll: ReturnType<typeof setInterval> | null = null;
    let es: EventSource | null = null;
    seen.current = new Set();
    setRun(null);
    setEvents([]);
    setError(null);

    const addEvents = (evs: RunEvent[]) => {
      const fresh = evs.filter((e) => !seen.current.has(e.id));
      fresh.forEach((e) => seen.current.add(e.id));
      if (fresh.length) setEvents((prev) => [...prev, ...fresh].sort((a, b) => a.id - b.id));
    };

    const refresh = async () => {
      try {
        const r = await api.run(runId);
        if (cancelled) return;
        setRun(r);
        addEvents(r.events ?? []);
        if (r.status !== "running") {
          if (poll) clearInterval(poll);
          es?.close();
        }
        return r;
      } catch (e) {
        if (!cancelled) setError((e as Error).message);
      }
    };

    refresh().then((r) => {
      if (cancelled || !r || r.status !== "running") return;
      es = new EventSource(`/api/research/${runId}/events`);
      es.addEventListener("agent", (m) => addEvents([JSON.parse((m as MessageEvent).data)]));
      es.addEventListener("done", () => {
        es?.close();
        refresh();
      });
      es.onerror = () => {
        // proxies sometimes break SSE — fall back to polling
        es?.close();
        if (!poll) poll = setInterval(refresh, 1000);
      };
    });

    return () => {
      cancelled = true;
      es?.close();
      if (poll) clearInterval(poll);
    };
  }, [runId]);

  return { run, events, error };
}
