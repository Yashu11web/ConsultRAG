"use client";
import { CheckCircle2, CircleDashed, FileSearch, ListTree, Microscope, PenLine, ShieldCheck, XCircle } from "lucide-react";
import type { RunEvent } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Spinner } from "@/components/ui/misc";

const STAGES = [
  { key: "planner", label: "Planner", icon: ListTree, desc: "Decomposes the question" },
  { key: "researcher", label: "Researchers", icon: FileSearch, desc: "Parallel hybrid retrieval" },
  { key: "analyst", label: "Analyst", icon: Microscope, desc: "Facts · calculations · interpretation" },
  { key: "verifier", label: "Verifier", icon: ShieldCheck, desc: "Checks claims vs evidence" },
  { key: "reporter", label: "Reporter", icon: PenLine, desc: "Writes the verified report" },
] as const;

type StageState = "idle" | "running" | "done" | "failed" | "warn";

function stageState(key: string, events: RunEvent[], runStatus?: string): StageState {
  const evs = events.filter((e) => e.agent === key || e.agent.startsWith(key + ":"));
  if (!evs.length) return "idle";
  if (key === "researcher") {
    const lastByWorker = new Map<string, RunEvent>();
    evs.forEach((e) => lastByWorker.set(e.agent, e));
    const anyRunning = [...lastByWorker.values()].some((e) => e.status === "running");
    if (anyRunning) return runStatus === "failed" ? "failed" : "running";
    return "done";
  }
  const last = evs[evs.length - 1];
  if (last.status === "running") return runStatus === "failed" ? "failed" : "running";
  if (last.status === "failed") return "failed";
  if (key === "verifier" && last.message.startsWith("FAIL")) return "warn";
  return "done";
}

export function AgentPipeline({ events, status }: { events: RunEvent[]; status?: string }) {
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
      {STAGES.map(({ key, label, icon: Icon, desc }) => {
        const st = stageState(key, events, status);
        const workers = key === "researcher" ? new Set(events.filter((e) => e.agent.startsWith("researcher:")).map((e) => e.agent)).size : 0;
        return (
          <div
            key={key}
            className={cn(
              "rounded-lg border p-3 transition-colors",
              st === "running" && "border-primary/50 bg-primary/5",
              st === "done" && "border-success/40 bg-success/5",
              st === "warn" && "border-warning/50 bg-warning/5",
              st === "failed" && "border-destructive/50 bg-destructive/5",
            )}
          >
            <div className="flex items-center justify-between">
              <Icon className="size-4 text-muted-foreground" />
              {st === "running" && <Spinner className="text-primary" />}
              {st === "done" && <CheckCircle2 className="size-4 text-success" />}
              {st === "warn" && <CheckCircle2 className="size-4 text-warning" />}
              {st === "failed" && <XCircle className="size-4 text-destructive" />}
              {st === "idle" && <CircleDashed className="size-4 text-muted-foreground/50" />}
            </div>
            <div className="mt-2 text-sm font-medium">
              {label}
              {workers > 0 && <span className="ml-1 text-xs font-normal text-muted-foreground">×{workers}</span>}
            </div>
            <div className="text-[11px] text-muted-foreground">{desc}</div>
          </div>
        );
      })}
    </div>
  );
}

const DOT: Record<string, string> = {
  running: "bg-primary",
  completed: "bg-success",
  failed: "bg-destructive",
  info: "bg-warning",
  pending: "bg-muted-foreground",
};

export function EventLog({ events }: { events: RunEvent[] }) {
  if (!events.length) return <p className="text-sm text-muted-foreground">Waiting for agents…</p>;
  const t0 = new Date(events[0].ts).getTime();
  return (
    <ol className="space-y-2">
      {events.map((e) => (
        <li key={e.id} className="flex gap-3 text-sm">
          <span className="w-14 shrink-0 pt-0.5 text-right font-mono text-[11px] tabular-nums text-muted-foreground">
            +{((new Date(e.ts).getTime() - t0) / 1000).toFixed(2)}s
          </span>
          <span className={cn("mt-1.5 size-2 shrink-0 rounded-full", DOT[e.status] ?? "bg-muted")} />
          <div className="min-w-0">
            <span className="font-mono text-xs font-medium">{e.agent}</span>{" "}
            <span className="text-muted-foreground">{e.message}</span>
          </div>
        </li>
      ))}
    </ol>
  );
}
