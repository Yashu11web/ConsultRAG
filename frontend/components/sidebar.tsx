"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { useTheme } from "next-themes";
import {
  Activity, BarChart3, FileText, FlaskConical, History, LayoutDashboard, Menu, Moon, Search, Settings, Sun, X,
} from "lucide-react";
import { api } from "@/lib/api";
import type { LLMStatus, Mode } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";

const NAV = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/documents", label: "Documents", icon: FileText },
  { href: "/research", label: "Research Studio", icon: Search },
  { href: "/monitor", label: "Agent Monitor", icon: Activity },
  { href: "/evaluation", label: "Evaluation Lab", icon: FlaskConical },
  { href: "/history", label: "History", icon: History },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function ModeBadge({ mode, model }: { mode: Mode | null; model?: string | null }) {
  if (!mode) return <Badge variant="outline">connecting…</Badge>;
  return mode === "llm" ? (
    <Badge variant="success" title="Agents call the local LLM; deterministic checks still run">
      Local LLM mode{model ? ` · ${model}` : ""}
    </Badge>
  ) : (
    <Badge variant="warning" title="Rule-based agents: deterministic extraction, no model calls, no generated text">
      Deterministic mode
    </Badge>
  );
}

/** Small status line for the configured LLM: green = reachable and model pulled. */
export function LLMHealthDot({ status }: { status: LLMStatus | null }) {
  if (!status || !status.llm_configured) return null;
  const h = status.health;
  const ok = status.llm_available && (h?.checked ? h.reachable && h.model_available : true);
  return (
    <div className="flex items-center gap-1.5 px-1 text-[11px] text-muted-foreground" title={h?.error ?? undefined}>
      <span className={cn("size-2 rounded-full", ok ? "bg-success" : "bg-destructive")} />
      {status.provider} · {status.model} {ok ? (h?.checked ? "ready" : "configured") : "unavailable"}
    </div>
  );
}

export function Sidebar() {
  const pathname = usePathname();
  const { resolvedTheme, setTheme } = useTheme();
  const [mode, setMode] = useState<Mode | null>(null);
  const [llm, setLlm] = useState<LLMStatus | null>(null);
  const [offline, setOffline] = useState(false);
  const [open, setOpen] = useState(false);
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
    api.settings().then((s) => setMode(s.mode)).catch(() => setOffline(true));
    api.llmStatus().then(setLlm).catch(() => undefined);
  }, []);
  useEffect(() => setOpen(false), [pathname]);

  const nav = (
    <nav className="flex flex-col gap-0.5">
      {NAV.map(({ href, label, icon: Icon }) => {
        const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
        return (
          <Link
            key={href}
            href={href}
            className={cn(
              "flex items-center gap-2.5 rounded-md px-3 py-2 text-sm transition-colors",
              active ? "bg-accent font-medium text-accent-foreground" : "text-muted-foreground hover:bg-muted hover:text-foreground",
            )}
          >
            <Icon className="size-4" />
            {label}
          </Link>
        );
      })}
    </nav>
  );

  const footer = (
    <div className="mt-auto space-y-3 border-t pt-4">
      <div className="flex items-center justify-between px-1">
        {offline ? <Badge variant="destructive">API offline</Badge> : <ModeBadge mode={mode} model={llm?.model} />}
        <button
          aria-label="Toggle theme"
          className="rounded-md p-1.5 text-muted-foreground hover:bg-muted"
          onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
        >
          {mounted && resolvedTheme === "dark" ? <Sun className="size-4" /> : <Moon className="size-4" />}
        </button>
      </div>
      <LLMHealthDot status={llm} />
    </div>
  );

  const brand = (
    <Link href="/" className="flex items-center gap-2 px-2">
      <div className="flex size-8 items-center justify-center rounded-md bg-primary text-primary-foreground">
        <BarChart3 className="size-4" />
      </div>
      <div>
        <div className="text-sm font-semibold leading-tight">ConsultRAG</div>
        <div className="text-[11px] text-muted-foreground">Multi-agent research</div>
      </div>
    </Link>
  );

  return (
    <>
      <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b bg-card px-4 lg:hidden">
        {brand}
        <button aria-label="Open menu" onClick={() => setOpen(true)} className="rounded-md p-2 hover:bg-muted">
          <Menu className="size-5" />
        </button>
      </header>
      {open && (
        <div className="fixed inset-0 z-40 bg-black/40 lg:hidden" onClick={() => setOpen(false)}>
          <aside className="flex h-full w-64 flex-col gap-6 bg-card p-4" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              {brand}
              <button aria-label="Close menu" onClick={() => setOpen(false)} className="rounded-md p-1 hover:bg-muted">
                <X className="size-5" />
              </button>
            </div>
            {nav}
            {footer}
          </aside>
        </div>
      )}
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col gap-6 border-r bg-card p-4 lg:flex">
        {brand}
        {nav}
        {footer}
      </aside>
    </>
  );
}
