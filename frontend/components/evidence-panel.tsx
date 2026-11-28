"use client";
import { ExternalLink, FileText, X } from "lucide-react";
import { fileUrl } from "@/lib/api";
import type { Evidence } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

/** Evidence explorer: the selected passage plus the source PDF opened at the cited page. */
export function EvidenceViewer({ evidence, onClose }: { evidence: Evidence; onClose: () => void }) {
  return (
    <div className="flex h-full flex-col rounded-lg border bg-card shadow-sm">
      <div className="flex items-start justify-between gap-2 border-b p-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge>{evidence.evidence_id}</Badge>
            <span className="truncate text-sm font-medium">{evidence.document_name}</span>
          </div>
          <div className="mt-1 flex flex-wrap gap-1.5 text-[11px] text-muted-foreground">
            <span>Page {evidence.page_number}</span>
            {evidence.section && <span>· {evidence.section}</span>}
            {evidence.company && <span>· {evidence.company}</span>}
            <span>· {evidence.retrieval_method} score {evidence.score.toFixed(3)}</span>
            {evidence.retrieved_by && <span>· {evidence.retrieved_by === "baseline" ? "baseline retrieval" : `LLM-requested ${evidence.retrieved_by}`}</span>}
          </div>
        </div>
        <div className="flex gap-1">
          <Button asChild variant="ghost" size="icon" title="Open PDF in a new tab">
            <a href={fileUrl(evidence.document_id, evidence.page_number)} target="_blank" rel="noreferrer">
              <ExternalLink />
            </a>
          </Button>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close evidence">
            <X />
          </Button>
        </div>
      </div>
      <blockquote className="max-h-48 overflow-y-auto border-b bg-muted/40 p-3 text-xs leading-relaxed">{evidence.text}</blockquote>
      <iframe
        key={`${evidence.document_id}-${evidence.page_number}`}
        title={`${evidence.document_name} page ${evidence.page_number}`}
        src={fileUrl(evidence.document_id, evidence.page_number)}
        className="min-h-[420px] w-full flex-1 rounded-b-lg"
      />
    </div>
  );
}

export function EvidenceList({
  evidence,
  activeId,
  onSelect,
}: {
  evidence: Evidence[];
  activeId?: string;
  onSelect: (e: Evidence) => void;
}) {
  return (
    <ul className="divide-y">
      {evidence.map((e) => (
        <li key={e.evidence_id}>
          <button
            onClick={() => onSelect(e)}
            className={cn("w-full px-3 py-2.5 text-left hover:bg-muted/60", activeId === e.evidence_id && "bg-accent")}
          >
            <div className="flex items-center gap-2 text-xs">
              <Badge variant="secondary">{e.evidence_id}</Badge>
              <FileText className="size-3.5 text-muted-foreground" />
              <span className="truncate font-medium">{e.document_name}</span>
              <span className="shrink-0 text-muted-foreground">p.{e.page_number}</span>
              <span className="ml-auto shrink-0 font-mono text-[10px] text-muted-foreground">{e.score.toFixed(3)}</span>
            </div>
            <p className="mt-1 line-clamp-2 text-xs text-muted-foreground">{e.text}</p>
            {e.retrieved_by && e.retrieved_by !== "baseline" && (
              <p className="mt-1 truncate font-mono text-[10px] text-primary" title="Requested by the LLM researcher, executed by Python">
                LLM-requested: {e.retrieved_by}
              </p>
            )}
          </button>
        </li>
      ))}
    </ul>
  );
}
