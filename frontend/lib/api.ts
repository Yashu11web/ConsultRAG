// All calls go to /api/* on the Next server, which proxies to FastAPI (see next.config.mjs).
import type { DocumentRow, EvalResult, HistoryRow, LibraryYears, LLMStatus, Run, SettingsView, Stats } from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, { cache: "no-store", ...init });
  } catch {
    throw new ApiError(0, "Cannot reach the backend. Is the API running on port 8000?");
  }
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* non-JSON error */
    }
    throw new ApiError(res.status, msg || `Request failed (${res.status})`);
  }
  if (res.status === 204) return undefined as T;
  return res.json();
}

const json = (body: unknown, method = "POST"): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  settings: () => req<SettingsView>("/settings"),
  llmStatus: () => req<LLMStatus>("/llm/status"),
  stats: () => req<Stats>("/stats"),
  documents: () => req<DocumentRow[]>("/documents"),
  document: (id: string) => req<DocumentRow>(`/documents/${id}`),
  upload: (file: File, company?: string, year?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    if (company) fd.append("company", company);
    if (year) fd.append("financial_year", year);
    return req<DocumentRow>("/documents", { method: "POST", body: fd });
  },
  updateDocument: (id: string, body: { company?: string; financial_year?: string }) =>
    req<DocumentRow>(`/documents/${id}`, json(body, "PATCH")),
  deleteDocument: (id: string) => req<void>(`/documents/${id}`, { method: "DELETE" }),
  startResearch: (body: {
    query: string;
    document_ids?: string[];
    companies?: string[];
    financial_years?: string[];
    report_years?: string[];
    mode?: "deterministic" | "llm";
    top_k?: number;
    retrieval?: string;
  }) => req<{ run_id: string }>("/research", json(body)),
  libraryYears: () => req<LibraryYears>("/library/years"),
  run: (id: string) => req<Run>(`/research/${id}`),
  history: () => req<HistoryRow[]>("/history"),
  deleteRun: (id: string) => req<void>(`/history/${id}`, { method: "DELETE" }),
  evalResults: () => req<EvalResult[]>("/evaluation/results"),
  runEval: (body: { top_k: number; include_pipeline: boolean; modes?: ("deterministic" | "llm")[]; question_ids?: string[] }) =>
    req<EvalResult>("/evaluation/run", json(body)),
};

export const fileUrl = (docId: string, page?: number) =>
  `/api/documents/${docId}/file${page ? `#page=${page}` : ""}`;
export const exportUrl = (runId: string, format: "md" | "pdf") => `/api/research/${runId}/export?format=${format}`;
