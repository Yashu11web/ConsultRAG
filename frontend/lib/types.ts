export type Mode = "llm" | "extractive";

export interface DocumentRow {
  id: string;
  name: string;
  size_bytes: number;
  pages: number;
  chunks: number;
  company: string | null;
  financial_year: string | null;
  status: "processing" | "indexed" | "failed";
  error: string | null;
  uploaded_at: string;
  sections?: { section: string | null; chunks: number; first_page: number }[];
}

export interface Evidence {
  evidence_id: string;
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number;
  text: string;
  company: string | null;
  financial_year: string | null;
  section: string | null;
  retrieval_method: string;
  score: number;
  task_id: string | null;
}

export interface ReportClaim {
  claim_id: string;
  text: string;
  kind: "fact" | "computed" | "interpretation";
  kind_label: string;
  topic: string;
  company: string | null;
  evidence_ids: string[];
  verification: { method: string; reason: string; score: number | null } | null;
}

export interface MetricRow {
  company: string | null;
  metric: string;
  financial_year: string;
  value: number;
  unit: string;
  evidence_id: string;
}

export interface Report {
  title: string;
  query: string;
  mode: Mode;
  executive_summary: string;
  methodology: {
    retrieval: string;
    tasks: { task_id: string; query: string; topic: string; company: string | null }[];
    companies: string[];
    financial_years: string[];
    verification_attempts: number;
    description: string;
  };
  findings: Record<string, ReportClaim[]>;
  metrics_table: MetricRow[];
  trends: ReportClaim[];
  risks: ReportClaim[];
  opportunities: ReportClaim[];
  recommendations: { source: "llm" | "heuristic"; items: { text: string; based_on?: string[] }[] };
  limitations: string[];
  verification: { verdict: "PASS" | "FAIL"; checked: number; supported: number; flagged: number };
  flagged_claims: ReportClaim[];
  references: { evidence_id: string; document_id: string; document_name: string; page_number: number; company: string | null; excerpt: string }[];
  stats: {
    latency_ms: number;
    retrieval_ms: number[];
    evidence_count: number;
    tokens: { input: number; output: number; total: number; llm_calls: number };
  };
  evidence: Evidence[];
}

export interface RunEvent {
  id: number;
  run_id: string;
  ts: string;
  agent: string;
  status: "pending" | "running" | "completed" | "failed" | "info";
  message: string;
  data: Record<string, unknown> | null;
}

export interface Run {
  id: string;
  query: string;
  status: "running" | "completed" | "failed";
  mode: Mode;
  config: { top_k: number; retrieval: string; document_ids: string[] | null; companies: string[] | null; financial_years: string[] | null };
  report: Report | null;
  verification: unknown;
  error: string | null;
  latency_ms: number | null;
  tokens: number | null;
  created_at: string;
  finished_at: string | null;
  events?: RunEvent[];
}

export interface HistoryRow {
  id: string;
  query: string;
  status: Run["status"];
  mode: Mode;
  latency_ms: number | null;
  tokens: number | null;
  created_at: string;
  finished_at: string | null;
  error: string | null;
  verdict: "PASS" | "FAIL" | null;
  supported: number | null;
  checked: number | null;
}

export interface Stats {
  documents: number;
  pages: number;
  chunks: number;
  companies: number;
  vectors: number | null;
  runs: number;
  runs_completed: number;
  runs_failed: number;
  avg_latency_ms: number | null;
  tokens: number;
  claims_checked: number;
  claims_supported: number;
  support_rate: number | null;
  by_company: { company: string; docs: number; chunks: number }[];
  runs_per_day: { day: string; runs: number }[];
  recent_runs: HistoryRow[];
  mode: Mode;
}

export interface EvalSummary {
  recall_at_k: number | null;
  mrr: number | null;
  latency_ms: number | null;
  latency_p95_ms: number | null;
  citation_accuracy: number | null;
  faithfulness: number | null;
  tokens: number | null;
  n: number;
  mode?: Mode;
}

export interface EvalResult {
  id: string;
  created_at: string;
  dataset: string;
  top_k: number;
  questions: number;
  summary: Record<string, EvalSummary>;
  per_question: Record<string, unknown>[];
  notes: Record<string, string>;
}

export interface SettingsView {
  mode: Mode;
  mode_description: string;
  llm_provider: string | null;
  llm_model: string | null;
  llm_key_configured: boolean;
  embedding_model: string;
  reranker_model: string;
  vector_store: string;
  chunk_size_words: number;
  chunk_overlap_words: number;
  default_top_k: number;
  rrf_k: number;
  max_verification_retries: number;
  verifier_support_threshold: number;
  max_upload_mb: number;
}
