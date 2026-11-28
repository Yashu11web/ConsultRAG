/** "extractive" is how runs before v1.1 stored deterministic mode. */
export type Mode = "llm" | "deterministic" | "extractive";
export type StageSource = "llm" | "rule" | "rule_fallback" | "rule+llm" | "partial";

export const isLLM = (m: Mode | null | undefined) => m === "llm";
export const modeLabel = (m: Mode | null | undefined, model?: string | null) =>
  m === "llm" ? `Local LLM mode${model ? ` · ${model}` : ""}` : "Deterministic mode";

export interface LLMHealth {
  provider?: string;
  model?: string | null;
  base_url?: string | null;
  configured: boolean;
  checked: boolean; // false = configuration only (hosted providers are not called)
  reachable: boolean | null;
  model_available: boolean | null;
  version?: string | null;
  latency_ms?: number | null;
  error: string | null;
}

export interface LLMStatus {
  llm_configured: boolean;
  llm_available: boolean;
  default_mode: "llm" | "deterministic";
  provider: string | null;
  model: string | null;
  max_concurrent_llm_calls: number;
  health: LLMHealth | null;
}

export interface ResearchTrace {
  round: number;
  assessment?: "sufficient" | "missing";
  missing?: string;
  error?: string;
  checklist?: { item: string; found: boolean }[];
  actions: { call: string; tool: string; proposed_by: "llm"; executed_by: "python"; status: "executed" | "rejected";
    error: string | null; hits: number; new_passages: number }[];
}

export interface NarrativeSection {
  text: string;
  claim_ids: string[];
  evidence_ids: string[];
  source: "llm" | "template";
  company?: string;
}

export interface Execution {
  mode: Mode;
  llm: { provider: string; model: string } | null;
  stages: Record<"planner" | "researcher" | "analyst" | "verifier" | "reporter", StageSource>;
  research_tasks_with_llm: string;
  llm_unavailable_reason: string | null;
  fallbacks: string[];
}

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
  retrieved_by?: string | null;
  retrieval_query?: string | null;
}

export interface ReportClaim {
  claim_id: string;
  text: string;
  kind: "fact" | "computed" | "interpretation";
  kind_label: string;
  topic: string;
  company: string | null;
  evidence_ids: string[];
  verification: { method: string; reason: string; score: number | null; llm_verdict?: string | null; llm_reason?: string | null } | null;
  origin?: "rule" | "llm";
}

export interface MetricRow {
  company: string | null;
  metric: string;
  financial_year: string;
  value: number;
  unit: string;
  evidence_id: string;
  unit_kind?: "currency" | "percent" | "quantity" | "unknown";
  currency?: string | null;
  scale?: string | null;
  basis?: "consolidated" | "standalone" | null;
  document_id?: string | null;
  document_name?: string | null;
  page_number?: number | null;
}

export interface DataIssue {
  kind: "missing_year" | "no_figures" | "conflict" | "incompatible_units" | "not_comparable" | "no_evidence"
    | "skipped_task" | "unknown_company";
  company: string | null;
  metric: string | null;
  financial_year: string | null;
  detail: string;
  evidence_ids: string[];
}

export interface CoverageRow {
  task_id: string | null;
  company: string | null;
  topic: string;
  status: "researched" | "no_evidence" | "skipped" | "failed";
  detail: string;
}

export interface YearScope {
  financial_years: string[];
  year_source: "user" | "query" | "none";
  report_years: string[];
  note: string;
}

export interface Report {
  title: string;
  query: string;
  mode: Mode;
  executive_summary: string;
  methodology: {
    retrieval: string;
    tasks: { task_id: string; query: string; topic: string; company: string | null; financial_years?: string[] }[];
    companies: string[];
    financial_years: string[];
    verification_attempts: number;
    task_limit?: number | null;
    year_scope?: YearScope;
    description: string;
  };
  findings: Record<string, ReportClaim[]>;
  metrics_table: MetricRow[];
  trends: ReportClaim[];
  risks: ReportClaim[];
  opportunities: ReportClaim[];
  recommendations: { source: "llm" | "heuristic"; items: { text: string; based_on?: string[] }[] };
  limitations: string[];
  coverage?: CoverageRow[];
  data_issues?: DataIssue[];
  narrative?: {
    source: "llm" | "template" | "template_fallback";
    note: string;
    rejected: { section: string; reason: string; text: string }[];
    sections: {
      executive_summary: NarrativeSection;
      company_comparison: NarrativeSection[];
      revenue_profitability: NarrativeSection | null;
      risk_analysis: NarrativeSection | null;
      growth_strategies: NarrativeSection | null;
      key_insights: NarrativeSection[];
      recommendations: NarrativeSection[];
    };
  };
  execution?: Execution;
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
  config: {
    top_k: number;
    retrieval: string;
    document_ids: string[] | null;
    companies: string[] | null;
    financial_years: string[] | null;
    report_years?: string[] | null;
    llm?: { provider: string; model: string } | null;
  };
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
  /** SELF-CHECK: share of claims the system's own verifier accepted. */
  verifier_pass_rate?: number | null;
  /** INDEPENDENT: share of hand-labelled answer facts stated correctly. */
  gold_fact_accuracy?: number | null;
  gold_facts?: { total: number; correct: number; contradicted: number; absent: number };
  /** Older results stored before the rename. */
  faithfulness?: number | null;
  tokens?: number | null;
  kind?: "retrieval" | "pipeline";
  model?: string | null;
  precision_at_k?: number | null;
  deterministic_pass_rate?: number | null;
  llm_critique_support_rate?: number | null;
  cost_usd?: number | null;
  failed_runs?: number;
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
  metric_kind?: Record<string, string>;
  question_ids?: string[];
  modes?: string[];
}

export interface LibraryYears {
  report_years: string[];
  fiscal_years: string[];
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
  modes_available?: ("deterministic" | "llm")[];
  max_concurrent_llm_calls?: number;
  researcher_llm_rounds?: number;
  verifier_llm_scope?: string;
  llm_think?: boolean;
  llm_num_ctx?: number;
  llm_timeout_s?: number;
  research_timeout_s?: number;
  max_research_tasks: number;
  max_parallel_researchers: number;
  verifier_support_threshold: number;
  max_upload_mb: number;
}
