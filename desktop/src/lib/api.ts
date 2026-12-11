import * as React from "react"

/** The local FraudShield engine (FastAPI, backend/api/main.py). Everything stays on this PC. */
export const API_BASE = (localStorage.getItem("fs.api") || "http://127.0.0.1:8000").replace(/\/$/, "")

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message) }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`, { ...init, headers: { "Content-Type": "application/json", ...(init?.headers || {}) } })
  } catch {
    throw new ApiError(0, "The engine is not running on this PC.")
  }
  if (!res.ok) {
    const txt = await res.text()
    let msg = txt || res.statusText
    try { const j = JSON.parse(txt); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail) } catch { /* plain text */ }
    throw new ApiError(res.status, res.status >= 500 ? `The engine is running, but this request failed: ${msg}` : msg)
  }
  return res.json() as Promise<T>
}

export const post = <T,>(path: string, body: unknown) => api<T>(path, { method: "POST", body: JSON.stringify(body) })

/** Poll-friendly fetch hook. `every` (ms) re-fetches in the background without flashing the loading state. */
export function useApi<T>(path: string | null, every?: number) {
  const [data, setData] = React.useState<T | undefined>()
  const [error, setError] = React.useState<ApiError | undefined>()
  const [loading, setLoading] = React.useState(!!path)
  const [tick, setTick] = React.useState(0)
  React.useEffect(() => {
    if (!path) return
    let alive = true
    const load = (first: boolean) => {
      if (first) setLoading(true)
      api<T>(path).then((d) => { if (alive) { setData(d); setError(undefined) } })
        .catch((e: ApiError) => { if (alive) setError(e) })
        .finally(() => { if (alive && first) setLoading(false) })
    }
    load(true)
    const id = every ? window.setInterval(() => load(false), every) : undefined
    return () => { alive = false; if (id) window.clearInterval(id) }
  }, [path, every, tick])
  return { data, error, loading, reload: () => setTick((t) => t + 1) }
}

// ------------------------------------------------------------------ types
export interface OperatingPoint { threshold: number; precision: number; recall: number; f1: number; false_positive_rate: number; tp: number; fp: number; fn: number; tn: number }
export interface TestReport {
  n_test: number; n_test_positive: number; test_fraud_rate: number; roc_auc: number; pr_auc: number
  brier_calibrated: number; pr_auc_random_baseline: number; operating_points: Record<string, OperatingPoint>
}
export interface VersionSummary {
  version_id: string; status: "champion" | "challenger" | "retired"; feature_set: string; created_at: string
  n_train: number; n_synthetic_train: number; best_iteration: number; smoke?: boolean; note?: string
  pr_auc: number; roc_auc: number; recall_at_0_1pct_fpr: number
  adversarial_recall: number | null; adversarial_held_out_recall: number | null
  run_id?: string; model_family?: string; eer?: number | null
}
export type Registry = Record<string, { champion: string | null; versions: VersionSummary[] }>

export interface Source { kind: string; file?: string; rows?: number; bytes?: number; fingerprint?: string; rounds?: number; train_rows?: number; adv_probe_rows?: number }
export interface VersionFull {
  version_id: string; domain: string; feature_set: string; created_at: string; sources: Source[]; features: string[]
  n_train: number; n_train_fraud: number; n_synthetic_train: number; best_iteration: number; train_seconds: number
  test: TestReport; segment_axis: string; segments: Record<string, { n_fraud: number; recall: number }>
  adversarial: null | { n_probe_fraud_rows: number; "recall_at_fpr_0.1pct": number; recall_held_out_cells: number | null; recall_train_cells: number | null
    per_cell: Record<string, { n: number; recall: number; mean_score: number }> }
  top_features: { feature: string; gain: number }[]; status: string; note: string
}
type Triple = [number | null, number | null, number | null]
export interface LedgerEntry {
  at: string; domain: string; version_id: string; feature_set: string; promoted: boolean; decision: string
  system_actions: string[]; headline: { pr_auc: number; "recall_at_0.1pct_fpr": number }
  diff: {
    first_version: boolean; compared_to?: string; test_set_identical?: boolean
    data?: { sources_added: Source[]; sources_removed: Source[]; train_rows: [number, number]; train_fraud_rows: [number, number]; synthetic_train_rows: [number, number] }
    features?: { added: string[]; removed: string[]; feature_set: [string, string] }
    training?: { params_changed: Record<string, [unknown, unknown]>; best_iteration: [number, number] }
    metrics?: Record<string, Triple | [number | null, number | null]>
    segments?: Record<string, { recall: [number | null, number | null]; delta: number | null; n_fraud: number }>
    adversarial_cells?: Record<string, { recall: [number | null, number | null] }>
  }
}
export interface Dataset { domain: string; label: string; present: boolean; files: { name: string; bytes: number }[] }
export interface RedTeam {
  initialised: boolean; rounds?: number
  history?: { round: number; budget: number; allocation: Record<string, number>; rows: number }[]
  cells?: { cell: string; miss_prob: number | null; evidence: number; held_out: boolean }[]
}
export interface Job { job_id: string; kind: string; state: "running" | "succeeded" | "failed"; started_at: number; log_tail: string; meta: Record<string, unknown> }

export const DOMAIN_LABEL: Record<string, string> = {
  paysim: "PaySim · mobile money", ieee_cis: "IEEE-CIS · card not present", ulb_card: "ULB · European cards",
  baf: "BAF · account opening", elliptic: "Elliptic · bitcoin graph", ibm_aml: "IBM AML · laundering",
  voice: "Voice deepfake", face: "Synthetic face (KYC)", text: "Phishing / scam text", document: "Invoice tampering",
  media: "Media datasets", ibm_aml_graph: "IBM AML · graph transformer", elliptic_graph: "Elliptic · graph transformer",
  custom_tx: "Custom transactions", behaviour: "Behaviour (customer histories)", kyc_identity: "Video-KYC identity",
}
export const MEDIA_DOMAINS = ["voice", "face", "text", "document"]
export const domainLabel = (d: string) => {
  const smoke = d.endsWith("__smoke")
  const base = d.replace(/__smoke$/, "")
  return `${DOMAIN_LABEL[base] ?? base}${smoke ? " (smoke)" : ""}`
}
export const pct = (x: number | null | undefined, d = 1) => (x === null || x === undefined ? "–" : `${(x * 100).toFixed(d)}%`)
export const num = (x: number | null | undefined, d = 3) => (x === null || x === undefined ? "–" : x.toFixed(d))
export const signed = (x: number | null | undefined, d = 3) => (x === null || x === undefined ? "–" : `${x >= 0 ? "+" : ""}${x.toFixed(d)}`)

export interface RunSummary {
  run_id: string; kind: string; domain: string; name: string; model_family: string | null; status: "running" | "succeeded" | "failed"
  started_at: string; ended_at: string | null; duration_s: number | null; version_id: string | null; decision: string | null
  tags: string[]; headline: Record<string, number | null>; params_short: Record<string, unknown>; n_changes: number
}
export interface Preview { columns: string[]; rows: unknown[][]; n_columns_total: number }
export interface RunDetail extends RunSummary {
  command: string; git: { commit: string | null; dirty: boolean | null }
  env: { python: string; platform: string; machine: string; cpu_count: number; gpu: string | null; packages: Record<string, string>; where: string }
  params: Record<string, unknown>
  data: { sources: Record<string, unknown>[]; splits: Record<string, Record<string, unknown>>; features: FeatureStat[]
    preview: Record<string, Preview>; samples: Record<string, Record<string, unknown>[]>; notes: string[] }
  curves: Record<string, Record<string, [number, number | null][]>>
  metrics: Record<string, unknown>; changes: { at: string; text: string }[]
  diff_vs_previous: null | { previous_run: string; params_changed: Record<string, [unknown, unknown]>; features_added: string[]; features_removed: string[]
    sources_added: string[]; sources_removed: string[]; metrics: Record<string, [number | null, number | null]> }
  artifacts: Record<string, string>; error: string | null; notes: string[]
  top_features?: { feature: string; importance: number }[]; pr_curve?: { precision: number[]; recall: number[] }
  layer_weights?: number[]; bandit_posterior_before?: Record<string, number>
  miss_analysis?: MissAnalysis[]
  population_drift?: { n_features: number; n_major_shift: number; n_moderate_shift: number; score_psi_val_to_test: number; top: { feature: string; psi: number }[] }
}
export interface MissFinding { kind: string; severity?: "high" | "medium"; text: string }
export interface MissAnalysis { set: string; n_fraud: number; threshold: number; recall?: number; median_score_missed?: number; findings: MissFinding[] }
export interface CoverageCell { cell: string; recall: number | null; n: number; held_out: boolean | null; status: "caught" | "partial" | "missed" | "untested" }
export interface CoverageFamily { family: string; detector: string | null; registry_domain: string | null; version_id: string | null; run_id: string | null
  smoke: boolean; recall: number | null; n_cells: number; n_caught: number; n_partial: number; n_missed: number; n_untested: number
  cells: CoverageCell[]; miss_analysis: MissAnalysis[] }
export interface FeatureStat { feature: string; dtype: string; null_rate: number | null; mean?: number; std?: number; min?: number; p50?: number; max?: number; mean_fraud?: number | null; mean_legit?: number | null }
export const fmtDur = (s: number | null | undefined) => (s == null ? "–" : s < 90 ? `${s.toFixed(0)}s` : s < 5400 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(1)} h`)
export const fmtVal = (v: unknown): string => {
  if (v === null || v === undefined) return "–"
  if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString() : Math.abs(v) < 1e-3 || Math.abs(v) >= 1e6 ? v.toExponential(3) : v.toFixed(4)
  if (typeof v === "object") return JSON.stringify(v)
  return String(v)
}

// ------------------------------------------------------------------ data picker / pipeline / audit
export interface CatalogGroup { split: string; label: number; cell: string; n: number; with_artifact: number }
export interface CatalogFamily { family: string; modality: string; n: number; n_fraud: number; n_train: number; n_held_out: number; sources: string[]; groups: CatalogGroup[] }
export interface Catalog { families: CatalogFamily[]; tables: { table: string; rows: number | null }[]; total_cases: number; cached_at: string }
export interface CaseRow {
  id: string; family: string; split: string; label: number; cell: string; modality: string; source_dataset: string | null; customer_id: string | null
  artifacts: Record<string, unknown>; mutation_params: Record<string, unknown> | null
  transaction_sequence: Record<string, unknown>[] | null; n_transactions: number | null
}
export interface Selection { family: string; split?: string; label?: number; cell?: string }
export interface CustomDataset { name: string; created_at: string; n: number; n_fraud: number; families: string[]; run_id: string }
export interface StorageItem { name: string; folder: boolean; size: number | null; mimetype: string | null; url: string | null }
export interface LocalPreview { name: string; label: string; present: boolean; file?: string; bytes?: number; error?: string; columns: string[]; rows: Record<string, unknown>[] }
export interface StageRun { run_id: string; name: string; status: string; started_at: string; duration_s: number | null; decision: string | null; headline: Record<string, number | null>; model_family: string | null; domain: string }
export interface Stage {
  id: string; title: string; group: "data" | "redteam" | "tabular" | "media" | "decide"; status: "done" | "failed" | "running" | "not_run"
  detail?: string; last?: StageRun | null; previous?: StageRun | null; items?: { name: string; ok: boolean }[]
  champion?: { domain: string; version_id: string; pr_auc: number; model_family: string | null; smoke: boolean } | null
}
export interface Pipeline { stages: Stage[]; edges: [string, string][]; generated_at: string }
export interface AuditEvent { ts: string; type: "run" | "decision" | "job"; kind?: string; domain?: string; title: string; status: string; run_id?: string; detail: string; duration_s?: number; changes?: string[] }
export interface ImprovementPoint { version_id: string; created_at: string; pr_auc: number; roc_auc: number; model_family: string | null; status: string; feature_set: string; note: string | null; run_id: string | null
  recall_at_0_1pct_fpr: number; adversarial_recall: number | null; comparable: boolean; champion: boolean }
export interface Improvement { domain: string; smoke: boolean; verdict: "improved" | "worse" | "no change" | "baseline only" | "challengers rejected"; pr_auc_delta: number
  adversarial_delta: number | null; n_versions: number; n_incomparable: number; first: ImprovementPoint; champion: ImprovementPoint; points: ImprovementPoint[] }
export const FAMILY_LABEL: Record<string, string> = {
  transaction_fraud: "Transaction fraud", account_takeover: "Account takeover", synthetic_identity: "Synthetic identity",
  mule_network: "Mule network", phishing_scam: "Phishing / scam messages", document_fraud: "Forged invoices",
  voice_scam: "Voice-clone calls", video_kyc_impersonation: "Video-KYC impersonation",
}
