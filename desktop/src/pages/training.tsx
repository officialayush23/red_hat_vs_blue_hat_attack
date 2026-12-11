import * as React from "react"
import { PlayIcon, SquareIcon } from "lucide-react"

import { Button, Card, Chip, Empty, ErrorNote, Note, PageHeader } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { DOMAIN_LABEL, post, useApi, type Dataset, type Job } from "@/lib/api"

const FEATURE_SETS: Record<string, string[]> = {
  paysim: ["full", "no_balance_artifacts", "core_only", "v1_equiv"],
  ieee_cis: ["full", "raw_only", "v1_equiv"],
  ulb_card: ["full", "pca_only"],
  baf: ["full", "no_device"],
  elliptic: ["full", "local_only", "local_plus_graph"],
  ibm_aml: ["full", "no_account_history"],
}

// datasets this form trains (train_v2.py). Voice, face, text, document, KYC and the graph
// transformers are trained in the "Deepfake and media detectors" card below.
const TABULAR_TRAIN = ["behaviour", "paysim", "ieee_cis", "ulb_card", "baf", "elliptic", "ibm_aml"]

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return <label className="flex flex-col gap-1.5 text-[13px]"><span className="text-ink-3">{label}</span>{children}</label>
}
const inputCls = "h-11 rounded-full bg-(--soft) px-4 text-sm outline-none focus-visible:ring-2 focus-visible:ring-foreground/15"

export function JobLog({ jobId, onDone }: { jobId: string; onDone?: () => void }) {
  const job = useApi<Job>(`/v2/jobs/${jobId}`, 2000)
  const ref = React.useRef<HTMLPreElement>(null)
  const done = job.data && job.data.state !== "running"
  React.useEffect(() => { ref.current?.scrollTo({ top: ref.current.scrollHeight }) }, [job.data?.log_tail])
  React.useEffect(() => { if (done) onDone?.() }, [done]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2 text-[13px]">
        <Chip tone={job.data?.state === "succeeded" ? "pass" : job.data?.state === "failed" ? "fail" : "review"}>{job.data?.state ?? "starting"}</Chip>
        <span className="ee-mono text-xs text-ink-3">{jobId}</span>
        {job.data?.state === "running" ? <Button size="sm" variant="danger" className="ml-auto" onClick={() => post(`/v2/jobs/${jobId}/stop`, {})}><SquareIcon /> Stop</Button> : null}
      </div>
      <pre ref={ref} className="ee-mono max-h-[360px] overflow-auto rounded-(--radius) bg-(--soft) p-4 text-[12px] leading-relaxed whitespace-pre-wrap">{job.data?.log_tail || "…"}</pre>
    </div>
  )
}

export function TrainingPage() {
  const datasets = useApi<Dataset[]>("/v2/datasets")
  const jobs = useApi<Job[]>("/v2/jobs", 4000)
  const [domain, setDomain] = React.useState("paysim")
  const [fs, setFs] = React.useState("")
  const [note, setNote] = React.useState("")
  const [model, setModel] = React.useState("lightgbm")
  const [active, setActive] = React.useState<string>()
  const [err, setErr] = React.useState<string>()
  const present = new Set((datasets.data ?? []).filter((d) => d.present).map((d) => d.domain))
  const ws = WORKSPACES.defend

  async function start(body: Record<string, unknown>, path = "/v2/jobs/train") {
    setErr(undefined)
    try { const j = await post<Job>(path, body); setActive(j.job_id); jobs.reload() } catch (e) { setErr((e as Error).message) }
  }

  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Training"
        subtitle="Train a dataset's model on this PC. The result is registered as a new version and compared with the champion automatically; open Model Lab to see what changed." />
      <ErrorNote error={datasets.error} />
      {err ? <Note tone="warn">{err}</Note> : null}
      <div className="grid gap-(--space-grid) xl:grid-cols-2">
        <Card title="Train one dataset" subtitle="Transaction datasets. Leave the feature set empty to run every ablation. Voice, face, text, documents, video-KYC and the graph transformer are in the Deepfake and media card below.">
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Dataset">
              <select className={inputCls} value={domain} onChange={(e) => { setDomain(e.target.value); setFs("") }}>
                {TABULAR_TRAIN.map((d) => <option key={d} value={d} disabled={!present.has(d)}>{DOMAIN_LABEL[d]}{present.has(d) ? "" : d === "behaviour" ? " (generate it first: Red team)" : " (not downloaded)"}</option>)}
              </select>
            </Field>
            <Field label="Feature set">
              <select className={inputCls} value={fs} onChange={(e) => setFs(e.target.value)}>
                <option value="">All ablations</option>
                {FEATURE_SETS[domain].map((f) => <option key={f} value={f}>{f}</option>)}
              </select>
            </Field>
            <Field label="Model family">
              <select className={inputCls} value={model} onChange={(e) => setModel(e.target.value)}>
                <option value="lightgbm">LightGBM</option><option value="xgboost">XGBoost</option>
                <option value="catboost">CatBoost</option><option value="logreg">Logistic regression (baseline)</option>
                <option value="__all">All four (baseline table)</option>
              </select>
            </Field>
            <Field label="Note for the ledger (optional)">
              <input className={inputCls} value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. tried more trees" />
            </Field>
            <div className="flex items-end"><Button variant="primary" disabled={!present.has(domain)} onClick={() => start({ domain, feature_set: fs || null, note: note || null, model: model === "__all" ? null : model, all_models: model === "__all" })}><PlayIcon /> Start training</Button></div>
          </div>
        </Card>
        <Card title="Adaptive loop" subtitle="Red team generates attacks where the model is weakest, the blue team retrains, the registry decides. Repeats for N rounds.">
          <AdaptiveForm onStart={(b) => start(b, "/v2/jobs/adaptive")} present={present} />
        </Card>
        <MediaCard onStart={(b) => start(b, "/v2/jobs/media")} />
      </div>
      {active ? <Card title="Live log"><JobLog jobId={active} onDone={() => jobs.reload()} /></Card> : null}
      <Card title="Recent jobs">
        {(jobs.data ?? []).length ? (
          <ul className="flex flex-col divide-y text-[13px]">
            {(jobs.data ?? []).map((j) => (
              <li key={j.job_id} className="flex items-center gap-3 py-3">
                <Chip tone={j.state === "succeeded" ? "pass" : j.state === "failed" ? "fail" : "review"}>{j.state}</Chip>
                <span className="font-medium">{j.kind}</span>
                <span className="ee-mono truncate text-xs text-ink-3">{j.job_id}</span>
                <Button size="sm" className="ml-auto" onClick={() => setActive(j.job_id)}>Log</Button>
              </li>
            ))}
          </ul>
        ) : <Empty>No jobs since the engine started.</Empty>}
      </Card>
    </>
  )
}

export const REDTEAM_DOMAINS = ["paysim", "ibm_aml", "ieee_cis"]

export function AdaptiveForm({ onStart, present, fixedDomain }: { onStart: (b: Record<string, unknown>) => void; present?: Set<string>; fixedDomain?: string }) {
  const [rounds, setRounds] = React.useState(3)
  const [budget, setBudget] = React.useState(600)
  const [dom, setDom] = React.useState(fixedDomain ?? "paysim")
  const [model, setModel] = React.useState("lightgbm")
  const d = fixedDomain ?? dom
  return (
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
      {!fixedDomain ? <Field label="Dataset"><select className={inputCls} value={dom} onChange={(e) => setDom(e.target.value)}>
        {REDTEAM_DOMAINS.map((x) => <option key={x} value={x}>{DOMAIN_LABEL[x]}</option>)}</select></Field> : null}
      <Field label="Model"><select className={inputCls} value={model} onChange={(e) => setModel(e.target.value)}>
        {["lightgbm", "xgboost", "catboost"].map((x) => <option key={x}>{x}</option>)}</select></Field>
      <Field label="Rounds"><input type="number" min={1} max={10} className={inputCls} value={rounds} onChange={(e) => setRounds(+e.target.value)} /></Field>
      <Field label="Attack episodes per round"><input type="number" min={50} step={50} className={inputCls} value={budget} onChange={(e) => setBudget(+e.target.value)} /></Field>
      <div className="flex items-end"><Button variant="primary" disabled={present ? !present.has(d) : false} onClick={() => onStart({ rounds, budget, domain: d, model })}><PlayIcon /> Run loop</Button></div>
    </div>
  )
}

const MEDIA: { id: string; label: string; presets: { label: string; args: string[] }[] }[] = [
  { id: "voice", label: "Voice deepfake", presets: [
    { label: "WavLM + head, ASVspoof (stream) + own clones", args: ["--asvspoof-hf"] },
    { label: "Same, and score the v1 model on identical clips", args: ["--asvspoof-hf", "--compare-v1"] },
    { label: "XLS-R 300M encoder (stronger, slower; GPU)", args: ["--asvspoof-hf", "--encoder", "facebook/wav2vec2-xls-r-300m"] }] },
  { id: "face", label: "Synthetic face (KYC)", presets: [
    { label: "CLIP ViT-B/32 + head, 140k faces (stream)", args: ["--hf"] },
    { label: "CLIP ViT-L/14 (stronger; GPU)", args: ["--hf", "--encoder", "openai/clip-vit-large-patch14"] }] },
  { id: "text", label: "Phishing / scam text", presets: [
    { label: "All three models (TF-IDF, MiniLM, hybrid)", args: ["--all-models"] },
    { label: "TF-IDF + logistic regression", args: ["--model", "tfidf_lr"] }] },
  { id: "document", label: "Invoice tampering", presets: [
    { label: "Forensics + content (OCR, QR, arithmetic)", args: [] },
    { label: "Forensics only (ablation)", args: ["--no-content"] },
    { label: "Add v1 OCR detector evidence", args: ["--with-ocr"] }] },
  { id: "kyc", label: "Video-KYC identity swap", presets: [
    { label: "FaceNet verification: LFW threshold + own KYC calls", args: [] },
    { label: "Quick (400 LFW pairs)", args: ["--smoke", "--max-lfw", "400"] }] },
  { id: "graph", label: "Graph transformer (GNN)", presets: [
    { label: "IBM AML: hybrid graph transformer + LightGBM (full)", args: ["--dataset", "ibm_aml"] },
    { label: "IBM AML: quick (first 1.5M edges, 5 epochs)", args: ["--dataset", "ibm_aml", "--smoke", "--max-edges", "1500000", "--epochs", "5"] },
    { label: "Elliptic Bitcoin: node classification", args: ["--dataset", "elliptic"] },
    { label: "Ablation: no temporal decay", args: ["--dataset", "ibm_aml", "--no-decay"] },
    { label: "Ablation: no contrastive loss", args: ["--dataset", "ibm_aml", "--no-contrastive"] },
    { label: "Ablation: no evidential head", args: ["--dataset", "ibm_aml", "--no-evidential"] },
    { label: "Ablation: no reverse MP / ports", args: ["--dataset", "ibm_aml", "--no-reverse", "--no-ports"] }] },
]

function MediaCard({ onStart }: { onStart: (b: Record<string, unknown>) => void }) {
  const [det, setDet] = React.useState("voice")
  const [preset, setPreset] = React.useState(0)
  const [extra, setExtra] = React.useState("")
  const m = MEDIA.find((x) => x.id === det)!
  return (
    <Card title="Deepfake and media detectors" subtitle="Voice, synthetic faces, scam text, documents and the graph transformer. Each run is logged and registered like the transaction models.">
      <div className="grid gap-4 sm:grid-cols-2">
        <Field label="Detector"><select className={inputCls} value={det} onChange={(e) => { setDet(e.target.value); setPreset(0) }}>
          {MEDIA.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}</select></Field>
        <Field label="Recipe"><select className={inputCls} value={preset} onChange={(e) => setPreset(+e.target.value)}>
          {m.presets.map((p, i) => <option key={i} value={i}>{p.label}</option>)}</select></Field>
        <Field label="Extra arguments (optional)"><input className={inputCls} value={extra} onChange={(e) => setExtra(e.target.value)} placeholder="--max-train 8000 --epochs 60" /></Field>
        <div className="flex items-end"><Button variant="primary" onClick={() => onStart({ detector: det, args: [...m.presets[preset].args, ...extra.split(/\s+/).filter(Boolean)] })}><PlayIcon /> Train</Button></div>
      </div>
    </Card>
  )
}

