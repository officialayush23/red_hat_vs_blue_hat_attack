import * as React from "react"
import { DownloadIcon, PlayIcon } from "lucide-react"

import { Button, Card, Chip, Empty, ErrorNote, Note, PageHeader, Table } from "@/components/ui"
import { WORKSPACES, startEngine, useEngine } from "@/components/shell"
import { JobLog } from "@/pages/training"
import { API_BASE, post, useApi, type Dataset, type Job } from "@/lib/api"

const mb = (b: number) => (b > 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${(b / 1e6).toFixed(1)} MB`)

export function DatasetsPage() {
  const ds = useApi<Dataset[]>("/v2/datasets", 20000)
  const [job, setJob] = React.useState<string>()
  const [err, setErr] = React.useState<string>()
  const ws = WORKSPACES.data
  const missing = (ds.data ?? []).filter((d) => !d.present && d.domain !== "redteam_v2").map((d) => d.domain)
  const acquire = async (only?: string[]) => {
    setErr(undefined)
    try { setJob((await post<Job>("/v2/jobs/acquire", { only: only ?? null })).job_id) } catch (e) { setErr((e as Error).message) }
  }
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Datasets"
        subtitle="Six public fraud datasets, each a different problem with its own model, plus the red team's synthetic attacks. Downloads use your Kaggle token and land in data\raw on this PC."
        actions={missing.length ? <Button variant="primary" onClick={() => acquire(missing)}><DownloadIcon /> Download {missing.length} missing</Button> : undefined} />
      <ErrorNote error={ds.error} />
      {err ? <Note tone="warn">{err}</Note> : null}
      {job ? <Card title="Download log"><JobLog jobId={job} onDone={() => ds.reload()} /></Card> : null}
      <Card>
        <Table head={["Dataset", "Status", "Files", ""]}>
          {(ds.data ?? []).map((d) => (
            <tr key={d.domain}>
              <td><div className="font-medium">{d.label}</div><div className="ee-mono text-xs text-ink-3">{d.domain}</div></td>
              <td><Chip tone={d.present ? "pass" : "nc"}>{d.present ? "On this PC" : "Not downloaded"}</Chip></td>
              <td className="text-xs text-ink-3">{d.files.slice(0, 3).map((f) => `${f.name} (${mb(f.bytes)})`).join(", ") || "–"}{d.files.length > 3 ? ` +${d.files.length - 3}` : ""}</td>
              <td className="text-right">{!d.present && d.domain !== "redteam_v2" ? <Button size="sm" onClick={() => acquire([d.domain])}><DownloadIcon /> Get</Button> : null}</td>
            </tr>
          ))}
        </Table>
      </Card>
      <Note>IEEE-CIS is a Kaggle competition: accept its rules once on kaggle.com before the download works. BAF downloads only Base.csv; IBM AML downloads only the HI-Small files.</Note>
    </>
  )
}

interface DetectorInfo { id?: string; name?: string; label?: string; modality?: string; status?: string; [k: string]: unknown }

export function DetectorsPage() {
  const det = useApi<DetectorInfo[] | { detectors: DetectorInfo[] }>("/detectors")
  const list = Array.isArray(det.data) ? det.data : det.data?.detectors ?? []
  const ws = WORKSPACES.defend
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Detectors"
        subtitle="The per-modality detectors from v1 (voice, document, phishing, video KYC, transaction). They are being moved onto the v2 registry one by one; until then their numbers come from the v1 evidence gate." />
      <ErrorNote error={det.error} />
      <Card>
        {list.length ? (
          <Table head={["Detector", "Modality", "Status"]}>
            {list.map((d, i) => (
              <tr key={String(d.id ?? i)}>
                <td className="font-medium">{String(d.label ?? d.name ?? d.id)}</td>
                <td>{String(d.modality ?? "–")}</td>
                <td><Chip tone={String(d.status ?? "").includes("experimental") ? "review" : "blue"}>{String(d.status ?? "available")}</Chip></td>
              </tr>
            ))}
          </Table>
        ) : <Empty>No detectors reported by the engine.</Empty>}
      </Card>
    </>
  )
}

export function EpisodesPage() {
  const ws = WORKSPACES.investigate
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Scam episodes"
        subtitle="Cross-modal kill chains: SMS, spoofed call, fake document, coerced transfer and mule hops scored together as one episode, with an evidence-locked case report from the local model." />
      <Card>
        <Empty>Not built yet. This is roadmap phase P3: the episode router, the evidence accumulator and the investigator (Ollama, ≤ 2B parameters). It will appear here when there is a real run to show.</Empty>
      </Card>
    </>
  )
}

export function SystemPage() {
  const { state, version, ping } = useEngine()
  const [msg, setMsg] = React.useState<string>()
  // asked through the engine: the app window itself is blocked from calling Ollama directly (CORS)
  const llm = useApi<{ ok: boolean; models: string[]; model: string | null; host: string; error: string | null }>("/v2/llm/status", 8000)
  const ollama = llm.data
  const [api, setApi] = React.useState(API_BASE)
  const ws = WORKSPACES.system
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="System" subtitle="Everything runs on this PC: the engine (FastAPI + models), training jobs, and the local language model." />
      {msg ? <Note>{msg}</Note> : null}
      <div className="grid gap-(--space-grid) lg:grid-cols-2">
        <Card title="Engine" subtitle={API_BASE}>
          <div className="flex flex-wrap items-center gap-3">
            <Chip tone={state === "online" ? "pass" : state === "offline" ? "fail" : "nc"}>{state === "online" ? `Online${version ? ` · ${version}` : ""}` : state}</Chip>
            {state !== "online" ? <Button variant="primary" onClick={async () => { try { setMsg(await startEngine()); setTimeout(ping, 3000) } catch (e) { setMsg(String(e)) } }}><PlayIcon /> Start engine</Button> : null}
          </div>
          <div className="mt-5 flex items-end gap-2">
            <label className="flex flex-1 flex-col gap-1.5 text-[13px]"><span className="text-ink-3">Engine address</span>
              <input className="h-11 rounded-full bg-(--soft) px-4 text-sm outline-none" value={api} onChange={(e) => setApi(e.target.value)} /></label>
            <Button onClick={() => { localStorage.setItem("fs.api", api); location.reload() }}>Save</Button>
          </div>
        </Card>
        <Card title="Local language model (Ollama)" subtitle="Used only by the evidence-locked investigator. Models live on D:.">
          {ollama?.ok ? (
            <div className="flex flex-wrap gap-2">{ollama.models.length ? ollama.models.map((m) => <Chip key={m} tone={m === ollama.model ? "pass" : "nc"}>{m}{m === ollama.model ? " · in use" : ""}</Chip>) : <Chip tone="review">Running, no models pulled: ollama pull qwen2.5:1.5b</Chip>}</div>
          ) : <Note tone="warn">The engine cannot reach Ollama at {ollama?.host ?? "127.0.0.1:11434"} ({ollama?.error ?? "checking"}). Start the Ollama app (or run <span className="ee-mono">ollama serve</span>). Install it to D:\Ollama, set OLLAMA_MODELS=D:\Ollama\models, then <span className="ee-mono">ollama pull qwen2.5:1.5b</span>.</Note>}
        </Card>
      </div>
    </>
  )
}
