import * as React from "react"
import { Link } from "react-router-dom"
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Scatter, ComposedChart, Tooltip, XAxis, YAxis } from "recharts"
import { DownloadIcon } from "lucide-react"

import { Button, Card, Chip, Empty, ErrorNote, Note, PageHeader, Segmented, Skeleton, cn, type Tone } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { domainLabel, num, pct, signed, useApi, type AuditEvent, type Improvement } from "@/lib/api"

const TYPE_TONE: Record<string, Tone> = { run: "blue", decision: "phys", job: "retake" }
const STATUS_TONE: Record<string, Tone> = { succeeded: "pass", promoted: "pass", failed: "fail", rejected: "review", running: "review", launched: "nc" }

export function AuditPage() {
  const ws = WORKSPACES.overview
  const ev = useApi<AuditEvent[]>("/v2/audit", 8000)
  const [type, setType] = React.useState<"all" | "run" | "decision" | "job">("all")
  const [q, setQ] = React.useState("")
  const list = (ev.data ?? []).filter((e) => (type === "all" || e.type === type) && (!q || JSON.stringify(e).toLowerCase().includes(q.toLowerCase())))
  const csv = () => {
    const cols = ["ts", "type", "kind", "domain", "title", "status", "run_id", "detail"] as const
    const esc = (v: unknown) => `"${String(v ?? "").replace(/"/g, '""')}"`
    const body = [cols.join(","), ...list.map((e) => cols.map((c) => esc(e[c])).join(","))].join("\n")
    const a = document.createElement("a")
    a.href = URL.createObjectURL(new Blob([body], { type: "text/csv" })); a.download = `fraudshield_audit_${new Date().toISOString().slice(0, 10)}.csv`; a.click()
  }
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Audit trail"
        subtitle="Every run, every promotion decision and every job started from this app, newest first. Nothing is deleted, including failed runs and rejected models."
        actions={<Button onClick={csv} disabled={!list.length}><DownloadIcon />Export CSV</Button>} />
      <div className="mb-5 flex flex-wrap items-center gap-3">
        <Segmented label="audit-type" value={type} onChange={setType} options={[{ value: "all", label: "All" }, { value: "run", label: "Runs" }, { value: "decision", label: "Decisions" }, { value: "job", label: "Jobs" }]} />
        <input className="ee-input w-72" placeholder="Search…" value={q} onChange={(e) => setQ(e.target.value)} />
        <span className="text-[13px] text-ink-3">{list.length.toLocaleString()} events</span>
      </div>
      <ErrorNote error={ev.error} />
      {ev.loading ? <Skeleton className="h-96" /> : !list.length ? <Empty>No events yet.</Empty> : (
        <Card pad={false} className="p-2">
          <ol className="relative">
            {list.map((e, i) => (
              <li key={i} className="grid grid-cols-[130px_16px_minmax(0,1fr)] gap-3 rounded-2xl px-4 py-3 hover:bg-(--row-hover)">
                <span className="ee-mono pt-0.5 text-[11px] text-ink-3">{e.ts.replace("T", " ").slice(0, 16)}</span>
                <span className="relative flex justify-center"><span className={cn("mt-1.5 size-2 rounded-full", e.type === "decision" ? "bg-(--phys-dot)" : e.type === "job" ? "bg-(--retake-dot)" : "bg-foreground")} /></span>
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <Chip tone={TYPE_TONE[e.type]} dot={false}>{e.type}{e.kind ? ` · ${e.kind}` : ""}</Chip>
                    {e.domain ? <span className="text-[13px] text-ink-2">{domainLabel(e.domain)}</span> : null}
                    <Chip tone={STATUS_TONE[e.status] ?? "blue"}>{e.status}</Chip>
                  </div>
                  <div className="mt-1 text-[13px] font-medium">{e.run_id ? <Link className="hover:underline" to={`/runs/${e.run_id}`}>{e.title}</Link> : e.title}</div>
                  {e.detail ? <p className="mt-0.5 text-xs text-ink-3">{e.detail}</p> : null}
                  {e.changes?.length ? <ul className="mt-1 list-disc pl-5 text-xs text-ink-2">{e.changes.map((c, j) => <li key={j}>{c}</li>)}</ul> : null}
                </div>
              </li>
            ))}
          </ol>
        </Card>
      )}
    </>
  )
}

const VERDICT_TONE: Record<Improvement["verdict"], Tone> = { improved: "pass", worse: "fail", "no change": "nc", "baseline only": "blue", "challengers rejected": "review" }

export function ImprovementPage() {
  const ws = WORKSPACES.defend
  const imp = useApi<Improvement[]>("/v2/improvement", 10000)
  const [showSmoke, setShowSmoke] = React.useState<"all" | "real" | "smoke">("all")
  const list = (imp.data ?? []).filter((x) => showSmoke === "all" || (showSmoke === "smoke") === x.smoke)
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Did the models improve?"
        subtitle="Each model's registered versions in order, on the same frozen test set. The verdict compares the current champion with the first comparable version." />
      <div className="mb-5"><Segmented label="smoke" value={showSmoke} onChange={setShowSmoke} options={[{ value: "all", label: "All" }, { value: "real", label: "Full runs" }, { value: "smoke", label: "Smoke tests" }]} /></div>
      <ErrorNote error={imp.error} />
      <Note>A version trained on a different test set (other data range, other <span className="ee-mono">--max-per-split</span>, custom data) cannot be compared, so it is shown grey and never counted in the verdict.</Note>
      <div className="mt-5 grid gap-5 lg:grid-cols-2">
        {imp.loading ? <Skeleton className="h-72" /> : !list.length ? <Empty>No registered models yet.</Empty> : list.map((m) => <ImproveCard key={m.domain} m={m} />)}
      </div>
    </>
  )
}

function ImproveCard({ m }: { m: Improvement }) {
  const data = m.points.map((p, i) => ({ i: i + 1, comparable: p.comparable ? p.pr_auc : null, other: p.comparable ? null : p.pr_auc, champion: p.champion ? p.pr_auc : null,
    adv: p.comparable ? p.adversarial_recall : null, label: `${p.model_family ?? ""} ${p.feature_set ?? ""}`.trim(), id: p.version_id, note: p.note }))
  const min = Math.max(0, Math.min(...m.points.map((p) => p.pr_auc)) - 0.02)
  return (
    <Card title={domainLabel(m.domain)} subtitle={`${m.n_versions} versions${m.n_incomparable ? ` · ${m.n_incomparable} on a different test set` : ""}`}
      actions={<Chip tone={VERDICT_TONE[m.verdict]}>{m.verdict}</Chip>}>
      <div className="mb-4 grid grid-cols-3 gap-3 text-[13px]">
        <div><div className="text-xs text-ink-3">First version</div>PR-AUC {num(m.first.pr_auc)}</div>
        <div><div className="text-xs text-ink-3">Champion now</div>PR-AUC {num(m.champion.pr_auc)}</div>
        <div><div className="text-xs text-ink-3">Change</div><span className={m.pr_auc_delta > 0.002 ? "text-pass" : m.pr_auc_delta < -0.002 ? "text-fail" : ""}>{signed(m.pr_auc_delta)}</span>
          {m.adversarial_delta != null ? <span className="text-ink-3"> · attacks {signed(m.adversarial_delta * 100, 1)} pts</span> : null}</div>
      </div>
      <div className="h-56">
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ left: 0, right: 8, top: 8 }}>
            <CartesianGrid vertical={false} stroke="var(--line)" />
            <XAxis dataKey="i" tick={{ fill: "var(--ink-3)", fontSize: 12 }} axisLine={false} tickLine={false} />
            <YAxis domain={[min, 1]} tick={{ fill: "var(--ink-3)", fontSize: 12 }} axisLine={false} tickLine={false} width={44} tickFormatter={(v) => v.toFixed(2)} />
            <Tooltip contentStyle={{ background: "var(--card-bg)", border: "none", borderRadius: 14, fontSize: 12 }}
              labelFormatter={(i) => { const d = data[Number(i) - 1]; return d ? `v${i} · ${d.label}${d.note ? ` · ${d.note}` : ""}` : "" }}
              formatter={(v: number, n: string) => [n === "adv" ? pct(v) : v?.toFixed(4), n === "comparable" ? "PR-AUC" : n === "other" ? "PR-AUC (other test set)" : n === "champion" ? "champion" : "attack recall"]} />
            <Line type="linear" dataKey="comparable" stroke="var(--foreground)" strokeWidth={2} connectNulls dot={{ r: 4 }} />
            <Line type="linear" dataKey="adv" stroke="var(--fail-dot)" strokeWidth={1.5} strokeDasharray="4 4" connectNulls dot={{ r: 3 }} />
            <Scatter dataKey="other" fill="var(--ink-3)" />
            <Scatter dataKey="champion" fill="var(--pass-dot)" shape="star" />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-2 text-xs text-ink-3">Black: PR-AUC on the frozen test set · red dashed: recall on red-team attack probes · star: champion · grey: not comparable.</p>
      <div className="mt-3 flex flex-wrap gap-2">{m.points.filter((p) => p.run_id).slice(-4).map((p) => <Link key={p.version_id} to={`/runs/${p.run_id}`} className="text-xs underline-offset-2 hover:underline">{p.version_id.split("-").slice(-2).join("-")}</Link>)}</div>
    </Card>
  )
}

void LineChart
