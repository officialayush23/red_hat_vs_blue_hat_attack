import * as React from "react"
import { Link } from "react-router-dom"
import { CheckCircle2Icon, CircleDashedIcon, Loader2Icon, XCircleIcon } from "lucide-react"

import { Card, Chip, ErrorNote, PageHeader, Skeleton, cn, type Tone, Note } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { useScope } from "@/lib/scope"
import { domainLabel, fmtDur, num, signed, useApi, type Pipeline, type Stage, type StageRun } from "@/lib/api"

const COLS: { id: Stage["group"][]; title: string }[] = [
  { id: ["data"], title: "1 · Data" }, { id: ["redteam"], title: "2 · Red team" },
  { id: ["tabular"], title: "3a · Transaction models" }, { id: ["media"], title: "3b · Media detectors" }, { id: ["decide"], title: "4 · Decide" },
]
const ST: Record<Stage["status"], { tone: Tone; label: string; icon: React.ReactNode }> = {
  done: { tone: "pass", label: "ran", icon: <CheckCircle2Icon className="size-4 text-pass" /> },
  failed: { tone: "fail", label: "failed", icon: <XCircleIcon className="size-4 text-fail" /> },
  running: { tone: "review", label: "running", icon: <Loader2Icon className="size-4 animate-spin text-review" /> },
  not_run: { tone: "nc", label: "not run yet", icon: <CircleDashedIcon className="size-4 text-ink-3" /> },
}
const head = (r?: StageRun | null) => {
  const h = r?.headline || {}
  return h.pr_auc != null ? `PR-AUC ${num(h.pr_auc as number)}` : h.eer != null ? `EER ${num(h.eer as number)}` : ""
}

export function PipelinePage() {
  const ws = WORKSPACES.overview
  const p = useApi<Pipeline>("/v2/pipeline", 5000)
  const { runId, ctx } = useScope()
  const [sel, setSel] = React.useState<string | null>(null)
  React.useEffect(() => { if (ctx?.pipeline_stage) setSel(ctx.pipeline_stage) }, [ctx?.pipeline_stage])
  const box = React.useRef<HTMLDivElement>(null)
  const refs = React.useRef<Record<string, HTMLButtonElement | null>>({})
  const [paths, setPaths] = React.useState<{ d: string; hot: boolean; on: boolean }[]>([])
  const layout = React.useCallback(() => {
    if (!box.current || !p.data) return
    const b = box.current.getBoundingClientRect()
    setPaths(p.data.edges.flatMap(([a, z]) => {
      const A = refs.current[a]?.getBoundingClientRect(), Z = refs.current[z]?.getBoundingClientRect()
      if (!A || !Z) return []
      const x1 = A.right - b.left, y1 = A.top + A.height / 2 - b.top, x2 = Z.left - b.left, y2 = Z.top + Z.height / 2 - b.top
      if (x2 <= x1) return []
      const mx = (x1 + x2) / 2
      const sa = p.data!.stages.find((s) => s.id === a)!, sz = p.data!.stages.find((s) => s.id === z)!
      return [{ d: `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`, hot: sel === a || sel === z, on: sa.status === "done" && sz.status === "done" }]
    }))
  }, [p.data, sel])
  React.useLayoutEffect(() => { layout() }, [layout])
  React.useEffect(() => {
    if (!box.current) return
    const ro = new ResizeObserver(layout); ro.observe(box.current); return () => ro.disconnect()
  }, [layout])
  const stage = p.data?.stages.find((s) => s.id === sel)
  const counts = p.data ? Object.fromEntries((["done", "failed", "running", "not_run"] as const).map((k) => [k, p.data!.stages.filter((s) => s.status === k).length])) : {}
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Pipeline"
        subtitle="Every stage from data to the promotion gate: what has run, what is running, what has never run, and what ran before it. Click a stage." />
      <ErrorNote error={p.error} />
      {runId && ctx ? <Note>Run <b>{ctx.name}</b> belongs to the stage outlined below ({ctx.pipeline_stage}). Its status: {ctx.status}{ctx.decision ? ` · gate: ${ctx.decision}` : ""}.</Note> : null}
      {p.data ? (
        <div className="mb-5 flex flex-wrap gap-2">
          <Chip tone="pass">{counts.done} ran</Chip><Chip tone="review">{counts.running} running</Chip><Chip tone="fail">{counts.failed} failed</Chip><Chip tone="nc">{counts.not_run} not run yet</Chip>
        </div>
      ) : null}
      {p.loading ? <Skeleton className="h-[520px]" /> : p.data ? (
        <div className="grid gap-5 2xl:grid-cols-[minmax(0,1fr)_380px]">
          <Card pad={false} className="overflow-x-auto p-6">
            <div ref={box} className="relative grid min-w-[1050px] grid-cols-5 gap-12">
              <svg className="pointer-events-none absolute inset-0 size-full overflow-visible" aria-hidden>
                {paths.map((e, i) => <path key={i} d={e.d} fill="none" strokeWidth={e.hot ? 2 : 1.2}
                  stroke={e.hot ? "var(--foreground)" : e.on ? "var(--pass-dot)" : "var(--line)"} strokeDasharray={e.on || e.hot ? undefined : "4 4"} />)}
              </svg>
              {COLS.map((c) => (
                <div key={c.title} className="relative space-y-3">
                  <div className="text-xs font-medium text-ink-3">{c.title}</div>
                  {p.data!.stages.filter((s) => c.id.includes(s.group)).map((s) => (
                    <button key={s.id} ref={(el) => { refs.current[s.id] = el }} onClick={() => setSel(sel === s.id ? null : s.id)}
                      className={cn("relative block w-full rounded-2xl bg-card p-3 text-left shadow-[0_0_0_1px_var(--line)] transition-shadow", sel === s.id && "shadow-[0_0_0_2px_var(--foreground)]", s.status === "not_run" && "opacity-70")}>
                      <div className="flex items-center gap-2">{ST[s.status].icon}<span className="truncate text-[13px] font-medium">{s.group === "tabular" || s.group === "media" ? domainLabel(s.title) : s.title}</span></div>
                      <div className="mt-1 truncate text-[11px] text-ink-3">{s.detail}</div>
                      {s.last ? <div className="mt-1 truncate text-[11px]">{head(s.last) || s.last.name} · {s.last.started_at?.slice(5, 16).replace("T", " ")}</div> : null}
                      {s.champion ? <div className="mt-1 text-[11px] text-pass">champion {s.champion.model_family ?? ""} {num(s.champion.pr_auc)}{s.champion.smoke ? " (smoke)" : ""}</div> : null}
                    </button>
                  ))}
                </div>
              ))}
            </div>
          </Card>
          <StagePanel s={stage} />
        </div>
      ) : null}
    </>
  )
}

function StagePanel({ s }: { s?: Stage }) {
  if (!s) return <Card title="Stage details"><p className="text-[13px] text-ink-3">Select a stage to compare its latest run with the run before it.</p></Card>
  const a = s.last, b = s.previous
  const keys = Array.from(new Set([...Object.keys(a?.headline ?? {}), ...Object.keys(b?.headline ?? {})])).filter((k) => typeof (a?.headline?.[k] ?? b?.headline?.[k]) === "number")
  return (
    <Card title={s.title} subtitle={s.detail} actions={<Chip tone={ST[s.status].tone}>{ST[s.status].label}</Chip>}>
      {s.items ? <div className="mb-4 flex flex-wrap gap-2">{s.items.map((i) => <Chip key={i.name} tone={i.ok ? "pass" : "nc"}>{i.name}</Chip>)}</div> : null}
      {s.champion ? <p className="mb-4 text-[13px]">Champion <span className="ee-mono text-xs">{s.champion.version_id}</span> · PR-AUC {num(s.champion.pr_auc)}</p> : null}
      {!a ? <p className="text-[13px] text-ink-3">This stage has never run. Start it from Training, Adaptive loop or Pick data.</p> : (
        <div className="space-y-4 text-[13px]">
          {[["Latest run", a], ["Run before it", b]].map(([t, r]) => r ? (
            <div key={t as string} className="rounded-(--radius) bg-(--soft) p-4">
              <div className="text-xs text-ink-3">{t as string}</div>
              <Link className="font-medium underline-offset-2 hover:underline" to={`/runs/${(r as StageRun).run_id}`}>{(r as StageRun).name}</Link>
              <div className="text-xs text-ink-3">{(r as StageRun).started_at?.replace("T", " ")} · {fmtDur((r as StageRun).duration_s)} · {(r as StageRun).status}</div>
              {(r as StageRun).decision ? <p className="mt-2 text-xs">{(r as StageRun).decision}</p> : null}
            </div>
          ) : <p key={t as string} className="text-xs text-ink-3">No earlier run.</p>)}
          {a && b && keys.length ? (
            <table className="w-full text-xs"><thead><tr className="text-ink-3"><th className="text-left font-normal">metric</th><th className="font-normal">before</th><th className="font-normal">latest</th><th className="font-normal">change</th></tr></thead>
              <tbody>{keys.map((k) => { const x = b.headline?.[k] as number | undefined, y = a.headline?.[k] as number | undefined
                return <tr key={k}><td className="py-1">{k}</td><td className="text-center">{num(x)}</td><td className="text-center">{num(y)}</td><td className="text-center">{x != null && y != null ? signed(y - x) : "–"}</td></tr> })}</tbody></table>
          ) : null}
        </div>
      )}
    </Card>
  )
}
