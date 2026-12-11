import * as React from "react"
import { Link, useNavigate, useParams } from "react-router-dom"
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { ArrowLeftIcon, RotateCwIcon } from "lucide-react"

import { Button, Card, Chip, Empty, ErrorNote, Note, PageHeader, Segmented, Skeleton, Table, cn, type Tone } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { useScope } from "@/lib/scope"
import { EpisodeReplay, RoundsFlow } from "@/pages/simulations"
import { domainLabel, fmtDur, fmtVal, pct, useApi, type MissAnalysis, type Preview, type RunDetail, type RunSummary } from "@/lib/api"

const KIND_TONE: Record<string, Tone> = { train: "blue", smoke: "nc", eval: "phys", redteam: "fail", acquire: "retake", adaptive: "review", media: "phys", dataset: "retake" }
const STATUS_TONE: Record<string, Tone> = { succeeded: "pass", failed: "fail", running: "review" }
const SERIES_COLOR = ["var(--foreground)", "var(--review-dot)", "var(--pass-dot)", "var(--fail-dot)", "var(--ws-rev)", "var(--phys-dot)"]
const tip = { contentStyle: { background: "var(--card-bg)", border: "none", borderRadius: 14, fontSize: 12 } }
const axis = { tick: { fill: "var(--ink-3)", fontSize: 12 }, axisLine: false, tickLine: false }

function headline(r: RunSummary) {
  const h = r.headline || {}
  if (h.pr_auc != null) return `PR-AUC ${(h.pr_auc as number).toFixed(3)}`
  if (h.eer != null) return `EER ${pct(h.eer as number)}`
  return "–"
}

/* ================================================================ list */
export function RunsPage() {
  const nav = useNavigate()
  const runs = useApi<RunSummary[]>("/v2/runs?limit=1000", 8000)
  const [kind, setKind] = React.useState("all")
  const [domain, setDomain] = React.useState("all")
  const all = runs.data ?? []
  const { runId: scopeId } = useScope()
  const domains = Array.from(new Set(all.map((r) => r.domain))).sort()
  const list = all.filter((r) => (kind === "all" || r.kind === kind) && (domain === "all" || r.domain === domain))
  // improvement over runs for the selected domain (training-type runs with a headline metric)
  const series = [...list].reverse().filter((r) => r.headline?.pr_auc != null || r.headline?.eer != null).map((r, i) => ({
    i: i + 1, name: r.name, pr_auc: r.headline?.pr_auc ?? null, eer: r.headline?.eer ?? null,
    recall: r.headline?.["recall_at_0.1pct_fpr"] ?? r.headline?.["recall_at_1pct_fpr"] ?? null, probes: r.headline?.adversarial_recall ?? null,
  }))
  const ws = WORKSPACES.overview
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Runs"
        subtitle="Every training run, evaluation, red-team round, download and test, including smoke tests and failed runs. Open one to see exactly which data it used, its hyperparameters, curves, results and what the system changed."
        actions={<Button onClick={runs.reload}><RotateCwIcon /> Refresh</Button>} />
      <ErrorNote error={runs.error} />
      <div className="flex flex-wrap gap-3">
        <Segmented label="kind" value={kind} onChange={setKind} options={["all", ...Array.from(new Set(all.map((r) => r.kind))).sort()].map((k) => ({ value: k, label: k }))} />
        <select value={domain} onChange={(e) => setDomain(e.target.value)} className="h-11 rounded-full bg-card px-4 text-sm outline-none">
          <option value="all">All datasets / detectors</option>
          {domains.map((d) => <option key={d} value={d}>{domainLabel(d)}</option>)}
        </select>
      </div>
      {domain !== "all" && series.length > 1 ? (
        <Card title={`How ${domainLabel(domain)} changed across runs`} subtitle="Headline test metrics of each run, in the order they ran">
          <div className="h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={series} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
                <CartesianGrid stroke="var(--line)" vertical={false} />
                <XAxis dataKey="i" {...axis} /><YAxis domain={[0, 1]} {...axis} />
                <Tooltip {...tip} labelFormatter={(i) => series[Number(i) - 1]?.name ?? i} formatter={(v: number) => v?.toFixed?.(3) ?? v} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line dataKey="pr_auc" name="PR-AUC" stroke="var(--foreground)" strokeWidth={2} dot={{ r: 3 }} connectNulls />
                <Line dataKey="recall" name="Recall at fixed FPR" stroke="var(--pass-dot)" strokeWidth={2} dot={{ r: 3 }} connectNulls />
                <Line dataKey="probes" name="Red-team probes" stroke="var(--review-dot)" strokeWidth={2} dot={{ r: 3 }} connectNulls />
                <Line dataKey="eer" name="EER (lower is better)" stroke="var(--fail-dot)" strokeWidth={2} strokeDasharray="4 4" dot={{ r: 3 }} connectNulls />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      ) : null}
      <Card pad={false} className="p-(--space-card)">
        {runs.loading ? <Skeleton className="h-40" /> : list.length ? (
          <Table head={["Started", "Run", "Dataset / detector", "Kind", "Status", "Duration", "Headline", "Outcome", "Changes"]}>
            {list.map((r) => (
              <tr key={r.run_id} className={cn("cursor-pointer", scopeId === r.run_id && "bg-(--soft)")} onClick={() => nav(`/runs/${r.run_id}`)}>
                <td className="whitespace-nowrap text-ink-3">{new Date(r.started_at).toLocaleString()}</td>
                <td><div className="font-medium">{r.name}</div><div className="ee-mono text-[11px] text-ink-3">{r.run_id}</div></td>
                <td>{domainLabel(r.domain)}</td>
                <td><Chip tone={KIND_TONE[r.kind] ?? "blue"}>{r.kind}</Chip></td>
                <td><Chip tone={STATUS_TONE[r.status] ?? "nc"}>{r.status}</Chip></td>
                <td className="tabular-nums">{fmtDur(r.duration_s)}</td>
                <td className="tabular-nums">{headline(r)}</td>
                <td>{r.decision ? <Chip tone={r.decision.startsWith("promoted") || r.decision.startsWith("first") ? "pass" : "review"}>{r.decision.startsWith("promoted") ? "promoted" : r.decision.startsWith("first") ? "first champion" : "kept champion"}</Chip> : <span className="text-ink-3">–</span>}</td>
                <td className="tabular-nums">{r.n_changes || "–"}</td>
              </tr>
            ))}
          </Table>
        ) : <Empty>No runs logged yet. Every training run, evaluation and red-team round appears here automatically.</Empty>}
      </Card>
    </>
  )
}

/* ============================================================== detail */
export function MissCard({ items }: { items: MissAnalysis[] }) {
  return (
    <Card title="Why attacks were missed" subtitle="Computed from this run's own numbers, rule by rule; nothing here is generated text">
      <div className="space-y-4">
        {items.map((m) => (
          <div key={m.set}>
            <div className="mb-1 flex items-center gap-2 text-[13px] font-medium">{m.set}{m.recall != null ? <Chip tone={m.recall >= 0.9 ? "pass" : m.recall >= 0.5 ? "review" : "fail"}>{pct(m.recall)} caught</Chip> : null}</div>
            <ul className="space-y-1.5">
              {m.findings.map((f, i) => (
                <li key={i} className={cn("rounded-xl px-3 py-2 text-[13px]", f.severity === "high" ? "bg-(--fail-bg)" : f.severity === "medium" ? "bg-(--review-bg)" : "bg-(--soft)")}>{f.text}</li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </Card>
  )
}

function KV({ rows }: { rows: [string, React.ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[minmax(140px,max-content)_1fr] gap-x-6 gap-y-2 text-[13px]">
      {rows.map(([k, v]) => <React.Fragment key={k}><dt className="text-ink-3">{k}</dt><dd className="min-w-0 break-words">{v}</dd></React.Fragment>)}
    </dl>
  )
}

function PreviewTable({ p }: { p: Preview }) {
  return (
    <div className="overflow-x-auto rounded-(--radius) bg-(--soft)">
      <table className="text-[12px] tabular-nums">
        <thead><tr>{p.columns.map((c) => <th key={c} className="px-3 py-2 text-left font-normal whitespace-nowrap text-ink-3">{c}</th>)}</tr></thead>
        <tbody>
          {p.rows.map((r, i) => (
            <tr key={i} className="border-t border-(--line)">
              {r.map((v, j) => <td key={j} className={cn("px-3 py-1.5 whitespace-nowrap", p.columns[j] === "label" && Number(v) === 1 && "font-medium text-fail")}>{fmtVal(v)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      {p.n_columns_total > p.columns.length ? <div className="px-3 py-2 text-xs text-ink-3">Showing {p.columns.length} of {p.n_columns_total} columns</div> : null}
    </div>
  )
}

function Samples({ items }: { items: Record<string, unknown>[] }) {
  const cols = Array.from(new Set(items.flatMap((i) => Object.keys(i)))).slice(0, 8)
  return (
    <div className="max-h-[420px] overflow-auto rounded-(--radius) bg-(--soft)">
      <table className="text-[12px]">
        <thead className="sticky top-0 bg-(--soft)"><tr>{cols.map((c) => <th key={c} className="px-3 py-2 text-left font-normal text-ink-3">{c}</th>)}</tr></thead>
        <tbody>
          {items.map((r, i) => (
            <tr key={i} className="border-t border-(--line) align-top">
              {cols.map((c) => <td key={c} className={cn("max-w-[420px] px-3 py-1.5", c === "label" && Number(r[c]) === 1 && "font-medium text-fail")}>{fmtVal(r[c])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function CurveChart({ name, series }: { name: string; series: Record<string, [number, number | null][]> }) {
  const steps = new Map<number, Record<string, number | null>>()
  for (const [s, pts] of Object.entries(series)) for (const [x, y] of pts) steps.set(x, { ...(steps.get(x) ?? { x }), [s]: y })
  const data = [...steps.values()].sort((a, b) => (a.x as number) - (b.x as number))
  return (
    <Card title={name} subtitle={`${data.length} points · ${Object.keys(series).join(", ")}`}>
      <div className="h-[240px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -8 }}>
            <CartesianGrid stroke="var(--line)" vertical={false} />
            <XAxis dataKey="x" {...axis} /><YAxis {...axis} domain={["auto", "auto"]} />
            <Tooltip {...tip} formatter={(v: number) => v?.toFixed?.(4) ?? v} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {Object.keys(series).map((s, i) => <Line key={s} dataKey={s} stroke={SERIES_COLOR[i % SERIES_COLOR.length]} strokeWidth={2} dot={data.length < 30 ? { r: 3 } : false} />)}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

function LogTab({ id, live }: { id: string; live: boolean }) {
  const log = useApi<{ log: string; lines: number }>(`/v2/runs/${id}/log`, live ? 3000 : undefined)
  return <pre className="ee-mono max-h-[640px] overflow-auto rounded-(--radius) bg-(--soft) p-4 text-[12px] leading-relaxed whitespace-pre-wrap">{log.data?.log || "No output recorded."}</pre>
}

type Tab = "overview" | "data" | "params" | "curves" | "results" | "simulation" | "log"

export function RunDetailPage() {
  const { id = "" } = useParams()
  const nav = useNavigate()
  const run = useApi<RunDetail>(`/v2/runs/${id}`, 5000)
  const [tab, setTab] = React.useState<Tab>("overview")
  const { runId, ctx, setRun } = useScope()
  React.useEffect(() => { if (id) setRun(id) }, [id, setRun])   // opening a run scopes every page to it
  const r = run.data
  const ws = WORKSPACES.overview
  if (run.error) return <ErrorNote error={run.error} />
  if (!r) return <Skeleton className="h-64" />
  const m = r.metrics as Record<string, unknown>
  const ops = (m.operating_points ?? {}) as Record<string, Record<string, number>>
  const segs = (m.segments ?? {}) as Record<string, { n_fraud: number; recall: number }>
  const adv = m.adversarial as null | { per_cell: Record<string, { n: number; recall: number }>; recall_held_out_cells: number | null; recall_train_cells: number | null }
  const testSets = (m.test_sets ?? null) as null | Record<string, Record<string, number | string>>
  const params = Object.entries(r.params).sort(([a], [b]) => Number(a.startsWith("hp.")) - Number(b.startsWith("hp.")) || a.localeCompare(b))
  const d = r.diff_vs_previous
  return (
    <>
      <button onClick={() => nav("/runs")} className="inline-flex w-fit items-center gap-1 text-[13px] text-ink-2 hover:text-foreground"><ArrowLeftIcon className="size-4" /> All runs</button>
      <PageHeader eyebrow={`${domainLabel(r.domain)} · ${r.kind}`} color={ws.color} title={r.name}
        subtitle={<span className="ee-mono">{r.run_id}</span>}
        actions={<div className="flex flex-wrap items-center gap-2">
          <Chip tone={STATUS_TONE[r.status]}>{r.status}</Chip><Chip tone={KIND_TONE[r.kind] ?? "blue"}>{r.kind}</Chip>
          {r.version_id ? <Button size="sm" onClick={() => nav(`/lab?d=${encodeURIComponent(r.domain)}`)}>Version {r.version_id.split("-").slice(-1)[0]}</Button> : null}
        </div>} />
      {r.error ? <Note tone="warn"><b>This run failed.</b><pre className="ee-mono mt-2 text-[11px] whitespace-pre-wrap">{r.error.slice(-1500)}</pre></Note> : null}
      {r.decision ? <Note>{r.decision}</Note> : null}
      <Segmented label="run tabs" value={tab} onChange={setTab} options={[
        { value: "overview", label: "Overview" }, { value: "data", label: "Data" }, { value: "params", label: "Hyperparameters" },
        { value: "curves", label: `Training curves (${Object.keys(r.curves).length})` }, { value: "results", label: "Results" },
        ...(ctx && runId === id && (ctx.has_episodes || (ctx.is_adaptive && ctx.history?.length)) ? [{ value: "simulation" as Tab, label: "Simulation" }] : []),
        { value: "log", label: "Log" }]} />
      {runId === id ? <p className="-mt-2 text-xs text-ink-3">Every page (Pipeline, Audit trail, Improvement, Coverage, Simulations) now shows only this run. Use “Show all runs” in the dark bar to go back.</p> : null}
      {tab === "simulation" && ctx ? (<>
        {ctx.is_adaptive && ctx.history?.length ? <RoundsFlow history={ctx.history} /> : null}
        {ctx.has_episodes ? <EpisodeReplay runId={id} /> : null}
      </>) : null}

      {tab === "overview" ? (
        <div className="grid gap-(--space-grid) xl:grid-cols-2">
          <Card title="Headline">
            <div className="grid grid-cols-2 gap-3 md:grid-cols-3">
              {(["pr_auc", "roc_auc", "eer", "recall_at_0.1pct_fpr", "recall_at_1pct_fpr", "adversarial_recall", "adversarial_held_out_recall", "brier"] as const)
                .filter((k) => m[k] != null).map((k) => (
                  <div key={k} className="rounded-(--radius) bg-(--soft) p-3"><div className="text-[11px] text-ink-3">{k.replaceAll("_", " ")}</div><div className="mt-1 text-[22px] font-light tabular-nums">{(m[k] as number).toFixed(4)}</div></div>
                ))}
            </div>
            {!Object.keys(m).length ? <Empty>No metrics recorded.</Empty> : null}
          </Card>
          <Card title="What the system changed in this run" subtitle="Runtime decisions and data changes, in order">
            {r.changes.length ? <ul className="flex flex-col gap-2 text-[13px]">{r.changes.map((c, i) => <li key={i} className="flex gap-3"><span className="ee-mono shrink-0 text-xs text-ink-3">{c.at}</span><span>{c.text}</span></li>)}</ul> : <Empty>No runtime changes recorded.</Empty>}
          </Card>
          <Card title="Compared with the previous run" subtitle={d ? <>Previous: <Link className="ee-mono underline" to={`/runs/${d.previous_run}`}>{d.previous_run}</Link></> : "First run of its kind"}>
            {d ? (
              <div className="flex flex-col gap-4 text-[13px]">
                {Object.keys(d.metrics).length ? <Table head={["Metric", "Previous", "This run", "Δ"]}>{Object.entries(d.metrics).map(([k, [a, b]]) => (
                  <tr key={k}><td>{k}</td><td className="tabular-nums">{fmtVal(a)}</td><td className="tabular-nums">{fmtVal(b)}</td>
                    <td className={cn("tabular-nums", a != null && b != null && (k === "eer" ? b < a : b > a) ? "text-pass" : a != null && b != null && a !== b ? "text-fail" : "")}>{a != null && b != null ? `${b - a >= 0 ? "+" : ""}${(b - a).toFixed(4)}` : "–"}</td></tr>))}</Table> : null}
                <div><div className="mb-1 text-xs text-ink-3">Hyperparameters changed</div>{Object.keys(d.params_changed).length ? Object.entries(d.params_changed).map(([k, [a, b]]) => <div key={k} className="ee-mono text-xs">{k}: {fmtVal(a)} → {fmtVal(b)}</div>) : <span className="text-ink-3">none</span>}</div>
                <div><div className="mb-1 text-xs text-ink-3">Data sources</div>{d.sources_added.map((s) => <div key={s} className="text-pass">+ {s}</div>)}{d.sources_removed.map((s) => <div key={s} className="text-fail">− {s}</div>)}{!d.sources_added.length && !d.sources_removed.length ? <span className="text-ink-3">unchanged</span> : null}</div>
                <div><div className="mb-1 text-xs text-ink-3">Features</div>{d.features_added.length ? <div className="text-pass">+ {d.features_added.join(", ")}</div> : null}{d.features_removed.length ? <div className="text-fail">− {d.features_removed.join(", ")}</div> : null}{!d.features_added.length && !d.features_removed.length ? <span className="text-ink-3">unchanged</span> : null}</div>
              </div>
            ) : <Empty>Nothing to compare with yet.</Empty>}
          </Card>
          <Card title="Where and how it ran">
            <KV rows={[["Started", new Date(r.started_at).toLocaleString()], ["Duration", fmtDur(r.duration_s)], ["Machine", `${r.env.where} · ${r.env.machine}`],
              ["Python", r.env.python], ["CPU / GPU", `${r.env.cpu_count} cores · ${r.env.gpu ?? "no GPU"}`],
              ["Git", r.git.commit ? `${r.git.commit}${r.git.dirty ? " (uncommitted changes)" : ""}` : "–"],
              ["Command", <span className="ee-mono text-xs">{r.command}</span>],
              ["Packages", <span className="text-xs">{Object.entries(r.env.packages).map(([k, v]) => `${k} ${v}`).join(" · ")}</span>],
              ["Artifacts", <span className="ee-mono text-xs">{Object.values(r.artifacts).join(", ") || "–"}</span>]]} />
          </Card>
        </div>
      ) : null}

      {tab === "data" ? (
        <div className="flex flex-col gap-(--space-grid)">
          <Card title="Data sources" subtitle="Every file or dataset this run read">
            <Table head={["Kind", "Name / file", "Rows", "Fraud rows", "Details"]}>
              {r.data.sources.map((s, i) => (
                <tr key={i}><td><Chip tone={String(s.kind).includes("synthetic") || String(s.kind).includes("own") ? "review" : "blue"}>{String(s.kind)}</Chip></td>
                  <td className="ee-mono text-xs">{String(s.name ?? s.file ?? "–")}</td><td className="tabular-nums">{fmtVal(s.rows ?? s.files)}</td>
                  <td className="tabular-nums">{fmtVal(s.fraud_rows ?? s.train_rows)}</td>
                  <td className="text-xs text-ink-3">{Object.entries(s).filter(([k]) => !["kind", "name", "file", "rows", "fraud_rows", "files"].includes(k)).map(([k, v]) => `${k}: ${fmtVal(v)}`).join(" · ")}</td></tr>
              ))}
            </Table>
          </Card>
          <Card title="Splits" subtitle="Rows and positives in each split; test rows are never used for training or threshold choice">
            <Table head={["Split", "Rows", "Positives", "Positive rate", "Details"]}>
              {Object.entries(r.data.splits).map(([k, s]) => (
                <tr key={k}><td className="font-medium">{k}</td><td className="tabular-nums">{fmtVal(s.n)}</td><td className="tabular-nums">{fmtVal(s.n_pos)}</td>
                  <td className="tabular-nums">{s.pos_rate != null ? pct(s.pos_rate as number, 2) : "–"}</td>
                  <td className="text-xs text-ink-3">{Object.entries(s).filter(([kk]) => !["n", "n_pos", "pos_rate"].includes(kk)).map(([kk, v]) => `${kk}: ${fmtVal(v)}`).join(" · ")}</td></tr>
              ))}
            </Table>
            {r.data.notes.map((n, i) => <p key={i} className="mt-3 text-[13px] text-ink-2">{n}</p>)}
          </Card>
          {Object.entries(r.data.preview).map(([k, p]) => <Card key={k} title={`Rows — ${k}`} subtitle="A sample of fraud (label 1, red) and legitimate rows as the model saw them"><PreviewTable p={p} /></Card>)}
          {Object.entries(r.data.samples).map(([k, items]) => <Card key={k} title={`Samples — ${k}`} subtitle={`${items.length} items actually used`}><Samples items={items} /></Card>)}
          {r.data.features.length ? (
            <Card title={`Features (${r.data.features.length})`} subtitle="Statistics on the training split; fraud vs legitimate means show what separates the classes">
              <div className="max-h-[520px] overflow-auto">
                <Table head={["Feature", "Null rate", "Mean", "Std", "Min", "Median", "Max", "Mean (fraud)", "Mean (legit)"]}>
                  {r.data.features.map((f) => (
                    <tr key={f.feature}><td className="ee-mono text-xs">{f.feature}</td><td className="tabular-nums">{f.null_rate != null ? pct(f.null_rate) : "–"}</td>
                      {[f.mean, f.std, f.min, f.p50, f.max, f.mean_fraud, f.mean_legit].map((v, i) => <td key={i} className="tabular-nums">{fmtVal(v)}</td>)}</tr>
                  ))}
                </Table>
              </div>
            </Card>
          ) : null}
        </div>
      ) : null}

      {tab === "params" ? (
        <Card title="Hyperparameters and settings" subtitle="Everything passed to the model and the run (hp.* = model hyperparameters)">
          <Table head={["Name", "Value", "Changed since previous run"]}>
            {params.map(([k, v]) => (
              <tr key={k}><td className="ee-mono text-xs">{k}</td><td className="ee-mono text-xs break-all">{fmtVal(v)}</td>
                <td>{d?.params_changed[k] ? <Chip tone="review">{fmtVal(d.params_changed[k][0])} → {fmtVal(d.params_changed[k][1])}</Chip> : null}</td></tr>
            ))}
          </Table>
        </Card>
      ) : null}

      {tab === "curves" ? (
        Object.keys(r.curves).length ? <div className="grid gap-(--space-grid) xl:grid-cols-2">{Object.entries(r.curves).map(([k, s]) => <CurveChart key={k} name={k} series={s} />)}</div>
          : <Card><Empty>This run recorded no training curves.</Empty></Card>
      ) : null}

      {tab === "results" ? (
        <div className="grid gap-(--space-grid) xl:grid-cols-2">
          {r.miss_analysis?.length ? <div className="xl:col-span-2"><MissCard items={r.miss_analysis} /></div> : null}
          {r.population_drift ? (
            <Card title="Drift between training and test" subtitle="Population Stability Index: above 0.25 is a major shift, 0.1 to 0.25 moderate">
              <p className="mb-3 text-[13px]">{r.population_drift.n_major_shift} features with a major shift, {r.population_drift.n_moderate_shift} moderate; model score PSI validation → test {r.population_drift.score_psi_val_to_test}</p>
              <Table head={["Feature", "PSI"]}>{r.population_drift.top.map((x) => <tr key={x.feature}><td className="ee-mono text-xs">{x.feature}</td><td className={x.psi > 0.25 ? "text-fail tabular-nums" : "tabular-nums"}>{x.psi.toFixed(3)}</td></tr>)}</Table>
            </Card>
          ) : null}
          {Object.keys(ops).length ? (
            <Card title="Operating points on the test set" subtitle="Each threshold was picked on validation and applied unchanged to test">
              <Table head={["Threshold rule", "Precision", "Recall", "F1", "False alarms", "TP / FP / FN"]}>
                {Object.entries(ops).map(([k, o]) => <tr key={k}><td>{k.replaceAll("_", " ")}</td><td className="tabular-nums">{pct(o.precision)}</td><td className="tabular-nums">{pct(o.recall)}</td><td className="tabular-nums">{o.f1?.toFixed(3)}</td><td className="tabular-nums">{pct(o.false_positive_rate, 3)}</td><td className="tabular-nums text-xs">{o.tp} / {o.fp} / {o.fn}</td></tr>)}
              </Table>
            </Card>
          ) : null}
          {testSets ? (
            <Card title="Every test set" subtitle="Same model, same validation threshold">
              <Table head={["Test set", "n", "Positives", "ROC-AUC", "PR-AUC", "EER", "Recall @1% FPR", "False alarms"]}>
                {Object.entries(testSets).map(([k, t]) => <tr key={k}><td className="font-medium">{k}</td><td className="tabular-nums">{fmtVal(t.n)}</td><td className="tabular-nums">{fmtVal(t.n_pos)}</td>
                  <td className="tabular-nums">{fmtVal(t.roc_auc)}</td><td className="tabular-nums">{fmtVal(t.pr_auc)}</td><td className="tabular-nums">{t.eer != null ? pct(t.eer as number) : "–"}</td>
                  <td className="tabular-nums">{t.recall_at_1pct_fpr != null ? pct(t.recall_at_1pct_fpr as number) : "–"}</td><td className="tabular-nums">{t.fpr_at_val_1pct_threshold != null ? pct(t.fpr_at_val_1pct_threshold as number, 2) : "–"}</td></tr>)}
              </Table>
            </Card>
          ) : null}
          {r.pr_curve ? (
            <Card title="Precision–recall curve (test)">
              <div className="h-[260px]"><ResponsiveContainer width="100%" height="100%">
                <LineChart data={r.pr_curve.recall.map((x, i) => ({ recall: x, precision: r.pr_curve!.precision[i] }))} margin={{ top: 8, right: 12, bottom: 0, left: -8 }}>
                  <CartesianGrid stroke="var(--line)" /><XAxis dataKey="recall" type="number" domain={[0, 1]} {...axis} /><YAxis domain={[0, 1]} {...axis} />
                  <Tooltip {...tip} formatter={(v: number) => v.toFixed(3)} /><Line dataKey="precision" stroke="var(--foreground)" strokeWidth={2} dot={false} />
                </LineChart></ResponsiveContainer></div>
            </Card>
          ) : null}
          {Object.keys(segs).length ? (
            <Card title={`Recall by ${String(m.segment_axis ?? "segment")}`}>
              <div className="h-[260px]"><ResponsiveContainer width="100%" height="100%">
                <BarChart data={Object.entries(segs).map(([k, v]) => ({ k, recall: v.recall, n: v.n_fraud }))} margin={{ top: 8, right: 12, bottom: 0, left: -8 }}>
                  <CartesianGrid stroke="var(--line)" vertical={false} /><XAxis dataKey="k" {...axis} /><YAxis domain={[0, 1]} {...axis} />
                  <Tooltip {...tip} formatter={(v: number) => pct(v)} /><Bar dataKey="recall" fill="var(--foreground)" radius={[8, 8, 0, 0]} />
                </BarChart></ResponsiveContainer></div>
            </Card>
          ) : null}
          {adv ? (
            <Card title="Red-team attack types" subtitle={`Trained-on types ${pct(adv.recall_train_cells)} · never-trained types ${pct(adv.recall_held_out_cells)}`}>
              <div className="max-h-[320px] overflow-auto"><Table head={["Attack type", "Fraud rows", "Recall"]}>
                {Object.entries(adv.per_cell).sort((a, b) => a[1].recall - b[1].recall).map(([c, v]) => <tr key={c}><td className="ee-mono text-xs">{c}</td><td className="tabular-nums">{v.n}</td><td className={cn("tabular-nums", v.recall < 0.5 ? "text-fail" : v.recall < 0.85 ? "text-review" : "text-pass")}>{pct(v.recall)}</td></tr>)}
              </Table></div>
            </Card>
          ) : null}
          {r.top_features?.length ? (
            <Card title="Most important features">
              <div className="h-[340px]"><ResponsiveContainer width="100%" height="100%">
                <BarChart layout="vertical" data={r.top_features.slice(0, 15)} margin={{ top: 0, right: 12, bottom: 0, left: 80 }}>
                  <XAxis type="number" hide /><YAxis type="category" dataKey="feature" width={160} {...axis} /><Tooltip {...tip} />
                  <Bar dataKey="importance" fill="var(--ws-rev)" radius={[0, 8, 8, 0]} />
                </BarChart></ResponsiveContainer></div>
            </Card>
          ) : null}
          {r.layer_weights?.length ? (
            <Card title="Encoder layers the head relies on" subtitle="Learned softmax weights over the frozen encoder's layers">
              <div className="h-[220px]"><ResponsiveContainer width="100%" height="100%">
                <BarChart data={r.layer_weights.map((w, i) => ({ layer: `L${i}`, w }))}><XAxis dataKey="layer" {...axis} /><YAxis {...axis} /><Tooltip {...tip} formatter={(v: number) => v.toFixed(3)} /><Bar dataKey="w" fill="var(--foreground)" radius={[6, 6, 0, 0]} /></BarChart>
              </ResponsiveContainer></div>
            </Card>
          ) : null}
          {!Object.keys(ops).length && !testSets ? <Card><Empty>This run produced no evaluation results (see Overview and Log).</Empty></Card> : null}
        </div>
      ) : null}

      {tab === "log" ? <Card title="Full log" subtitle="Everything the run printed"><LogTab id={r.run_id} live={r.status === "running"} /></Card> : null}
    </>
  )
}

