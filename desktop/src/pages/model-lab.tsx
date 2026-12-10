import * as React from "react"
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Legend } from "recharts"
import { ChevronDownIcon, RotateCwIcon } from "lucide-react"
import { useNavigate, useSearchParams } from "react-router-dom"

import { Button, Card, Chip, Empty, ErrorNote, Kpi, Note, PageHeader, Segmented, Skeleton, Table, cn } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { domainLabel, num, pct, signed, useApi, type LedgerEntry, type Registry } from "@/lib/api"

const METRIC_LABEL: Record<string, string> = {
  pr_auc: "PR-AUC (real test)", roc_auc: "ROC-AUC (real test)", "recall_at_0.1pct_fpr": "Recall @ 0.1% FPR",
  brier: "Brier (calibrated, lower is better)", adversarial_probe_recall: "Red-team probe recall",
}

function Delta({ v, invert }: { v: number | null | undefined; invert?: boolean }) {
  if (v === null || v === undefined) return <span className="text-ink-3">–</span>
  const good = invert ? v < 0 : v > 0
  const tone = Math.abs(v) < 1e-4 ? "text-ink-3" : good ? "text-pass" : "text-fail"
  return <span className={cn("tabular-nums", tone)}>{signed(v, 4)}</span>
}

function LedgerCard({ e, runId }: { e: LedgerEntry; runId?: string }) {
  const [open, setOpen] = React.useState(false)
  const nav = useNavigate()
  const d = e.diff
  const segMovers = Object.entries(d.segments ?? {}).filter(([, s]) => s.delta !== null).sort((a, b) => Math.abs(b[1].delta!) - Math.abs(a[1].delta!)).slice(0, 8)
  const cellMovers = Object.entries(d.adversarial_cells ?? {})
    .map(([c, v]) => [c, v.recall[0], v.recall[1]] as const)
    .filter(([, a, b]) => a !== null && b !== null)
    .sort((x, y) => Math.abs((y[2]! - y[1]!)) - Math.abs((x[2]! - x[1]!))).slice(0, 10)
  return (
    <article className="rounded-(--radius) bg-(--soft) p-5">
      <div className="flex flex-wrap items-center gap-2">
        <Chip tone={e.promoted ? "pass" : d.first_version ? "blue" : "review"}>{e.promoted ? (d.first_version ? "First champion" : "Promoted to champion") : "Kept previous champion"}</Chip>
        <span className="ee-mono text-xs text-ink-3">{e.version_id}</span>
        <span className="text-xs text-ink-3">· {e.feature_set} · {new Date(e.at).toLocaleString()}</span>
        {runId ? <button onClick={() => nav(`/runs/${runId}`)} className="ml-auto text-[13px] font-medium underline">Data, hyperparameters, curves →</button> : null}
      </div>
      <p className="mt-3 text-[13px] text-ink-2">{e.decision}</p>

      {e.system_actions.length ? (
        <div className="mt-4">
          <div className="text-xs text-ink-3">What the system changed</div>
          <ul className="mt-2 flex flex-col gap-1.5 text-[13px]">
            {e.system_actions.map((a, i) => <li key={i} className="flex gap-2"><span aria-hidden className="mt-2 size-1.5 shrink-0 rounded-full bg-foreground" />{a}</li>)}
          </ul>
        </div>
      ) : null}

      {d.metrics ? (
        <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-5">
          {Object.entries(d.metrics).map(([k, v]) => (
            <div key={k} className="rounded-(--radius) bg-card p-3">
              <div className="text-[11px] text-ink-3">{METRIC_LABEL[k] ?? k}</div>
              <div className="mt-1 flex items-baseline gap-2 text-[15px] tabular-nums">
                <span className="text-ink-3">{num(v[0] as number, k === "brier" ? 5 : 3)}</span><span className="text-ink-3">→</span><span>{num(v[1] as number, k === "brier" ? 5 : 3)}</span>
              </div>
              {v.length === 3 ? <div className="mt-0.5 text-xs"><Delta v={v[2] as number} invert={k === "brier"} /></div> : null}
            </div>
          ))}
        </div>
      ) : null}

      {!d.first_version ? (
        <button onClick={() => setOpen((o) => !o)} className="mt-4 inline-flex items-center gap-1 text-[13px] font-medium text-ink-2 hover:text-foreground">
          <ChevronDownIcon className={cn("size-4 transition-transform", open && "rotate-180")} /> {open ? "Hide" : "Show"} full diff
        </button>
      ) : null}
      {open ? (
        <div className="mt-4 grid gap-4 lg:grid-cols-2">
          <div className="rounded-(--radius) bg-card p-4 text-[13px]">
            <div className="mb-2 text-xs text-ink-3">Data</div>
            <div>Training rows {d.data?.train_rows[0]?.toLocaleString()} → {d.data?.train_rows[1]?.toLocaleString()}</div>
            <div>Fraud rows in training {d.data?.train_fraud_rows[0]?.toLocaleString()} → {d.data?.train_fraud_rows[1]?.toLocaleString()}</div>
            <div>Synthetic red-team rows {d.data?.synthetic_train_rows[0]?.toLocaleString()} → {d.data?.synthetic_train_rows[1]?.toLocaleString()}</div>
            {d.data?.sources_added.map((s, i) => <div key={i} className="text-pass">+ {s.kind} {s.file ?? `rounds ${s.rounds}`}</div>)}
            {d.data?.sources_removed.map((s, i) => <div key={i} className="text-fail">− {s.kind} {s.file ?? `rounds ${s.rounds}`}</div>)}
            <div className="mt-3 mb-2 text-xs text-ink-3">Features ({d.features?.feature_set.join(" → ")})</div>
            {d.features?.added.length ? <div className="text-pass">+ {d.features.added.join(", ")}</div> : null}
            {d.features?.removed.length ? <div className="text-fail">− {d.features.removed.join(", ")}</div> : null}
            {!d.features?.added.length && !d.features?.removed.length ? <div className="text-ink-3">No feature changes</div> : null}
            <div className="mt-3 mb-2 text-xs text-ink-3">Training</div>
            <div>Best iteration {d.training?.best_iteration.join(" → ")}</div>
            {Object.entries(d.training?.params_changed ?? {}).map(([k, [a, b]]) => <div key={k}>{k}: {String(a)} → {String(b)}</div>)}
            {!d.test_set_identical ? <div className="mt-3"><Note tone="warn">Different test set from the champion, so these deltas are not comparable.</Note></div> : null}
          </div>
          <div className="flex flex-col gap-4">
            {segMovers.length ? (
              <div className="rounded-(--radius) bg-card p-4">
                <div className="mb-2 text-xs text-ink-3">Recall by segment (biggest moves)</div>
                {segMovers.map(([k, s]) => (
                  <div key={k} className="flex items-center justify-between gap-3 py-1 text-[13px]">
                    <span className="truncate">{k} <span className="text-ink-3">· {s.n_fraud} fraud</span></span>
                    <span className="tabular-nums text-ink-3">{pct(s.recall[0])} → <span className="text-foreground">{pct(s.recall[1])}</span> <Delta v={s.delta} /></span>
                  </div>
                ))}
              </div>
            ) : null}
            {cellMovers.length ? (
              <div className="rounded-(--radius) bg-card p-4">
                <div className="mb-2 text-xs text-ink-3">Red-team attack types (biggest moves)</div>
                {cellMovers.map(([c, a, b]) => (
                  <div key={c} className="flex items-center justify-between gap-3 py-1 text-[13px]">
                    <span className="ee-mono truncate text-xs">{c}</span>
                    <span className="tabular-nums text-ink-3">{pct(a)} → <span className="text-foreground">{pct(b)}</span> <Delta v={b! - a!} /></span>
                  </div>
                ))}
              </div>
            ) : null}
          </div>
        </div>
      ) : null}
    </article>
  )
}

export function ModelLabPage() {
  const nav = useNavigate()
  const [params, setParams] = useSearchParams()
  const reg = useApi<Registry>("/v2/registry", 15000)
  const domains = Object.keys(reg.data ?? {}).sort((a, b) => Number(a.endsWith("__smoke")) - Number(b.endsWith("__smoke")) || a.localeCompare(b))
  const domain = params.get("d") && domains.includes(params.get("d")!) ? params.get("d")! : domains[0]
  const ledger = useApi<LedgerEntry[]>(domain ? `/v2/ledger?domain=${encodeURIComponent(domain)}` : null, 15000)
  const dom = domain ? reg.data?.[domain] : undefined
  const champ = dom?.versions.find((v) => v.version_id === dom.champion)
  const series = (dom?.versions ?? []).map((v, i) => ({
    family: v.model_family ?? "lightgbm",
    i: i + 1, name: v.version_id.split("-").slice(-2).join("-"), pr_auc: v.pr_auc, recall: v.recall_at_0_1pct_fpr,
    adversarial: v.adversarial_recall, held_out: v.adversarial_held_out_recall,
  }))
  const ws = WORKSPACES.defend
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Model Lab"
        subtitle="Every training run is a version. Each one is compared with the current champion on the same frozen, time-based test set, and the system records what it changed and whether that helped."
        actions={<><Button onClick={() => { reg.reload(); ledger.reload() }}><RotateCwIcon /> Refresh</Button><Button variant="primary" onClick={() => nav("/train")}>Train or improve</Button></>} />
      <ErrorNote error={reg.error} />
      {reg.loading ? <Skeleton className="h-40" /> : !domains.length ? (
        <Card><Empty>No versions yet. Run a training job from <b>Training</b>; the first run of each dataset becomes its champion.</Empty></Card>
      ) : (
        <>
          <Segmented label="dataset" value={domain} onChange={(d) => setParams({ d })} options={domains.map((d) => ({ value: d, label: domainLabel(d) }))} />
          <div className="grid gap-(--space-grid) sm:grid-cols-2 xl:grid-cols-4">
            <Kpi label="Champion PR-AUC" value={champ ? champ.pr_auc.toFixed(3) : "–"} caption={champ ? `${champ.feature_set} · ROC-AUC ${champ.roc_auc.toFixed(3)}` : undefined} spark={series.map((s) => s.pr_auc)} />
            <Kpi label="Recall at 0.1% false alarms" value={champ ? pct(champ.recall_at_0_1pct_fpr, 1) : "–"} tone="pass" caption="Threshold picked on validation, applied to test" />
            <Kpi label="Red-team probe recall" value={champ?.adversarial_recall != null ? pct(champ.adversarial_recall, 1) : "–"} tone="review"
              caption={champ?.adversarial_held_out_recall != null ? `Never-trained attack types: ${pct(champ.adversarial_held_out_recall, 1)}` : "Run the adaptive loop to measure"} />
            <Kpi label="Versions" value={dom?.versions.length ?? 0} caption={`${(ledger.data ?? []).filter((e) => e.promoted).length} promoted`} />
          </div>
          <Card title="Improvement over versions" subtitle="Real-data quality and robustness to red-team attacks, per version, in training order">
            <div className="h-[280px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={series} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
                  <CartesianGrid stroke="var(--line)" vertical={false} />
                  <XAxis dataKey="i" tick={{ fill: "var(--ink-3)", fontSize: 12 }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 1]} tick={{ fill: "var(--ink-3)", fontSize: 12 }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={{ background: "var(--card-bg)", border: "none", borderRadius: 14, fontSize: 12 }} formatter={(v: number) => v?.toFixed?.(3) ?? v} labelFormatter={(i) => `Version ${i} · ${series[Number(i) - 1]?.family ?? ""}`} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="pr_auc" name="PR-AUC" stroke="var(--foreground)" strokeWidth={2} dot={{ r: 3 }} />
                  <Line type="monotone" dataKey="recall" name="Recall @0.1% FPR" stroke="var(--pass-dot)" strokeWidth={2} dot={{ r: 3 }} />
                  <Line type="monotone" dataKey="adversarial" name="Red-team probes" stroke="var(--review-dot)" strokeWidth={2} dot={{ r: 3 }} connectNulls />
                  <Line type="monotone" dataKey="held_out" name="Never-trained attacks" stroke="var(--fail-dot)" strokeWidth={2} strokeDasharray="4 4" dot={{ r: 3 }} connectNulls />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Card title="Improvement ledger" subtitle="Newest first. What the system changed, the measured effect, and the rule that decided promotion.">
            <ErrorNote error={ledger.error} />
            <div className="flex flex-col gap-3">
              {[...(ledger.data ?? [])].reverse().map((e) => <LedgerCard key={e.version_id} e={e} runId={dom?.versions.find((v) => v.version_id === e.version_id)?.run_id} />)}
              {!ledger.loading && !(ledger.data ?? []).length ? <Empty>No ledger entries for this dataset yet.</Empty> : null}
            </div>
          </Card>
          <Card title="All versions">
            <Table head={["Version", "Status", "Model", "Feature set", "Train rows", "Synthetic", "PR-AUC", "Recall @0.1%", "Probe recall", "Run"]}>
              {[...(dom?.versions ?? [])].reverse().map((v) => (
                <tr key={v.version_id}>
                  <td className="ee-mono text-xs">{v.version_id}</td>
                  <td><Chip tone={v.status === "champion" ? "pass" : v.status === "retired" ? "nc" : "blue"}>{v.status}</Chip></td>
                  <td>{v.model_family ?? "lightgbm"}</td>
                  <td>{v.feature_set}</td>
                  <td className="tabular-nums">{v.n_train?.toLocaleString?.() ?? "–"}</td>
                  <td className="tabular-nums">{v.n_synthetic_train.toLocaleString()}</td>
                  <td className="tabular-nums">{v.pr_auc.toFixed(4)}</td>
                  <td className="tabular-nums">{pct(v.recall_at_0_1pct_fpr)}</td>
                  <td className="tabular-nums">{pct(v.adversarial_recall)}</td>
                  <td>{v.run_id ? <button className="text-[13px] font-medium underline" onClick={() => nav(`/runs/${v.run_id}`)}>Details</button> : <span className="text-ink-3">{new Date(v.created_at).toLocaleDateString()}</span>}</td>
                </tr>
              ))}
            </Table>
          </Card>
        </>
      )}
    </>
  )
}
