import * as React from "react"
import { Link, useNavigate } from "react-router-dom"
import { motion, AnimatePresence } from "motion/react"
import { SparklesIcon, PauseIcon, PlayIcon, SkipBackIcon, SkipForwardIcon, SwordIcon, ShieldIcon, ArrowRightIcon } from "lucide-react"

import { Button, Card, Chip, Empty, ErrorNote, Note, PageHeader, Segmented, Skeleton, cn, type Tone } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { api, domainLabel, pct, useApi } from "@/lib/api"
import { useScope, type AdaptiveRound } from "@/lib/scope"

/* ------------------------------------------------------------------ types */
export interface EpStep {
  event_id: string; customer_id: string; beneficiary_id: string; amount: number; txn_type: string; channel: string
  country: string; city?: string; device_id: string; merchant_category: string; is_fraud: number; victim_leg?: boolean
  t_hours: number; day: number; facts: Record<string, number | null>; score?: number; flagged?: boolean
}
export interface Episode {
  scenario_id: string; family: string; cell: string; held_out: boolean; n_steps: number; n_fraud_steps: number; scored: boolean
  caught?: boolean | null; first_flag_step?: number | null; fraud_steps_flagged?: number | null; max_score?: number | null
  false_alarms?: number | null; accounts: string[]; steps: EpStep[]
}
interface EpisodesFile { run_id: string; threshold: number | null; scored: boolean; episodes: Episode[] }
interface SimRun { run_id: string; kind: string; domain: string; name: string; status: string; started_at: string; has_episodes: boolean; n_episodes?: number; rounds?: number }

const FAMILY_TONE: Record<string, Tone> = { transaction_fraud: "retake", account_takeover: "fail", synthetic_identity: "phys", mule_network: "review", genuine: "pass" }
const FAMILY_LABEL: Record<string, string> = { transaction_fraud: "Card / payment fraud", account_takeover: "Account takeover", synthetic_identity: "Synthetic identity", mule_network: "Mule network", genuine: "Genuine customer" }
const FACT_LABEL: Record<string, (v: number) => string | null> = {
  new_device_for_customer: (v) => (v ? "new device for this customer" : null),
  new_beneficiary_for_customer: (v) => (v ? "payee never paid before" : null),
  new_country_for_customer: (v) => (v ? "new country for this customer" : null),
  device_customers_so_far: (v) => (v > 1 ? `device already used by ${v} customers` : null),
  beneficiary_payers_so_far: (v) => (v >= 3 ? `payee receives from ${v} payers` : null),
  d_amount_drift: (v) => (Math.abs(v) >= 2 ? `amount ${v > 0 ? "far above" : "far below"} this customer's usual (drift ${v.toFixed(1)})` : null),
  g_passthrough_ratio: (v) => (v > 0.7 ? `money passes straight through (${pct(v)})` : null),
  g_src_fanin_w: (v) => (v >= 3 ? `${v} inbound payers in 24 h` : null),
}
const short = (id: string) => id.replace(/^MULEBEN-.*/, "attacker payee").replace(/^CUSTV2-0*/, "C").replace(/^MULE-[A-Z]+-\d+-/, "mule ").replace(/^CASHOUT-.*/, "cash-out").replace(/^M-/, "shop ").replace(/^SYN-[A-Z]+-\d+.*/, "synthetic")
const money = (v: number) => `₹${Math.round(v).toLocaleString("en-IN")}`

/* ================================================================ page */
export function SimulationsPage() {
  const ws = WORKSPACES.attack
  const { runId, ctx, setRun } = useScope()
  const nav = useNavigate()
  const sims = useApi<SimRun[]>("/v2/simulations", 10000)
  const scoped = runId && ctx && (ctx.has_episodes || ctx.is_adaptive)
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Simulations"
        subtitle="Replay what the red team generated and what the blue team did with it: each attack as a chain of steps, which step was flagged, which slipped through, and how the accounts are linked." />
      <ErrorNote error={sims.error} />
      {runId && ctx && !scoped ? <Note>Run <b>{ctx.name}</b> has no simulation to replay (only red-team generations, behaviour trainings and adaptive loops do). Pick one below or clear the scope.</Note> : null}
      {scoped ? (
        <>
          {ctx.is_adaptive && ctx.history?.length ? <RoundsFlow history={ctx.history} /> : null}
          {ctx.has_episodes ? <EpisodeReplay runId={runId!} /> : null}
        </>
      ) : (
        <Card title="Runs you can replay" subtitle="Newest first. Opening one scopes the whole app to that run.">
          {sims.loading ? <Skeleton className="h-48" /> : !sims.data?.length ? <Empty>No simulations yet. Run the behaviour red team (setup step "behaviour") and they appear here.</Empty> : (
            <div className="divide-y divide-(--line)">
              {sims.data.map((s) => (
                <button key={s.run_id} onClick={() => { setRun(s.run_id); nav("/simulations") }} className="flex w-full flex-wrap items-center gap-3 px-2 py-3 text-left hover:bg-(--row-hover)">
                  <Chip tone={s.kind === "redteam" ? "fail" : s.kind === "adaptive" ? "review" : "blue"}>{s.kind}</Chip>
                  <span className="text-[13px] font-medium">{s.name}</span>
                  <span className="text-xs text-ink-3">{domainLabel(s.domain)} · {s.started_at?.replace("T", " ").slice(0, 16)}</span>
                  <span className="ml-auto text-xs text-ink-2">{s.n_episodes ? `${s.n_episodes} attack chains` : ""}{s.rounds ? `${s.rounds} rounds` : ""}</span>
                </button>
              ))}
            </div>
          )}
        </Card>
      )}
    </>
  )
}

/* ================================================== scam episodes (investigate) */
export function ScamEpisodesPage() {
  const ws = WORKSPACES.investigate
  const { runId, ctx, setRun } = useScope()
  const sims = useApi<SimRun[]>("/v2/simulations", 15000)
  const llm = useApi<{ ok: boolean; model: string | null; models: string[]; error: string | null }>("/v2/llm/status", 10000)
  const scored = (sims.data ?? []).filter((s) => s.has_episodes && s.kind !== "redteam")
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Scam episodes"
        subtitle="One attack = one episode: every step of the chain with the detector's verdict, and a case report written by the local model from the recorded facts only." />
      <div className="flex flex-wrap items-center gap-2 text-[13px]">
        <span className="text-ink-3">Investigator:</span>
        {llm.data?.ok && llm.data.model ? <Chip tone="pass">Ollama · {llm.data.model}</Chip> : <Chip tone="review">{llm.data?.error ?? "checking Ollama…"}</Chip>}
        {llm.data && !llm.data.model ? <span className="text-xs text-ink-3">Reports fall back to the rule-based text until a model answers.</span> : null}
      </div>
      <Note>Episodes are behaviour chains (card fraud, account takeover, synthetic identity, mule networks). SMS, call and document steps join an episode once the cross-modal episode generator exists; that part is not built yet.</Note>
      {runId && ctx?.has_episodes && ctx.kind !== "redteam" ? <EpisodeReplay runId={runId} /> : (
        <Card title="Pick a scored run" subtitle="Behaviour trainings save their test-period attack chains with the detector's score per step.">
          {sims.loading ? <Skeleton className="h-40" /> : !scored.length ? <Empty>No scored episodes yet. Run: setup_and_run.ps1 -Only behaviour -Force</Empty> : (
            <div className="divide-y divide-(--line)">
              {scored.map((s) => (
                <button key={s.run_id} onClick={() => setRun(s.run_id)} className="flex w-full flex-wrap items-center gap-3 px-2 py-3 text-left hover:bg-(--row-hover)">
                  <Chip tone="blue">{s.kind}</Chip><span className="text-[13px] font-medium">{s.name}</span>
                  <span className="text-xs text-ink-3">{s.started_at?.replace("T", " ").slice(0, 16)}</span>
                  <span className="ml-auto text-xs text-ink-2">{s.n_episodes} chains</span>
                </button>
              ))}
            </div>
          )}
        </Card>
      )}
    </>
  )
}

/* ============================================================ adaptive rounds */
export function RoundsFlow({ history }: { history: AdaptiveRound[] }) {
  const cells = Array.from(new Set(history.flatMap((h) => Object.keys(h.held_out_cells ?? {}))))
  return (
    <Card title="Red team ↔ blue team, round by round" subtitle="Each round the red team sends harder variants of the weakest attacks (training period only); the blue team retrains; recall is measured on attack variants it never trained on.">
      <div className="flex gap-3 overflow-x-auto pb-2">
        {history.map((h, i) => (
          <React.Fragment key={h.round}>
            {i > 0 ? <div className="flex shrink-0 flex-col items-center justify-center gap-1 text-ink-3"><SwordIcon className="size-4 text-fail" /><ArrowRightIcon className="size-4" /><ShieldIcon className="size-4 text-pass" /></div> : null}
            <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.08 }}
              className="w-[230px] shrink-0 rounded-2xl bg-(--soft) p-3">
              <div className="flex items-center justify-between"><span className="text-xs font-medium">{h.round === 0 ? "Baseline" : `Round ${h.round}`}</span>
                <Link to={`/runs/${h.run_id}`} className="text-[11px] text-ink-3 hover:underline">run</Link></div>
              <div className="mt-2 text-2xl font-semibold tabular-nums">{pct(h.held_out_recall)}</div>
              <div className="text-[11px] text-ink-3">caught on unseen variants · PR-AUC {h.test_pr_auc.toFixed(4)}</div>
              <div className="mt-2 space-y-1">
                {cells.map((c) => {
                  const v = h.held_out_cells?.[c]
                  return v == null ? null : (
                    <div key={c} title={c} className="flex items-center gap-2">
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-background"><div className="h-full rounded-full" style={{ width: `${v * 100}%`, background: v < 0.8 ? "var(--fail-dot)" : v < 0.95 ? "var(--review-dot)" : "var(--pass-dot)" }} /></div>
                      <span className="w-9 text-right text-[10px] tabular-nums text-ink-3">{Math.round(v * 100)}%</span>
                    </div>
                  )
                })}
              </div>
            </motion.div>
          </React.Fragment>
        ))}
      </div>
      <p className="mt-2 text-xs text-ink-3">Bars, top to bottom: {cells.map((c) => c.split(" | ")[0].replace(/_/g, " ")).join(" · ")}.</p>
    </Card>
  )
}

/* ============================================================ episode replay */
export function EpisodeReplay({ runId }: { runId: string }) {
  const f = useApi<EpisodesFile>(`/v2/runs/${runId}/episodes`)
  const [fam, setFam] = React.useState("all")
  const [st, setSt] = React.useState<"all" | "missed" | "caught" | "held" | "genuine">("all")
  const [sel, setSel] = React.useState<string | null>(null)
  if (f.error) return <ErrorNote error={f.error} />
  if (!f.data) return <Skeleton className="h-96" />
  const eps = f.data.episodes
  const fams = Array.from(new Set(eps.map((e) => e.family)))
  const list = eps.filter((e) => (fam === "all" || e.family === fam) && (
    st === "all" || (st === "missed" && e.fraud_steps_flagged != null && e.fraud_steps_flagged < e.n_fraud_steps) || (st === "caught" && e.caught === true) || (st === "held" && e.held_out) || (st === "genuine" && e.family === "genuine")))
  const cur = eps.find((e) => e.scenario_id === sel) ?? list[0]
  const att = eps.filter((e) => e.family !== "genuine")
  return (
    <>
      <div className="grid gap-3 sm:grid-cols-4">
        <Stat label="Attack chains replayable" value={String(att.length)} />
        {f.data.scored ? <>
          <Stat label="Caught (≥1 fraud step flagged)" value={`${att.filter((e) => e.caught).length}`} tone="pass" />
          <Stat label="Missed entirely / with missed steps" value={`${att.filter((e) => e.caught === false).length} / ${att.filter((e) => (e.fraud_steps_flagged ?? 0) < e.n_fraud_steps).length}`} tone="fail" />
          <Stat label="Operating threshold" value={f.data.threshold != null ? f.data.threshold.toFixed(4) : "–"} />
        </> : <div className="sm:col-span-3"><Note>These chains come from a red-team generation run, before any model saw them, so there is no blue-team verdict. Open a training run to see them scored.</Note></div>}
      </div>
      <div className="grid gap-5 xl:grid-cols-[340px_minmax(0,1fr)]">
        <Card pad={false} className="p-3">
          <div className="space-y-2 px-1 pb-3">
            <select value={fam} onChange={(e) => setFam(e.target.value)} className="h-10 w-full rounded-full bg-(--soft) px-4 text-sm outline-none">
              <option value="all">All families</option>{fams.map((x) => <option key={x} value={x}>{FAMILY_LABEL[x] ?? x}</option>)}
            </select>
            <Segmented label="episode status" value={st} onChange={setSt} options={[{ value: "all", label: "All" }, { value: "missed", label: "Has misses" }, { value: "caught", label: "Caught" }, { value: "held", label: "Unseen" }, { value: "genuine", label: "Genuine" }]} />
          </div>
          <div className="max-h-[640px] space-y-1 overflow-y-auto">
            {!list.length ? <Empty>Nothing matches.</Empty> : list.map((e) => (
              <button key={e.scenario_id} onClick={() => setSel(e.scenario_id)}
                className={cn("block w-full rounded-2xl px-3 py-2 text-left hover:bg-(--row-hover)", cur?.scenario_id === e.scenario_id && "bg-(--soft)")}>
                <div className="flex items-center gap-2">
                  <span className={cn("size-2 shrink-0 rounded-full", e.caught === true ? "bg-(--pass-dot)" : e.caught === false ? "bg-(--fail-dot)" : e.family === "genuine" ? (e.false_alarms ? "bg-(--review-dot)" : "bg-(--nc-dot)") : "bg-(--nc-dot)")} />
                  <span className="truncate text-[13px] font-medium">{FAMILY_LABEL[e.family] ?? e.family}</span>
                  {e.held_out ? <Chip tone="phys" dot={false}>unseen</Chip> : null}
                </div>
                <div className="mt-0.5 truncate text-[11px] text-ink-3">{e.cell.replace(/\|/g, " · ").replace(/_/g, " ") || e.scenario_id} · {e.n_steps} steps</div>
              </button>
            ))}
          </div>
        </Card>
        {cur ? <EpisodeView key={cur.scenario_id} e={cur} threshold={f.data.threshold} runId={runId} /> : <Empty>Pick a chain.</Empty>}
      </div>
    </>
  )
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: "pass" | "fail" }) {
  return <div className="rounded-3xl bg-card p-4"><div className="text-xs text-ink-3">{label}</div><div className={cn("mt-1 text-2xl font-semibold tabular-nums", tone === "pass" && "text-pass", tone === "fail" && "text-fail")}>{value}</div></div>
}

function EpisodeView({ e, threshold, runId }: { e: Episode; threshold: number | null; runId: string }) {
  const [pos, setPos] = React.useState(e.steps.length)       // how many steps are revealed
  const [playing, setPlaying] = React.useState(false)
  React.useEffect(() => {
    if (!playing) return
    if (pos >= e.steps.length) { setPlaying(false); return }
    const id = window.setTimeout(() => setPos((p) => p + 1), 900)
    return () => window.clearTimeout(id)
  }, [playing, pos, e.steps.length])
  const play = () => { if (pos >= e.steps.length) setPos(0); setPlaying(true) }
  const shown = e.steps.slice(0, pos)
  const verdict = e.family === "genuine" ? (e.false_alarms ? `${e.false_alarms} false alarm(s) on a genuine customer` : "no false alarms")
    : e.caught == null ? "not scored" : e.caught ? `caught at step ${(e.first_flag_step ?? 0) + 1} · ${e.fraud_steps_flagged}/${e.n_fraud_steps} fraud steps flagged` : `missed: none of ${e.n_fraud_steps} fraud steps crossed the threshold`
  return (
    <div className="space-y-5">
      <Card title={`${FAMILY_LABEL[e.family] ?? e.family}${e.held_out ? " · variant never seen in training" : ""}`}
        subtitle={<span className="ee-mono">{e.scenario_id}{e.cell ? ` · ${e.cell}` : ""}</span>}
        actions={<Chip tone={e.caught === true ? "pass" : e.caught === false ? "fail" : e.family === "genuine" ? (e.false_alarms ? "review" : "pass") : "nc"}>{verdict}</Chip>}>
        <ChainGraph e={e} upto={pos} />
        <div className="mt-4 flex items-center gap-2">
          <Button size="icon" onClick={() => { setPlaying(false); setPos((p) => Math.max(0, p - 1)) }} aria-label="Step back"><SkipBackIcon /></Button>
          {playing ? <Button onClick={() => setPlaying(false)}><PauseIcon />Pause</Button> : <Button variant="primary" onClick={play}><PlayIcon />Replay</Button>}
          <Button size="icon" onClick={() => { setPlaying(false); setPos((p) => Math.min(e.steps.length, p + 1)) }} aria-label="Step forward"><SkipForwardIcon /></Button>
          <span className="ml-2 text-xs text-ink-3">step {pos} of {e.steps.length}</span>
        </div>
      </Card>
      <CaseReport runId={runId} sid={e.scenario_id} />
      <Card title="Step by step" subtitle={`Left: what the red team did. Right: the blue team's score for that step${threshold != null ? ` (flag at ≥ ${threshold.toFixed(4)})` : ""}.`}>
        <ol className="space-y-2">
          <AnimatePresence initial={false}>
            {shown.map((s, i) => <StepRow key={s.event_id} s={s} i={i} family={e.family} />)}
          </AnimatePresence>
        </ol>
        {!shown.length ? <Empty>Press Replay.</Empty> : null}
      </Card>
    </div>
  )
}

interface Report { source: "llm" | "rules"; text: string; model?: string; llm_unavailable?: string; llm_rejected?: string }
function CaseReport({ runId, sid }: { runId: string; sid: string }) {
  const [r, setR] = React.useState<Report>()
  const [busy, setBusy] = React.useState(false)
  const [err, setErr] = React.useState<string>()
  const go = async () => {
    setBusy(true); setErr(undefined)
    try { setR(await api<Report>(`/v2/runs/${runId}/episodes/${encodeURIComponent(sid)}/investigate`)) } catch (x) { setErr((x as Error).message) } finally { setBusy(false) }
  }
  return (
    <Card title="Case report" subtitle="Written by the local model from this chain's recorded facts only. It never scores or decides; if it invents a number, its text is discarded."
      actions={<Button size="sm" onClick={go} disabled={busy}><SparklesIcon />{busy ? "Writing… (first call loads the model)" : r ? "Write again" : "Write case report"}</Button>}>
      {err ? <Note tone="warn">{err}</Note> : null}
      {r ? (<>
        <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
          <Chip tone={r.source === "llm" ? "pass" : "nc"}>{r.source === "llm" ? `local LLM · ${r.model}` : "rule-based (from the records)"}</Chip>
          {r.llm_unavailable ? <span className="text-ink-3">Ollama: {r.llm_unavailable}</span> : null}
          {r.llm_rejected ? <span className="text-review">{r.llm_rejected}</span> : null}
        </div>
        <pre className="text-[13px] leading-relaxed whitespace-pre-wrap font-[inherit]">{r.text}</pre>
      </>) : !err ? <p className="text-[13px] text-ink-3">Press the button to have the investigator write up this chain.</p> : null}
    </Card>
  )
}

function StepRow({ s, i, family }: { s: EpStep; i: number; family: string }) {
  const facts = Object.entries(s.facts ?? {}).map(([k, v]) => (v == null || !FACT_LABEL[k] ? null : FACT_LABEL[k](v))).filter(Boolean) as string[]
  const tag = s.is_fraud ? (s.victim_leg ? "victim's money leaves" : family === "mule_network" ? "mule hop" : "fraud step") : "cover activity"
  return (
    <motion.li initial={{ opacity: 0, x: -12 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}
      className="grid grid-cols-[28px_minmax(0,1fr)_24px_190px] items-center gap-3 rounded-2xl bg-(--soft) p-3">
      <span className="text-center text-xs tabular-nums text-ink-3">{i + 1}</span>
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2 text-[13px]">
          <SwordIcon className={cn("size-3.5", s.is_fraud ? "text-fail" : "text-ink-3")} />
          <b>{short(s.customer_id)}</b><ArrowRightIcon className="size-3 text-ink-3" /><b>{short(s.beneficiary_id)}</b>
          <span className="tabular-nums">{money(s.amount)}</span>
          <span className="text-xs text-ink-3">{s.txn_type} · {s.channel} · {s.city ?? s.country} · +{s.t_hours}h</span>
          <Chip tone={s.is_fraud ? "fail" : "nc"} dot={false}>{tag}</Chip>
        </div>
        {facts.length ? <div className="mt-1 flex flex-wrap gap-1">{facts.map((x) => <span key={x} className="rounded-full bg-background px-2 py-0.5 text-[11px] text-ink-2">{x}</span>)}</div> : null}
      </div>
      <ShieldIcon className={cn("size-4", s.flagged ? "text-pass" : s.score == null ? "text-ink-3" : s.is_fraud ? "text-fail" : "text-ink-3")} />
      {s.score == null ? <span className="text-xs text-ink-3">not scored</span> : (
        <div>
          <div className="flex items-center justify-between text-[11px]"><span className={cn("font-medium", s.flagged ? (s.is_fraud ? "text-pass" : "text-review") : s.is_fraud ? "text-fail" : "text-ink-3")}>
            {s.flagged ? (s.is_fraud ? "flagged ✓" : "false alarm") : s.is_fraud ? "missed ✗" : "passed"}</span><span className="tabular-nums text-ink-3">{s.score.toFixed(4)}</span></div>
          <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-background"><motion.div initial={{ width: 0 }} animate={{ width: `${Math.max(2, s.score * 100)}%` }} transition={{ duration: 0.5 }} className="h-full rounded-full" style={{ background: s.flagged ? "var(--pass-dot)" : s.is_fraud ? "var(--fail-dot)" : "var(--nc-dot)" }} /></div>
        </div>
      )}
    </motion.li>
  )
}

/* Accounts as nodes in order of first appearance, payments as arrows. Red = fraud step missed,
   green = fraud step flagged, grey = genuine/cover payment. Shows how the chain links up. */
function ChainGraph({ e, upto }: { e: Episode; upto: number }) {
  const order: string[] = []
  e.steps.forEach((s) => { for (const a of [s.customer_id, s.beneficiary_id]) if (!order.includes(a)) order.push(a) })
  const W = Math.max(640, order.length * 110), H = 190, y0 = 95
  const x = (a: string) => 50 + order.indexOf(a) * ((W - 100) / Math.max(1, order.length - 1))
  const role = (a: string) => a.startsWith("MULEBEN") ? "attacker" : a.startsWith("MULE") ? "mule" : a.startsWith("CASHOUT") ? "cash-out" : a.startsWith("M-") ? "merchant" : a.startsWith("SYN") ? "synthetic" : "customer"
  const fill: Record<string, string> = { mule: "var(--review-dot)", attacker: "var(--fail-dot)", "cash-out": "var(--fail-dot)", merchant: "var(--nc-dot)", synthetic: "var(--phys-dot)", customer: "var(--foreground)" }
  return (
    <div className="overflow-x-auto">
      <svg viewBox={`0 0 ${W} ${H}`} className="h-[200px] min-w-full" style={{ width: W }}>
        <defs>{["pass", "fail", "nc"].map((k) => <marker key={k} id={`ah-${k}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill={`var(--${k}-dot)`} /></marker>)}</defs>
        {e.steps.slice(0, upto).map((s, i) => {
          const a = x(s.customer_id), b = x(s.beneficiary_id)
          if (a === b) return null
          const pair = [s.customer_id, s.beneficiary_id].sort().join("|")
          const rep = e.steps.slice(0, i).filter((t) => [t.customer_id, t.beneficiary_id].sort().join("|") === pair).length
          const k = s.flagged ? "pass" : s.is_fraud ? "fail" : "nc"
          const up = rep % 2 === 0 ? -1 : 1
          const h = Math.min(80, 16 + Math.abs(b - a) * 0.12 + Math.floor(rep / 2) * 14)
          const d = `M${a},${y0} Q${(a + b) / 2},${y0 + up * h} ${b},${y0}`
          return (
            <g key={s.event_id}>
              <motion.path d={d} fill="none" stroke={`var(--${k}-dot)`} strokeWidth={s.is_fraud ? 2.2 : 1.2} strokeDasharray={s.is_fraud ? undefined : "4 4"}
                markerEnd={`url(#ah-${k})`} initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 0.5 }} />
              <text x={(a + b) / 2} y={y0 + up * (h / 2 + 8)} textAnchor="middle" fontSize="10" fill="var(--ink-3)">{i + 1}</text>
            </g>
          )
        })}
        {order.map((a) => (
          <g key={a}>
            <circle cx={x(a)} cy={y0} r={11} fill={fill[role(a)]} />
            <text x={x(a)} y={y0 + 30} textAnchor="middle" fontSize="10" fill="var(--ink-2)">{short(a)}</text>
            <text x={x(a)} y={y0 + 42} textAnchor="middle" fontSize="9" fill="var(--ink-3)">{role(a)}</text>
          </g>
        ))}
      </svg>
      <div className="mt-1 flex flex-wrap gap-3 text-[11px] text-ink-3">
        <span><span className="mr-1 inline-block h-0.5 w-4 align-middle" style={{ background: "var(--pass-dot)" }} />fraud step flagged</span>
        <span><span className="mr-1 inline-block h-0.5 w-4 align-middle" style={{ background: "var(--fail-dot)" }} />fraud step missed / unscored</span>
        <span><span className="mr-1 inline-block h-0.5 w-4 align-middle" style={{ background: "var(--nc-dot)" }} />genuine / cover payment</span>
      </div>
    </div>
  )
}
