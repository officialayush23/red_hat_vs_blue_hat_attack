import * as React from "react"
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"

import { Card, Chip, Empty, ErrorNote, Note, PageHeader, Segmented, Skeleton, cn } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { JobLog, AdaptiveForm } from "@/pages/training"
import { pct, post, useApi, type Job, type Registry, type RedTeam, type VersionFull } from "@/lib/api"

const TYPO_LABEL: Record<string, string> = {
  drain_cashout: "Drain + cash-out", mule_fanin: "Mule fan-in", smurfing: "Smurfing", camouflage: "Camouflage",
  fan_out: "Fan-out", fan_in: "Fan-in", cycle: "Cycle", scatter_gather: "Scatter-gather", bipartite: "Bipartite",
  card_testing: "Card testing", account_takeover: "Account takeover", bust_out: "Bust-out",
}
const RT_DOMAINS = ["paysim", "ibm_aml", "ieee_cis"]
const RT_LABEL: Record<string, string> = { paysim: "PaySim", ibm_aml: "IBM AML", ieee_cis: "IEEE-CIS" }
/** cells look like "typology|amount|x|y": rows = typology+amount, columns = the last two dimensions */
function dims(cells: string[]) {
  const rows = Array.from(new Set(cells.map((c) => c.split("|").slice(0, 2).join("|"))))
  const cols = Array.from(new Set(cells.map((c) => c.split("|").slice(2).join("|"))))
  return { rows, cols }
}

/** recall 0 -> red, 1 -> green, through amber */
function heat(r: number | null | undefined) {
  if (r === null || r === undefined) return "var(--track)"
  const c = r < 0.5 ? "var(--fail-dot)" : r < 0.85 ? "var(--review-dot)" : "var(--pass-dot)"
  return `color-mix(in srgb, ${c} ${Math.round(25 + 60 * (r < 0.5 ? 1 - r : r))}%, var(--card-bg))`
}

function Grid({ value, heldOut, mode, cells }: { value: (cell: string) => number | null | undefined; heldOut: Set<string>; mode: "recall" | "miss"; cells: string[] }) {
  const { rows, cols } = dims(cells)
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-separate border-spacing-1.5 text-[12px]">
        <thead>
          <tr className="text-ink-3">
            <th className="px-2 text-left font-normal">Attack · amount</th>
            {cols.map((c) => <th key={c} className="px-2 font-normal">{c.replaceAll("|", " · ")}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((rk) => {
            const [ty, am] = rk.split("|")
            return (
            <tr key={rk}>
              <td className="px-2 whitespace-nowrap"><span className="font-medium">{TYPO_LABEL[ty] ?? ty}</span> <span className="text-ink-3">· {am}</span></td>
              {cols.map((ck) => {
                const cell = `${rk}|${ck}`
                const v = value(cell)
                const shown = v === null || v === undefined ? null : mode === "miss" ? v : v
                const ho = heldOut.has(cell)
                return (
                  <td key={cell} title={cell} className={cn("h-11 min-w-28 rounded-[10px] text-center tabular-nums", ho && "outline-2 outline-dashed outline-offset-[-3px] outline-foreground/40")}
                    style={{ background: mode === "miss" ? heat(shown === null ? null : 1 - shown) : heat(shown) }}>
                    {shown === null ? (ho && mode === "miss" ? "held out" : "–") : pct(shown, 0)}
                  </td>
                )
              })}
            </tr>
          )})}
        </tbody>
      </table>
    </div>
  )
}

export function AdaptiveLoopPage() {
  const [dom, setDom] = React.useState("paysim")
  const rt = useApi<RedTeam>(`/v2/redteam?domain=${dom}`, 10000)
  const [job, setJob] = React.useState<string>()
  const [err, setErr] = React.useState<string>()
  const ws = WORKSPACES.attack
  const held = new Set((rt.data?.cells ?? []).filter((c) => c.held_out).map((c) => c.cell))
  const miss = new Map((rt.data?.cells ?? []).map((c) => [c.cell, c.miss_prob]))
  const typos = Array.from(new Set((rt.data?.cells ?? []).map((c) => c.cell.split("|")[0])))
  const hist = (rt.data?.history ?? []).map((h) => {
    const byTypo: Record<string, number> = {}
    for (const [c, n] of Object.entries(h.allocation)) byTypo[c.split("|")[0]] = (byTypo[c.split("|")[0]] ?? 0) + n
    return { round: `Round ${h.round}`, ...byTypo }
  })
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Adaptive loop"
        subtitle="A Thompson-sampling bandit chooses which attack types to generate next, rewarded by how often the current model misses them. Held-out attack types are never generated for training: they only measure whether the defence generalises." />
      <ErrorNote error={rt.error} />
      {err ? <Note tone="warn">{err}</Note> : null}
      <Segmented label="red-team dataset" value={dom} onChange={setDom} options={RT_DOMAINS.map((d) => ({ value: d, label: RT_LABEL[d] }))} />
      <Card title="Run rounds" subtitle="Each round: generate a targeted batch, retrain on real + all synthetic rounds, evaluate on the frozen test period and the frozen probe set, register.">
        <AdaptiveForm fixedDomain={dom} onStart={async (b) => { setErr(undefined); try { setJob((await post<Job>("/v2/jobs/adaptive", b)).job_id) } catch (e) { setErr((e as Error).message) } }} />
        {job ? <div className="mt-5"><JobLog jobId={job} onDone={() => rt.reload()} /></div> : null}
      </Card>
      {rt.loading ? <Skeleton className="h-64" /> : !rt.data?.initialised ? (
        <Card><Empty>The red team has not been initialised. Run the loop once to create the frozen probe set.</Empty></Card>
      ) : (
        <>
          <Card title="Where the red team thinks the model is weakest" subtitle={`Posterior miss probability per attack type after ${rt.data.rounds} round(s). Dashed = held out (never trained on).`}>
            <Grid value={(c) => miss.get(c) ?? null} heldOut={held} mode="miss" cells={(rt.data.cells ?? []).map((c) => c.cell)} />
          </Card>
          <Card title="What the red team generated" subtitle="Attack episodes per round, by typology">
            {hist.length ? (
              <div className="h-[260px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={hist} margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
                    <CartesianGrid stroke="var(--line)" vertical={false} />
                    <XAxis dataKey="round" tick={{ fill: "var(--ink-3)", fontSize: 12 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: "var(--ink-3)", fontSize: 12 }} axisLine={false} tickLine={false} />
                    <Tooltip contentStyle={{ background: "var(--card-bg)", border: "none", borderRadius: 14, fontSize: 12 }} />
                    {typos.map((t, i) => <Bar key={t} dataKey={t} name={TYPO_LABEL[t] ?? t} stackId="a" radius={i === typos.length - 1 ? [8, 8, 0, 0] : 0}
                      fill={["var(--foreground)", "var(--ws-rev)", "var(--review-dot)", "var(--fail-dot)", "var(--phys-dot)"][i % 5]} />)}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : <Empty>No rounds yet.</Empty>}
          </Card>
        </>
      )}
    </>
  )
}

export function BlindSpotPage() {
  const reg = useApi<Registry>("/v2/registry", 15000)
  const paysimDomains = Object.keys(reg.data ?? {}).filter((d) => RT_DOMAINS.some((x) => d.startsWith(x)) && reg.data![d].versions.some((v) => v.adversarial_recall !== null))
  const [dom, setDom] = React.useState<string>()
  const domain = dom && paysimDomains.includes(dom) ? dom : paysimDomains.find((d) => d === "paysim") ?? paysimDomains[0]
  const versions = domain ? reg.data![domain].versions.filter((v) => v.adversarial_recall !== null) : []
  const [vid, setVid] = React.useState<string>()
  const chosen = versions.find((v) => v.version_id === vid) ?? versions.find((v) => v.version_id === reg.data?.[domain!]?.champion) ?? versions[versions.length - 1]
  const first = versions[0]
  const full = useApi<VersionFull>(chosen ? `/v2/versions/${chosen.version_id}` : null)
  const base = useApi<VersionFull>(first && chosen && first.version_id !== chosen.version_id ? `/v2/versions/${first.version_id}` : null)
  const rt = useApi<RedTeam>(domain ? `/v2/redteam?domain=${domain.replace(/__smoke$/, "")}` : null)
  const held = new Set((rt.data?.cells ?? []).filter((c) => c.held_out).map((c) => c.cell))
  const pc = full.data?.adversarial?.per_cell ?? {}
  const bc = base.data?.adversarial?.per_cell ?? {}
  const ws = WORKSPACES.attack
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Blind-spot map"
        subtitle="Recall on the frozen red-team probe set, per attack type, at the operational threshold (0.1% false alarms on real validation data). Red cells are attacks this model lets through." />
      <ErrorNote error={reg.error} />
      {!versions.length ? <Card><Empty>No version has been evaluated against red-team probes yet. Run the adaptive loop.</Empty></Card> : (
        <>
          <div className="flex flex-wrap gap-3">
            {paysimDomains.length > 1 ? <Segmented label="registry" value={domain!} onChange={setDom} options={paysimDomains.map((d) => ({ value: d, label: `${RT_LABEL[d.replace(/__smoke$/, "")] ?? d}${d.endsWith("__smoke") ? " (smoke)" : ""}` }))} /> : null}
            <Segmented label="version" value={chosen.version_id} onChange={setVid} options={versions.map((v, i) => ({ value: v.version_id, label: `v${i + 1}${v.status === "champion" ? " · champion" : ""}` }))} />
          </div>
          <div className="grid gap-(--space-grid) md:grid-cols-3">
            <Card><div className="text-[13px] text-ink-3">All probe attacks</div><div className="mt-3 text-[40px] font-light tabular-nums">{pct(chosen.adversarial_recall)}</div></Card>
            <Card><div className="text-[13px] text-ink-3">Never-trained attack types</div><div className="mt-3 text-[40px] font-light tabular-nums">{pct(chosen.adversarial_held_out_recall)}</div></Card>
            <Card><div className="text-[13px] text-ink-3">First version, for comparison</div><div className="mt-3 text-[40px] font-light tabular-nums">{pct(first.adversarial_recall)}</div></Card>
          </div>
          <Card title={`Recall per attack type — ${chosen.version_id}`} subtitle="Dashed = held out from training">
            <Grid value={(c) => pc[c]?.recall} heldOut={held} mode="recall" cells={Array.from(new Set([...(rt.data?.cells ?? []).map((c) => c.cell), ...Object.keys(pc)]))} />
          </Card>
          {base.data ? (
            <Card title="Change since the first version" subtitle="Percentage points of recall gained per attack type">
              <div className="flex flex-wrap gap-2">
                {Object.keys(pc).map((c) => ({ c, d: (pc[c]?.recall ?? 0) - (bc[c]?.recall ?? 0) })).sort((a, b) => b.d - a.d).slice(0, 16).map(({ c, d }) => (
                  <Chip key={c} tone={d > 0.01 ? "pass" : d < -0.01 ? "fail" : "nc"}><span className="ee-mono">{c}</span> {d >= 0 ? "+" : ""}{(d * 100).toFixed(0)} pp</Chip>
                ))}
              </div>
            </Card>
          ) : null}
        </>
      )}
    </>
  )
}
