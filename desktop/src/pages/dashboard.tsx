import { useNavigate } from "react-router-dom"
import { ArrowRightIcon } from "lucide-react"

import { Button, Card, Chip, Empty, ErrorNote, HatchBar, Kpi, PageHeader, Skeleton } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { domainLabel, pct, useApi, type Dataset, type LedgerEntry, type Registry, type RedTeam } from "@/lib/api"

function greeting() {
  const h = new Date().getHours()
  return h < 12 ? "Good morning" : h < 17 ? "Good afternoon" : "Good evening"
}

export function DashboardPage() {
  const nav = useNavigate()
  const reg = useApi<Registry>("/v2/registry", 15000)
  const ledger = useApi<LedgerEntry[]>("/v2/ledger?limit=400", 15000)
  const data = useApi<Dataset[]>("/v2/datasets", 30000)
  const rt = useApi<RedTeam>("/v2/redteam", 15000)

  const real = Object.entries(reg.data ?? {}).filter(([d]) => !d.endsWith("__smoke"))
  const champs = real.map(([d, r]) => ({ d, v: r.versions.find((v) => v.version_id === r.champion) })).filter((x) => x.v)
  const present = (data.data ?? []).filter((d) => d.present && d.domain !== "redteam_v2").length
  const totalDs = (data.data ?? []).filter((d) => d.domain !== "redteam_v2").length
  const promoted = (ledger.data ?? []).filter((e) => e.promoted && !e.diff.first_version && !e.domain.endsWith("__smoke"))
  const missing = (data.data ?? []).filter((d) => !d.present && d.domain !== "redteam_v2")
  const untrained = (data.data ?? []).filter((d) => d.present && d.domain !== "redteam_v2" && !reg.data?.[d.domain])
  const worstCells = (rt.data?.cells ?? []).filter((c) => !c.held_out && c.miss_prob !== null).sort((a, b) => b.miss_prob! - a.miss_prob!).slice(0, 4)
  const ws = WORKSPACES.overview

  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title={`${greeting()}`}
        subtitle="FraudShield: a red team that attacks, a blue team that learns from it, and a ledger that shows what changed."
        actions={<><Button onClick={() => nav("/loop")}>Open adaptive loop</Button><Button variant="primary" onClick={() => nav("/lab")}>Model Lab <ArrowRightIcon /></Button></>} />
      <ErrorNote error={reg.error} />
      {reg.loading ? <Skeleton className="h-36" /> : (
        <div className="grid gap-(--space-grid) sm:grid-cols-2 xl:grid-cols-4">
          <Kpi label="Datasets on this PC" value={present} unit={`/ ${totalDs || 6}`} caption="Each one is its own model, never merged" onClick={() => nav("/data")} />
          <Kpi label="Champion models" value={champs.length} tone="pass" caption="One per dataset, frozen time-based test" onClick={() => nav("/lab")} />
          <Kpi label="Improvements promoted" value={promoted.length} tone="pass" caption="Passed the promotion rule against the previous champion" onClick={() => nav("/lab")} />
          <Kpi label="Red-team rounds" value={rt.data?.rounds ?? 0} tone="review" caption={rt.data?.initialised ? "Bandit-targeted attack batches" : "Not initialised yet"} onClick={() => nav("/loop")} />
        </div>
      )}
      <div className="grid gap-(--space-grid) xl:grid-cols-3">
        <Card className="xl:col-span-2" title="Champions" subtitle="Best version per dataset. PR-AUC measures how well fraud is ranked above legitimate traffic; random equals the fraud rate.">
          {champs.length ? (
            <div className="flex flex-col gap-5">
              {champs.map(({ d, v }) => (
                <button key={d} onClick={() => nav(`/lab?d=${d}`)} className="flex flex-col gap-2 text-left">
                  <div className="flex items-baseline justify-between gap-3">
                    <span className="text-sm font-medium">{domainLabel(d)}</span>
                    <span className="text-[13px] text-ink-3 tabular-nums">PR-AUC <span className="text-foreground">{v!.pr_auc.toFixed(3)}</span> · recall @0.1% FPR <span className="text-foreground">{pct(v!.recall_at_0_1pct_fpr)}</span>{v!.adversarial_recall != null ? <> · probes <span className="text-foreground">{pct(v!.adversarial_recall)}</span></> : null}</span>
                  </div>
                  <HatchBar value={v!.pr_auc} total={1} label={`PR-AUC ${v!.pr_auc.toFixed(3)}`} />
                </button>
              ))}
            </div>
          ) : <Empty>No champions yet. Download datasets, then run training.</Empty>}
        </Card>
        <Card title="Needs attention">
          <ul className="flex flex-col gap-3 text-[13px]">
            {missing.length ? <li className="flex items-center justify-between gap-3"><span className="flex items-center gap-2"><Chip tone="nc">{missing.length}</Chip>Datasets not downloaded</span><Button size="sm" onClick={() => nav("/data")}>Get</Button></li> : null}
            {untrained.length ? <li className="flex items-center justify-between gap-3"><span className="flex items-center gap-2"><Chip tone="review">{untrained.length}</Chip>Datasets present but never trained</span><Button size="sm" onClick={() => nav("/train")}>Train</Button></li> : null}
            {worstCells.map((c) => (
              <li key={c.cell} className="flex items-center justify-between gap-3">
                <span className="flex min-w-0 items-center gap-2"><Chip tone="fail">{pct(c.miss_prob, 0)}</Chip><span className="ee-mono truncate text-xs">{c.cell}</span></span>
                <span className="shrink-0 text-xs text-ink-3">miss rate</span>
              </li>
            ))}
            {!missing.length && !untrained.length && !worstCells.length ? <li className="text-ink-3">Nothing waiting.</li> : null}
          </ul>
        </Card>
      </div>
      <Card title="Latest ledger entries" actions={<Button size="sm" onClick={() => nav("/lab")}>All</Button>}>
        <ul className="flex flex-col divide-y">
          {[...(ledger.data ?? [])].reverse().slice(0, 6).map((e) => (
            <li key={e.version_id} className="flex flex-wrap items-center gap-3 py-3 text-[13px]">
              <Chip tone={e.promoted ? "pass" : "review"}>{e.promoted ? "Promoted" : "Kept champion"}</Chip>
              <span className="font-medium">{domainLabel(e.domain)}</span>
              <span className="min-w-0 flex-1 truncate text-ink-3">{e.decision}</span>
            </li>
          ))}
          {!(ledger.data ?? []).length ? <li className="py-3 text-ink-3">No training runs recorded yet.</li> : null}
        </ul>
      </Card>
    </>
  )
}
