import * as React from "react"
import { Link } from "react-router-dom"

import { Card, Chip, Empty, ErrorNote, Note, PageHeader, Segmented, Skeleton, cn, type Tone } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { FAMILY_LABEL, pct, useApi, type CoverageCell, type CoverageFamily } from "@/lib/api"
import { MissCard } from "@/pages/runs"
import { useScope } from "@/lib/scope"

const STATUS: Record<CoverageCell["status"], { tone: Tone; label: string }> = {
  caught: { tone: "pass", label: "caught ≥ 90%" }, partial: { tone: "review", label: "partly caught" },
  missed: { tone: "fail", label: "mostly missed" }, untested: { tone: "nc", label: "not tested yet" },
}

export function CoveragePage() {
  const ws = WORKSPACES.defend
  const { runId, ctx } = useScope()
  const cov = useApi<CoverageFamily[]>(runId ? `/v2/coverage?run=${runId}` : "/v2/coverage", 10000)
  const [open, setOpen] = React.useState<string | null>(null)
  const [filter, setFilter] = React.useState<"all" | "gaps">("gaps")
  const fams = cov.data ?? []
  const totals = fams.reduce((a, f) => ({ cells: a.cells + f.n_cells, caught: a.caught + f.n_caught, partial: a.partial + f.n_partial,
    missed: a.missed + f.n_missed, untested: a.untested + f.n_untested }), { cells: 0, caught: 0, partial: 0, missed: 0, untested: 0 })
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Attack coverage"
        subtitle="Every attack family and variant, the detector responsible for it, how much of it is caught at the detector's operating threshold, and why the rest is missed." />
      <ErrorNote error={cov.error} />
      {runId ? <Note>Coverage measured with the model that run <b>{ctx?.name ?? runId}</b> produced{ctx?.version_id ? ` (version ${ctx.version_id})` : ""}. Families it does not cover are hidden.</Note> : null}
      {cov.loading ? <Skeleton className="h-96" /> : !fams.length ? <Empty>{runId ? "This run did not register a model, so it has no coverage. Clear the scope to see the current models." : "No coverage yet."}</Empty> : (
        <>
          <div className="mb-5 flex flex-wrap items-center gap-2">
            <Chip tone="pass">{totals.caught} caught</Chip><Chip tone="review">{totals.partial} partly</Chip>
            <Chip tone="fail">{totals.missed} mostly missed</Chip><Chip tone="nc">{totals.untested} not tested</Chip>
            <span className="text-[13px] text-ink-3">of {totals.cells} attack variants in {fams.length} families</span>
            <span className="ml-auto"><Segmented label="cov-filter" value={filter} onChange={setFilter} options={[{ value: "gaps", label: "Show gaps first" }, { value: "all", label: "All variants" }]} /></span>
          </div>
          <Note>Recall is measured on the most recent test set of each detector. Smoke runs (small samples) are marked; numbers from them are rough.</Note>
          <div className="mt-5 grid gap-4 lg:grid-cols-2">
            {fams.map((f) => {
              const cells = filter === "gaps" ? [...f.cells].sort((a, b) => (a.recall ?? -1) - (b.recall ?? -1)) : f.cells
              const isOpen = open === f.family
              return (
                <Card key={f.family} title={FAMILY_LABEL[f.family] ?? f.family}
                  subtitle={`${f.detector ?? "no detector"}${f.smoke ? " · smoke run" : ""}`}
                  actions={<Chip tone={f.recall == null ? "nc" : f.recall >= 0.9 ? "pass" : f.recall >= 0.5 ? "review" : "fail"}>{f.recall == null ? "untested" : `${pct(f.recall)} caught`}</Chip>}>
                  <div className="mb-3 flex h-2 overflow-hidden rounded-full bg-(--soft)">
                    {(["caught", "partial", "missed", "untested"] as const).map((k) => {
                      const n = k === "caught" ? f.n_caught : k === "partial" ? f.n_partial : k === "missed" ? f.n_missed : f.n_untested
                      return n ? <div key={k} style={{ width: `${(100 * n) / Math.max(1, f.n_cells)}%`, background: `var(--${STATUS[k].tone === "nc" ? "line" : STATUS[k].tone + "-dot"})` }} /> : null
                    })}
                  </div>
                  <div className="max-h-64 space-y-1 overflow-auto">
                    {cells.slice(0, isOpen ? undefined : 6).map((c) => (
                      <div key={c.cell} className="flex items-center gap-2 rounded-xl px-2 py-1 text-[12px] hover:bg-(--row-hover)">
                        <span className={cn("size-2 shrink-0 rounded-full", c.status === "caught" ? "bg-(--pass-dot)" : c.status === "partial" ? "bg-(--review-dot)" : c.status === "missed" ? "bg-(--fail-dot)" : "bg-(--line)")} />
                        <span className="ee-mono min-w-0 flex-1 truncate" title={c.cell}>{c.cell}</span>
                        {c.held_out ? <Chip tone="nc" dot={false}>held-out</Chip> : null}
                        <span className="w-24 text-right tabular-nums">{c.recall == null ? "–" : `${pct(c.recall)} of ${c.n}`}</span>
                      </div>
                    ))}
                  </div>
                  <div className="mt-3 flex items-center gap-3 text-xs">
                    {f.cells.length > 6 ? <button className="underline-offset-2 hover:underline" onClick={() => setOpen(isOpen ? null : f.family)}>{isOpen ? "Show fewer" : `Show all ${f.cells.length} variants and why`}</button> : f.miss_analysis.length ? <button className="underline-offset-2 hover:underline" onClick={() => setOpen(isOpen ? null : f.family)}>{isOpen ? "Hide" : "Why"}</button> : null}
                    {f.run_id ? <Link className="text-ink-3 underline-offset-2 hover:underline" to={`/runs/${f.run_id}`}>run</Link> : null}
                  </div>
                  {isOpen && f.miss_analysis.length ? <div className="mt-4"><MissCard items={f.miss_analysis} /></div> : null}
                </Card>
              )
            })}
          </div>
        </>
      )}
    </>
  )
}
