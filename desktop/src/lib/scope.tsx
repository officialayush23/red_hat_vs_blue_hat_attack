import * as React from "react"
import { Link } from "react-router-dom"
import { XIcon, FocusIcon } from "lucide-react"

import { domainLabel, useApi } from "@/lib/api"

export interface StoryStep {
  version_id: string; run_id: string | null; created_at?: string; model_family?: string; feature_set?: string; note?: string
  comparable: boolean; compared_to: string | null; outcome: string; promoted: boolean; champion: boolean; gate_decision?: string
  metrics: Record<string, number | null>; delta: Record<string, number | null>; what_changed: string[]
}
export interface Story {
  domain: string; smoke: boolean; verdict: string; pr_auc_change: number | null; attack_recall_change: number | null
  first: { version_id: string; metrics: Record<string, number | null>; model_family?: string; feature_set?: string }
  champion: { version_id: string; metrics: Record<string, number | null>; model_family?: string; feature_set?: string; run_id?: string }
  n_versions: number; n_comparable: number; what_helped: { version_id: string; delta: Record<string, number | null>; what_changed: string[] }[]
  recommendations: string[]; steps: StoryStep[]
}
export interface RunContext {
  run_id: string; kind: string; domain: string; name: string; status: string; started_at: string; model_family?: string
  version_id?: string; decision?: string; registry_domain: string | null; pipeline_stage: string; story_step: StoryStep | null
  has_episodes: boolean; is_adaptive: boolean; history?: AdaptiveRound[] | null
}
export interface AdaptiveRound { round: number; run_id: string; version_id: string; test_pr_auc: number; held_out_recall: number; held_out_cells: Record<string, number>; targets?: unknown; plan?: unknown }

interface ScopeValue { runId: string | null; ctx?: RunContext; setRun: (id: string | null) => void }
const Ctx = React.createContext<ScopeValue>({ runId: null, setRun: () => {} })

export function ScopeProvider({ children }: { children: React.ReactNode }) {
  const [runId, setRunId] = React.useState<string | null>(() => localStorage.getItem("fs.scope"))
  const ctx = useApi<RunContext>(runId ? `/v2/runs/${runId}/context` : null, 15000)
  const setRun = React.useCallback((id: string | null) => {
    setRunId(id)
    if (id) localStorage.setItem("fs.scope", id); else localStorage.removeItem("fs.scope")
  }, [])
  React.useEffect(() => { if (ctx.error?.status === 404) setRun(null) }, [ctx.error, setRun])
  return <Ctx.Provider value={{ runId, ctx: runId ? ctx.data : undefined, setRun }}>{children}</Ctx.Provider>
}
export const useScope = () => React.useContext(Ctx)

/** The bar under the top bar: which run every page is scoped to, and a way out. */
export function ScopeBanner() {
  const { runId, ctx, setRun } = useScope()
  if (!runId) return null
  return (
    <div className="mx-(--space-content-x) mb-4 flex flex-wrap items-center gap-3 rounded-full bg-foreground px-5 py-2.5 text-[13px] text-background">
      <FocusIcon className="size-4" />
      <span>Every page shows only run <Link to={`/runs/${runId}`} className="font-medium underline-offset-2 hover:underline">{ctx?.name ?? runId}</Link>
        {ctx ? <span className="opacity-70"> · {domainLabel(ctx.domain)} · {ctx.kind} · {ctx.started_at?.replace("T", " ").slice(0, 16)}</span> : null}</span>
      <button onClick={() => setRun(null)} className="ml-auto inline-flex items-center gap-1 rounded-full bg-background/15 px-3 py-1 hover:bg-background/25">
        <XIcon className="size-3.5" /> Show all runs
      </button>
    </div>
  )
}
