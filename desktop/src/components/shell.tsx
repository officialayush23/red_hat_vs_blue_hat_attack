import * as React from "react"
import { motion, useReducedMotion, AnimatePresence } from "motion/react"
import { Link, NavLink, useLocation } from "react-router-dom"
import {
  ActivityIcon, BrainCircuitIcon, ListChecksIcon, CrosshairIcon, DatabaseIcon, GaugeIcon, LayoutGridIcon, MoonIcon,
  RadarIcon, ServerIcon, PlayCircleIcon, GitForkIcon, ScrollTextIcon, TrendingUpIcon, MousePointerClickIcon, ShieldCheckIcon, ShieldHalfIcon, SunIcon, SwordsIcon, WorkflowIcon,
} from "lucide-react"
import type { LucideIcon } from "lucide-react"

import { API_BASE } from "@/lib/api"
import { SPRING, cn } from "@/components/ui"
import { ScopeBanner, ScopeProvider } from "@/lib/scope"

export interface Workspace { id: string; heading: string; color: string }
export const WORKSPACES: Record<string, Workspace> = {
  overview: { id: "overview", heading: "Overview", color: "var(--ws-overview)" },
  defend: { id: "defend", heading: "Blue team · defend", color: "var(--ws-setup)" },
  attack: { id: "attack", heading: "Red team · attack", color: "var(--ws-red)" },
  investigate: { id: "investigate", heading: "Investigate", color: "var(--ws-rev)" },
  data: { id: "data", heading: "Data", color: "var(--ws-close)" },
  system: { id: "system", heading: "System", color: "var(--ws-sys)" },
}
export interface NavItem { id: string; label: string; to: string; icon: LucideIcon; ws: keyof typeof WORKSPACES }
export const NAV: NavItem[] = [
  { id: "dash", label: "Dashboard", to: "/", icon: LayoutGridIcon, ws: "overview" },
  { id: "pipeline", label: "Pipeline", to: "/pipeline", icon: GitForkIcon, ws: "overview" },
  { id: "runs", label: "Runs", to: "/runs", icon: ListChecksIcon, ws: "overview" },
  { id: "audit", label: "Audit trail", to: "/audit", icon: ScrollTextIcon, ws: "overview" },
  { id: "lab", label: "Model Lab", to: "/lab", icon: BrainCircuitIcon, ws: "defend" },
  { id: "improve", label: "Improvement", to: "/improvement", icon: TrendingUpIcon, ws: "defend" },
  { id: "coverage", label: "Coverage", to: "/coverage", icon: ShieldCheckIcon, ws: "defend" },
  { id: "train", label: "Training", to: "/train", icon: GaugeIcon, ws: "defend" },
  { id: "detectors", label: "Detectors", to: "/detectors", icon: ShieldHalfIcon, ws: "defend" },
  { id: "sims", label: "Simulations", to: "/simulations", icon: PlayCircleIcon, ws: "attack" },
  { id: "loop", label: "Adaptive loop", to: "/loop", icon: SwordsIcon, ws: "attack" },
  { id: "blind", label: "Blind-spot map", to: "/blindspots", icon: CrosshairIcon, ws: "attack" },
  { id: "episodes", label: "Scam episodes", to: "/episodes", icon: WorkflowIcon, ws: "investigate" },
  { id: "picker", label: "Pick data", to: "/picker", icon: MousePointerClickIcon, ws: "data" },
  { id: "data", label: "Datasets", to: "/data", icon: DatabaseIcon, ws: "data" },
  { id: "system", label: "System", to: "/system", icon: ServerIcon, ws: "system" },
]
export const routeItem = (path: string) => NAV.find((n) => (n.to === "/" ? path === "/" : path.startsWith(n.to))) ?? NAV[0]

/* ------------------------------------------------------------- theme */
export function useTheme() {
  const [dark, setDark] = React.useState(() => localStorage.getItem("fs.theme") === "dark")
  React.useEffect(() => {
    document.documentElement.classList.toggle("dark", dark)
    localStorage.setItem("fs.theme", dark ? "dark" : "light")
  }, [dark])
  return { dark, toggle: () => setDark((d) => !d) }
}

/* ------------------------------------------------------- engine status */
export function useEngine() {
  const [state, setState] = React.useState<"checking" | "online" | "offline">("checking")
  const [version, setVersion] = React.useState<string>()
  const ping = React.useCallback(async () => {
    try {
      const r = await fetch(`${API_BASE}/health`)
      setState(r.ok ? "online" : "offline")
      if (r.ok) fetch(`${API_BASE}/version`).then((x) => x.json()).then((v) => setVersion(v?.commit?.slice?.(0, 7) ?? v?.version)).catch(() => {})
    } catch { setState("offline") }
  }, [])
  React.useEffect(() => { ping(); const id = window.setInterval(ping, 5000); return () => window.clearInterval(id) }, [ping])
  return { state, version, ping }
}

const isTauri = () => typeof window !== "undefined" && "__TAURI_INTERNALS__" in window
export async function startEngine(): Promise<string> {
  if (!isTauri()) return "Open the desktop app to start the engine from here, or run it in a terminal."
  const { invoke } = await import("@tauri-apps/api/core")
  return invoke<string>("start_engine")
}

function EngineStatus() {
  const { state, version } = useEngine()
  const color = state === "online" ? "var(--pass-dot)" : state === "offline" ? "var(--fail-dot)" : "var(--nc-dot)"
  return (
    <Link to="/system" className="flex h-11 items-center gap-2 rounded-full bg-card px-4 text-[13px] text-ink-2 hover:text-foreground">
      <span aria-hidden className={cn("size-2 rounded-full", state === "checking" && "animate-pulse")} style={{ background: color }} />
      {state === "online" ? `Engine online${version ? ` · ${version}` : ""}` : state === "offline" ? "Engine offline" : "Checking engine"}
    </Link>
  )
}

/* -------------------------------------------------------------- rail */
function Rail() {
  const reduce = useReducedMotion()
  const loc = useLocation()
  const current = routeItem(loc.pathname)
  const groups = Object.keys(WORKSPACES).map((ws) => ({ ws: WORKSPACES[ws], items: NAV.filter((n) => n.ws === ws) })).filter((g) => g.items.length)
  return (
    <aside className="flex w-[84px] shrink-0 flex-col items-center py-4 pl-4" aria-label="Main navigation">
      <Link to="/" aria-label="FraudShield home" className="mb-4 flex size-12 items-center justify-center rounded-full bg-foreground text-background">
        <RadarIcon className="size-5" strokeWidth={1.6} />
      </Link>
      <nav className="flex min-h-0 w-[60px] flex-1 flex-col items-center gap-1 overflow-y-auto rounded-full bg-card py-3 [scrollbar-width:none]">
        {groups.map((g, gi) => (
          <div key={g.ws.id} className="flex flex-col items-center gap-1">
            {gi > 0 ? <span aria-hidden className="my-2 size-1.5 rounded-full" style={{ background: g.ws.color }} title={g.ws.heading} /> : null}
            {g.items.map((n) => {
              const active = current.id === n.id
              return (
                <NavLink key={n.id} to={n.to} end={n.to === "/"} aria-label={n.label} title={`${n.label} · ${g.ws.heading}`}
                  className={cn("relative flex size-11 items-center justify-center rounded-full transition-colors duration-150",
                    active ? "text-background" : "text-ink-3 hover:bg-(--soft) hover:text-foreground")}>
                  {active ? <motion.span layoutId="rail-active" aria-hidden className="absolute inset-0 rounded-full bg-foreground" transition={reduce ? { duration: 0 } : SPRING} /> : null}
                  <n.icon className="relative size-[19px]" strokeWidth={1.6} />
                </NavLink>
              )
            })}
          </div>
        ))}
      </nav>
    </aside>
  )
}

function TopBar() {
  const loc = useLocation()
  const item = routeItem(loc.pathname)
  const ws = WORKSPACES[item.ws]
  const { dark, toggle } = useTheme()
  return (
    <header className="sticky top-0 z-30 flex h-[76px] shrink-0 items-center gap-3 bg-background/85 px-(--space-content-x) backdrop-blur-md">
      <nav aria-label="Breadcrumb" className="flex items-center gap-1.5 text-sm">
        <span className="flex h-11 items-center rounded-full px-4 text-ink-2">FraudShield</span>
        <span className="text-ink-3">›</span>
        <span className="flex h-11 items-center gap-2 rounded-full bg-card px-4 font-medium">
          <span aria-hidden className="size-1.5 rounded-full" style={{ background: ws.color }} />{item.label}
        </span>
      </nav>
      <div className="ml-auto flex items-center gap-3">
        <span className="hidden h-11 items-center gap-2 rounded-full bg-card px-4 text-[13px] text-ink-3 lg:flex">
          <ActivityIcon className="size-4" /> Runs on this PC · no data leaves it
        </span>
        <EngineStatus />
        <button onClick={toggle} aria-label={dark ? "Light mode" : "Dark mode"} className="flex size-11 items-center justify-center rounded-full bg-card text-foreground hover:bg-muted [&_svg]:size-4">
          {dark ? <SunIcon /> : <MoonIcon />}
        </button>
      </div>
    </header>
  )
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const loc = useLocation()
  const reduce = useReducedMotion()
  const scroller = React.useRef<HTMLElement>(null)
  React.useEffect(() => { scroller.current?.scrollTo({ top: 0 }) }, [loc.pathname])
  return (
    <ScopeProvider>
    <div className="flex h-screen w-full overflow-hidden bg-background text-foreground">
      <Rail />
      <div className="flex min-w-0 flex-1 flex-col">
        <main ref={scroller} className="min-h-0 flex-1 overflow-y-auto">
          <TopBar />
          <ScopeBanner />
          <div className="mx-auto flex max-w-[1600px] flex-col gap-(--space-section) px-(--space-content-x) pt-(--space-content-y) pb-12">
            <AnimatePresence mode="wait" initial={false}>
              <motion.div key={loc.pathname} className="flex flex-col gap-(--space-section)"
                initial={reduce ? false : { opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={reduce ? undefined : { opacity: 0, y: -4 }}
                transition={{ duration: 0.22, ease: [0.22, 0.9, 0.3, 1] }}>
                {children}
              </motion.div>
            </AnimatePresence>
          </div>
        </main>
      </div>
    </div>
    </ScopeProvider>
  )
}
