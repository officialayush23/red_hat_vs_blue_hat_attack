import * as React from "react"
import { motion, useReducedMotion } from "motion/react"
import { ArrowUpRightIcon } from "lucide-react"

export const SPRING = { type: "spring", stiffness: 420, damping: 36, mass: 0.8 } as const
export const cn = (...c: (string | false | null | undefined)[]) => c.filter(Boolean).join(" ")

/* ---------------------------------------------------------------- Card */
export function Card({ title, subtitle, actions, className, children, pad = true }: {
  title?: React.ReactNode; subtitle?: React.ReactNode; actions?: React.ReactNode; className?: string; children?: React.ReactNode; pad?: boolean
}) {
  return (
    <section className={cn("ee-card min-w-0 rounded-(--radius-card) bg-card", pad && "p-(--space-card)", className)}>
      {title || actions ? (
        <header className={cn("mb-5 flex flex-wrap items-start justify-between gap-3", !pad && "px-(--space-card) pt-(--space-card)")}>
          <div className="min-w-0">
            {title ? <h3 className="text-[17px] font-medium">{title}</h3> : null}
            {subtitle ? <p className="mt-1 text-[13px] text-ink-3">{subtitle}</p> : null}
          </div>
          {actions ? <div className="flex items-center gap-2">{actions}</div> : null}
        </header>
      ) : null}
      {children}
    </section>
  )
}

/* -------------------------------------------------------------- Button */
type BtnVariant = "primary" | "outline" | "ghost" | "danger"
export function Button({ variant = "outline", size = "md", className, children, ...rest }: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: BtnVariant; size?: "sm" | "md" | "icon" }) {
  const v: Record<BtnVariant, string> = {
    primary: "bg-foreground text-background hover:opacity-90",
    outline: "bg-card text-foreground hover:bg-muted",
    ghost: "bg-transparent text-ink-2 hover:bg-(--soft)",
    danger: "bg-fail-bg text-fail hover:brightness-95",
  }
  const s = { sm: "h-9 px-4 text-[13px]", md: "h-11 px-5 text-sm", icon: "size-11 justify-center" }[size]
  return (
    <button data-slot="button" data-variant={variant} className={cn("inline-flex shrink-0 items-center gap-2 rounded-full font-medium transition-[background,opacity,filter] disabled:pointer-events-none disabled:opacity-50 [&_svg]:size-4", v[variant], s, className)} {...rest}>
      {children}
    </button>
  )
}

/* ---------------------------------------------------------------- Chip */
export type Tone = "pass" | "fail" | "review" | "retake" | "nc" | "phys" | "blue"
const TONE: Record<Tone, string> = {
  pass: "bg-pass-bg text-pass", fail: "bg-fail-bg text-fail", review: "bg-review-bg text-review",
  retake: "bg-retake-bg text-retake", nc: "bg-nc-bg text-nc", phys: "bg-phys-bg text-phys", blue: "bg-(--soft) text-ink-2",
}
const DOT: Record<Tone, string> = {
  pass: "var(--pass-dot)", fail: "var(--fail-dot)", review: "var(--review-dot)", retake: "var(--retake-dot)",
  nc: "var(--nc-dot)", phys: "var(--phys-dot)", blue: "var(--nc-dot)",
}
export function Chip({ tone = "blue", dot = true, className, children }: { tone?: Tone; dot?: boolean; className?: string; children: React.ReactNode }) {
  return (
    <span className={cn("inline-flex w-fit shrink-0 items-center gap-1.5 rounded-full px-3 py-1 text-xs leading-4 font-medium whitespace-nowrap", TONE[tone], className)}>
      {dot ? <span aria-hidden className="size-1.5 rounded-full" style={{ background: DOT[tone] }} /> : null}
      {children}
    </span>
  )
}

/* ----------------------------------------------------------------- KPI */
export function Kpi({ label, value, caption, tone, unit, spark, onClick }: {
  label: string; value: React.ReactNode; caption?: React.ReactNode; tone?: "pass" | "fail" | "review"; unit?: string; spark?: number[]; onClick?: () => void
}) {
  const reduce = useReducedMotion()
  const body = (
    <>
      <div className="flex items-center gap-2 text-[13px] text-ink-3">
        {tone ? <span aria-hidden className="size-1.5 rounded-full" style={{ background: DOT[tone] }} /> : null}
        <span className="min-w-0 flex-1 truncate">{label}</span>
        {onClick ? <span aria-hidden className="flex size-7 items-center justify-center rounded-full bg-(--soft) text-foreground"><ArrowUpRightIcon className="size-3.5" /></span> : null}
      </div>
      <div className="mt-6 flex items-end justify-between gap-3">
        <div className="text-[48px] leading-none font-light tracking-[-0.045em] tabular-nums text-foreground">
          {value}{unit ? <span className="ml-1 text-[20px] tracking-normal text-ink-3">{unit}</span> : null}
        </div>
        {spark?.length ? <Sparkbars values={spark} className="h-9 w-24 shrink-0" /> : null}
      </div>
      {caption ? <div className="mt-3 text-xs text-ink-3">{caption}</div> : null}
    </>
  )
  const cls = "flex w-full flex-col justify-start rounded-(--radius-card) bg-card p-6 text-left"
  return onClick
    ? <motion.button type="button" onClick={onClick} className={cn(cls, "cursor-pointer")} whileHover={reduce ? undefined : { y: -2 }} transition={SPRING}>{body}</motion.button>
    : <div className={cls}>{body}</div>
}

/* -------------------------------------------------------------- charts */
export function Sparkbars({ values, highlight, className }: { values: number[]; highlight?: number; className?: string }) {
  const max = Math.max(1e-9, ...values)
  const hi = highlight ?? values.length - 1
  return (
    <div className={cn("flex items-end gap-[3px]", className)} aria-hidden>
      {values.map((v, i) => (
        <span key={i} className="flex-1 rounded-full" style={{ height: `${Math.max(10, (v / max) * 100)}%`, background: i === hi ? "var(--foreground)" : "var(--track)" }} />
      ))}
    </div>
  )
}

export function HatchBar({ value, total = 1, color = "var(--foreground)", className, label }: { value: number; total?: number; color?: string; className?: string; label?: string }) {
  const p = total ? Math.min(100, Math.max(0, (100 * value) / total)) : 0
  return (
    <div role="img" aria-label={label ?? `${value} of ${total}`} className={cn("flex h-2 w-full overflow-hidden rounded-full", className)}>
      <span className="h-full rounded-full" style={{ width: `${p}%`, background: color }} />
      <span className="ee-hatch h-full flex-1 rounded-full" />
    </div>
  )
}

/* ------------------------------------------------------------ misc bits */
export function PageHeader({ eyebrow, color, title, subtitle, actions }: { eyebrow: string; color: string; title: string; subtitle?: React.ReactNode; actions?: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-4 pt-4 pb-2">
      <div className="flex min-w-0 flex-col items-start gap-2">
        <span className="inline-flex items-center gap-2 text-[13px] text-ink-3"><span aria-hidden className="size-1.5 rounded-full" style={{ background: color }} />{eyebrow}</span>
        <h1 className="text-[36px] leading-[1.1] font-normal tracking-[-0.035em]">{title}</h1>
        {subtitle ? <p className="max-w-3xl text-sm text-ink-3">{subtitle}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  )
}

export function Empty({ children }: { children: React.ReactNode }) {
  return <div className="rounded-(--radius) bg-(--soft) px-5 py-8 text-center text-sm text-ink-3">{children}</div>
}

export function Note({ tone = "info", children }: { tone?: "info" | "warn"; children: React.ReactNode }) {
  return (
    <div className={cn("rounded-(--radius) px-5 py-4 text-[13px]", tone === "warn" ? "bg-(--note-bg) text-(--note-text)" : "bg-(--info-bg) text-(--info-text)")}>
      {children}
    </div>
  )
}

export function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; label: string }) {
  const reduce = useReducedMotion()
  return (
    <div role="tablist" aria-label={label} className="ee-segmented inline-flex flex-wrap rounded-full p-1">
      {options.map((o) => {
        const on = o.value === value
        return (
          <button key={o.value} role="tab" aria-selected={on} onClick={() => onChange(o.value)}
            className={cn("relative h-9 rounded-full px-4 text-[13px] font-medium transition-colors", on ? "text-background" : "text-ink-2 hover:text-foreground")}>
            {on ? <motion.span layoutId={`seg-${label}`} className="ee-segmented-pill absolute inset-0 rounded-full" transition={reduce ? { duration: 0 } : SPRING} /> : null}
            <span className="relative">{o.label}</span>
          </button>
        )
      })}
    </div>
  )
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cn("ee-skeleton rounded-(--radius)", className)} />
}

export function ErrorNote({ error }: { error?: { message: string } }) {
  if (!error) return null
  return <Note tone="warn">{error.message} Start it from <b>System</b> or run <span className="ee-mono">uvicorn api.main:app</span> in <span className="ee-mono">backend\</span>.</Note>
}

export function Table({ head, children }: { head: React.ReactNode[]; children: React.ReactNode }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-[13px]">
        <thead>
          <tr className="text-xs text-ink-3">{head.map((h, i) => <th key={i} className="px-3 pb-3 font-normal whitespace-nowrap">{h}</th>)}</tr>
        </thead>
        <tbody className="[&_td]:border-t [&_td]:px-3 [&_td]:py-3 [&_tr:hover]:bg-(--row-hover)">{children}</tbody>
      </table>
    </div>
  )
}
