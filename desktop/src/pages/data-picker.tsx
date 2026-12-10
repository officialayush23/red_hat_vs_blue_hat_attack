import * as React from "react"
import { Link } from "react-router-dom"
import { CheckIcon, DatabaseIcon, FileAudioIcon, FileImageIcon, FileTextIcon, FileVideoIcon, NetworkIcon, RefreshCwIcon, ShuffleIcon, TableIcon, WalletIcon, PlayIcon, FolderIcon } from "lucide-react"
import type { LucideIcon } from "lucide-react"

import { Button, Card, Chip, Empty, ErrorNote, Note, PageHeader, Segmented, Skeleton, Table, cn } from "@/components/ui"
import { WORKSPACES } from "@/components/shell"
import { FAMILY_LABEL, api, fmtVal, post, useApi, type CaseRow, type Catalog, type CatalogFamily, type CustomDataset, type Dataset, type Job, type LocalPreview, type Selection, type StorageItem } from "@/lib/api"

const MOD_ICON: Record<string, LucideIcon> = { image: FileImageIcon, audio: FileAudioIcon, video: FileVideoIcon, text: FileTextIcon, graph: NetworkIcon, transactions: WalletIcon }
const MOD_FIELDS: Record<string, string> = { image: "invoice image", audio: "call audio", video: "KYC video + reference photo", text: "subject, body, sender, channel, URL", graph: "mule graph (nodes, edges)", transactions: "transaction rows (v1 features)" }
const key = (s: Selection) => JSON.stringify([s.family, s.split ?? null, s.label ?? null, s.cell ?? null])
const TRAINERS: Record<string, { label: string; families: string[]; run: (name: string) => Promise<Job> }> = {
  text: { label: "Text detector", families: ["phishing_scam"], run: (n) => post<Job>("/v2/jobs/media", { detector: "text", args: ["--custom", n] }) },
  voice: { label: "Voice detector", families: ["voice_scam"], run: (n) => post<Job>("/v2/jobs/media", { detector: "voice", args: ["--custom", n] }) },
  document: { label: "Document detector", families: ["document_fraud"], run: (n) => post<Job>("/v2/jobs/media", { detector: "document", args: ["--custom", n] }) },
  custom_tx: { label: "Transaction model", families: ["transaction_fraud", "account_takeover", "synthetic_identity", "mule_network"], run: (n) => post<Job>("/v2/jobs/train", { domain: "custom_tx", custom: n, model: "lightgbm" }) },
}

type Tab = "cases" | "storage" | "tables" | "local" | "built"

export function DataPickerPage() {
  const ws = WORKSPACES.data
  const [tab, setTab] = React.useState<Tab>("cases")
  return (
    <>
      <PageHeader eyebrow={ws.heading} color={ws.color} title="Pick data"
        subtitle="Everything in Supabase (attack cases, media, tables, storage) and every dataset on this PC. Select whole groups, shuffle, and build a dataset to train on." />
      <div className="mb-6">
        <Segmented label="data-tab" value={tab} onChange={setTab} options={[
          { value: "cases", label: "Attack cases" }, { value: "storage", label: "Storage" }, { value: "tables", label: "Tables" },
          { value: "local", label: "On this PC" }, { value: "built", label: "Built datasets" }]} />
      </div>
      {tab === "cases" ? <CasesTab /> : tab === "storage" ? <StorageTab /> : tab === "tables" ? <TablesTab /> : tab === "local" ? <LocalTab /> : <BuiltTab />}
    </>
  )
}

/* ------------------------------------------------------------ attack cases */
function CasesTab() {
  const [refresh, setRefresh] = React.useState(0)
  const cat = useApi<Catalog>(`/v2/data/catalog${refresh ? `?refresh=true&r=${refresh}` : ""}`)
  const [sel, setSel] = React.useState<Record<string, Selection>>({})
  const [focus, setFocus] = React.useState<Selection | null>(null)
  const toggle = (s: Selection) => setSel((p) => { const k = key(s); const n = { ...p }; if (n[k]) delete n[k]; else n[k] = s; return n })
  const count = (s: Selection) => {
    const f = cat.data?.families.find((x) => x.family === s.family)
    if (!f) return 0
    return f.groups.filter((g) => (s.split == null || g.split === s.split) && (s.label == null || g.label === s.label) && (s.cell == null || g.cell === s.cell)).reduce((a, g) => a + g.n, 0)
  }
  const selected = Object.values(sel)
  if (cat.error) return <ErrorNote error={cat.error} />
  return (
    <div className="grid gap-5 xl:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-[13px] text-ink-3">{cat.data ? <>{cat.data.total_cases.toLocaleString()} cases in <span className="ee-mono">attack_cases</span> · catalog cached {cat.data.cached_at.replace("T", " ")}</> : "Loading the catalog from Supabase (first load takes about a minute)…"}</p>
          <Button size="sm" onClick={() => setRefresh(Date.now())}><RefreshCwIcon />Refresh from Supabase</Button>
        </div>
        {cat.loading ? <Skeleton className="h-96" /> : cat.data?.families.map((f) => (
          <FamilyCard key={f.family} f={f} sel={sel} toggle={toggle} focus={focus} setFocus={setFocus} />
        ))}
      </div>
      <div className="space-y-5 xl:sticky xl:top-6 xl:self-start">
        <BuildPanel selected={selected} count={count} clear={() => setSel({})} />
        <PreviewPanel focus={focus} />
      </div>
    </div>
  )
}

function FamilyCard({ f, sel, toggle, focus, setFocus }: { f: CatalogFamily; sel: Record<string, Selection>; toggle: (s: Selection) => void; focus: Selection | null; setFocus: (s: Selection) => void }) {
  const [open, setOpen] = React.useState(false)
  const Icon = MOD_ICON[f.modality] ?? DatabaseIcon
  const whole: Selection = { family: f.family }
  const subsets: { s: Selection; label: string }[] = [
    { s: { family: f.family, split: "train", label: 1 }, label: "Train · fraud" },
    { s: { family: f.family, split: "train", label: 0 }, label: "Train · legitimate" },
    { s: { family: f.family, split: "held_out", label: 1 }, label: "Held-out cells · fraud" },
    { s: { family: f.family, split: "held_out", label: 0 }, label: "Held-out · legitimate" },
  ].filter((x) => f.groups.some((g) => g.split === x.s.split && g.label === x.s.label))
  const n = (s: Selection) => f.groups.filter((g) => (s.split == null || g.split === s.split) && (s.label == null || g.label === s.label) && (s.cell == null || g.cell === s.cell)).reduce((a, g) => a + g.n, 0)
  const isFocus = (s: Selection) => focus && key(focus) === key(s)
  return (
    <Card pad={false} className="p-5">
      <div className="flex flex-wrap items-center gap-4">
        <Check on={!!sel[key(whole)]} onClick={() => toggle(whole)} />
        <span className="grid size-11 place-items-center rounded-full bg-(--soft)"><Icon className="size-5" /></span>
        <button className="min-w-0 flex-1 text-left" onClick={() => setFocus(whole)}>
          <div className="text-[15px] font-medium">{FAMILY_LABEL[f.family] ?? f.family}</div>
          <div className="text-xs text-ink-3">fields: {MOD_FIELDS[f.modality] ?? f.modality}{f.sources.length ? ` · from ${f.sources.join(", ")}` : ""}</div>
        </button>
        <div className="flex flex-wrap gap-2 text-xs">
          <Chip tone="blue" dot={false}>{f.n.toLocaleString()} cases</Chip>
          <Chip tone="fail" dot={false}>{f.n_fraud.toLocaleString()} fraud</Chip>
          <Chip tone="nc" dot={false}>{f.n_held_out.toLocaleString()} held-out</Chip>
        </div>
        <Button size="sm" variant="ghost" onClick={() => setOpen(!open)}>{open ? "Hide groups" : `${f.groups.length} groups`}</Button>
      </div>
      {open ? (
        <div className="mt-4 space-y-3">
          <div className="flex flex-wrap gap-2">
            {subsets.map(({ s, label }) => (
              <span key={key(s)} className={cn("inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-[13px]", isFocus(s) ? "bg-foreground text-background" : "bg-(--soft)")}>
                <Check small on={!!sel[key(s)]} onClick={() => toggle(s)} />
                <button onClick={() => setFocus(s)}>{label} <span className="opacity-60">{n(s).toLocaleString()}</span></button>
              </span>
            ))}
          </div>
          <div className="max-h-72 overflow-auto rounded-(--radius) bg-(--soft) p-2">
            {f.groups.map((g) => {
              const s: Selection = { family: f.family, split: g.split, label: g.label, cell: g.cell }
              return (
                <div key={key(s)} className={cn("flex items-center gap-3 rounded-xl px-3 py-2 text-[13px]", isFocus(s) && "bg-card")}>
                  <Check small on={!!sel[key(s)]} onClick={() => toggle(s)} />
                  <button className="min-w-0 flex-1 truncate text-left ee-mono text-xs" onClick={() => setFocus(s)} title={g.cell}>{g.cell}</button>
                  <Chip tone={g.split === "held_out" ? "nc" : "blue"} dot={false}>{g.split}</Chip>
                  <Chip tone={g.label ? "fail" : "pass"} dot={false}>{g.label ? "fraud" : "legit"}</Chip>
                  <span className="w-12 text-right tabular-nums">{g.n}</span>
                </div>
              )
            })}
          </div>
        </div>
      ) : null}
    </Card>
  )
}

function Check({ on, onClick, small }: { on: boolean; onClick: () => void; small?: boolean }) {
  return (
    <button role="checkbox" aria-checked={on} onClick={onClick}
      className={cn("grid shrink-0 place-items-center rounded-full border transition-colors", small ? "size-5" : "size-6", on ? "border-foreground bg-foreground text-background" : "border-line bg-card")}>
      {on ? <CheckIcon className={small ? "size-3" : "size-3.5"} /> : null}
    </button>
  )
}

function BuildPanel({ selected, count, clear }: { selected: Selection[]; count: (s: Selection) => number; clear: () => void }) {
  const [name, setName] = React.useState("")
  const [shuffle, setShuffle] = React.useState(true)
  const [seed, setSeed] = React.useState(42)
  const [cap, setCap] = React.useState<string>("")
  const [split, setSplit] = React.useState<"keep_portion" | "random" | "stratified">("keep_portion")
  const [download, setDownload] = React.useState(true)
  const [job, setJob] = React.useState<Job | null>(null)
  const [err, setErr] = React.useState<string | null>(null)
  const live = useApi<Job>(job ? `/v2/jobs/${job.job_id}` : null, 2000)
  const total = selected.reduce((a, s) => a + Math.min(count(s), cap ? Number(cap) : Infinity), 0)
  const build = async () => {
    setErr(null)
    try {
      setJob(await post<Job>("/v2/jobs/dataset", { name: name || `dataset_${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "")}`, groups: selected,
        shuffle, seed, max_per_group: cap ? Number(cap) : null, split_strategy: split, download }))
    } catch (e) { setErr((e as Error).message) }
  }
  const state = live.data?.state
  return (
    <Card title="Build a dataset" subtitle={selected.length ? `${selected.length} group${selected.length > 1 ? "s" : ""} selected · about ${total.toLocaleString()} cases (overlaps are removed)` : "Tick whole families, a split, or single mutation cells."}
      actions={selected.length ? <Button size="sm" variant="ghost" onClick={clear}>Clear</Button> : null}>
      {selected.length ? (
        <div className="mb-4 flex flex-wrap gap-2">
          {selected.map((s) => <Chip key={key(s)} tone="blue" dot={false}>{FAMILY_LABEL[s.family] ?? s.family}{s.split ? ` · ${s.split}` : ""}{s.label != null ? ` · ${s.label ? "fraud" : "legit"}` : ""}{s.cell ? ` · ${s.cell.slice(0, 28)}` : ""}</Chip>)}
        </div>
      ) : null}
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="text-xs text-ink-3">Name<input className="ee-input mt-1 w-full" value={name} onChange={(e) => setName(e.target.value)} placeholder="voice_and_docs_v1" /></label>
        <label className="text-xs text-ink-3">Max cases per group<input className="ee-input mt-1 w-full" inputMode="numeric" value={cap} onChange={(e) => setCap(e.target.value.replace(/\D/g, ""))} placeholder="all" /></label>
        <label className="text-xs text-ink-3">Shuffle seed<input className="ee-input mt-1 w-full" inputMode="numeric" value={seed} onChange={(e) => setSeed(Number(e.target.value.replace(/\D/g, "")) || 0)} /></label>
        <div className="flex items-end gap-4 pb-1 text-[13px]">
          <span className="flex items-center gap-2"><Check small on={shuffle} onClick={() => setShuffle(!shuffle)} /><ShuffleIcon className="size-4" />Shuffle</span>
          <span className="flex items-center gap-2"><Check small on={download} onClick={() => setDownload(!download)} />Download media</span>
        </div>
      </div>
      <div className="mt-4">
        <Segmented label="split" value={split} onChange={setSplit} options={[{ value: "keep_portion", label: "Keep held-out cells unseen" }, { value: "stratified", label: "Stratified 70/15/15" }, { value: "random", label: "Random 70/15/15" }]} />
        <p className="mt-2 text-xs text-ink-3">{split === "keep_portion" ? "Held-out mutation cells go to test only, so the test measures attacks the model never trained on." : "Mixes held-out cells into training, so test scores will be higher and less honest."}</p>
      </div>
      <div className="mt-5 flex items-center gap-3">
        <Button variant="primary" disabled={!selected.length || state === "running"} onClick={build}><DatabaseIcon />Build dataset</Button>
        {state ? <Chip tone={state === "succeeded" ? "pass" : state === "failed" ? "fail" : "review"}>{state}</Chip> : null}
      </div>
      {err ? <div className="mt-3"><Note tone="warn">{err}</Note></div> : null}
      {live.data?.log_tail ? <pre className="ee-mono mt-4 max-h-40 overflow-auto rounded-(--radius) bg-(--soft) p-3 text-[11px] whitespace-pre-wrap">{live.data.log_tail.split("\n").slice(-12).join("\n")}</pre> : null}
    </Card>
  )
}

function PreviewPanel({ focus }: { focus: Selection | null }) {
  const [shuffleSeed, setShuffleSeed] = React.useState(0)
  const qs = focus ? new URLSearchParams({ family: focus.family, limit: "18", ...(focus.split ? { split: focus.split } : {}), ...(focus.label != null ? { label: String(focus.label) } : {}),
    ...(focus.cell ? { cell: focus.cell } : {}), ...(shuffleSeed ? { shuffle: "true", seed: String(shuffleSeed) } : {}) }).toString() : null
  const rows = useApi<CaseRow[]>(qs ? `/v2/data/preview?${qs}` : null)
  return (
    <Card title="Preview" subtitle={focus ? `${FAMILY_LABEL[focus.family] ?? focus.family}${focus.split ? ` · ${focus.split}` : ""}${focus.label != null ? ` · ${focus.label ? "fraud" : "legit"}` : ""}${focus.cell ? ` · ${focus.cell}` : ""}` : "Click a family, split or cell to see its rows and media."}
      actions={focus ? <Button size="sm" onClick={() => setShuffleSeed(Math.floor(Math.random() * 1e6) + 1)}><ShuffleIcon />Shuffle</Button> : null}>
      {!focus ? <Empty>Nothing focused yet.</Empty> : rows.loading ? <Skeleton className="h-64" /> : rows.error ? <ErrorNote error={rows.error} /> :
        <div className="grid max-h-[62vh] gap-3 overflow-auto sm:grid-cols-2">{rows.data?.map((r) => <CaseCard key={r.id} r={r} />)}</div>}
    </Card>
  )
}

function CaseCard({ r }: { r: CaseRow }) {
  const a = r.artifacts as Record<string, string | undefined | unknown>
  const s = (k: string) => (typeof a[k] === "string" ? (a[k] as string) : undefined)
  return (
    <div className="min-w-0 rounded-(--radius) bg-(--soft) p-3 text-xs">
      <div className="mb-2 flex flex-wrap items-center gap-1.5">
        <span className="ee-mono truncate text-[11px] text-ink-3">{r.id}</span>
        <Chip tone={r.label ? "fail" : "pass"} dot={false}>{r.label ? "fraud" : "legit"}</Chip>
      </div>
      {s("image_url") ? <a href={s("image_url")} target="_blank" rel="noreferrer"><img loading="lazy" src={s("image_url")} alt="" className="mb-2 max-h-48 w-full rounded-lg bg-card object-contain" /></a> : null}
      {s("audio_url") ? <audio controls preload="none" src={s("audio_url")} className="mb-2 w-full" /> : null}
      {s("video_url") ? <video controls preload="none" src={s("video_url")} className="mb-2 max-h-48 w-full rounded-lg bg-black" /> : null}
      {s("reference_photo_url") ? <img loading="lazy" src={s("reference_photo_url")} alt="" className="mb-2 h-16 rounded-lg" /> : null}
      {s("body") ? <p className="mb-2 line-clamp-6 whitespace-pre-wrap">{s("subject") ? <b>{s("subject")} — </b> : null}{s("body")}</p> : null}
      {Array.isArray(a.edges) ? <p className="mb-2">graph: {(a.nodes as unknown[] | undefined)?.length ?? "?"} nodes, {(a.edges as unknown[]).length} edges</p> : null}
      {r.transaction_sequence?.length ? <p className="mb-2">{r.n_transactions} transactions · first amount {fmtVal(r.transaction_sequence[0].amount)}</p> : null}
      <p className="ee-mono truncate text-[11px] text-ink-3" title={r.cell}>{r.cell}</p>
    </div>
  )
}

/* ------------------------------------------------------------ storage / tables / local / built */
function StorageTab() {
  const [bucket, setBucket] = React.useState("attack-artifacts")
  const [prefix, setPrefix] = React.useState("")
  const items = useApi<StorageItem[]>(`/v2/data/storage?bucket=${bucket}&prefix=${encodeURIComponent(prefix)}`)
  const crumbs = prefix.split("/").filter(Boolean)
  return (
    <Card title="Supabase storage" subtitle="Browse buckets and folders; images, audio and video play inline (public bucket).">
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Segmented label="bucket" value={bucket} onChange={(b) => { setBucket(b); setPrefix("") }} options={[{ value: "attack-artifacts", label: "attack-artifacts" }, { value: "generated-data", label: "generated-data" }, { value: "customer-identity", label: "customer-identity" }]} />
        <span className="text-[13px] text-ink-3"><button onClick={() => setPrefix("")}>/</button>{crumbs.map((c, i) => <button key={i} onClick={() => setPrefix(crumbs.slice(0, i + 1).join("/"))}>{c}/</button>)}</span>
      </div>
      {items.error ? <ErrorNote error={items.error} /> : items.loading ? <Skeleton className="h-64" /> : !items.data?.length ? <Empty>Empty.</Empty> : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {items.data.map((it) => it.folder ? (
            <button key={it.name} onClick={() => setPrefix(prefix ? `${prefix}/${it.name}` : it.name)} className="flex items-center gap-3 rounded-(--radius) bg-(--soft) p-4 text-left text-[13px]"><FolderIcon className="size-5" />{it.name}</button>
          ) : (
            <div key={it.name} className="min-w-0 rounded-(--radius) bg-(--soft) p-3 text-xs">
              {it.mimetype?.startsWith("image") && bucket === "attack-artifacts" ? <img loading="lazy" src={it.url!} alt="" className="mb-2 max-h-36 w-full rounded-lg object-contain" /> : null}
              {it.mimetype?.startsWith("audio") && bucket === "attack-artifacts" ? <audio controls preload="none" src={it.url!} className="mb-2 w-full" /> : null}
              {it.mimetype?.startsWith("video") && bucket === "attack-artifacts" ? <video controls preload="none" src={it.url!} className="mb-2 max-h-36 w-full rounded-lg" /> : null}
              <div className="ee-mono truncate">{it.name}</div>
              <div className="text-ink-3">{it.size ? `${(it.size / 1024).toFixed(0)} KB` : ""} {it.mimetype}</div>
            </div>
          ))}
        </div>
      )}
    </Card>
  )
}

function TablesTab() {
  const cat = useApi<Catalog>("/v2/data/catalog")
  const [table, setTable] = React.useState("evaluation_runs")
  const rows = useApi<Record<string, unknown>[]>(`/v2/data/table/${table}?limit=50`)
  const cols = rows.data?.length ? Object.keys(rows.data[0]) : []
  return (
    <div className="grid gap-5 lg:grid-cols-[260px_minmax(0,1fr)]">
      <Card title="Tables">
        <div className="space-y-1">{cat.data?.tables.map((t) => (
          <button key={t.table} onClick={() => setTable(t.table)} className={cn("flex w-full items-center justify-between rounded-full px-4 py-2 text-[13px]", t.table === table ? "bg-foreground text-background" : "hover:bg-(--soft)")}>
            <span className="flex items-center gap-2"><TableIcon className="size-4" />{t.table}</span><span className="tabular-nums opacity-70">{t.rows?.toLocaleString() ?? "?"}</span>
          </button>))}</div>
      </Card>
      <Card title={table} subtitle="Latest 50 rows">
        {rows.error ? <ErrorNote error={rows.error} /> : rows.loading ? <Skeleton className="h-64" /> : !cols.length ? <Empty>No rows.</Empty> : (
          <Table head={cols}>{rows.data!.map((r, i) => <tr key={i}>{cols.map((c) => <td key={c} className="max-w-64 truncate" title={fmtVal(r[c])}>{fmtVal(r[c])}</td>)}</tr>)}</Table>
        )}
      </Card>
    </div>
  )
}

function LocalTab() {
  const ds = useApi<Dataset[]>("/v2/datasets")
  const [name, setName] = React.useState<string | null>(null)
  const pv = useApi<LocalPreview>(name ? `/v2/data/local/${name}` : null)
  return (
    <div className="space-y-5">
      <Note>The large public datasets live on this PC (<span className="ee-mono">data\raw</span>, never uploaded — they do not fit Supabase's free tier). The trainers read them from disk.</Note>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {ds.data?.filter((d) => !d.domain.endsWith("_attacks") && d.domain !== "redteam_v2").map((d) => (
          <button key={d.domain} onClick={() => setName(d.domain)} className={cn("ee-card rounded-(--radius-card) bg-card p-5 text-left", name === d.domain && "ring-2 ring-foreground")}>
            <div className="flex items-center justify-between gap-2"><span className="text-[15px] font-medium">{d.label}</span><Chip tone={d.present ? "pass" : "nc"}>{d.present ? "on disk" : "missing"}</Chip></div>
            <div className="mt-2 text-xs text-ink-3">{d.files.map((f) => `${f.name} · ${(f.bytes / 1e6).toFixed(0)} MB`).join(" · ") || "run acquire to download"}</div>
          </button>
        ))}
      </div>
      {name ? (
        <Card title={pv.data?.label ?? name} subtitle={pv.data?.file ? `${pv.data.file} · first ${pv.data.rows.length} rows` : undefined}>
          {pv.loading ? <Skeleton className="h-40" /> : pv.data?.error ? <Note tone="warn">{pv.data.error}</Note> : !pv.data?.columns.length ? <Empty>Not on this PC yet.</Empty> : (
            <Table head={pv.data.columns}>{pv.data.rows.map((r, i) => <tr key={i}>{pv.data!.columns.map((c) => <td key={c} className="whitespace-nowrap">{fmtVal(r[c])}</td>)}</tr>)}</Table>
          )}
        </Card>
      ) : null}
    </div>
  )
}

function BuiltTab() {
  const list = useApi<CustomDataset[]>("/v2/data/custom", 5000)
  const [open, setOpen] = React.useState<string | null>(null)
  const detail = useApi<{ manifest: Record<string, unknown> & { counts: { family: string; split: string; label: number; n: number }[] }; rows: Record<string, unknown>[] }>(open ? `/v2/data/custom/${open}` : null)
  const [msg, setMsg] = React.useState<string | null>(null)
  const train = async (t: string, n: string) => {
    try { const j = await TRAINERS[t].run(n); setMsg(`Started ${TRAINERS[t].label} on ${n} (job ${j.job_id}). Its run appears under Runs when it finishes.`) } catch (e) { setMsg((e as Error).message) }
  }
  return (
    <div className="space-y-5">
      {msg ? <Note>{msg} <Link className="underline" to="/runs">Open Runs</Link></Note> : null}
      {list.data?.length === 0 ? <Empty>No datasets built yet. Pick groups on the Attack cases tab.</Empty> : null}
      {list.data?.slice().reverse().map((d) => (
        <Card key={d.name} title={d.name} subtitle={`${d.n.toLocaleString()} cases · ${d.n_fraud.toLocaleString()} fraud · built ${d.created_at.replace("T", " ")}`}
          actions={<><Link to={`/runs/${d.run_id}`}><Button size="sm" variant="ghost">Build run</Button></Link><Button size="sm" onClick={() => setOpen(open === d.name ? null : d.name)}>{open === d.name ? "Hide" : "Inspect"}</Button></>}>
          <div className="flex flex-wrap gap-2">
            {d.families.map((f) => <Chip key={f} tone="blue" dot={false}>{FAMILY_LABEL[f] ?? f}</Chip>)}
          </div>
          <div className="mt-4 flex flex-wrap gap-2">
            {Object.entries(TRAINERS).filter(([, t]) => t.families.some((f) => d.families.includes(f))).map(([k, t]) => (
              <Button key={k} size="sm" variant="primary" onClick={() => train(k, d.name)}><PlayIcon />Train {t.label}</Button>
            ))}
          </div>
          {open === d.name && detail.data ? (
            <div className="mt-5 space-y-4">
              <Table head={["Family", "Split", "Label", "Cases"]}>{detail.data.manifest.counts.map((c, i) => <tr key={i}><td>{FAMILY_LABEL[c.family] ?? c.family}</td><td>{c.split}</td><td>{c.label ? "fraud" : "legit"}</td><td className="tabular-nums">{c.n}</td></tr>)}</Table>
              <Table head={["id", "family", "split", "label", "cell", "file / text"]}>{detail.data.rows.map((r) => (
                <tr key={String(r.id)}><td className="ee-mono text-xs">{String(r.id)}</td><td>{String(r.family)}</td><td>{String(r.split)}</td><td>{r.label ? "fraud" : "legit"}</td>
                  <td className="ee-mono max-w-56 truncate text-xs">{String(r.cell)}</td><td className="max-w-72 truncate text-xs">{String(r.file ?? r.text ?? "")}</td></tr>))}</Table>
            </div>
          ) : null}
        </Card>
      ))}
    </div>
  )
}

void api
