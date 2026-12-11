"""
FraudShield v2 API -- what the desktop app's Model Lab, Data and Red Team
pages read. Everything here is local: files under backend/defend/models/v2/
and data/, plus training jobs run as subprocesses on this machine.

Mounted from api/main.py:
    from api.v2_routes import router as v2_router
    app.include_router(v2_router)

Routes
  GET  /v2/registry                 champion + every version per domain
  GET  /v2/ledger?domain=&limit=    improvement ledger, newest last
  GET  /v2/versions/{version_id}    one version's full record
  GET  /v2/datasets                 which research datasets are on disk
  GET  /v2/redteam                  red-team bandit state + probe/round files
  POST /v2/jobs/train               {domain, feature_set?, augment_rounds?, note?}
  POST /v2/jobs/adaptive            {rounds, budget, feature_set?}
  POST /v2/jobs/acquire             {only?: [domains]}
  GET  /v2/runs?domain=&kind=&limit=   every logged run (training, eval, red team, smoke, acquire), newest first
  GET  /v2/runs/{run_id}            one run's full record (data, params, curves, metrics, changes, diff)
  GET  /v2/runs/{run_id}/log        the run's full printed log
  POST /v2/jobs/media               {detector: voice|face|text|document|graph, args: [...]}
  POST /v2/jobs/redteam             {domain, cmd: init|round, budget?}
  GET  /v2/jobs                     recent jobs
  GET  /v2/jobs/{job_id}            status + log tail
  POST /v2/jobs/{job_id}/stop
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel


class _SafeRoute(APIRoute):
    """An unhandled exception in an endpoint used to escape the CORS middleware: the browser
    then saw a response with no CORS headers, which looks exactly like "engine offline", so
    one page said Online and another said not running (2026-12-11, /v2/pipeline). Every v2
    endpoint now returns a normal JSON 500 with the real error instead."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def safe(request: Request):
            try:
                return await handler(request)
            except HTTPException:
                raise
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                return JSONResponse(status_code=500, content={"detail": f"{type(e).__name__}: {e}", "path": request.url.path})
        return safe

REPO = Path(__file__).resolve().parents[2]
V2 = REPO / "backend" / "defend" / "v2"
MODELS = REPO / "backend" / "defend" / "models" / "v2"
RAW = REPO / "data" / "raw"
JOBS_DIR = REPO / "data" / "generated" / "jobs_v2"

sys.path.insert(0, str(V2))

router = APIRouter(prefix="/v2", tags=["v2"], route_class=_SafeRoute)
_jobs: dict[str, dict] = {}

RUNS = MODELS / "runs"

DATASET_CHECKS = {
    "paysim": ("paysim", "PS_*.csv", "PaySim mobile money (ealaxi/paysim1)"),
    "ieee_cis": ("ieee_cis", "train_transaction.csv", "IEEE-CIS card-not-present (Vesta)"),
    "ulb_card": ("ulb_card", "creditcard.csv", "European cardholders 2013 (mlg-ulb/creditcardfraud)"),
    "baf": ("baf", "Base.csv", "Bank Account Fraud, NeurIPS 2022"),
    "elliptic": ("elliptic", "elliptic_txs_features.csv", "Elliptic Bitcoin transaction graph"),
    "ibm_aml": ("ibm_aml", "HI-Small_Trans.csv", "IBM AMLworld HI-Small (AMLSim successor)"),
    "asvspoof": ("voice/asvspoof2019_la", "*.parquet", "ASVspoof 2019 LA (voice deepfakes, 19 attack systems)"),
    "itw": ("voice/in_the_wild", "meta.csv", "In-the-Wild audio deepfakes (cross-domain test)"),
    "faces140k": ("faces_140k", "real-vs-fake", "140k Real and Fake Faces (StyleGAN)"),
    "sms_spam": ("sms_spam", "*.csv", "UCI SMS Spam Collection"),
    "difraud": ("difraud", "*.jsonl", "difraud phishing + SMS (real, labelled)"),
}
MEDIA_SCRIPTS = {"voice": "train_voice_v2.py", "face": "train_face_v2.py", "text": "train_text_v2.py",
                 "document": "train_document_v2.py", "graph": "train_gnn_v2.py",
                 "kyc": "train_kyc_v2.py"}
OWN_GENERATED = {"voice_attacks": "Own voice clones", "phishing_attacks": "Own phishing / scam messages",
                 "document_attacks": "Own forged invoices", "video_kyc_attacks": "Own video-KYC impersonation"}


def _read_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


@router.get("/registry")
def registry():
    reg = _read_json(MODELS / "registry.json", {})
    out = {}
    for dom, d in reg.items():
        versions = [{k: v.get(k) for k in ("version_id", "status", "feature_set", "created_at", "n_train",
                                          "n_synthetic_train", "best_iteration", "smoke", "note", "run_id", "model_family")}
                    | {"pr_auc": v["test"]["pr_auc"], "roc_auc": v["test"]["roc_auc"],
                       "recall_at_0_1pct_fpr": v["test"]["operating_points"]["fpr_0.1pct_on_val"]["recall"],
                       "adversarial_recall": (v.get("adversarial") or {}).get("recall_at_fpr_0.1pct"),
                       "adversarial_held_out_recall": (v.get("adversarial") or {}).get("recall_held_out_cells"),
                       "eer": ((v.get("test_sets") or {}).get(((v.get("test_sets") and next(iter(v["test_sets"]))) or ""), {}) or {}).get("eer")}
                    for v in d.get("versions", [])]
        out[dom] = {"champion": d.get("champion"), "versions": versions}
    return out


@router.get("/ledger")
def ledger(domain: str | None = None, limit: int = 200):
    p = MODELS / "ledger.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if domain:
        rows = [r for r in rows if r["domain"] == domain]
    return rows[-limit:]


@router.get("/versions/{version_id}")
def version(version_id: str):
    for d in _read_json(MODELS / "registry.json", {}).values():
        for v in d.get("versions", []):
            if v["version_id"] == version_id:
                return v
    raise HTTPException(404, "unknown version")


@router.get("/datasets")
def datasets():
    out = []
    for dom, (folder, pattern, label) in DATASET_CHECKS.items():
        hits = sorted((RAW / folder).rglob(pattern)) if (RAW / folder).exists() else []
        out.append({"domain": dom, "label": label, "present": bool(hits),
                    "files": [{"name": h.name, "bytes": h.stat().st_size} for h in hits[:5]]})
    for d, label in OWN_GENERATED.items():
        p = REPO / "data" / "generated" / d
        out.append({"domain": d, "label": label, "present": p.exists(),
                    "files": [{"name": f"{sum(1 for _ in p.rglob('*.json'))} cases", "bytes": sum(f.stat().st_size for f in p.rglob('*') if f.is_file())}] if p.exists() else []})
    beh = REPO / "data" / "generated" / "behaviour_v2" / "transactions.parquet"
    out.append({"domain": "behaviour", "label": "Behaviour red-team customer histories (generated on this PC)", "present": beh.exists(),
                "files": [{"name": beh.name, "bytes": beh.stat().st_size}] if beh.exists() else []})
    syn = REPO / "data" / "generated" / "redteam_v2"
    out.append({"domain": "redteam_v2", "label": "Red-team synthetic attacks (v2)", "present": syn.exists(),
                "files": [{"name": str(f.relative_to(syn)), "bytes": f.stat().st_size}
                          for f in sorted(syn.rglob("*.parquet"))] if syn.exists() else []})
    return out


@router.get("/redteam")
def redteam(domain: str = "paysim"):
    state = _read_json(MODELS / f"redteam_{domain}_state.json", None)
    if state is None:
        return {"initialised": False, "domain": domain}
    import redteam as rtmod
    rt = rtmod.get(domain)
    post = state["posterior"]
    cells = [{"cell": c, "miss_prob": a / (a + b), "evidence": a + b - 2,
              "held_out": False} for c, (a, b) in post.items()]
    cells += [{"cell": c, "miss_prob": None, "evidence": 0, "held_out": True} for c in sorted(rt.HELD_OUT)]
    return {"initialised": True, "domain": domain, "rounds": state["rounds"], "history": state["history"], "cells": cells}


@router.get("/runs")
def runs(domain: str | None = None, kind: str | None = None, limit: int = 100000):
    from tracker import list_runs
    rows = list_runs()
    if domain:
        rows = [r for r in rows if r["domain"] == domain]
    if kind:
        rows = [r for r in rows if r["kind"] == kind]
    return list(reversed(rows))[:limit]


@router.get("/runs/{run_id}")
def run_detail(run_id: str):
    p = RUNS / run_id / "run.json"
    if not p.exists() or ".." in run_id:
        raise HTTPException(404, "unknown run")
    return _read_json(p, {})


@router.get("/runs/{run_id}/log")
def run_log(run_id: str, tail: int = 4000):
    p = RUNS / run_id / "log.txt"
    if not p.exists() or ".." in run_id:
        return {"log": ""}
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"log": "\n".join(lines[-tail:]), "lines": len(lines)}


# ------------------------------------------------------------------ jobs
class TrainReq(BaseModel):
    domain: str
    custom: str | None = None
    feature_set: str | None = None
    model: str | None = None
    all_models: bool = False
    augment_rounds: int | None = None
    note: str | None = None


class AdaptiveReq(BaseModel):
    rounds: int = 3
    budget: int = 600
    domain: str = "paysim"
    model: str = "lightgbm"
    feature_set: str | None = None


class MediaReq(BaseModel):
    detector: str
    args: list[str] = []


class RedTeamReq(BaseModel):
    domain: str
    cmd: str = "round"
    budget: int = 600


class AcquireReq(BaseModel):
    only: list[str] | None = None


def _start(kind: str, args: list[str], meta: dict) -> dict:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    jid = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    log = JOBS_DIR / f"{jid}.log"
    fh = log.open("w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-u", *args], cwd=str(REPO), stdout=fh,
                            stderr=subprocess.STDOUT)
    job = {"job_id": jid, "kind": kind, "args": args, "meta": meta, "started_at": time.time(),
           "log": str(log), "pid": proc.pid}
    _jobs[jid] = job | {"_proc": proc}
    with (JOBS_DIR / "index.jsonl").open("a", encoding="utf-8") as fh:   # audit trail survives restarts
        fh.write(json.dumps({k: v for k, v in job.items()}, default=str) + "\n")
    return job


def _status(j: dict) -> dict:
    proc = j.get("_proc")
    rc = proc.poll() if proc else None
    tail = ""
    try:
        tail = "\n".join(Path(j["log"]).read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
    except FileNotFoundError:
        pass
    return {k: v for k, v in j.items() if not k.startswith("_")} | {
        "state": "running" if rc is None else ("succeeded" if rc == 0 else "failed"),
        "returncode": rc, "log_tail": tail}


@router.post("/jobs/train", status_code=202)
def job_train(req: TrainReq):
    args = [str(V2 / "train_v2.py"), "--domain", req.domain]
    if req.feature_set:
        args += ["--feature-set", req.feature_set]
    if req.model:
        args += ["--model", req.model]
    if req.all_models:
        args += ["--all-models"]
    if req.augment_rounds is not None:
        args += ["--augment-rounds", str(req.augment_rounds)]
    if req.note:
        args += ["--note", req.note]
    if req.custom:
        args += ["--custom", req.custom]
    return _start("train", args, req.model_dump())


@router.post("/jobs/adaptive", status_code=202)
def job_adaptive(req: AdaptiveReq):
    args = [str(V2 / "adaptive_loop.py"), "--domain", req.domain, "--rounds", str(req.rounds),
            "--budget", str(req.budget), "--model", req.model]
    if req.feature_set:
        args += ["--feature-set", req.feature_set]
    return _start("adaptive", args, req.model_dump())


@router.post("/jobs/media", status_code=202)
def job_media(req: MediaReq):
    if req.detector not in MEDIA_SCRIPTS:
        raise HTTPException(400, f"detector must be one of {sorted(MEDIA_SCRIPTS)}")
    bad = [a for a in req.args if not (a.startswith("--") or a.replace(".", "", 1).replace("/", "").replace("-", "").replace("_", "").isalnum())]
    if bad:
        raise HTTPException(400, f"unexpected arguments: {bad}")
    return _start(f"train-{req.detector}", [str(V2 / MEDIA_SCRIPTS[req.detector]), *req.args], req.model_dump())


@router.post("/jobs/redteam", status_code=202)
def job_redteam(req: RedTeamReq):
    if req.cmd not in ("init", "round"):
        raise HTTPException(400, "cmd must be init or round")
    args = [str(V2 / "redteam.py"), "--domain", req.domain, req.cmd] + (["--budget", str(req.budget)] if req.cmd == "round" else [])
    return _start("redteam", args, req.model_dump())


@router.post("/jobs/acquire", status_code=202)
def job_acquire(req: AcquireReq):
    args = [str(V2 / "acquire_v2.py")] + (["--only", *req.only] if req.only else [])
    return _start("acquire", args, req.model_dump())


@router.get("/jobs")
def jobs():
    return sorted((_status(j) for j in _jobs.values()), key=lambda x: -x["started_at"])[:30]


@router.get("/jobs/{job_id}")
def job(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "unknown job")
    return _status(_jobs[job_id])


@router.post("/jobs/{job_id}/stop")
def stop(job_id: str):
    j = _jobs.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    if j["_proc"].poll() is None:
        j["_proc"].terminate()
    return _status(j)


# ------------------------------------------------------------------ data picker
CUSTOM = REPO / "data" / "custom"


def _sb():
    import supabase_data
    return supabase_data


def _sb_call(fn, *a, **k):
    try:
        return fn(*a, **k)
    except RuntimeError as e:          # not configured
        raise HTTPException(503, str(e))
    except Exception as e:             # network / auth
        raise HTTPException(502, f"Supabase request failed: {e}")


@router.get("/data/catalog")
def data_catalog(refresh: bool = False):
    return _sb_call(lambda: _sb().catalog(refresh))


@router.get("/data/preview")
def data_preview(family: str, split: str | None = None, label: int | None = None, cell: str | None = None,
                 limit: int = 24, shuffle: bool = False, seed: int = 42):
    return _sb_call(lambda: _sb().preview(family, split, label, cell, min(limit, 200), shuffle, seed))


@router.get("/data/table/{table}")
def data_table(table: str, limit: int = 50):
    return _sb_call(lambda: _sb().table_preview(table, min(limit, 500)))


@router.get("/data/storage")
def data_storage(bucket: str = "attack-artifacts", prefix: str = "", limit: int = 200):
    if bucket not in _sb().BUCKETS or ".." in prefix:
        raise HTTPException(400, "unknown bucket")
    return _sb_call(lambda: _sb().storage_list(bucket, prefix, min(limit, 1000)))


@router.get("/data/local/{name}")
def data_local(name: str, rows: int = 25):
    """First rows of a local public dataset (read from disk, never uploaded)."""
    if name not in DATASET_CHECKS:
        raise HTTPException(404, "unknown dataset")
    folder, pattern, label = DATASET_CHECKS[name]
    hits = sorted((RAW / folder).rglob(pattern)) if (RAW / folder).exists() else []
    files = [h for h in hits if h.is_file()]
    if not files:
        return {"name": name, "label": label, "present": bool(hits), "columns": [], "rows": []}
    f = files[0]
    import pandas as pd
    try:
        if f.suffix == ".csv":
            df = pd.read_csv(f, nrows=rows)
        elif f.suffix == ".parquet":
            import pyarrow.parquet as pq
            t = pq.ParquetFile(f).read_row_group(0).slice(0, rows).to_pandas()
            df = t[[c for c in t.columns if t[c].dtype != object or not isinstance(t[c].iloc[0], (dict, bytes))]]
        elif f.suffix == ".jsonl":
            df = pd.read_json(f, lines=True, nrows=rows)
        else:
            return {"name": name, "label": label, "present": True, "file": f.name, "columns": [], "rows": []}
    except Exception as e:
        return {"name": name, "label": label, "present": True, "file": f.name, "error": str(e), "columns": [], "rows": []}
    df = df.head(rows).astype(object).where(df.notna(), None)
    return {"name": name, "label": label, "present": True, "file": f.name, "bytes": f.stat().st_size,
            "columns": [str(c) for c in df.columns][:80], "rows": json.loads(df.iloc[:, :80].to_json(orient="records", default_handler=str))}


@router.get("/data/custom")
def data_custom():
    return _read_json(CUSTOM / "index.json", [])


@router.get("/data/custom/{name}")
def data_custom_one(name: str, rows: int = 60):
    d = CUSTOM / name
    if ".." in name or not (d / "manifest.json").exists():
        raise HTTPException(404, "unknown dataset")
    man = _read_json(d / "manifest.json", {})
    out = []
    with (d / "cases.jsonl").open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= rows:
                break
            r = json.loads(line)
            r.pop("transaction_sequence", None)
            out.append(r)
    return {"manifest": man, "rows": out}


class DatasetReq(BaseModel):
    name: str
    groups: list[dict]
    shuffle: bool = True
    seed: int = 42
    max_per_group: int | None = None
    split_strategy: str = "keep_portion"
    ratios: list[float] = [0.7, 0.15, 0.15]
    download: bool = True


@router.post("/jobs/dataset", status_code=202)
def job_dataset(req: DatasetReq):
    if req.split_strategy not in ("keep_portion", "random", "stratified"):
        raise HTTPException(400, "split_strategy must be keep_portion, random or stratified")
    if not req.groups:
        raise HTTPException(400, "select at least one group")
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    spec = JOBS_DIR / f"dataset_spec_{uuid.uuid4().hex[:8]}.json"
    spec.write_text(json.dumps(req.model_dump()), encoding="utf-8")
    return _start("dataset", [str(V2 / "build_dataset.py"), "--spec", str(spec)], req.model_dump())


# ------------------------------------------------------------------ pipeline + audit
TABULAR = ["behaviour", "paysim", "ieee_cis", "ulb_card", "baf", "elliptic", "ibm_aml", "custom_tx", "ibm_aml_graph", "elliptic_graph"]
MEDIA = ["voice", "face", "text", "document", "kyc_identity"]


def _base(dom: str) -> str:
    return dom.replace("__smoke", "")


@router.get("/pipeline")
def pipeline():
    """Every stage of the research pipeline with its current status, latest run and the run before it."""
    from tracker import list_runs
    runs_ = list_runs()
    reg = _read_json(MODELS / "registry.json", {})
    ds = {d["domain"]: d for d in datasets()}

    def last(pred):
        hits = [r for r in runs_ if pred(r)]
        return (hits[-1] if hits else None), (hits[-2] if len(hits) > 1 else None)

    def status(cur):
        if cur is None:
            return "not_run"
        return {"succeeded": "done", "failed": "failed", "running": "running"}.get(cur.get("status"), "done")

    def slim(r):
        return None if r is None else {k: r.get(k) for k in ("run_id", "name", "status", "started_at", "duration_s",
                                                          "decision", "headline", "model_family", "domain")}

    stages = []
    present = [k for k, v in ds.items() if v["present"]]
    stages.append({"id": "acquire", "title": "Public datasets", "group": "data",
                   "detail": f"{len([k for k in DATASET_CHECKS if ds.get(k, {}).get('present')])}/{len(DATASET_CHECKS)} on this PC",
                   "status": "done" if any(ds.get(k, {}).get("present") for k in DATASET_CHECKS) else "not_run",
                   "items": [{"name": k, "ok": ds.get(k, {}).get("present", False)} for k in DATASET_CHECKS]})
    cat = REPO / "data" / "generated" / "supabase_catalog.parquet"
    stages.append({"id": "supabase", "title": "Supabase attack cases", "group": "data",
                   "detail": "catalog cached " + time.strftime("%Y-%m-%d %H:%M", time.localtime(cat.stat().st_mtime)) if cat.exists() else "not loaded yet",
                   "status": "done" if cat.exists() else "not_run"})
    cur, prev = last(lambda r: r["kind"] == "dataset")
    stages.append({"id": "custom", "title": "Custom datasets", "group": "data", "status": status(cur),
                   "detail": f"{len(_read_json(CUSTOM / 'index.json', []))} built", "last": slim(cur), "previous": slim(prev)})
    for dom in ["behaviour", "paysim", "ieee_cis", "ibm_aml", "text"]:
        cur, prev = last(lambda r, d=dom: r["kind"] == "redteam" and _base(r["domain"]) == d)
        st = _read_json(MODELS / f"redteam_{dom}_state.json", None) or _read_json(MODELS / f"redteam_{dom}__smoke_state.json", None)
        stages.append({"id": f"redteam:{dom}", "title": f"Red team: {dom}", "group": "redteam", "status": status(cur),
                       "detail": (f"{st.get('rounds', len(st.get('history', [])))} rounds" if st else ("generated" if cur else "not initialised")),
                       "last": slim(cur), "previous": slim(prev)})
    for dom in TABULAR + MEDIA:
        cur, prev = last(lambda r, d=dom: r["kind"] in ("train", "smoke", "adaptive", "media") and _base(r["domain"]) == d)
        champs = {k: v for k, v in reg.items() if _base(k) == dom}
        champ = None
        for k, v in champs.items():
            for ver in v.get("versions", []):
                if ver["version_id"] == v.get("champion"):
                    champ = {"domain": k, "version_id": ver["version_id"], "pr_auc": ver["test"]["pr_auc"],
                             "model_family": ver.get("model_family"), "smoke": ver.get("smoke", "__smoke" in k)}
        stages.append({"id": f"train:{dom}", "title": dom, "group": "media" if dom in MEDIA else "tabular",
                       "status": status(cur), "last": slim(cur), "previous": slim(prev), "champion": champ,
                       "detail": f"{sum(len(v.get('versions', [])) for v in champs.values())} versions"})
    led = ledger(limit=10000)
    stages.append({"id": "registry", "title": "Registry + promotion gate", "group": "decide",
                   "status": "done" if led else "not_run",
                   "detail": f"{len(led)} decisions, {sum(1 for x in led if x.get('promoted'))} promotions"})
    edges = [["acquire", "train:" + d] for d in TABULAR if d not in ("custom_tx", "behaviour")] + [["supabase", "custom"], ["custom", "train:custom_tx"]] + \
            [["custom", "train:" + m] for m in MEDIA if m != "face"] + [["acquire", "train:" + m] for m in MEDIA] + \
            [[f"redteam:{d}", f"train:{d}"] for d in ["behaviour", "paysim", "ieee_cis", "ibm_aml", "text"]] + \
            [[f"train:{d}", "registry"] for d in TABULAR + MEDIA]
    return {"stages": stages, "edges": edges, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


@router.get("/audit")
def audit(limit: int = 2000, run: str | None = None, domain: str | None = None):
    """One timeline: runs (start + finish), promotion decisions, dataset builds and jobs launched from the app.
    ?run= keeps only that run's events (its start/finish and the gate decision on it); ?domain= one model."""
    from tracker import list_runs
    ev = []
    for r in list_runs():
        ev.append({"ts": r.get("started_at"), "type": "run", "kind": r.get("kind"), "domain": r.get("domain"),
                   "title": r.get("name"), "status": r.get("status"), "run_id": r.get("run_id"),
                   "detail": r.get("decision") or "", "duration_s": r.get("duration_s")})
    for x in ledger(limit=100000):
        ev.append({"ts": x.get("at"), "type": "decision", "domain": x.get("domain"),
                   "title": f"{'promoted' if x.get('promoted') else 'kept champion over'} {x.get('version_id')}",
                   "status": "promoted" if x.get("promoted") else "rejected", "run_id": x.get("run_id"),
                   "detail": str(x.get("decision", "")), "changes": x.get("system_actions", []), "headline": x.get("headline")})
    p = JOBS_DIR / "index.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                j = json.loads(line)
                ev.append({"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(j["started_at"])), "type": "job",
                           "kind": j["kind"], "title": " ".join(Path(a).name if "/" in a or "\\" in a else a for a in j["args"])[:200],
                           "status": "launched", "detail": j["job_id"]})
    ev = [e for e in ev if e["ts"]]
    if run:
        ev = [e for e in ev if e.get("run_id") == run]
    if domain:
        ev = [e for e in ev if e.get("domain") and _base(e["domain"]) == _base(domain)]
    ev.sort(key=lambda e: str(e["ts"]), reverse=True)
    return ev[:limit]


@router.get("/improvement")
def improvement():
    """Per model: every registered version in order, champion vs first version, and a verdict."""
    reg = _read_json(MODELS / "registry.json", {})
    out = []
    for dom, d in reg.items():
        vs = d.get("versions", [])
        if not vs:
            continue
        champ_v = next((v for v in vs if v["version_id"] == d.get("champion")), vs[-1])
        fp = champ_v.get("test_fingerprint")
        pts = [{"version_id": v["version_id"], "created_at": v.get("created_at"), "pr_auc": v["test"]["pr_auc"],
                "roc_auc": v["test"].get("roc_auc"), "model_family": v.get("model_family"), "status": v.get("status"),
                "feature_set": v.get("feature_set"), "note": v.get("note"), "run_id": v.get("run_id"),
                "recall_at_0_1pct_fpr": v["test"]["operating_points"]["fpr_0.1pct_on_val"]["recall"],
                "adversarial_recall": (v.get("adversarial") or {}).get("recall_at_fpr_0.1pct"),
                "comparable": v.get("test_fingerprint") == fp,
                "champion": v["version_id"] == d.get("champion")} for v in vs]
        comp = [p for p in pts if p["comparable"]]
        first, champ = comp[0], next(p for p in comp if p["champion"]) if any(p["champion"] for p in comp) else comp[-1]
        delta = champ["pr_auc"] - first["pr_auc"]
        adv = None if champ["adversarial_recall"] is None or first["adversarial_recall"] is None else champ["adversarial_recall"] - first["adversarial_recall"]
        if len(comp) == 1:
            verdict = "baseline only"
        elif champ is first:
            verdict = "challengers rejected"
        elif delta >= 0.002 or (adv is not None and adv >= 0.05):
            verdict = "improved"
        elif delta <= -0.002:
            verdict = "worse"
        else:
            verdict = "no change"
        n_incomparable = len(pts) - len(comp)
        out.append({"domain": dom, "smoke": "__smoke" in dom, "verdict": verdict, "pr_auc_delta": delta,
                    "adversarial_delta": adv, "n_versions": len(pts), "n_incomparable": n_incomparable, "first": first, "champion": champ, "points": pts})
    return out


# ------------------------------------------------------------------ coverage
COVERAGE_MAP = {
    "transaction_fraud": "behaviour", "account_takeover": "behaviour", "synthetic_identity": "behaviour",
    "mule_network": "behaviour", "phishing_scam": "text", "voice_scam": "voice", "document_fraud": "document",
    "video_kyc_impersonation": "kyc_identity",
}
FAMILY_DETECTOR = {
    "behaviour": "behaviour model (trees on raw fields + device/payee history + graph patterns + drift)",
    "text": "scam-text model", "voice": "voice deepfake model", "document": "invoice tampering model",
    "kyc_identity": "face verification (reference photo vs call video)",
}


def _pick_version(reg, dom):
    """The best version on the NEWEST test set: data gets regenerated, so the champion can be a
    version measured on older data. Take the latest version's test fingerprint, then the
    highest PR-AUC among versions with that same fingerprint. Full runs before smoke runs."""
    for key in (dom, dom + "__smoke"):
        d = reg.get(key)
        if d and d.get("versions"):
            vs = d["versions"]
            fp = vs[-1].get("test_fingerprint")
            same = [v for v in vs if v.get("test_fingerprint") == fp and v.get("test")]
            return key, max(same or vs[-1:], key=lambda v: (v.get("test") or {}).get("pr_auc") or 0)
    return None, None


@router.get("/coverage")
def coverage(run: str | None = None):
    """Every attack family and variant (cell) -> which detector covers it, recall at its
    operating threshold, and why misses happen (from the run's miss analysis).
    ?run= measures coverage with the version that run produced (only the families it covers)."""
    reg = _read_json(MODELS / "registry.json", {})
    pinned = None
    if run:
        for k, d in reg.items():
            for ver in d.get("versions", []):
                if ver.get("run_id") == run:
                    pinned = (k, ver)
    try:
        import redteam_behaviour as rb
        beh_cells = {f: [rb.cell_key(p) for p in rb.all_cells(f)] for f in rb.CELLS}
        beh_held = rb.HELD_OUT
    except Exception:
        beh_cells, beh_held = {}, {}
    fams = []
    for fam, dom in COVERAGE_MAP.items():
        if run:
            if not pinned or _base(pinned[0]) != dom:
                continue
            key, v = pinned
        else:
            key, v = _pick_version(reg, dom)
        cells = {}
        if v:
            if dom == "behaviour":
                for k, s in (v.get("segments") or {}).items():
                    if not k.startswith(fam + " | "):
                        continue
                    c = k.split(" | ", 1)[1]
                    held = c.endswith("[held-out]")
                    c = c.replace(" [held-out]", "")
                    cells[c] = {"recall": s["recall"], "n": s["n_fraud"], "held_out": held}
            elif dom == "kyc_identity":
                own = (v.get("test_sets") or {}).get("test", {}) or {}
                ts = v.get("test_sets") or {}
                for name, m in ts.items():
                    for k, s in (m.get("segments") or {}).items():
                        cells[f"{name}: {k}"] = {"recall": s["recall"], "n": s["n_fraud"], "held_out": False}
                if not cells and v.get("test"):
                    cells["LFW identity pairs"] = {"recall": v["test"]["operating_points"]["fpr_1pct_on_val"]["recall"],
                                                   "n": v["test"]["n_test_positive"], "held_out": False}
                del own
            else:
                per = (v.get("adversarial") or {}).get("per_cell") or {}
                for c, s in per.items():
                    cells[c] = {"recall": s["recall"], "n": s["n"], "held_out": None}
                if not per:
                    for k, s in (v.get("segments") or {}).items():
                        cells[k] = {"recall": s["recall"], "n": s["n_fraud"], "held_out": None}
        if fam in beh_cells:
            for c in beh_cells[fam]:
                cells.setdefault(c, {"recall": None, "n": 0, "held_out": c in beh_held.get(fam, [])})
        rows = []
        for c, s in sorted(cells.items()):
            r = s["recall"]
            status = "untested" if r is None or not s["n"] else "caught" if r >= 0.9 else "partial" if r >= 0.5 else "missed"
            rows.append({"cell": c, **s, "status": status})
        miss = []
        if v and v.get("run_id"):
            run_json = _read_json(RUNS / v["run_id"] / "run.json", {})
            miss = run_json.get("miss_analysis") or []
        tested = [r for r in rows if r["status"] != "untested"]
        n = sum(r["n"] for r in tested)
        fams.append({"family": fam, "detector": FAMILY_DETECTOR.get(dom), "registry_domain": key, "version_id": v and v["version_id"],
                     "run_id": v and v.get("run_id"), "smoke": bool(key and key.endswith("__smoke")),
                     "recall": (sum(r["recall"] * r["n"] for r in tested) / n) if n else None,
                     "n_cells": len(rows), "n_caught": sum(r["status"] == "caught" for r in rows),
                     "n_partial": sum(r["status"] == "partial" for r in rows), "n_missed": sum(r["status"] == "missed" for r in rows),
                     "n_untested": sum(r["status"] == "untested" for r in rows), "cells": rows, "miss_analysis": miss})
    return fams


# ------------------------------------------------------------------ simulations (episode replays)
@router.get("/runs/{run_id}/episodes")
def run_episodes(run_id: str):
    p = RUNS / run_id / "episodes.json"
    if ".." in run_id or not p.exists():
        raise HTTPException(404, "this run has no episodes")
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/simulations")
def simulations(limit: int = 200):
    """Runs that can be replayed: red-team generations (unscored chains), trainings that scored
    episodes, and adaptive loops (red team round -> blue team retrain)."""
    from tracker import list_runs
    out = []
    for r in reversed(list_runs()):
        has_ep = (RUNS / r["run_id"] / "episodes.json").exists()
        if not (has_ep or r.get("kind") == "adaptive"):
            continue
        rj = _read_json(RUNS / r["run_id"] / "run.json", {})
        out.append({**{k: r.get(k) for k in ("run_id", "kind", "domain", "name", "status", "started_at", "duration_s")},
                    "has_episodes": has_ep, "n_episodes": rj.get("n_episodes"),
                    "rounds": len(rj.get("history") or []) or None})
        if len(out) >= limit:
            break
    return out


# ------------------------------------------------------------------ improvement story + LLM explanation
@router.get("/improvement/stories")
def improvement_stories():
    from improvement_story import all_stories
    return all_stories()


@router.get("/improvement/{domain}/story")
def improvement_story_one(domain: str):
    from improvement_story import story
    return story(domain)


@router.get("/improvement/{domain}/explain")
def improvement_explain(domain: str, refresh: bool = False):
    """Evidence-locked narration. Uses the local LLM when Ollama runs; otherwise the rule-based text."""
    from improvement_story import explain
    return explain(domain, refresh)


@router.get("/runs/{run_id}/context")
def run_context(run_id: str):
    """Everything the other pages need to scope themselves to one run."""
    from improvement_story import story
    r = run_detail(run_id)
    dom = r.get("domain") or ""
    reg = _read_json(MODELS / "registry.json", {})
    reg_key = None
    for k, d in reg.items():
        if any(v.get("run_id") == run_id for v in d.get("versions", [])):
            reg_key = k
            break
    st = story(reg_key) if reg_key else None
    step = next((x for x in (st or {}).get("steps", []) if x.get("run_id") == run_id), None)
    stage = ("redteam:" + _base(dom)) if r.get("kind") == "redteam" else ("custom" if r.get("kind") == "dataset" else "train:" + _base(dom))
    return {"run_id": run_id, "kind": r.get("kind"), "domain": dom, "name": r.get("name"), "status": r.get("status"),
            "started_at": r.get("started_at"), "model_family": r.get("model_family"), "version_id": r.get("version_id"),
            "decision": r.get("decision"), "registry_domain": reg_key, "pipeline_stage": stage, "story_step": step,
            "has_episodes": (RUNS / run_id / "episodes.json").exists(), "is_adaptive": r.get("kind") == "adaptive",
            "history": r.get("history"), "miss_analysis": r.get("miss_analysis")}


# ------------------------------------------------------------------ local LLM + investigator
@router.get("/llm/status")
def llm_status_route():
    """Checked by the ENGINE (no browser CORS issue): is Ollama up, which models, which one is used."""
    from improvement_story import llm_status
    return llm_status()


@router.get("/runs/{run_id}/episodes/{scenario_id}/investigate")
def investigate_episode(run_id: str, scenario_id: str):
    from investigator import investigate
    if ".." in run_id or not (RUNS / run_id / "episodes.json").exists():
        raise HTTPException(404, "this run has no episodes")
    try:
        return investigate(run_id, scenario_id)
    except KeyError:
        raise HTTPException(404, "unknown episode")
