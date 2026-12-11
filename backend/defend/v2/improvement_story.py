"""
FraudShield v2 -- the improvement story of each model, built only from recorded evidence.

For every registered model (registry domain) it walks the versions in order and, for each
version, states what the system changed (data added, features, model family, params, red-team
rounds), what happened to the metrics on the SAME frozen test set, and what the promotion gate
decided. For models that did not improve it adds recommendations derived from the latest run's
miss analysis.

`explain()` asks a local LLM (Ollama) to narrate these facts in plain words. The LLM only
rewrites the facts it is given: any number in its answer that is not in the facts makes the
answer rejected and the rule-based text is used instead (evidence-locked; standing rule).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models" / "v2"
RUNS = MODELS / "runs"
EXPL = MODELS / "explanations"

KEYS = ("pr_auc", "roc_auc", "recall_at_0.1pct_fpr", "adversarial_recall")


def _j(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _ledger() -> dict:
    out = {}
    p = MODELS / "ledger.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    x = json.loads(line)
                    out[x.get("version_id")] = x
                except json.JSONDecodeError:
                    pass
    return out


def _m(v: dict) -> dict:
    t = v.get("test", {})
    return {"pr_auc": t.get("pr_auc"), "roc_auc": t.get("roc_auc"),
            "recall_at_0.1pct_fpr": ((t.get("operating_points") or {}).get("fpr_0.1pct_on_val") or {}).get("recall"),
            "adversarial_recall": (v.get("adversarial") or {}).get("recall_at_fpr_0.1pct")}


def _r(x, d=4):
    return None if x is None else round(float(x), d)


def _changes(v: dict, prev: dict | None, led: dict | None, run: dict | None) -> list[str]:
    """What the system did differently for this version, from the recorded diffs only."""
    out = []
    if prev is None:
        out.append(f"first version: {v.get('model_family')} on feature set '{v.get('feature_set')}'")
    else:
        if v.get("model_family") != prev.get("model_family"):
            out.append(f"model family changed: {prev.get('model_family')} -> {v.get('model_family')}")
        if v.get("feature_set") != prev.get("feature_set"):
            out.append(f"feature set changed: '{prev.get('feature_set')}' -> '{v.get('feature_set')}'")
    d = (led or {}).get("diff") or {}
    data = d.get("data") or {}
    for s in data.get("sources_added") or []:
        out.append(f"training data added: {s}")
    for s in data.get("sources_removed") or []:
        out.append(f"training data removed: {s}")
    for k in ("train_rows", "train_fraud_rows", "synthetic_train_rows"):
        a = data.get(k)
        if isinstance(a, list) and len(a) == 2 and a[0] != a[1]:
            out.append(f"{k.replace('_', ' ')}: {a[0]:,} -> {a[1]:,}")
    f = d.get("features") or {}
    if f.get("added"):
        out.append(f"features added ({len(f['added'])}): " + ", ".join(f["added"][:8]) + (" ..." if len(f["added"]) > 8 else ""))
    if f.get("removed"):
        out.append(f"features removed ({len(f['removed'])}): " + ", ".join(f["removed"][:8]) + (" ..." if len(f["removed"]) > 8 else ""))
    tr = (d.get("training") or {}).get("params_changed") or {}
    for k, ab in list(tr.items())[:6]:
        out.append(f"training setting {k}: {ab[0]} -> {ab[1]}")
    for a in (led or {}).get("system_actions") or []:
        out.append(f"system action: {a}")
    for c in (run or {}).get("changes") or []:
        out.append(f"during the run: {c.get('text')}")
    dv = (run or {}).get("diff_vs_previous") or {}
    if not d and dv:
        for s in dv.get("sources_added") or []:
            out.append(f"training data added: {s}")
        for k, ab in list((dv.get("params_changed") or {}).items())[:6]:
            out.append(f"setting {k}: {ab[0]} -> {ab[1]}")
    # de-duplicate, keep order
    seen, res = set(), []
    for x in out:
        if x not in seen:
            seen.add(x); res.append(x)
    return res


def _recommend(dom: str, verdict: str, latest_run: dict | None, steps: list[dict]) -> list[str]:
    rec = []
    for ma in (latest_run or {}).get("miss_analysis") or []:
        for f in ma.get("findings", []):
            k = f.get("kind")
            if k == "threshold":
                rec.append("Ranking is good but the operating threshold misses attacks: calibrate the threshold on more "
                           "validation examples from this source (a new model is not the fix).")
            elif k == "separation":
                rec.append("The inputs do not separate these attacks: add new evidence (features or a new data source), "
                           "not more of the same model.")
            elif k == "small_validation":
                rec.append("The threshold was chosen on very few validation attacks: generate or collect more validation cases.")
            elif k == "unseen_variant":
                rec.append("Unseen attack variants are caught less often than trained ones: let the red team produce more "
                           "diverse variants of the weak families (adaptive rounds) and keep held-out cells test-only.")
            elif k in ("weakest_cells", "weakest_segments"):
                rec.append("Target the weakest attack variants named here: " + f.get("text", ""))
    if verdict in ("no change", "challengers rejected") and len(steps) >= 3:
        fams = {s["model_family"] for s in steps}
        fsets = {s["feature_set"] for s in steps}
        if len(fams) == 1:
            rec.append(f"Every version used the same model family ({next(iter(fams))}): try a different family "
                       "(e.g. graph transformer or a fusion) before more tuning.")
        if len(fsets) == 1:
            rec.append("Every version used the same feature set: run the ablation sets (+graph, +drift) to see which evidence helps.")
    if verdict == "worse":
        rec.append("The latest versions score lower than the first: compare their data/feature changes above and revert the one "
                   "that coincides with the drop; the gate already kept the better champion.")
    if verdict == "baseline only":
        rec.append("Only one version exists: retrain with a change (more data, red-team rounds or another feature set) to measure improvement.")
    if dom.startswith("behaviour") and any("account_takeover" in x for x in rec):
        rec.append("For account takeover with a slow ramp to a new payee: add payee-side features (payee never paid before, "
                   "amount ramp to that payee).")
    seen, out = set(), []
    for x in rec:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def story(domain: str) -> dict:
    reg = _j(MODELS / "registry.json", {})
    d = reg.get(domain)
    if not d or not d.get("versions"):
        return {"domain": domain, "steps": [], "verdict": "no versions", "recommendations": []}
    led = _ledger()
    vs = d["versions"]
    fpk = lambda v: json.dumps(v.get("test_fingerprint"), sort_keys=True, default=str)
    fp = next((fpk(v) for v in vs if v["version_id"] == d.get("champion")), fpk(vs[-1]))
    steps, prev_by_fp = [], {}
    for v in vs:
        f = fpk(v)
        prev = prev_by_fp.get(f)
        run = _j(RUNS / v["run_id"] / "run.json", None) if v.get("run_id") else None
        m, pm = _m(v), (_m(prev) if prev else None)
        delta = {k: (None if m[k] is None or pm is None or pm[k] is None else _r(m[k] - pm[k])) for k in KEYS}
        if pm is None:
            outcome = "first on this test set"
        elif (delta["pr_auc"] or 0) >= 0.002 or (delta["adversarial_recall"] or 0) >= 0.05:
            outcome = "improved"
        elif (delta["pr_auc"] or 0) <= -0.002 or (delta["adversarial_recall"] or 0) <= -0.05:
            outcome = "worse"
        else:
            outcome = "no meaningful change"
        lx = led.get(v["version_id"])
        steps.append({"version_id": v["version_id"], "run_id": v.get("run_id"), "created_at": v.get("created_at"),
                      "model_family": v.get("model_family"), "feature_set": v.get("feature_set"), "note": v.get("note"),
                      "comparable": f == fp, "compared_to": prev["version_id"] if prev else None,
                      "metrics": {k: _r(x) for k, x in m.items()}, "delta": delta, "outcome": outcome,
                      "promoted": bool(lx and lx.get("promoted")) or v["version_id"] == d.get("champion") and prev is None,
                      "champion": v["version_id"] == d.get("champion"),
                      "gate_decision": (lx or {}).get("decision"),
                      "what_changed": _changes(v, prev, lx, run)})
        prev_by_fp[f] = v
    comp = [s for s in steps if s["comparable"]]
    first = comp[0]
    champ = next((s for s in comp if s["champion"]), comp[-1])
    dp = None if champ["metrics"]["pr_auc"] is None else _r(champ["metrics"]["pr_auc"] - first["metrics"]["pr_auc"])
    da = (None if champ["metrics"]["adversarial_recall"] is None or first["metrics"]["adversarial_recall"] is None
          else _r(champ["metrics"]["adversarial_recall"] - first["metrics"]["adversarial_recall"]))
    if len(comp) == 1:
        verdict = "baseline only"
    elif champ is first:
        verdict = "challengers rejected"
    elif (dp or 0) >= 0.002 or (da or 0) >= 0.05:
        verdict = "improved"
    elif (dp or 0) <= -0.002:
        verdict = "worse"
    else:
        verdict = "no change"
    helped = [s for s in comp if s["outcome"] == "improved"]
    latest_run = _j(RUNS / steps[-1]["run_id"] / "run.json", None) if steps[-1].get("run_id") else None
    return {"domain": domain, "smoke": "__smoke" in domain, "verdict": verdict, "pr_auc_change": dp, "attack_recall_change": da,
            "first": {k: first[k] for k in ("version_id", "metrics", "model_family", "feature_set")},
            "champion": {k: champ[k] for k in ("version_id", "metrics", "model_family", "feature_set", "run_id")},
            "n_versions": len(steps), "n_comparable": len(comp),
            "what_helped": [{"version_id": s["version_id"], "delta": s["delta"], "what_changed": s["what_changed"]} for s in helped],
            "recommendations": _recommend(domain, verdict, latest_run, comp), "steps": steps}


def all_stories() -> list[dict]:
    reg = _j(MODELS / "registry.json", {})
    return [story(k) for k in reg]


# ------------------------------------------------------------------ narration
def rule_text(s: dict) -> str:
    """Plain-words narration from the facts alone (also the fallback when no LLM is available)."""
    L = [f"{s['domain']}: {s['n_versions']} versions, {s['n_comparable']} on the current test set. Verdict: {s['verdict']}."]
    if s.get("pr_auc_change") is not None:
        L.append(f"PR-AUC went from {s['first']['metrics']['pr_auc']} (first) to {s['champion']['metrics']['pr_auc']} "
                 f"(champion), a change of {s['pr_auc_change']:+.4f}.")
    if s["what_helped"]:
        L.append("Steps that raised the score:")
        for h in s["what_helped"]:
            L.append(f"- {h['version_id']} (PR-AUC {h['delta']['pr_auc']:+} , attack recall "
                     f"{'n/a' if h['delta']['adversarial_recall'] is None else format(h['delta']['adversarial_recall'], '+')}): "
                     + ("; ".join(h["what_changed"]) or "no recorded change (retrain on same data)"))
    else:
        L.append("No step raised the score beyond the promotion gate's margin.")
    if s.get("attack_recall_change") is not None:
        L.append(f"Recall on red-team attacks changed by {s['attack_recall_change']:+.4f} between the first version and the champion.")
    if s["recommendations"]:
        L.append("What to try next:")
        L += [f"- {r}" for r in s["recommendations"]]
    return "\n".join(L)


def _numbers(text: str) -> set[str]:
    return {n.lstrip("+-").rstrip(".").lstrip("0") or "0" for n in re.findall(r"[-+]?\d[\d,]*\.?\d*", text.replace(",", ""))}


def _host() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    if host.startswith("0.0.0.0"):
        host = host.replace("0.0.0.0", "127.0.0.1")
    if not host.startswith("http"):
        host = "http://" + host
    return host.replace("//0.0.0.0", "//127.0.0.1")


def llm_status() -> dict:
    """Is Ollama reachable from the engine, which models are pulled, which one we will use."""
    host = _host()
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=4) as r:
            models = [m["name"] for m in json.loads(r.read().decode()).get("models", [])]
    except Exception as e:
        why = "Ollama is not running: open the Ollama app or run  ollama serve" if "refused" in str(e).lower() else f"{type(e).__name__}: {e}"
        return {"ok": False, "host": host, "models": [], "model": None, "error": why}
    want = os.environ.get("FS_LLM_MODEL", "qwen2.5:1.5b")
    model = want if want in models else next((m for m in models if m.startswith(want.split(":")[0])), models[0] if models else None)
    return {"ok": True, "host": host, "models": models, "model": model,
            "error": None if model else "Ollama runs but no model is pulled: run  ollama pull qwen2.5:1.5b"}


def _ollama(prompt: str, timeout: float = 180.0) -> tuple[str | None, str | None]:
    st = llm_status()
    if not st["ok"] or not st["model"]:
        return None, st["error"]
    host, model = st["host"], st["model"]
    try:
        req = urllib.request.Request(host + "/api/generate", data=json.dumps(
            {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.1, "num_predict": 700}}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode()).get("response", "").strip(), model
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def explain(domain: str, refresh: bool = False) -> dict:
    s = story(domain)
    facts = {k: s[k] for k in ("domain", "verdict", "pr_auc_change", "attack_recall_change", "first", "champion",
                                "what_helped", "recommendations")}
    facts["not_helped"] = [{"version_id": x["version_id"], "outcome": x["outcome"], "what_changed": x["what_changed"]}
                           for x in s["steps"] if x["comparable"] and x["outcome"] in ("worse", "no meaningful change")][-6:]
    fj = json.dumps(facts, sort_keys=True, default=str)
    key = hashlib.sha1(fj.encode()).hexdigest()[:12]
    EXPL.mkdir(parents=True, exist_ok=True)
    cache = EXPL / f"{domain}.json"
    c = _j(cache, None)
    if c and c.get("facts_hash") == key and not refresh:
        return c
    base = rule_text(s)
    prompt = ("You explain how a fraud-detection model was improved. Use ONLY the facts in the JSON below. "
              "Do not invent numbers, causes or steps. Do not give fraud probabilities. Quote numbers exactly as written. "
              "Write three short sections with these headings: 'What raised accuracy', 'What did not help', 'What to try next'. "
              "Under each heading use short bullet points that name the version id.\n\nFACTS:\n" + fj)
    text, model = _ollama(prompt)
    out = {"domain": domain, "facts_hash": key, "rule_text": base, "facts": facts}
    if text:
        allowed = _numbers(fj) | _numbers(base) | {"1", "2", "3"}
        bad = sorted(n for n in _numbers(text) if n not in allowed)
        if bad:
            out.update(source="rules", llm_rejected=f"the model wrote numbers that are not in the facts ({', '.join(bad[:6])}); "
                                                    "its answer was discarded", text=base, model=model)
        else:
            out.update(source="llm", text=text, model=model)
    else:
        out.update(source="rules", text=base, llm_unavailable=model)
    cache.write_text(json.dumps(out, default=str), encoding="utf-8")
    return out
