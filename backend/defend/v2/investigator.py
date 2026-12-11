"""
FraudShield v2 -- evidence-locked case report for one attack episode (one chain of events).

The facts are the episode's recorded steps: who paid whom, amounts, device / payee / country
novelty the detector derived, and the blue team's score per step at the run's threshold. The
local LLM (Ollama) only rewrites these facts as an analyst's case note. It does not score,
does not decide, and every number it writes must appear in the facts; otherwise its text is
discarded and the rule-based report is returned (standing rule: the LLM never invents evidence).
"""
from __future__ import annotations

import json

from improvement_story import _numbers, _ollama, RUNS

CLUES = {
    "new_device_for_customer": lambda v: "new device for this customer" if v else None,
    "new_beneficiary_for_customer": lambda v: "payee never paid before" if v else None,
    "new_country_for_customer": lambda v: "new country for this customer" if v else None,
    "device_customers_so_far": lambda v: f"device already used by {int(v)} customers" if v and v > 1 else None,
    "beneficiary_payers_so_far": lambda v: f"payee already received from {int(v)} payers" if v and v >= 3 else None,
    "d_amount_drift": lambda v: f"amount drift {v:+.1f} vs this customer's usual" if v is not None and abs(v) >= 2 else None,
    "g_passthrough_ratio": lambda v: f"pass-through ratio {v:.2f}" if v is not None and v > 0.7 else None,
}


def facts(ep: dict, threshold) -> dict:
    steps = []
    for i, s in enumerate(ep["steps"], 1):
        clues = [c for k, f in CLUES.items() if (c := f((s.get("facts") or {}).get(k)))]
        steps.append({"step": i, "hours_from_start": s["t_hours"], "from": s["customer_id"], "to": s["beneficiary_id"],
                      "amount_inr": round(s["amount"], 2), "type": s["txn_type"], "channel": s["channel"],
                      "place": s.get("city") or s["country"], "device": s["device_id"], "is_fraud_step": bool(s["is_fraud"]),
                      "detector_score": s.get("score"), "flagged": s.get("flagged"), "clues": clues})
    return {"scenario_id": ep["scenario_id"], "attack_family": ep["family"], "variant": ep["cell"],
            "variant_unseen_in_training": ep["held_out"], "threshold": None if threshold is None else round(threshold, 4), "steps": steps,
            "caught": ep.get("caught"), "fraud_steps": ep["n_fraud_steps"], "fraud_steps_flagged": ep.get("fraud_steps_flagged")}


def rule_report(F: dict) -> str:
    L = [f"Case {F['scenario_id']}: {F['attack_family'].replace('_', ' ')} ({F['variant'] or 'genuine activity'})"
         + (", a variant never seen in training." if F["variant_unseen_in_training"] else ".")]
    if F["caught"] is not None:
        L.append(f"Outcome: {F['fraud_steps_flagged']} of {F['fraud_steps']} fraud steps flagged at threshold {F['threshold']}"
                 + ("" if F["caught"] else " -- the whole chain was missed.") )
    L.append("Timeline:")
    for s in F["steps"]:
        v = "" if s["detector_score"] is None else f" | score {s['detector_score']} -> {'FLAGGED' if s['flagged'] else 'passed'}"
        L.append(f"- step {s['step']} (+{s['hours_from_start']}h): {s['from']} -> {s['to']} INR {s['amount_inr']} "
                 f"{s['type']}/{s['channel']} from {s['place']}{' [fraud]' if s['is_fraud_step'] else ''}{v}"
                 + (f"; clues: {', '.join(s['clues'])}" if s["clues"] else ""))
    missed = [s for s in F["steps"] if s["is_fraud_step"] and s["flagged"] is False]
    if missed:
        quiet = [s["step"] for s in missed if not s["clues"]]
        L.append(f"Missed fraud steps: {', '.join(str(s['step']) for s in missed)}."
                 + (f" Steps {', '.join(map(str, quiet))} carried none of the tracked clues, so the detector had no evidence to act on." if quiet else ""))
    return "\n".join(L)


def investigate(run_id: str, scenario_id: str) -> dict:
    p = RUNS / run_id / "episodes.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    ep = next((e for e in data["episodes"] if e["scenario_id"] == scenario_id), None)
    if ep is None:
        raise KeyError(scenario_id)
    F = facts(ep, data.get("threshold"))
    base = rule_report(F)
    fj = json.dumps(F, default=str)
    prompt = ("You are a fraud analyst writing a short case note. Use ONLY the facts in the JSON. Do not invent numbers, "
              "people, motives or evidence. Do not give a fraud probability or recommend punishing anyone. Copy numbers exactly. "
              "Write: 1) one-sentence summary, 2) how the chain unfolded (accounts and money flow), 3) which steps the detector "
              "flagged or missed and which clues it had, 4) what extra evidence would have caught the missed steps.\n\nFACTS:\n" + fj)
    text, model = _ollama(prompt)
    out = {"scenario_id": scenario_id, "rule_text": base, "facts": F}
    if text:
        bad = sorted(n for n in _numbers(text) if n not in (_numbers(fj) | _numbers(base) | {"1", "2", "3", "4"}))
        if bad:
            out.update(source="rules", text=base, model=model,
                       llm_rejected=f"the model wrote numbers not in the facts ({', '.join(bad[:6])}); its text was discarded")
        else:
            out.update(source="llm", text=text, model=model)
    else:
        out.update(source="rules", text=base, llm_unavailable=model)
    return out
