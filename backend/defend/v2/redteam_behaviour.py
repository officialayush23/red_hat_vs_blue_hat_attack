"""
FraudShield v2 -- behaviour red team: customer histories with attacks inside them.

Why: the v1 cases in Supabase for transaction_fraud, account_takeover, synthetic_identity
and mule_network are fraud rows only, for 21 customers, with no timestamps beyond the hour
and no device / location / beneficiary fields. Their mutation_params say "device: new",
"location: new", "beneficiary_change: true", but nothing a detector can read carries that,
and there is no normal history to drift FROM. So those attacks could not be caught as
designed by any model. This generator fixes the data, not the model.

What it writes (data/generated/behaviour_v2/):
  transactions.parquet  one row per event, raw fields only (no engineered features, no hints):
      ts, customer_id (the paying account), beneficiary_id (the receiving account or merchant),
      amount, txn_type, channel, country, city, device_id, merchant_category, is_fraud,
      family, cell, held_out_cell, scenario_id
  customers.parquet     baseline of every customer (seeded from Supabase synthetic_customers
                        when reachable, then extended with sampled customers)
  manifest.json         cells, held-out cells, counts, seed

Population: N customers with 90 days of legitimate activity drawn from their own baseline
(normal amount range, login-hour range, channels, countries, trusted beneficiaries, monthly
transfer count, devices), INCLUDING their legitimate "occasional" behaviour (travel country,
odd hour, a big purchase), so drift is not trivially fraud.

Attack families and their mutation cells (the same dimensions as the v1 split policy):
  transaction_fraud   amount {low,mid,high} x velocity {low,moderate,high}
                      x time_of_day {business_hours,normal,off_hours} x merchant_category {mismatch,new}
                      -> stolen-card spends on the victim's account, attacker device
  account_takeover    velocity {gradual_ramp,high} x location {new,trusted}
                      -> new device logs in, adds a new beneficiary, drains to it
  synthetic_identity  behavior_pattern {gradual_ramp_relationship_building, normal_then_abnormal}
                      -> a NEW account with a thin history that builds trust, then busts out
  mule_network        hop_count {2_3,4_plus} x timing_gaps {short,long_irregular} x shared_device {yes,no}
                      -> victims pay mule accounts that forward the money along a chain
Held-out cells (never in train or validation, only in the test period) are listed in
HELD_OUT and in the manifest.

Time split used by the detector: days 0-59 train, 60-74 validation, 75-89 test. Attacks
from training cells occur in every period; held-out cells only in days 75-89.

  python backend/defend/v2/redteam_behaviour.py                 # 3,000 customers
  python backend/defend/v2/redteam_behaviour.py --customers 800 --attacks-per-cell 15
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402
from tracker import Run  # noqa: E402

OUT = REPO_ROOT / "data" / "generated" / "behaviour_v2"
DAY = 86400.0
DAYS = 90
TRAIN_END, VAL_END = 60, 75

CELLS = {
    "transaction_fraud": {"amount": ["low", "mid", "high"], "velocity": ["low", "moderate", "high"],
                          "time_of_day": ["business_hours", "normal", "off_hours"], "merchant_category": ["mismatch", "new"]},
    "account_takeover": {"velocity": ["gradual_ramp", "high"], "location": ["new", "trusted"]},
    "synthetic_identity": {"behavior_pattern": ["gradual_ramp_relationship_building", "normal_then_abnormal"]},
    "mule_network": {"hop_count": ["2_3", "4_plus"], "timing_gaps": ["short", "long_irregular"], "shared_device": ["yes", "no"]},
}
# one or more harder cells per family are held out (only in the test period)
HELD_OUT = {
    "transaction_fraud": ["amount=low|merchant_category=mismatch|time_of_day=business_hours|velocity=low",
                          "amount=mid|merchant_category=new|time_of_day=normal|velocity=low"],
    "account_takeover": ["location=trusted|velocity=gradual_ramp"],
    "synthetic_identity": ["behavior_pattern=normal_then_abnormal"],
    "mule_network": ["hop_count=4_plus|shared_device=no|timing_gaps=long_irregular"],
}
MCC = ["grocery", "fuel", "restaurant", "pharmacy", "electronics", "travel", "utilities", "clothing", "entertainment", "education"]
RISKY_MCC = ["jewellery", "gift_cards", "crypto_exchange", "money_transfer", "gaming"]
CITIES = {"IN": ["Pune", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Chennai", "Kolkata", "Jaipur"],
          "US": ["New York", "San Jose"], "AE": ["Dubai"], "GB": ["London"], "SG": ["Singapore"],
          "NG": ["Lagos"], "RU": ["Moscow"], "VN": ["Hanoi"]}


def cell_key(params: dict) -> str:
    return "|".join(f"{k}={params[k]}" for k in sorted(params))


def all_cells(family: str):
    dims = CELLS[family]
    keys = sorted(dims)
    for combo in itertools.product(*[dims[k] for k in keys]):
        yield dict(zip(keys, combo))


# ------------------------------------------------------------------ customers
def seed_customers() -> list[dict]:
    """Baselines from Supabase synthetic_customers when reachable (read-only)."""
    try:
        import supabase_data as sb
        rows = sb.rest("synthetic_customers", {"select": "id,device_history,account_age_days,metadata"})
    except Exception as e:
        print(f"   (Supabase customers not used: {e})")
        return []
    out = []
    for r in rows:
        b = (r.get("metadata") or {}).get("behavior_baseline") or {}
        if not b:
            continue
        out.append({"customer_id": r["id"], "account_age_days": r.get("account_age_days") or 365,
                    "devices": [d.get("device", "phone") for d in (r.get("device_history") or [])] or ["phone"],
                    "trusted_beneficiaries": (r.get("metadata") or {}).get("trusted_beneficiaries") or [],
                    **{k: b.get(k) for k in ("normal_amount_range", "occasional_amount_range", "normal_login_hour_range",
                                             "occasional_login_hours", "normal_countries", "occasional_countries",
                                             "normal_channels", "occasional_channels", "normal_monthly_transfer_count",
                                             "normal_beneficiary_count")}, "source": "supabase"})
    return out


def sample_customer(i: int, rng) -> dict:
    lo = float(np.exp(rng.normal(7.0, 0.8)))
    hi = lo * rng.uniform(2.5, 6)
    start = int(rng.integers(6, 11))
    return {"customer_id": f"CUSTV2-{i:06d}", "account_age_days": int(rng.integers(120, 3000)),
            "devices": [f"dev_{i}_{k}" for k in range(int(rng.integers(1, 3)))],
            "trusted_beneficiaries": [], "normal_amount_range": [round(lo, 2), round(hi, 2)],
            "occasional_amount_range": [round(hi, 2), round(hi * rng.uniform(3, 6), 2)],
            "normal_login_hour_range": [start, int(min(23, start + rng.integers(8, 14)))],
            "occasional_login_hours": [int(rng.integers(0, 6))], "normal_countries": ["IN"],
            "occasional_countries": [str(rng.choice(["US", "AE", "GB", "SG"]))],
            "normal_channels": list(rng.choice(["mobile_app", "netbanking", "upi", "card"], size=2, replace=False)),
            "occasional_channels": ["branch"], "normal_monthly_transfer_count": int(rng.integers(2, 12)),
            "normal_beneficiary_count": int(rng.integers(2, 8)), "source": "sampled"}


def normalise(c: dict, i: int, rng) -> dict:
    d = sample_customer(i, rng)
    for k, v in c.items():
        if v not in (None, [], ""):
            d[k] = v
    d["devices"] = [f"{c['customer_id']}::{x}" for x in d["devices"]]          # device ids unique per customer
    d["home_city"] = str(rng.choice(CITIES["IN"]))
    d["merchants"] = list(rng.choice(MCC, size=4, replace=False))
    nb = max(2, int(d.get("normal_beneficiary_count") or 4))
    d["beneficiaries"] = list(d.get("trusted_beneficiaries") or []) + [f"BEN-{d['customer_id']}-{k}" for k in range(nb)]
    return d


# ------------------------------------------------------------------ legitimate activity
def legit_events(c: dict, rng, day_from=0, day_to=DAYS) -> list[dict]:
    ev = []
    lo, hi = c["normal_amount_range"]
    olo, ohi = c["occasional_amount_range"]
    h0, h1 = c["normal_login_hour_range"]
    if c.get("joined_day"):
        day_from = max(day_from, c["joined_day"])
    days = max(1, day_to - day_from)
    # payments to merchants: ~0.6-2 per day
    n_pay = rng.poisson(rng.uniform(0.6, 2.0) * days)
    # transfers to beneficiaries: monthly count
    n_tr = rng.poisson(c["normal_monthly_transfer_count"] * days / 30)
    # legitimate change, so "new" is not the same as "fraud": ~15% of customers get a new phone
    # during the 90 days, people pay new payees, buy gift cards, travel, make one big purchase
    devices = list(c["devices"])
    switch_day = rng.uniform(day_from, day_to) if rng.random() < 0.15 else None
    new_dev = f"{c['customer_id']}::newphone"
    for kind, n in (("payment", n_pay), ("transfer", n_tr)):
        for _ in range(int(n)):
            occasional = rng.random() < 0.04
            day = rng.uniform(day_from, day_to)
            hour = (rng.choice(c["occasional_login_hours"]) + rng.random()) if (occasional and rng.random() < 0.5) else rng.uniform(h0, h1 + 1)
            if kind == "payment":
                amt = rng.uniform(lo * 0.05, lo * 0.8) if not occasional else rng.uniform(lo, hi)
                r = rng.random()
                pool = c["merchants"] if r > 0.08 else (RISKY_MCC if r < 0.03 else [m for m in MCC if m not in c["merchants"]])
                ben = f"M-{rng.choice(pool)}-{rng.integers(0, 30)}"
                mcc = ben.split("-")[1]
            else:
                amt = rng.uniform(lo, hi) if not occasional else rng.uniform(olo, ohi)
                ben = str(rng.choice(c["beneficiaries"])) if rng.random() > 0.08 else f"NEWPAYEE-{c['customer_id']}-{rng.integers(0, 10**6)}"
                mcc = "p2p"
            r = rng.random()
            country = (str(rng.choice(c["occasional_countries"])) if (occasional and r < 0.3)
                       else str(rng.choice(["AE", "SG", "GB", "VN", "NG"])) if r < 0.004 else "IN")
            ch = str(rng.choice(c["normal_channels"] if not occasional else c["normal_channels"] + c["occasional_channels"]))
            if kind == "transfer" and ch == "card":
                ch = "netbanking"
            ev.append({"ts": (np.floor(day) + hour / 24.0) * DAY, "customer_id": c["customer_id"], "beneficiary_id": ben,
                       "amount": round(float(amt), 2), "txn_type": kind, "channel": ch,
                       "country": country, "city": c["home_city"] if country == "IN" else str(rng.choice(CITIES.get(country, ["Abroad"]))),
                       "device_id": "CARD" if ch == "card" else (new_dev if (switch_day is not None and day >= switch_day) else str(rng.choice(devices))),
                       "merchant_category": mcc, "is_fraud": 0, "family": "legit", "cell": "", "held_out_cell": False, "scenario_id": ""})
    return ev


def _attack_day(held: bool, rng, train_only: bool = False) -> float:
    if held:
        return rng.uniform(TRAIN_END + (VAL_END - TRAIN_END), DAYS - 2)          # test period only
    if train_only:
        return rng.uniform(5, TRAIN_END - 3)                                    # adaptive extra rounds: training period only
    return rng.uniform(5, DAYS - 2)


# ------------------------------------------------------------------ attacks
def attack_transaction_fraud(c, p, held, sid, rng, ev_lvl=0.0, train_only=False):
    """ev_lvl 0..1: how hard the attacker tries to look like the customer (the adaptive loop raises it)."""
    lo, hi = c["normal_amount_range"]
    n = {"low": rng.integers(1, 3), "moderate": rng.integers(3, 7), "high": rng.integers(8, 20)}[p["velocity"]]
    gap = {"low": 6 * 3600, "moderate": 1800, "high": 120}[p["velocity"]]
    amt = {"low": (lo * 0.05, lo * 0.5), "mid": (lo, hi), "high": (hi * 1.5, hi * 5)}[p["amount"]]
    hours = {"business_hours": (10, 17), "normal": tuple(c["normal_login_hour_range"]), "off_hours": (1, 5)}[p["time_of_day"]]
    start = (np.floor(_attack_day(held, rng, train_only)) + rng.uniform(*hours) / 24) * DAY
    att_dev = f"ATT-{sid}"
    ev = []
    gap = gap * (1 + 4 * ev_lvl)                                      # slower
    amt = (amt[0] * (1 - ev_lvl) + lo * 0.2 * ev_lvl, amt[1] * (1 - ev_lvl) + hi * ev_lvl)   # closer to the usual range
    for k in range(int(n)):
        if rng.random() < 0.6 * ev_lvl:                               # shops where the customer shops
            mcc = str(rng.choice(c["merchants"]))
        else:
            mcc = str(rng.choice(RISKY_MCC)) if p["merchant_category"] == "mismatch" else str(rng.choice([m for m in MCC if m not in c["merchants"]]))
        ev.append({"ts": start + k * gap * rng.uniform(0.6, 1.4), "customer_id": c["customer_id"],
                   "beneficiary_id": f"M-{mcc}-X{rng.integers(0, 500)}", "amount": round(float(rng.uniform(*amt)), 2),
                   "txn_type": "payment", "channel": "card", "country": "IN" if rng.random() < 0.6 + 0.4 * ev_lvl else str(rng.choice(["NG", "VN", "RU"])),
                   "city": str(rng.choice(CITIES["IN"])), "device_id": "CARD", "merchant_category": mcc})
    del att_dev
    return ev


def attack_account_takeover(c, p, held, sid, rng, ev_lvl=0.0, train_only=False):
    lo, hi = c["normal_amount_range"]
    olo, ohi = c["occasional_amount_range"]
    day = np.floor(_attack_day(held, rng, train_only))
    p_own_device = (0.5 + 0.5 * ev_lvl) if p["location"] == "trusted" else 0.3 * ev_lvl    # remote access / SIM swap
    dev = str(rng.choice(c["devices"])) if rng.random() < p_own_device else f"ATT-{sid}"
    country = "IN" if p["location"] == "trusted" else str(rng.choice(["NG", "RU", "VN", "AE"]))
    city = c["home_city"] if p["location"] == "trusted" else str(rng.choice(CITIES.get(country, ["Abroad"])))
    mule = f"MULEBEN-{sid}"
    ev = []
    if p["velocity"] == "high":
        t = (day + rng.uniform(0, 24) / 24) * DAY
        for k in range(int(rng.integers(3, 7))):
            ev.append(dict(ts=t + k * rng.uniform(60, 600), amount=round(float(rng.uniform(hi, ohi * 1.2)), 2)))
    else:                                   # gradual ramp over several days, inside normal hours
        h0, h1 = c["normal_login_hour_range"]
        top = ohi * (1 - 0.6 * ev_lvl) + hi * 0.6 * ev_lvl            # a patient attacker stays nearer the usual amounts
        amts = np.geomspace(lo * 0.5, max(top, lo), int(rng.integers(5, 9) + round(6 * ev_lvl)))
        for k, a in enumerate(amts):
            ev.append(dict(ts=(day + k * rng.uniform(0.7, 1.5) + rng.uniform(h0, h1) / 24) * DAY, amount=round(float(a), 2)))
    for e in ev:
        e.update(customer_id=c["customer_id"], beneficiary_id=mule, txn_type="transfer",
                 channel=str(rng.choice(c["normal_channels"])), country=country, city=city, device_id=dev, merchant_category="p2p")
    return ev


def attack_synthetic_identity(p, held, sid, rng, ev_lvl=0.0, train_only=False):
    """A brand-new synthetic account: thin history, builds trust, then busts out."""
    cid = f"SYN-{sid}"
    dev = f"SYNDEV-{sid}"
    open_day = rng.uniform(0, 20) if not held else rng.uniform(TRAIN_END - 10, TRAIN_END + 5)
    bust_day = _attack_day(held, rng) if held else min((TRAIN_END - 3) if train_only else (DAYS - 2), open_day + rng.uniform(20, 60))
    ev = []
    n_build = int(rng.integers(6, 20) + round(20 * ev_lvl))
    for k in range(n_build):
        day = open_day + (bust_day - open_day) * (k + 1) / (n_build + 1)
        if p["behavior_pattern"] == "gradual_ramp_relationship_building":
            amt = 200 * (1.35 ** k)
        else:
            amt = rng.uniform(300, 1500)                             # looks normal ...
        ev.append({"ts": (np.floor(day) + rng.uniform(9, 20) / 24) * DAY, "customer_id": cid,
                   "beneficiary_id": f"M-{rng.choice(MCC)}-{rng.integers(0, 30)}", "amount": round(float(amt), 2),
                   "txn_type": "payment", "channel": "upi", "country": "IN", "city": str(rng.choice(CITIES["IN"])),
                   "device_id": dev, "merchant_category": None, "_build": True})
    t = (np.floor(bust_day) + rng.uniform(0, 24) / 24) * DAY       # ... then the bust-out
    for k in range(int(rng.integers(3, 8))):
        mcc = str(rng.choice(RISKY_MCC))
        ev.append({"ts": t + k * rng.uniform(300, 3600), "customer_id": cid, "beneficiary_id": f"M-{mcc}-B{rng.integers(0, 50)}",
                   "amount": round(float(rng.uniform(15000, 90000) * (1 - 0.7 * ev_lvl)), 2), "txn_type": "payment", "channel": "card",
                   "country": "IN", "city": str(rng.choice(CITIES["IN"])), "device_id": dev, "merchant_category": mcc})
    for e in ev:
        if e.get("merchant_category") is None:
            e["merchant_category"] = e["beneficiary_id"].split("-")[1]
    return ev


def attack_mule_network(victims, p, held, sid, rng, shared_dev_pool, ev_lvl=0.0, train_only=False):
    hops = int(rng.integers(2, 4)) if p["hop_count"] == "2_3" else int(rng.integers(4, 7))
    mules = [f"MULE-{sid}-{k}" for k in range(hops + 1)]
    dev_of = {m: (shared_dev_pool if p["shared_device"] == "yes" else f"MDEV-{sid}-{k}") for k, m in enumerate(mules)}
    t = (np.floor(_attack_day(held, rng, train_only)) + rng.uniform(0, 24) / 24) * DAY
    ev = []
    total = 0.0
    for v in victims:                                                 # victims pay the first mule (distributed beneficiaries)
        a = round(float(rng.uniform(5000, 60000)), 2)
        total += a
        ev.append({"ts": t + rng.uniform(0, 3600), "customer_id": v["customer_id"], "beneficiary_id": mules[0], "amount": a,
                   "txn_type": "transfer", "channel": str(rng.choice(v["normal_channels"])), "country": "IN",
                   "city": v["home_city"], "device_id": str(rng.choice(v["devices"])), "merchant_category": "p2p",
                   "_victim_leg": True})
    t_hop = t + 3600
    amt = total
    for k in range(hops):
        gap = (rng.uniform(120, 1800) if p["timing_gaps"] == "short" else rng.uniform(6 * 3600, 3 * DAY)) * (1 + 2 * ev_lvl)
        t_hop += gap
        amt *= rng.uniform(0.92, 0.99)                                # each hop keeps a cut
        ev.append({"ts": t_hop, "customer_id": mules[k], "beneficiary_id": mules[k + 1], "amount": round(float(amt), 2),
                   "txn_type": "transfer", "channel": "upi", "country": "IN", "city": str(rng.choice(CITIES["IN"])),
                   "device_id": dev_of[mules[k]], "merchant_category": "p2p"})
    ev.append({"ts": t_hop + rng.uniform(600, 7200), "customer_id": mules[-1], "beneficiary_id": f"CASHOUT-{sid}",
               "amount": round(float(amt * rng.uniform(0.95, 1.0)), 2), "txn_type": "cash_out", "channel": "atm", "country": "IN",
               "city": str(rng.choice(CITIES["IN"])), "device_id": dev_of[mules[-1]], "merchant_category": "cash"})
    # camouflage: mules also have a little ordinary history in the weeks before
    for m in mules:
        for _ in range(int(rng.integers(0, 6) + round(15 * ev_lvl))):          # more camouflage history
            d = rng.uniform(max(0, t / DAY - 30), max(1, t / DAY - 1))
            ev.append({"ts": (np.floor(d) + rng.uniform(9, 21) / 24) * DAY, "customer_id": m,
                       "beneficiary_id": f"M-{rng.choice(MCC)}-{rng.integers(0, 30)}", "amount": round(float(rng.uniform(100, 2000)), 2),
                       "txn_type": "payment", "channel": "upi", "country": "IN", "city": str(rng.choice(CITIES["IN"])),
                       "device_id": dev_of[m], "merchant_category": None, "_camouflage": True})
    for e in ev:
        if e.get("merchant_category") is None:
            e["merchant_category"] = e["beneficiary_id"].split("-")[1]
    return ev


# ------------------------------------------------------------------ scenarios
def make_scenario(fam, p, key, held, scen, rs, customers, ev_lvl, train_only):
    if fam == "transaction_fraud":
        ev = attack_transaction_fraud(customers[rs.integers(len(customers))], p, held, scen, rs, ev_lvl, train_only)
    elif fam == "account_takeover":
        ev = attack_account_takeover(customers[rs.integers(len(customers))], p, held, scen, rs, ev_lvl, train_only)
    elif fam == "synthetic_identity":
        ev = attack_synthetic_identity(p, held, scen, rs, ev_lvl, train_only)
    else:
        victims = [customers[j] for j in rs.choice(len(customers), int(rs.integers(2, 6)), replace=False)]
        pool = f"SHAREDDEV-{scen[:-1]}"                  # scenarios of one cell share a few device pools
        ev = attack_mule_network(victims, p, held, scen, rs, pool, ev_lvl, train_only)
    out = []
    for e in ev:
        lab = 0 if (e.pop("_build", False) or e.pop("_camouflage", False)) else 1
        victim_leg = e.pop("_victim_leg", False)
        # victim legs of a mule scheme are authorised by the victim (APP fraud): labelled fraud,
        # because the payee is a mule -- the detector must see it from the receiver side
        e.update(is_fraud=lab, family=fam, cell=key, held_out_cell=held, scenario_id=scen, victim_leg=bool(victim_leg),
                 evasion=float(ev_lvl))
        out.append(e)
    return out


# ------------------------------------------------------------------ main
def generate(args, run):
    rng = np.random.default_rng(args.seed)
    seeds = seed_customers() if not args.no_supabase else []
    customers = [normalise(c, i, rng) for i, c in enumerate(seeds)]
    customers += [normalise(sample_customer(len(customers) + i, rng), len(customers) + i, rng)
                  for i in range(max(0, args.customers - len(customers)))]
    for c in customers:                       # ~12% are genuinely new accounts that open during the 90 days
        if c.get("source") == "sampled" and rng.random() < 0.12:
            c["joined_day"] = float(rng.uniform(0, DAYS - 10))
            c["account_age_days"] = 0
    run.change(f"{len(customers):,} customers ({len(seeds)} baselines from Supabase synthetic_customers, the rest sampled "
               f"to the same shape); {DAYS} days of legitimate history each, including legitimate 'occasional' behaviour")
    rows = []
    for c in customers:
        rows += legit_events(c, rng)
    n_legit = len(rows)
    counts = {}
    for fi, fam in enumerate(CELLS):
        for ci, p in enumerate(all_cells(fam)):
            key = cell_key(p)
            held = key in HELD_OUT.get(fam, [])
            k_per = args.attacks_per_cell * (2 if fam != "transaction_fraud" else 1)
            for k in range(k_per):
                # one rng per scenario, so the base set (and its frozen test period) is identical
                # however many extra adaptive rounds are generated later
                rs = np.random.default_rng([args.seed, fi, ci, k])
                rows += make_scenario(fam, p, key, held, f"{fam[:3].upper()}-{fi}{ci:02d}{k:04d}", rs, customers, 0.0, False)
                counts[(fam, key)] = counts.get((fam, key), 0) + 1
    df = pd.DataFrame(rows)
    df["victim_leg"] = df["victim_leg"].fillna(False).astype(bool)
    df = df[df["ts"] < DAYS * DAY].sort_values("ts", kind="stable").reset_index(drop=True)
    df["event_id"] = [f"EV{i:08d}" for i in range(len(df))]
    df["day"] = (df["ts"] // DAY).astype(int)
    df["period"] = np.where(df["day"] < TRAIN_END, "train", np.where(df["day"] < VAL_END, "val", "test"))
    # the held-out guarantee, asserted rather than assumed
    bad = df[(df["held_out_cell"]) & (df["is_fraud"] == 1) & (df["period"] != "test")]
    if len(bad):
        raise AssertionError(f"{len(bad)} held-out attack rows outside the test period")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "transactions.parquet", index=False)
    pd.DataFrame(customers).astype(str).to_parquet(OUT / "customers.parquet", index=False)
    (OUT / "customers.json").write_text(json.dumps(customers, default=str))
    for old in OUT.glob("extra_round_*.parquet"):        # extra rounds belong to the previous base set
        old.unlink()
    fam_counts = df[df["is_fraud"] == 1].groupby("family").size().to_dict()
    man = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": args.seed, "customers": len(customers),
           "rows": int(len(df)), "legit_rows": int((df["is_fraud"] == 0).sum()), "fraud_rows": int(df["is_fraud"].sum()),
           "fraud_rows_by_family": {k: int(v) for k, v in fam_counts.items()},
           "cells": {f: [cell_key(p) for p in all_cells(f)] for f in CELLS}, "held_out": HELD_OUT,
           "split_days": {"train": [0, TRAIN_END - 1], "val": [TRAIN_END, VAL_END - 1], "test": [VAL_END, DAYS - 1]},
           "scenarios_per_cell": {f"{f}|{k}": n for (f, k), n in counts.items()}, "run_id": run.id}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))
    run.data_source(kind="synthetic", name="behaviour red team v2", rows=int(len(df)), fraud_rows=int(df["is_fraud"].sum()),
                    fingerprint=f"behaviour_v2:seed{args.seed}:{len(df)}")
    for per in ("train", "val", "test"):
        d = df[df["period"] == per]
        run.split(per, int(len(d)), int(d["is_fraud"].sum()))
    run.samples("events", df.sample(min(80, len(df)), random_state=1).to_dict("records"))
    try:
        from episodes import write_episodes                # unscored chains: what the red team generated
        write_episodes(run, df, max_per_cell=3, n_legit_customers=6)
    except Exception as e:
        run.data_note(f"episodes not written: {e}")
    run.metrics(rows=int(len(df)), fraud_rows=int(df["is_fraud"].sum()), n_cells=sum(len(list(all_cells(f))) for f in CELLS),
                n_held_out_cells=sum(len(v) for v in HELD_OUT.values()))
    run.change(f"{sum(counts.values()):,} attack scenarios over {len(counts)} cells in 4 families; held-out cells: "
               + "; ".join(f"{f}: {', '.join(v)}" for f, v in HELD_OUT.items()))
    print(f"wrote {OUT} -- {len(df):,} events, {int(df['is_fraud'].sum()):,} fraud ({n_legit:,} legit before trimming)")
    print(json.dumps(man["fraud_rows_by_family"]))


def extra_round(args, run):
    """Adaptive round: more scenarios for the cells in --plan, at a higher evasion level,
    placed in the TRAINING period only. The base set (and its test period) is untouched."""
    plan = json.loads(Path(args.plan).read_text())
    customers = json.loads((OUT / "customers.json").read_text())
    rows, n_scen = [], 0
    fam_idx = {f: i for i, f in enumerate(CELLS)}
    for item in plan["cells"]:
        fam, key = item["family"], item["cell"]
        if key in HELD_OUT.get(fam, []):
            raise ValueError(f"refusing to generate training data for held-out cell {fam} | {key}")
        p = dict(kv.split("=", 1) for kv in key.split("|"))
        ci = [cell_key(q) for q in all_cells(fam)].index(key)
        for k in range(int(item["budget"])):
            rs = np.random.default_rng([args.seed, 1000 + args.extra_round, fam_idx[fam], ci, k])
            rows += make_scenario(fam, p, key, False, f"R{args.extra_round}-{fam[:3].upper()}-{ci:02d}{k:04d}", rs, customers,
                                  float(item["evasion"]), True)
            n_scen += 1
    df = pd.DataFrame(rows)
    df = df[df["ts"] < TRAIN_END * DAY].copy()
    df["victim_leg"] = df["victim_leg"].fillna(False).astype(bool)
    df["day"] = (df["ts"] // DAY).astype(int)
    df["period"] = "train"
    df["event_id"] = [f"R{args.extra_round}EV{i:07d}" for i in range(len(df))]
    df["extra_round"] = args.extra_round
    path = OUT / f"extra_round_{args.extra_round}.parquet"
    df.to_parquet(path, index=False)
    run.change(f"adaptive round {args.extra_round}: {n_scen} scenarios in {len(plan['cells'])} targeted cells "
               f"(evasion levels {sorted({round(c['evasion'], 2) for c in plan['cells']})}), training period only")
    run.data_source(kind="synthetic", name=f"behaviour red team round {args.extra_round}", rows=int(len(df)),
                    fraud_rows=int(df["is_fraud"].sum()), fingerprint=f"behaviour_v2:round{args.extra_round}:{len(df)}")
    run.set(plan=plan)
    try:
        from episodes import write_episodes
        write_episodes(run, df, max_per_cell=4, n_legit_customers=0)
    except Exception as e:
        run.data_note(f"episodes not written: {e}")
    run.metrics(rows=int(len(df)), fraud_rows=int(df["is_fraud"].sum()), scenarios=n_scen)
    print(f"wrote {path}: {len(df):,} rows, {int(df['is_fraud'].sum()):,} fraud")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=3000)
    ap.add_argument("--attacks-per-cell", type=int, default=12)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--no-supabase", action="store_true")
    ap.add_argument("--extra-round", type=int, default=None, help="adaptive mode: write extra_round_N.parquet from --plan")
    ap.add_argument("--plan", default=None)
    a = ap.parse_args()
    name = ("behaviour red team: customer histories with attacks inside" if a.extra_round is None
            else f"behaviour red team: adaptive round {a.extra_round}")
    with Run(kind="redteam", domain="behaviour", name=name, model_family=None) as run:
        run.params(**vars(a))
        if a.extra_round is None:
            generate(a, run)
        else:
            extra_round(a, run)


if __name__ == "__main__":
    main()
