"""
FraudShield v2 -- graph-pattern features for gradient-boosted trees, and behaviour-drift
features. Both are CAUSAL: a row only ever sees rows that happened before it.

1) Graph patterns (after IBM's Graph Feature Preprocessor, Blanusa et al., ICAIF 2024).
   GFP mines fan-in/fan-out, gather-scatter, scatter-gather and (temporal) cycles in
   sliding time windows and attaches the counts and account statistics to every
   transaction; GFP + XGBoost beat the GNNs it was compared with on IBM AML (minority F1
   64.8 vs 56.8 for PNA on HI-Small). This is our own numba implementation of the same
   pattern families, so it runs on Windows with no extra package:
     fan-in / fan-out (distinct counterparties) of sender and receiver in the window
     gather-scatter flags (fan-in >= 2 and fan-out >= 2 on one account)
     scatter-gather: distinct intermediaries m with  src -> m -> dst  inside the window
     temporal cycles closed by this transfer: length 2 (dst -> src) and 3 (dst -> w -> src)
     window statistics: sender outflow sum/mean/max, receiver inflow sum/mean,
     sender inflow in the window and pass-through ratio, seconds since the sender last
     received money (mules forward quickly)

2) Behaviour drift (dual timescale): each entity (account, card uid, customer) keeps a
   short EWMA and a long EWMA of its own behaviour; the features measure how far THIS
   transaction and the recent short-term regime have moved away from the long-term
   profile: amount drift, regime shift, own-history z-score, velocity change, time-gap
   ratio, hour-of-day deviation, new counterparty. Account takeover, synthetic identities
   that "ramp up" and bust-out fraud all show up as drift against the account's own past.

3) Population drift monitor: PSI of every feature and of the model score between the
   training period and later periods, logged with each run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from numba import njit
except Exception:                                           # pragma: no cover
    def njit(*a, **k):
        def wrap(f):
            return f
        return wrap(a[0]) if a and callable(a[0]) else wrap


# ------------------------------------------------------------------ CSR helpers
def _csr(keys: np.ndarray, n: int):
    """Edge indices grouped by key, ascending edge index (= time order) inside each group,
    and each edge's position inside its group."""
    order = np.argsort(keys, kind="stable")
    counts = np.bincount(keys, minlength=n)
    ptr = np.zeros(n + 1, np.int64)
    ptr[1:] = np.cumsum(counts)
    pos = np.empty(len(keys), np.int64)
    pos[order] = np.arange(len(keys)) - ptr[keys[order]]
    return ptr, order.astype(np.int64), pos


@njit(cache=True)
def _graph_kernel(src, dst, t, amt, out_ptr, out_idx, out_pos, in_ptr, in_idx, in_pos, n_nodes,
                  W, SGW, cap):
    E = len(src)
    F = 18
    res = np.zeros((E, F), np.float32)
    stamp = np.full(n_nodes, -1, np.int64)
    stamp2 = np.full(n_nodes, -1, np.int64)
    tmark = np.zeros(n_nodes, np.float64)
    for i in range(E):
        u = src[i]; v = dst[i]; ti = t[i]
        lo = ti - W
        # ---- sender u: out-edges before i in window
        p0 = out_ptr[u]; p = p0 + out_pos[i] - 1
        fo = 0; osum = 0.0; omax = 0.0; k = 0
        while p >= p0 and k < cap:
            e = out_idx[p]
            if t[e] < lo:
                break
            w = dst[e]
            if stamp[w] != 2 * i:
                stamp[w] = 2 * i; fo += 1
            osum += amt[e]
            if amt[e] > omax:
                omax = amt[e]
            p -= 1; k += 1
        n_out = k
        # ---- sender u: in-edges in window (edges before i)
        q0 = in_ptr[u]; q1 = in_ptr[u + 1]
        # find in-edges of u with index < i: binary search on in_idx (ascending edge ids)
        lo_i = q0; hi_i = q1
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if in_idx[mid] < i:
                lo_i = mid + 1
            else:
                hi_i = mid
        q = lo_i - 1
        fi = 0; isum = 0.0; last_in = -1.0; k = 0; cyc2 = 0
        while q >= q0 and k < cap:
            e = in_idx[q]
            if t[e] < lo:
                break
            w = src[e]
            if last_in < 0:
                last_in = t[e]
            if stamp[w] != 2 * i + 1:
                stamp[w] = 2 * i + 1; fi += 1
            isum += amt[e]
            if w == v:
                cyc2 += 1
            q -= 1; k += 1
        # ---- receiver v: in-edges before i in window
        r0 = in_ptr[v]; r = r0 + in_pos[i] - 1
        vfi = 0; vsum = 0.0; k = 0
        while r >= r0 and k < cap:
            e = in_idx[r]
            if t[e] < lo:
                break
            w = src[e]
            if stamp2[w] != 2 * i:
                stamp2[w] = 2 * i; vfi += 1
            vsum += amt[e]
            r -= 1; k += 1
        n_vin = k
        # ---- receiver v: out-edges in window (before i)
        s0 = out_ptr[v]; s1 = out_ptr[v + 1]
        lo_i = s0; hi_i = s1
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if out_idx[mid] < i:
                lo_i = mid + 1
            else:
                hi_i = mid
        s = lo_i - 1
        vfo = 0; k = 0
        # mark v's out-neighbours w (v -> w) with their earliest time, for 3-cycles
        while s >= s0 and k < cap:
            e = out_idx[s]
            if t[e] < lo:
                break
            w = dst[e]
            if stamp2[w] != 2 * i + 1:
                stamp2[w] = 2 * i + 1; vfo += 1; tmark[w] = t[e]
            elif t[e] < tmark[w]:
                tmark[w] = t[e]
            s -= 1; k += 1
        # 3-cycles v -> w -> u -> v(this edge): in-edges of u from a marked w after v->w
        cyc3 = 0
        q = lo_i  # reuse: scan u's in-edges again
        q = q0
        lo_q = q0; hi_q = q1
        while lo_q < hi_q:
            mid = (lo_q + hi_q) // 2
            if in_idx[mid] < i:
                lo_q = mid + 1
            else:
                hi_q = mid
        q = lo_q - 1; k = 0
        while q >= q0 and k < cap:
            e = in_idx[q]
            if t[e] < lo:
                break
            w = src[e]
            if w != v and stamp2[w] == 2 * i + 1 and tmark[w] <= t[e]:
                cyc3 += 1
                stamp2[w] = -2          # count each w once
            q -= 1; k += 1
        # ---- scatter-gather: intermediaries m with u -> m (in SGW) and m -> v after it
        p = p0 + out_pos[i] - 1; k = 0; sg = 0
        while p >= p0 and k < cap:
            e = out_idx[p]
            if t[e] < ti - SGW:
                break
            m = dst[e]
            if m != v:
                tmark[m] = t[e]
                stamp[m] = -3 - i   # unique tag for this edge
            p -= 1; k += 1
        r = r0 + in_pos[i] - 1; k = 0
        while r >= r0 and k < cap:
            e = in_idx[r]
            if t[e] < ti - SGW:
                break
            m = src[e]
            if stamp[m] == -3 - i and tmark[m] <= t[e]:
                sg += 1
                stamp[m] = -1
            r -= 1; k += 1
        res[i, 0] = fo; res[i, 1] = fi; res[i, 2] = vfi; res[i, 3] = vfo
        res[i, 4] = 1.0 if (fi >= 2 and fo >= 2) else 0.0
        res[i, 5] = 1.0 if (vfi >= 2 and vfo >= 2) else 0.0
        res[i, 6] = sg; res[i, 7] = cyc2; res[i, 8] = cyc3
        res[i, 9] = osum; res[i, 10] = osum / n_out if n_out else 0.0; res[i, 11] = omax
        res[i, 12] = vsum; res[i, 13] = vsum / n_vin if n_vin else 0.0
        res[i, 14] = isum
        res[i, 15] = amt[i] / isum if isum > 0 else -1.0
        res[i, 16] = (ti - last_in) if last_in >= 0 else -1.0
        res[i, 17] = amt[i] / (osum / n_out) if n_out and osum > 0 else -1.0
    return res


GRAPH_COLS = ["g_src_fanout_w", "g_src_fanin_w", "g_dst_fanin_w", "g_dst_fanout_w", "g_src_gather_scatter",
              "g_dst_gather_scatter", "g_scatter_gather_paths", "g_cycle2", "g_cycle3", "g_src_out_sum_w",
              "g_src_out_mean_w", "g_src_out_max_w", "g_dst_in_sum_w", "g_dst_in_mean_w", "g_src_in_sum_w",
              "g_passthrough_ratio", "g_secs_since_src_received", "g_amt_over_src_out_mean_w"]


def graph_pattern_features(src, dst, t, amt, window_s: float = 86400.0, sg_window_s: float = 6 * 3600.0,
                           cap: int = 2000) -> pd.DataFrame:
    """src/dst: integer account codes; t: seconds (or any monotone time unit); rows MUST be
    sorted by time. Returns one row of pattern features per transaction."""
    src = np.asarray(src, np.int64); dst = np.asarray(dst, np.int64)
    t = np.asarray(t, np.float64); amt = np.asarray(amt, np.float64)
    if len(t) > 1 and np.any(np.diff(t) < 0):
        raise ValueError("graph_pattern_features: rows must be sorted by time")
    n = int(max(src.max(initial=0), dst.max(initial=0)) + 1)
    out_ptr, out_idx, out_pos = _csr(src, n)
    in_ptr, in_idx, in_pos = _csr(dst, n)
    res = _graph_kernel(src, dst, t, amt, out_ptr, out_idx, out_pos, in_ptr, in_idx, in_pos, n,
                        float(window_s), float(sg_window_s), int(cap))
    df = pd.DataFrame(res, columns=GRAPH_COLS)
    for c in ("g_src_out_sum_w", "g_src_out_mean_w", "g_src_out_max_w", "g_dst_in_sum_w", "g_dst_in_mean_w", "g_src_in_sum_w"):
        df[c] = np.log1p(df[c]).astype(np.float32)
    df.loc[df["g_passthrough_ratio"] < 0, "g_passthrough_ratio"] = np.nan
    df.loc[df["g_secs_since_src_received"] < 0, "g_secs_since_src_received"] = np.nan
    df.loc[df["g_amt_over_src_out_mean_w"] < 0, "g_amt_over_src_out_mean_w"] = np.nan
    return df


# ------------------------------------------------------------------ behaviour drift
@njit(cache=True)
def _drift_kernel(key, t, la, hour, n_keys, a_s, a_l):
    E = len(key)
    out = np.full((E, 8), np.nan, np.float32)
    ms = np.zeros(n_keys); ml = np.zeros(n_keys); vl = np.zeros(n_keys)
    gs = np.zeros(n_keys); gl = np.zeros(n_keys)
    hc = np.zeros(n_keys); hsn = np.zeros(n_keys)
    cnt = np.zeros(n_keys, np.int64); last = np.zeros(n_keys)
    for i in range(E):
        k = key[i]
        c = cnt[k]
        ang = 2.0 * np.pi * hour[i] / 24.0
        if c > 0:
            gap = np.log1p(max(t[i] - last[k], 0.0))
            out[i, 0] = la[i] - ml[k]                                   # amount vs long-term profile
            out[i, 1] = ms[k] - ml[k]                                   # short-term regime vs long-term
            sd = np.sqrt(vl[k]) if vl[k] > 1e-9 else np.nan
            out[i, 2] = (la[i] - ml[k]) / sd if sd == sd else np.nan    # own-history z-score
            out[i, 3] = gap
            out[i, 4] = gap - gl[k] if c > 1 else np.nan                # faster / slower than usual
            out[i, 5] = (gs[k] - gl[k]) if c > 2 else np.nan            # velocity regime shift
            r = np.sqrt(hc[k] ** 2 + hsn[k] ** 2)
            if r > 1e-9:
                out[i, 6] = 1.0 - (np.cos(ang) * hc[k] + np.sin(ang) * hsn[k]) / r   # off the usual hours
            out[i, 7] = c
            # update gap EWMAs
            if c == 1:
                gs[k] = gap; gl[k] = gap
            else:
                gs[k] = (1 - a_s) * gs[k] + a_s * gap
                gl[k] = (1 - a_l) * gl[k] + a_l * gap
        else:
            out[i, 7] = 0
        # update amount EWMAs (after the features were read: causal)
        if c == 0:
            ms[k] = la[i]; ml[k] = la[i]; vl[k] = 0.0
            hc[k] = np.cos(ang); hsn[k] = np.sin(ang)
        else:
            d = la[i] - ml[k]
            ms[k] = (1 - a_s) * ms[k] + a_s * la[i]
            ml[k] = ml[k] + a_l * d
            vl[k] = (1 - a_l) * (vl[k] + a_l * d * d)
            hc[k] = (1 - a_l) * hc[k] + a_l * np.cos(ang)
            hsn[k] = (1 - a_l) * hsn[k] + a_l * np.sin(ang)
        cnt[k] = c + 1
        last[k] = t[i]
    return out


DRIFT_COLS = ["amount_drift", "regime_shift", "own_amount_z", "log_gap", "gap_vs_usual", "velocity_shift",
              "hour_deviation", "n_prior"]


def behaviour_drift_features(key, t, amount, hour=None, counterparty=None, prefix="d_",
                             short_alpha: float = 0.5, long_alpha: float = 0.05) -> pd.DataFrame:
    """Dual-timescale behaviour drift per entity. Rows MUST be sorted by time.
    short_alpha 0.5 ~ the last 2 events; long_alpha 0.05 ~ the last 20 events."""
    codes, _ = pd.factorize(pd.Series(key))
    t = np.asarray(t, np.float64)
    la = np.log1p(np.maximum(np.asarray(amount, np.float64), 0))
    hr = np.asarray(hour, np.float64) if hour is not None else ((t // 3600) % 24)
    res = _drift_kernel(codes.astype(np.int64), t, la, hr, int(codes.max() + 1) if len(codes) else 1,
                        float(short_alpha), float(long_alpha))
    df = pd.DataFrame(res, columns=[prefix + c for c in DRIFT_COLS])
    if counterparty is not None:
        pair = pd.DataFrame({"k": codes, "c": pd.Series(counterparty).to_numpy()})
        df[prefix + "new_counterparty"] = (~pair.duplicated()).astype(np.float32).to_numpy()
        df.loc[df[prefix + "n_prior"] == 0, prefix + "new_counterparty"] = np.nan
    return df


# ------------------------------------------------------------------ population drift
def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index; < 0.1 stable, 0.1-0.25 moderate, > 0.25 major shift."""
    e = np.asarray(expected, np.float64); a = np.asarray(actual, np.float64)
    e = e[np.isfinite(e)]; a = a[np.isfinite(a)]
    if len(e) < 50 or len(a) < 50:
        return float("nan")
    qs = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    ec = np.histogram(np.clip(e, qs[0], qs[-1]), qs)[0] / len(e)
    ac = np.histogram(np.clip(a, qs[0], qs[-1]), qs)[0] / len(a)
    ec = np.clip(ec, 1e-4, None); ac = np.clip(ac, 1e-4, None)
    return float(np.sum((ac - ec) * np.log(ac / ec)))


def drift_report(X_train: pd.DataFrame, X_later: pd.DataFrame, top: int = 15, sample: int = 200_000, seed: int = 7):
    rng = np.random.default_rng(seed)
    a = X_train.sample(min(sample, len(X_train)), random_state=seed) if len(X_train) > sample else X_train
    b = X_later.sample(min(sample, len(X_later)), random_state=seed) if len(X_later) > sample else X_later
    vals = {}
    for c in a.columns:
        try:
            vals[c] = psi(a[c].to_numpy(np.float64), b[c].to_numpy(np.float64))
        except Exception:
            continue
    s = pd.Series(vals).dropna().sort_values(ascending=False)
    del rng
    return {"n_features": int(len(s)), "n_major_shift": int((s > 0.25).sum()), "n_moderate_shift": int(((s > 0.1) & (s <= 0.25)).sum()),
            "top": [{"feature": k, "psi": round(float(v), 4)} for k, v in s.head(top).items()]}
