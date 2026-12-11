"""
FraudShield v2 -- hybrid graph transformer for transaction graphs (IBM AML, Elliptic).

Why this design (sources in docs/RESEARCH_ROADMAP_V2.md, "Pass 7"):
  * FraudGT (Lin et al., ICAIF 2024, MIT + IBM): a graph transformer whose attention is
    restricted to graph neighbours, with an edge-feature attention BIAS, a sigmoid edge
    GATE on every message and edge-representation updates; plus the directed-multigraph
    tricks of Multi-GNN (Egressy et al., AAAI 2024): reverse message passing and port
    numbers. Best published minority-class F1 on IBM AML HI-Small (76.1 vs 63.2 for
    XGBoost + graph features).
  * ST-CGNN (Shi & Tang, Scientific Reports 2026): (1) relation-specific temporal decay
    of edge influence, (2) a hard-negative contrastive regulariser, (3) an evidential
    (Dirichlet) triage head, so every score comes with an uncertainty and cases can be
    routed to auto-block vs analyst review.
  * Hybrid: late fusion of the graph model with a LightGBM on tabular + causal account
    features. The IBM AML benchmark itself found graph-feature trees beat most GNNs, so
    the honest question is whether the GNN adds anything ON TOP of the trees.

Every component can be switched off (--no-decay, --no-contrastive, --no-evidential,
--no-reverse, --no-ports) so ablations are one flag each. All runs are logged and
registered (domain "<dataset>_graph"), with the LightGBM baseline, the GNN and the
hybrid registered on the same frozen test set so the Improvement page compares them.

Tasks
  ibm_aml   edge (transaction) classification, chronological 60/20/20 split by edge time,
            the protocol of the Multi-GNN / FraudGT papers. Mini-batches are TIME WINDOWS:
            the targets are a block of consecutive edges, the graph is every edge from
            --lookback-hours before the block up to its end (no future edges; labels of
            context edges are never used). No extra dependencies (pure torch scatter ops).
  elliptic  node classification, full batch; train timesteps 1-30, val 31-34, test 35-49.

  python backend/defend/v2/train_gnn_v2.py --dataset ibm_aml
  python backend/defend/v2/train_gnn_v2.py --dataset elliptic
  python backend/defend/v2/train_gnn_v2.py --dataset ibm_aml --smoke --max-edges 600000 --epochs 3
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REPO_ROOT, epoch_seconds, causal_count, causal_sum, causal_unique_count, full_report,  # noqa: E402
                    safe_ratio, threshold_at_fpr)
from media_common import register_media  # noqa: E402
from tracker import Run  # noqa: E402

RAW = REPO_ROOT / "data" / "raw"
OUT = REPO_ROOT / "backend" / "defend" / "models" / "v2" / "graph"


def _find(folder: Path, name: str) -> Path:
    hits = sorted(folder.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {folder} (run acquire_v2.py)")
    return hits[0]


# ============================================================== data: IBM AML (edges)
def load_ibm(args):
    path = Path(args.ibm_aml) if args.ibm_aml else _find(RAW / "ibm_aml", "HI-Small_Trans.csv")
    df = pd.read_csv(path)
    df.columns = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv", "cur_recv",
                  "amt_paid", "cur_paid", "fmt", "y"]
    df["t"] = epoch_seconds(pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M"))
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    if args.max_edges and len(df) > args.max_edges:
        df = df.iloc[: args.max_edges].reset_index(drop=True)      # a time PREFIX keeps the graph intact
    acct = pd.concat([df["from_bank"].astype(str) + "_" + df["from_acct"].astype(str),
                      df["to_bank"].astype(str) + "_" + df["to_acct"].astype(str)])
    codes, uniq = pd.factorize(acct)
    n = len(df)
    df["src"], df["dst"] = codes[:n], codes[n:]
    t = df["t"].to_numpy().astype(np.float64)

    # ports (Multi-GNN): the k-th DISTINCT neighbour of a node, in order of first appearance
    first_in = df.drop_duplicates(["dst", "src"])[["dst", "src"]].copy()
    first_in["port_in"] = first_in.groupby("dst").cumcount()
    first_out = df.drop_duplicates(["src", "dst"])[["src", "dst"]].copy()
    first_out["port_out"] = first_out.groupby("src").cumcount()
    df = df.merge(first_in, on=["dst", "src"], how="left").merge(first_out, on=["src", "dst"], how="left")
    # merge keeps row order of the left frame

    amt_p, amt_r = df["amt_paid"].astype(np.float64), df["amt_recv"].astype(np.float64)
    hour = (t % 86400) / 3600.0
    dow = ((t // 86400) + 4) % 7
    fmt_codes, fmt_names = pd.factorize(df["fmt"].astype(str))
    cur_codes, _ = pd.factorize(pd.concat([df["cur_paid"], df["cur_recv"]]).astype(str))
    edge_num = np.column_stack([
        np.log1p(amt_p), np.log1p(amt_r), np.log1p(amt_r) - np.log1p(amt_p),
        (df["cur_paid"] == df["cur_recv"]).astype(float), (df["from_bank"] == df["to_bank"]).astype(float),
        (df["src"] == df["dst"]).astype(float),
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        np.log1p(df["port_in"].to_numpy()), np.log1p(df["port_out"].to_numpy()),
        (amt_p % 100 == 0).astype(float),
    ]).astype(np.float32)
    names = ["log_amt_paid", "log_amt_recv", "log_ratio", "same_currency", "same_bank", "self_loop",
             "hour_sin", "hour_cos", "dow_sin", "dow_cos", "log_port_in", "log_port_out", "round_amount"]

    # causal tabular features for the LightGBM baseline (only the past of each account)
    src, dst = df["src"].to_numpy(), df["dst"].to_numpy()
    S, Dd, A = pd.Series(src), pd.Series(dst), pd.Series(amt_p.to_numpy())
    tab = pd.DataFrame(edge_num, columns=names)
    tab["fmt"] = fmt_codes
    tab["cur_paid"] = cur_codes[:n]
    tab["cur_recv"] = cur_codes[n:]
    # Graph-pattern trees (IBM GFP-style windowed patterns) + dual-timescale behaviour drift.
    # Deliberately NO all-history counts ("how many transfers so far"): they grow with time, so
    # the test period sits outside the training range. On HI-Small (2026-12-11) src_out_n had
    # ROC-AUC 0.48 on train and 0.30 on test, and a LightGBM built on such counts scored test
    # ROC-AUC 0.49. Windowed counts and ratios are stable over time.
    from graph_features import graph_pattern_features, behaviour_drift_features
    gfe = graph_pattern_features(src, dst, t, amt_p.to_numpy())
    drift = pd.concat([behaviour_drift_features(src, t, amt_p.to_numpy(), counterparty=dst, prefix="ds_"),
                       behaviour_drift_features(dst, t, amt_p.to_numpy(), counterparty=src, prefix="dr_")], axis=1)
    drift = drift[[c for c in drift.columns if not c.endswith("n_prior")]]
    cum_mean = safe_ratio(causal_sum(S, A), causal_count(S))
    tab["amt_over_src_mean"] = safe_ratio(A.to_numpy(), cum_mean)
    tab = pd.concat([tab, gfe, drift], axis=1)

    y = df["y"].to_numpy().astype(np.int64)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    split = np.array(["train"] * i1 + ["val"] * (i2 - i1) + ["test"] * (n - i2))
    return {"kind": "edge", "n_nodes": len(uniq), "src": src, "dst": dst, "t": t, "edge_x": edge_num,
            "edge_names": names, "rel": fmt_codes.astype(np.int64), "rel_names": list(fmt_names),
            "cur": tab[["cur_paid", "cur_recv"]].to_numpy(), "y": y, "split": split, "tab": tab,
            "source": dict(kind="real", name="IBM AML HI-Small", file=str(path.relative_to(REPO_ROOT)) if REPO_ROOT in path.parents else str(path),
                           rows=int(n), fraud_rows=int(y.sum())),
            "time_range": (pd.to_datetime(t.min(), unit="s"), pd.to_datetime(t.max(), unit="s"))}


def _causal_cross_count(key_seen: np.ndarray, key_query: np.ndarray) -> np.ndarray:
    """For each row i: how many earlier rows had key_seen == key_query[i]
    (e.g. how many transfers the SENDER of row i had RECEIVED before row i)."""
    n = len(key_seen)
    counts: dict[int, int] = {}
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        out[i] = counts.get(int(key_query[i]), 0)
        k = int(key_seen[i])
        counts[k] = counts.get(k, 0) + 1
    return out


# ============================================================== data: Elliptic (nodes)
def load_elliptic(args):
    folder = RAW / "elliptic"
    feats = pd.read_csv(_find(folder, "elliptic_txs_features.csv"), header=None)
    classes = pd.read_csv(_find(folder, "elliptic_txs_classes.csv"))
    edges = pd.read_csv(_find(folder, "elliptic_txs_edgelist.csv"))
    ids = feats[0].to_numpy()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    step = feats[1].to_numpy()
    x = feats.iloc[:, 2:].to_numpy(np.float32)
    mu, sd = x[step <= 30].mean(0), x[step <= 30].std(0) + 1e-6
    x = (x - mu) / sd
    lab = classes.set_index("txId").loc[ids, "class"].astype(str).to_numpy()
    y = np.where(lab == "1", 1, np.where(lab == "2", 0, -1))
    src = pos.loc[edges.iloc[:, 0]].to_numpy()
    dst = pos.loc[edges.iloc[:, 1]].to_numpy()
    split = np.where(step <= 30, "train", np.where(step <= 34, "val", "test"))
    tab = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    return {"kind": "node", "n_nodes": len(ids), "src": src, "dst": dst, "t": step.astype(np.float64)[src],
            "node_x": x, "edge_x": np.zeros((len(src), 1), np.float32), "edge_names": ["const"],
            "rel": np.zeros(len(src), np.int64), "rel_names": ["tx"], "y": y, "split": split, "tab": tab,
            "step": step,
            "source": dict(kind="real", name="Elliptic Bitcoin", rows=int(len(ids)), fraud_rows=int((y == 1).sum()))}


# ============================================================== model
def build_model(torch, d_edge_in, d_node_in, n_rel, args):
    nn = torch.nn
    H, D = args.heads, args.hidden
    dh = D // H

    def seg_softmax(logit, index, n):
        mx = torch.full((n, logit.shape[1]), -1e30, device=logit.device, dtype=logit.dtype)
        mx = mx.scatter_reduce(0, index[:, None].expand_as(logit), logit, reduce="amax", include_self=True)
        e = (logit - mx[index]).exp()
        s = torch.zeros((n, logit.shape[1]), device=logit.device, dtype=logit.dtype).index_add_(0, index, e)
        return e / (s[index] + 1e-16)

    class Conv(nn.Module):
        """FraudGT-style edge-aware attention over in-neighbours of each node."""
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
            self.ek = nn.Linear(D, D)              # edge -> key/value offset
            self.eb = nn.Linear(D, H)              # edge attention bias  b_ij = E_ij W_E
            self.eg = nn.Linear(D, D)              # edge message gate    G_ij = sigma(E_ij W_G)
            self.decay = nn.Parameter(torch.zeros(n_rel, H))   # ST-CGNN relation-specific temporal decay

        def forward(self, h, e, src, dst, rel, dt_days, n):
            q = self.q(h)[dst].view(-1, H, dh)
            ke = self.ek(e).view(-1, H, dh)
            k = self.k(h)[src].view(-1, H, dh) + ke
            v = self.v(h)[src].view(-1, H, dh) + ke
            logit = (q * k).sum(-1) / math.sqrt(dh) + self.eb(e)
            if args.decay:
                logit = logit - nn.functional.softplus(self.decay[rel]) * dt_days[:, None]
            a = seg_softmax(logit, dst, n)
            msg = a[..., None] * torch.sigmoid(self.eg(e)).view(-1, H, dh) * v
            return torch.zeros((n, H, dh), device=h.device, dtype=h.dtype).index_add_(0, dst, msg).view(n, D)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.fwd = Conv()
            self.rev = Conv() if args.reverse else None     # Multi-GNN reverse message passing
            self.o = nn.Linear(D * (2 if args.reverse else 1), D)
            self.n1, self.n2, self.ne = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
            self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(args.dropout), nn.Linear(2 * D, D))
            self.eu = nn.Sequential(nn.Linear(3 * D, D), nn.GELU(), nn.Linear(D, D))   # edge update
            self.drop = nn.Dropout(args.dropout)

        def forward(self, h, e, src, dst, rel, dt, n):
            parts = [self.fwd(h, e, src, dst, rel, dt, n)]
            if self.rev is not None:
                parts.append(self.rev(h, e, dst, src, rel, dt, n))
            h = self.n1(h + self.drop(self.o(torch.cat(parts, -1))))
            h = self.n2(h + self.drop(self.ff(h)))
            e = self.ne(e + self.drop(self.eu(torch.cat([e, h[src], h[dst]], -1))))
            return h, e

    class HybridGT(nn.Module):
        def __init__(self):
            super().__init__()
            self.e_in = nn.Sequential(nn.Linear(d_edge_in, D), nn.GELU(), nn.Linear(D, D))
            self.rel_emb = nn.Embedding(max(n_rel, 1), D)
            self.n_in = nn.Linear(d_node_in, D) if d_node_in else None
            self.n_bias = nn.Parameter(torch.zeros(D))
            self.deg = nn.Linear(2, D)
            self.layers = nn.ModuleList([Layer() for _ in range(args.layers)])
            d_out = 3 * D if args.task == "edge" else D
            self.head = nn.Sequential(nn.Linear(d_out, D), nn.GELU(), nn.Dropout(args.dropout), nn.Linear(D, 2))
            self.proj = nn.Sequential(nn.Linear(d_out, D), nn.GELU(), nn.Linear(D, 32))   # contrastive space

        def forward(self, g):
            n = g["n"]
            src, dst = g["src"], g["dst"]
            deg = torch.zeros((n, 2), device=src.device)
            deg[:, 0].index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
            deg[:, 1].index_add_(0, src, torch.ones_like(src, dtype=torch.float))
            h = self.n_bias + self.deg(torch.log1p(deg))
            if self.n_in is not None:
                h = h + self.n_in(g["node_x"])
            e = self.e_in(g["edge_x"]) + self.rel_emb(g["rel"])
            for layer in self.layers:
                h, e = layer(h, e, src, dst, g["rel"], g["dt"], n)
            if args.task == "edge":
                ti = g["targets"]
                z = torch.cat([h[src[ti]], e[ti], h[dst[ti]]], -1)
            else:
                z = h[g["targets"]]
            return self.head(z), self.proj(z), z

    return HybridGT()


def edl_loss(torch, out, y, epoch, args, pos_weight):
    """Evidential (Dirichlet) loss, Sensoy et al. 2018, with class weighting and annealed KL.
    out: raw head output [B,2]; returns loss, p(fraud), uncertainty u = K/S."""
    F = torch.nn.functional
    if not args.evidential:
        loss = F.cross_entropy(out, y, weight=torch.tensor([1.0, pos_weight], device=out.device))
        p = out.softmax(-1)[:, 1]
        return loss, p, torch.zeros_like(p)
    alpha = F.softplus(out) + 1.0
    S = alpha.sum(-1, keepdim=True)
    yo = F.one_hot(y, 2).float()
    w = torch.where(y == 1, torch.full_like(y, 1, dtype=torch.float) * pos_weight, torch.ones_like(y, dtype=torch.float))
    nll = (yo * (torch.digamma(S) - torch.digamma(alpha))).sum(-1)
    at = yo + (1 - yo) * alpha                                     # remove evidence of the true class
    St = at.sum(-1, keepdim=True)
    kl = (torch.lgamma(St).squeeze(-1) - math.lgamma(2.0) - torch.lgamma(at).sum(-1)
          + ((at - 1) * (torch.digamma(at) - torch.digamma(St))).sum(-1))
    coef = min(1.0, epoch / max(1, args.kl_anneal)) * args.kl_weight
    loss = (w * (nll + coef * kl)).sum() / w.sum()
    return loss, (alpha[:, 1] / S.squeeze(-1)), (2.0 / S.squeeze(-1))


def contrastive_loss(torch, z, y, p, args):
    """ST-CGNN-style hard-negative supervised contrastive loss: each fraud anchor is pulled
    towards other fraud items and pushed from the legitimate items the model currently
    scores HIGHEST (the hard negatives)."""
    F = torch.nn.functional
    pos = (y == 1).nonzero().squeeze(-1)
    neg = (y == 0).nonzero().squeeze(-1)
    if len(pos) < 2 or len(neg) == 0:
        return z.sum() * 0
    pos = pos[torch.randperm(len(pos), device=z.device)[:256]]
    hard = neg[p[neg].detach().topk(min(512, len(neg))).indices]
    zz = F.normalize(z, dim=-1)
    a = zz[pos]
    sim_pos = a @ zz[pos].T / args.tau
    sim_neg = a @ zz[hard].T / args.tau
    eye = torch.eye(len(pos), device=z.device, dtype=torch.bool)
    sim_pos = sim_pos.masked_fill(eye, -1e9)
    num = torch.logsumexp(sim_pos, -1)
    den = torch.logsumexp(torch.cat([sim_pos, sim_neg], -1), -1)
    return (den - num).mean()


# ============================================================== batching
class EdgeWindows:
    """Time-window mini-batches for edge classification. Targets: a block of consecutive
    edges of one split. Graph: every edge with t in [t_block_start - lookback, t_block_end]
    and index <= the block's last index (never a later edge)."""

    def __init__(self, data, args, torch, device):
        self.d, self.args, self.torch, self.dev = data, args, torch, device
        self.t = data["t"]
        self.ex = torch.tensor(data["edge_x"], dtype=torch.float32)
        self.rel = torch.tensor(data["rel"], dtype=torch.long)
        self.src = torch.tensor(data["src"], dtype=torch.long)
        self.dst = torch.tensor(data["dst"], dtype=torch.long)

    def blocks(self, split, shuffle, rng):
        idx = np.flatnonzero(self.d["split"] == split)
        bs = self.args.batch_edges
        starts = list(range(0, len(idx), bs))
        if shuffle:
            rng.shuffle(starts)
        for s in starts:
            yield idx[s: s + bs]

    def graph(self, targets):
        torch = self.torch
        t0, t1 = self.t[targets[0]], self.t[targets[-1]]
        lo = int(np.searchsorted(self.t, t0 - self.args.lookback_hours * 3600, side="left"))
        hi = int(targets[-1]) + 1
        if hi - lo > self.args.max_window_edges:                 # cap context, keep the most recent edges
            lo = hi - self.args.max_window_edges
        e_idx = np.arange(lo, hi)
        src, dst = self.src[lo:hi], self.dst[lo:hi]
        nodes, inv = torch.unique(torch.cat([src, dst]), return_inverse=True)
        m = hi - lo
        dt = torch.tensor((t1 - self.t[lo:hi]) / 86400.0, dtype=torch.float32)
        g = {"n": int(len(nodes)), "src": inv[:m], "dst": inv[m:], "edge_x": self.ex[lo:hi], "rel": self.rel[lo:hi],
             "dt": dt, "targets": torch.tensor(targets - lo, dtype=torch.long)}
        g = {k: (v.to(self.dev) if hasattr(v, "to") else v) for k, v in g.items()}
        return g, e_idx


def node_graph(data, torch, device):
    g = {"n": data["n_nodes"], "src": torch.tensor(data["src"]), "dst": torch.tensor(data["dst"]),
         "edge_x": torch.tensor(data["edge_x"]), "rel": torch.tensor(data["rel"]),
         "dt": torch.zeros(len(data["src"])), "node_x": torch.tensor(data["node_x"])}
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in g.items()}


# ============================================================== train / predict
def run_gnn(data, args, run, torch, device):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    y_all = data["y"]
    tr = (data["split"] == "train") & (y_all >= 0)
    pos_weight = float(min(args.max_pos_weight, (tr.sum() - y_all[tr].sum()) / max(1, y_all[tr].sum())))
    d_node = data["node_x"].shape[1] if "node_x" in data else 0
    model = build_model(torch, data["edge_x"].shape[1], d_node, len(data["rel_names"]), args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    run.params(model_parameters=int(n_params), pos_weight=round(pos_weight, 2))
    print(f"model: {n_params:,} parameters on {device}; pos_weight {pos_weight:.1f}")

    if data["kind"] == "edge":
        win = EdgeWindows(data, args, torch, device)

        def predict(split):
            model.eval()
            P, U, Z, I = [], [], [], []
            with torch.no_grad():
                for tg in win.blocks(split, False, rng):
                    g, _ = win.graph(tg)
                    out, _, z = model(g)
                    _, p, u = edl_loss(torch, out, torch.zeros(len(tg), dtype=torch.long, device=device), 1, args, 1.0)
                    P.append(p.cpu().numpy()); U.append(u.cpu().numpy()); Z.append(z[:, :16].cpu().numpy()); I.append(tg)
            return np.concatenate(I), np.concatenate(P), np.concatenate(U)

        def train_epoch(ep):
            model.train()
            tot, nb = 0.0, 0
            for tg in win.blocks("train", True, rng):
                g, _ = win.graph(tg)
                yb = torch.tensor(y_all[tg], dtype=torch.long, device=device)
                out, z, _ = model(g)
                loss, p, _ = edl_loss(torch, out, yb, ep, args, pos_weight)
                if args.contrastive:
                    loss = loss + args.con_weight * contrastive_loss(torch, z, yb, p, args)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item(); nb += 1
            return tot / max(1, nb)
    else:
        g_full = node_graph(data, torch, device)
        lab = y_all >= 0

        def predict(split):
            model.eval()
            idx = np.flatnonzero((data["split"] == split) & lab)
            with torch.no_grad():
                g = dict(g_full, targets=torch.tensor(idx, device=device))
                out, _, _ = model(g)
                _, p, u = edl_loss(torch, out, torch.zeros(len(idx), dtype=torch.long, device=device), 1, args, 1.0)
            return idx, p.cpu().numpy(), u.cpu().numpy()

        def train_epoch(ep):
            model.train()
            idx = np.flatnonzero(tr)
            g = dict(g_full, targets=torch.tensor(idx, device=device))
            yb = torch.tensor(y_all[idx], dtype=torch.long, device=device)
            out, z, _ = model(g)
            loss, p, _ = edl_loss(torch, out, yb, ep, args, pos_weight)
            if args.contrastive:
                loss = loss + args.con_weight * contrastive_loss(torch, z, yb, p, args)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            return loss.item()

    from sklearn.metrics import average_precision_score
    best, best_state, bad = -1.0, None, 0
    curve = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        loss = train_epoch(ep)
        vi, vp, vu = predict("val")
        ap = float(average_precision_score(y_all[vi], vp)) if y_all[vi].sum() else float("nan")
        curve.append({"epoch": ep, "train_loss": loss, "val_pr_auc": ap, "seconds": round(time.time() - t0, 1)})
        print(f"  epoch {ep:3d}  loss {loss:.4f}  val PR-AUC {ap:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if ap > best + 1e-4:
            best, bad = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    run.curves_bulk("gnn", "train_loss", [c["train_loss"] for c in curve])
    run.curves_bulk("gnn", "val_pr_auc", [c["val_pr_auc"] for c in curve])
    model.load_state_dict(best_state)
    best_epoch = int(max(curve, key=lambda c: c["val_pr_auc"])["epoch"])
    out = {s: predict(s) for s in ("val", "test")}
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / f"{run.id}.pt")
    return out, best_epoch, curve, n_params


def run_lgbm(data, run):
    import lightgbm as lgb
    tab, y, split = data["tab"], data["y"], data["split"]
    m = y >= 0
    tr, va = (split == "train") & m, (split == "val") & m
    cats = [c for c in ("fmt", "cur_paid", "cur_recv") if c in tab.columns]
    # Tuned on HI-Small validation (2026-12-11): heavy positive weighting (scale_pos_weight 50)
    # early-stopped at iteration 2 (test PR-AUC 0.48); no weighting + stronger regularisation
    # reached validation PR-AUC 0.599 / test 0.711. Chosen on validation, reported on test.
    mdl = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1)
    hist = {}
    mdl.fit(tab[tr], y[tr], eval_set=[(tab[va], y[va])], eval_metric="average_precision", categorical_feature=cats or "auto",
            callbacks=[lgb.early_stopping(200, verbose=False), lgb.record_evaluation(hist)])
    run.curves_bulk("lightgbm", "val_average_precision", list(hist.get("valid_0", {}).get("average_precision", [])))
    preds = {s: mdl.predict_proba(tab[(split == s) & m])[:, 1] for s in ("val", "test")}
    idx = {s: np.flatnonzero((split == s) & m) for s in ("val", "test")}
    return idx, preds, int(mdl.best_iteration_ or 0)


def fuse(y, idx, lg, gn, gu, seed):
    """Late fusion: logistic regression on [logit(LightGBM), logit(GNN), GNN uncertainty,
    product], fitted on the EARLIER half of validation (both models are out-of-sample
    there) and applied to test. The later half of validation is kept for thresholds."""
    from sklearn.linear_model import LogisticRegression
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    X = lambda a, b, u: np.column_stack([logit(a), logit(b), u, logit(a) * logit(b)])  # noqa: E731
    vi = idx["val"]
    half = len(vi) // 2
    A, B = slice(0, half), slice(half, None)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)
    clf.fit(X(lg["val"][A], gn["val"][A], gu["val"][A]), y[vi][A])
    return ({"val_b": clf.predict_proba(X(lg["val"][B], gn["val"][B], gu["val"][B]))[:, 1],
             "test": clf.predict_proba(X(lg["test"], gn["test"], gu["test"]))[:, 1]},
            {"coef": dict(zip(["logit_lgbm", "logit_gnn", "gnn_uncertainty", "interaction"], np.round(clf.coef_[0], 4).tolist()))},
            B)


def triage(y, p, u, budget_frac=0.005):
    """ST-CGNN-style triage: confident fraud (high p, low u) vs analyst review (uncertain).
    Reports what share of fraud each queue catches and how full each queue is."""
    if not np.any(u):
        return None
    k = max(1, int(len(p) * budget_frac))
    order_p = np.argsort(-p)[:k]
    score = p * (1 + u)                     # rank uncertain-but-suspicious cases higher for review
    order_r = np.argsort(-score)[:k]
    n_pos = max(1, int(y.sum()))
    return {"budget": k, "fraud_caught_by_p": int(y[order_p].sum()) / n_pos,
            "fraud_caught_by_p_times_1_plus_u": int(y[order_r].sum()) / n_pos,
            "mean_u_fraud": float(u[y == 1].mean()) if y.sum() else None, "mean_u_legit": float(u[y == 0].mean())}


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ibm_aml", "elliptic"], default="ibm_aml")
    ap.add_argument("--ibm-aml", default=None)
    ap.add_argument("--max-edges", type=int, default=None, help="IBM AML: keep the first N edges in time")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-edges", type=int, default=8192)
    ap.add_argument("--lookback-hours", type=float, default=12.0)
    ap.add_argument("--max-window-edges", type=int, default=200_000)   # fits a 6 GB GPU
    ap.add_argument("--max-pos-weight", type=float, default=50.0)
    ap.add_argument("--kl-weight", type=float, default=0.05)
    ap.add_argument("--kl-anneal", type=int, default=10)
    ap.add_argument("--con-weight", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--no-decay", dest="decay", action="store_false")
    ap.add_argument("--no-contrastive", dest="contrastive", action="store_false")
    ap.add_argument("--no-evidential", dest="evidential", action="store_false")
    ap.add_argument("--no-reverse", dest="reverse", action="store_false")
    ap.add_argument("--no-ports", dest="ports", action="store_false")
    ap.add_argument("--no-hybrid", dest="hybrid", action="store_false")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    args.task = "edge" if args.dataset == "ibm_aml" else "node"

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    domain = f"{args.dataset}_graph"
    comps = [c for c, on in (("temporal decay", args.decay), ("contrastive", args.contrastive),
                             ("evidential head", args.evidential), ("reverse MP", args.reverse),
                             ("ports", args.ports and args.task == "edge")) if on]
    family = "hybrid_gt"
    with Run(kind="smoke" if args.smoke else "train", domain=domain + ("__smoke" if args.smoke else ""),
             name=f"graph transformer ({', '.join(comps) or 'plain'}) on {args.dataset}", model_family=family) as run:
        run.params(**{k: v for k, v in vars(args).items() if k not in ("ibm_aml", "device")}, device=device)
        t0 = time.time()
        data = load_ibm(args) if args.dataset == "ibm_aml" else load_elliptic(args)
        if not args.ports and args.task == "edge":
            keep = [i for i, n in enumerate(data["edge_names"]) if not n.startswith("log_port")]
            data["edge_x"] = data["edge_x"][:, keep]
            data["edge_names"] = [data["edge_names"][i] for i in keep]
        print(f"loaded {args.dataset}: {data['n_nodes']:,} nodes, {len(data['src']):,} edges in {time.time() - t0:.0f}s")
        y = data["y"]
        run.data_source(**data["source"])
        for s in ("train", "val", "test"):
            m = (data["split"] == s) & (y >= 0)
            run.split(s, int(m.sum()), int(y[m].sum()))
        from tracker import feature_stats
        trm = (data["split"] == "train") & (y >= 0)
        run.features(feature_stats(data["tab"][trm], y[trm]))
        run.change(f"graph model: {args.layers} edge-gated graph-transformer layers, {args.heads} heads, "
                   f"hidden {args.hidden}; components: {', '.join(comps) or 'none'}")

        # 1) LightGBM baseline on tabular (+ causal account) features
        li, lp, lbest = run_lgbm(data, run)
        # 2) graph transformer
        gout, best_epoch, curve, n_params = run_gnn(data, args, run, torch, device)
        gi = {s: gout[s][0] for s in gout}
        for s in ("val", "test"):
            if not np.array_equal(gi[s], li[s]):
                raise RuntimeError(f"index mismatch between GNN and LightGBM on {s}")
        gp = {s: gout[s][1] for s in gout}
        gu = {s: gout[s][2] for s in gout}

        test_idx = li["test"]
        yv, yt = y[li["val"]], y[test_idx]
        common = dict(sources=[data["source"]], n_train=int(((data["split"] == "train") & (y >= 0)).sum()),
                      n_train_pos=int(y[(data["split"] == "train") & (y >= 0)].sum()), test_ids=test_idx.tolist(),
                      smoke=args.smoke)

        def report(name, test_scores, val_scores, y_val):
            rep = full_report(test_scores, yt, val_scores, y_val)
            f1s = []
            from sklearn.metrics import precision_recall_curve
            pr, rc, th = precision_recall_curve(y_val, val_scores)
            f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
            thr = th[int(np.nanargmax(f1[:-1]))] if len(th) else 0.5
            pred = test_scores >= thr
            tp = int((pred & (yt == 1)).sum()); fp = int((pred & (yt == 0)).sum()); fn = int((~pred & (yt == 1)).sum())
            rep["minority_f1_at_val_best_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
            print(f"   [{name}] PR-AUC {rep['pr_auc']:.4f}  ROC {rep['roc_auc']:.4f}  minority F1 {rep['minority_f1_at_val_best_f1']:.4f}  "
                  f"recall@0.1%FPR {rep['operating_points']['fpr_0.1pct_on_val']['recall']:.4f}")
            return rep

        r_l = report("lightgbm", lp["test"], lp["val"], yv)
        r_g = report("graph transformer", gp["test"], gp["val"], yv)
        tri = triage(yt, gp["test"], gu["test"])
        if tri:
            print(f"   [triage] top {tri['budget']:,} by p catches {tri['fraud_caught_by_p']:.3f} of fraud; "
                  f"by p*(1+u) {tri['fraud_caught_by_p_times_1_plus_u']:.3f}; mean u fraud {tri['mean_u_fraud']:.3f} vs legit {tri['mean_u_legit']:.3f}")
        results = {"lightgbm": r_l, "graph_transformer": r_g}
        if args.hybrid:
            fused, info, B = fuse(y, li, lp, gp, gu, args.seed)
            r_h = report("hybrid (LightGBM + graph transformer)", fused["test"], fused["val_b"], yv[B])
            results["hybrid"] = r_h
            run.set(fusion=info)

        run.metrics(**{f"{k}.pr_auc": v["pr_auc"] for k, v in results.items()},
                    **{f"{k}.minority_f1": v["minority_f1_at_val_best_f1"] for k, v in results.items()},
                    pr_auc=max(v["pr_auc"] for v in results.values()), triage=tri, best_epoch=best_epoch)
        run.set(comparison={k: {m: v.get(m) for m in ("pr_auc", "roc_auc", "minority_f1_at_val_best_f1")} for k, v in results.items()},
                literature_reference="IBM AML HI-Small minority F1 (different split code, same 60/20/20 temporal protocol): "
                                     "XGBoost+graph features 63.2, Multi-PNA 68.2, Multi-FraudGT 76.1 (Lin et al. 2024)")
        # register all three on the same frozen test set: baseline -> GNN -> hybrid
        params_g = {**{k: getattr(args, k) for k in ("hidden", "heads", "layers", "lr", "batch_edges", "lookback_hours",
                                                       "decay", "contrastive", "evidential", "reverse", "ports")},
                    "best_epoch": best_epoch, "parameters": n_params}
        register_media(run, domain, "lightgbm", "graph patterns + drift", r_l, {"test": r_l}, None,
                       params={"best_iteration": lbest}, note="baseline for the graph model", **common)
        register_media(run, domain, family, "graph", r_g, {"test": r_g}, None, params=params_g,
                       note=args.note or ", ".join(comps), artifacts={"weights": f"models/v2/graph/{run.id}.pt"}, **common)
        if args.hybrid:
            register_media(run, domain, "hybrid_lgbm_gt", "tabular+graph late fusion", results["hybrid"], {"test": results["hybrid"]},
                           None, params={**params_g, **info}, note="late fusion", **common)


if __name__ == "__main__":
    main()
