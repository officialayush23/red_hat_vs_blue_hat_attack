"""
FraudShield v2 -- voice deepfake / voice-modulation detector.

Why this design: v1 used an off-the-shelf classifier (n=204 evaluation,
bonafide from LibriSpeech = a channel confound). Published work shows that a
frozen self-supervised speech encoder with a small trained back-end, using a
learned weighting over the encoder's LAYERS, generalises better to unseen
attacks than end-to-end classifiers trained on one corpus. So:

  audio (16 kHz, first --max-seconds) -> [optional telephony / modulation augmentation]
        -> frozen SSL encoder (default microsoft/wavlm-base-plus), every hidden layer
           mean-pooled over time -> (L, D) per clip, cached on disk
        -> head: softmax layer weights -> LayerNorm -> MLP -> logit   (trained here)

Data (each optional except that training needs at least one source):
  asvspoof   ASVspoof 2019 LA (train/dev/eval, 19 attack systems; eval attacks A07-A19
             are mostly UNSEEN in train). Local parquet in data/raw/voice/asvspoof2019_la/
             or streamed from Hugging Face (Bisher/ASVspoof_2019_LA) with --asvspoof-hf.
  itw        In-the-Wild (real-world deepfakes of 58 public figures): cross-domain TEST only.
             data/raw/voice/in_the_wild/release_in_the_wild/{meta.csv, *.wav}
  own        our Chatterbox clones (data/generated/voice_attacks, train / held_out
             mutation cells) and our bonafide recordings (data/generated/voice_bonafide).

Augmentation (--augment P, training only): with probability P a training clip is
also added as a degraded copy -- 8 kHz telephone band, mu-law companding, additive
noise at 10-30 dB SNR, random gain, or pitch/tempo "voice modulation". This is the
red-team move a scammer actually makes (a cloned voice over a phone line).

Usage:
  python backend/defend/v2/train_voice_v2.py --asvspoof-hf --max-train 6000 --max-val 2000 --max-test 4000
  python backend/defend/v2/train_voice_v2.py --encoder facebook/wav2vec2-xls-r-300m --augment 0.5
  python backend/defend/v2/train_voice_v2.py --compare-v1          # also scores the v1 model on the same sets
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from media_common import EMB_CACHE, RAW, evaluate_sets, own_cases, register_media  # noqa: E402
from common import REPO_ROOT  # noqa: E402
import registry  # noqa: E402
from tracker import Run  # noqa: E402

SR = 16_000
ASV_HF = "Bisher/ASVspoof_2019_LA"
ASV_SPLITS = {"train": "train", "val": "validation", "test": "test"}


# ------------------------------------------------------------------ audio
def decode(item) -> np.ndarray:
    import soundfile as sf
    import librosa
    if isinstance(item, (bytes, bytearray)):
        wav, sr = sf.read(io.BytesIO(item), dtype="float32", always_2d=False)
    else:
        try:
            wav, sr = sf.read(str(item), dtype="float32", always_2d=False)
        except Exception:
            wav, sr = librosa.load(str(item), sr=None, mono=True)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav.astype(np.float32)


def crop(w: np.ndarray, seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    if len(w) >= n:
        return w[:n]
    return np.pad(w, (0, n - len(w)))


AUGS = ["telephone_8k", "mulaw", "noise", "gain", "modulation"]


def augment(w: np.ndarray, kind: str, rng) -> np.ndarray:
    import librosa
    if kind == "telephone_8k":
        return librosa.resample(librosa.resample(w, orig_sr=SR, target_sr=8000), orig_sr=8000, target_sr=SR)[: len(w)]
    if kind == "mulaw":
        mu = 255.0
        x = np.sign(w) * np.log1p(mu * np.abs(np.clip(w, -1, 1))) / np.log1p(mu)
        q = np.round((x + 1) / 2 * mu) / mu * 2 - 1
        return (np.sign(q) * (np.power(1 + mu, np.abs(q)) - 1) / mu).astype(np.float32)
    if kind == "noise":
        snr = rng.uniform(10, 30)
        p = np.mean(w ** 2) + 1e-9
        return (w + rng.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(w))).astype(np.float32)
    if kind == "gain":
        return np.clip(w * rng.uniform(0.3, 1.8), -1, 1).astype(np.float32)
    if kind == "modulation":   # pitch shift +-1..3 semitones = cheap "voice changer"
        return librosa.effects.pitch_shift(w, sr=SR, n_steps=float(rng.choice([-3, -2, -1, 1, 2, 3])))[: len(w)]
    return w


# --------------------------------------------------------------- sources
def asvspoof_items(split: str, n_max: int, use_hf: bool, seed: int, bona_frac: float | None):
    """Sample up to n_max clips from an ASVspoof split, spread across row groups.
    bona_frac: target bonafide fraction (None = natural ~10%)."""
    import pyarrow.parquet as pq
    name = ASV_SPLITS[split]
    local = sorted((RAW / "voice" / "asvspoof2019_la").glob(f"{name}-*.parquet"))
    if local:
        files, opener = local, (lambda p: open(p, "rb"))
        where = "local"
    elif use_hf:
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        files = sorted(fs.glob(f"datasets/{ASV_HF}/data/{name}-*.parquet"))
        opener = fs.open
        where = "huggingface (streamed)"
    else:
        return [], None
    rng = np.random.default_rng(seed)
    items = []
    for f in files:
        pf = pq.ParquetFile(opener(f))
        groups = np.arange(pf.metadata.num_row_groups)
        rng.shuffle(groups)
        per_group = max(4, int(np.ceil(n_max / max(1, min(len(groups), max(1, n_max // 24))))))
        for g in groups:
            if len(items) >= n_max:
                break
            t = pf.read_row_group(int(g), columns=["audio_file_name", "system_id", "key", "audio"]).to_pandas()
            if bona_frac is not None:
                b, s = t[t["key"] == 0], t[t["key"] == 1]
                nb = int(round(per_group * bona_frac))
                t = pd.concat([b.sample(min(len(b), nb), random_state=int(g)),
                               s.sample(min(len(s), per_group - min(len(b), nb)), random_state=int(g))])
            else:
                t = t.sample(min(len(t), per_group), random_state=int(g))
            for r in t.itertuples():
                items.append({"id": f"asv:{r.audio_file_name}", "label": int(r.key), "audio": r.audio["bytes"],
                              "segment": "bonafide" if r.key == 0 else str(r.system_id), "source": f"asvspoof2019_la/{name}",
                              "cell": None})
    return items[:n_max], where


def itw_items(n_max: int, seed: int):
    root = RAW / "voice" / "in_the_wild"
    meta = sorted(root.rglob("meta.csv"))
    if not meta:
        return []
    m = pd.read_csv(meta[0])
    m = m.sample(min(len(m), n_max), random_state=seed)
    base = meta[0].parent
    return [{"id": f"itw:{r.file}", "label": 0 if str(r.label).startswith("bona") else 1, "audio": str(base / r.file),
             "segment": str(r.speaker), "source": "in_the_wild", "cell": None} for r in m.itertuples()]


def own_items(custom: str | None = None):
    if custom:
        from media_common import custom_cases
        df = custom_cases(custom, "voice_scam", "file")
    else:
        df = own_cases("voice_attacks", "voice_bonafide", "audio_path", "*.wav")
    if not len(df):
        return {}
    out = {}
    for split, g in df.groupby("split"):
        out[split] = [{"id": f"own:{r.id}", "label": int(r.label), "audio": r.payload, "segment": r.cell,
                       "source": r.source, "cell": r.cell if r.label == 1 else "bonafide", "portion": r.portion}
                      for r in g.itertuples()]
    held = set(df.loc[(df["portion"] == "held_out") & (df["label"] == 1), "cell"])
    return out | {"_held_out_cells": held}


# --------------------------------------------------------------- encoder
class Encoder:
    def __init__(self, model_id: str, device: str | None):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        from media_common import hf_safetensors_dir
        path = hf_safetensors_dir(model_id)      # transformers 5 + torch 2.2 cannot read .bin weights
        self.fe = AutoFeatureExtractor.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, use_safetensors=True).to(self.device).eval()
        self.model_id = model_id

    def embed(self, wavs: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        inp = self.fe(wavs, sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True)
        with torch.no_grad():
            out = self.model(input_values=inp["input_values"].to(self.device),
                             attention_mask=inp.get("attention_mask").to(self.device) if inp.get("attention_mask") is not None else None,
                             output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)  # B, L, T, D
        if inp.get("attention_mask") is not None:
            # frame-level mask from sample-level mask
            frames = hs.shape[2]
            lens = inp["attention_mask"].sum(1).float() / inp["attention_mask"].shape[1] * frames
            mask = (torch.arange(frames, device=hs.device)[None, :] < lens.to(hs.device)[:, None]).float()
            pooled = (hs * mask[:, None, :, None]).sum(2) / mask.sum(1).clamp(min=1)[:, None, None]
        else:
            pooled = hs.mean(2)
        return pooled.cpu().numpy().astype(np.float16)


class EmbCache:
    """id(+augmentation tag) -> (L, D) float16, persisted per encoder."""

    def __init__(self, model_id: str):
        self.path = EMB_CACHE / "voice" / (model_id.replace("/", "__") + ".npz")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.data = dict(zip(z["ids"].tolist(), z["emb"]))
        self.dirty = False

    def get(self, key):
        return self.data.get(key)

    def put(self, key, emb):
        self.data[key] = emb
        self.dirty = True

    def save(self):
        if self.dirty and self.data:
            ids = np.array(list(self.data.keys()))
            np.savez(self.path, ids=ids, emb=np.stack(list(self.data.values())))


def embed_items(items, enc: Encoder, cache: EmbCache, seconds: float, aug_p: float, rng, batch: int, run, tag: str):
    """Returns (X (N,L,D) float32, y, meta) -- includes augmented copies for training."""
    X, rows, todo = [], [], []
    for it in items:
        variants = [("clean", None)]
        if aug_p > 0 and rng.random() < aug_p:
            variants.append(("aug", str(rng.choice(AUGS))))
        for v, kind in variants:
            key = hashlib.sha1(f"{it['id']}|{seconds}|{kind}".encode()).hexdigest()
            rows.append({**{k: it[k] for k in ("id", "label", "segment", "source", "cell")}, "augmentation": kind, "_key": key})
            if cache.get(key) is None:
                todo.append((key, it, kind))
    t0 = time.time()
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        wavs = []
        for key, it, kind in chunk:
            try:
                w = crop(decode(it["audio"]), seconds)
            except Exception as e:
                print(f"   [skip] {it['id']}: {e}")
                w = np.zeros(int(seconds * SR), np.float32)
            if kind:
                w = crop(augment(w, kind, rng), seconds)
            wavs.append(w)
        embs = enc.embed(wavs)
        for (key, _, _), e in zip(chunk, embs):
            cache.put(key, e)
        done = min(i + batch, len(todo))
        if done % (batch * 10) == 0 or done == len(todo):
            print(f"   [{tag}] embedded {done:,}/{len(todo):,} new clips ({time.time() - t0:.0f}s)")
    if todo:
        cache.save()
        run.change(f"embedded {len(todo):,} new {tag} clips with {enc.model_id} (cached for later runs)")
    X = np.stack([cache.get(r["_key"]) for r in rows]).astype(np.float32)
    meta = pd.DataFrame(rows).drop(columns=["_key"])
    return X, meta["label"].to_numpy(), meta


# ------------------------------------------------------------------ head
def train_head(Xtr, ytr, Xva, yva, args, run):
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from media_common import eer
    torch.manual_seed(42)
    L, D = Xtr.shape[1], Xtr.shape[2]

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(L))
            self.net = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, args.hidden), nn.GELU(), nn.Dropout(args.dropout),
                                     nn.Linear(args.hidden, 1))

        def forward(self, x):
            a = torch.softmax(self.w, 0)
            return self.net((x * a[None, :, None]).sum(1)).squeeze(-1)

    m = Head()
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pos_w = torch.tensor((ytr == 0).sum() / max(1, (ytr == 1).sum()), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    Xv, yv = torch.tensor(Xva), torch.tensor(yva, dtype=torch.float32)
    best, best_state, bad = 9.0, None, 0
    for ep in range(1, args.epochs + 1):
        m.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(Xt), args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = lossf(m(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        m.eval()
        with torch.no_grad():
            sv = torch.sigmoid(m(Xv)).numpy()
            vloss = float(lossf(m(Xv), yv))
        auc, e = roc_auc_score(yva, sv), eer(sv, yva)
        run.curve("loss", ep, tot / len(Xt), "train")
        run.curve("loss", ep, vloss, "val")
        run.curve("val ROC-AUC", ep, auc, "val")
        run.curve("val EER (lower is better)", ep, e, "val")
        print(f"   epoch {ep:3d}  train loss {tot / len(Xt):.4f}  val loss {vloss:.4f}  val AUC {auc:.4f}  val EER {e:.4f}")
        if e < best - 1e-4:
            best, best_state, bad, best_ep = e, {k: v.clone() for k, v in m.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= args.patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    weights = torch.softmax(m.w, 0).detach().numpy()
    run.set(layer_weights=[float(x) for x in weights])
    run.change(f"head kept epoch {best_ep} (best val EER {best:.4f}); encoder layers weighted most: "
               + ", ".join(f"L{i} {w:.2f}" for i, w in sorted(enumerate(weights), key=lambda x: -x[1])[:3]))

    def predict(X):
        with torch.no_grad():
            return torch.sigmoid(m(torch.tensor(X))).numpy()
    return m, predict, best_ep


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="microsoft/wavlm-base-plus")
    ap.add_argument("--max-seconds", type=float, default=4.0)
    ap.add_argument("--asvspoof-hf", action="store_true", help="stream ASVspoof 2019 LA from Hugging Face if not on disk")
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--max-val", type=int, default=2000)
    ap.add_argument("--max-test", type=int, default=4000)
    ap.add_argument("--max-itw", type=int, default=3000)
    ap.add_argument("--train-bona-frac", type=float, default=0.3, help="oversample bonafide in the ASVspoof training sample")
    ap.add_argument("--no-own-train", action="store_true", help="do not train on our own train-portion clones")
    ap.add_argument("--augment", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--embed-batch", type=int, default=16)
    ap.add_argument("--primary", default=None, help="test set registered as the frozen test: asvspoof_eval | own | in_the_wild")
    ap.add_argument("--compare-v1", action="store_true")
    ap.add_argument("--custom", default=None, help="use a custom dataset (data/custom/<name>) for our own clones + bonafide")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    rng = np.random.default_rng(42)

    with Run(kind="smoke" if args.smoke else "train", domain="voice" + ("__smoke" if args.smoke else ""),
             name=f"{args.encoder.split('/')[-1]} + layer-weighted MLP", model_family="ssl_head",
             tags=["deepfake", "voice"]) as run:
        params = {k: v for k, v in vars(args).items() if k not in ("note",)}
        run.params(**params)
        sources, splits = [], {"train": [], "val": [], "test": {}}
        for sp, n, bf in (("train", args.max_train, args.train_bona_frac), ("val", args.max_val, None), ("test", args.max_test, None)):
            items, where = asvspoof_items(sp, n, args.asvspoof_hf, seed=7, bona_frac=bf)
            if items:
                sources.append({"kind": "real", "name": f"ASVspoof 2019 LA / {ASV_SPLITS[sp]}", "where": where,
                                "rows": len(items), "fraud_rows": int(sum(i["label"] for i in items)),
                                "fingerprint": f"asvspoof2019la:{ASV_SPLITS[sp]}:{n}:{bf}"})
                if sp == "test":
                    splits["test"]["asvspoof_eval"] = items
                else:
                    splits[sp] += items
        itw = itw_items(args.max_itw, seed=7)
        if itw:
            splits["test"]["in_the_wild"] = itw
            sources.append({"kind": "real", "name": "In-the-Wild (cross-domain test)", "rows": len(itw),
                            "fraud_rows": int(sum(i["label"] for i in itw)), "fingerprint": f"itw:{args.max_itw}"})
        own = own_items(args.custom)
        held_cells = own.pop("_held_out_cells", set()) if own else set()
        if own:
            if not args.no_own_train:
                splits["train"] += own.get("train", [])
            splits["val"] += own.get("val", [])
            splits["test"]["own"] = own.get("test", [])
            sources.append({"kind": "own_generated", "name": "FraudShield voice clones + bonafide",
                            "rows": sum(len(v) for v in own.values()), "held_out_cells": sorted(held_cells),
                            "fingerprint": f"own_voice:{sum(len(v) for v in own.values())}"})
        if not splits["train"] or not splits["val"]:
            raise SystemExit("no training data: download ASVspoof (acquire_media.py) or pass --asvspoof-hf, "
                             "and/or generate voice attacks")
        for s in sources:
            run.data_source(**s)
        primary = args.primary or ("asvspoof_eval" if "asvspoof_eval" in splits["test"] else "own")
        run.data_note(f"Primary (registered, frozen) test set: {primary}. Thresholds are picked on the validation "
                      f"set ({len(splits['val'])} clips) and applied unchanged to every test set.")
        if held_cells:
            run.data_note("Held-out voice cells (never trained on): " + ", ".join(sorted(held_cells)))
        if args.augment > 0:
            run.change(f"telephony/modulation augmentation on {args.augment:.0%} of training clips: {', '.join(AUGS)}")

        enc = Encoder(args.encoder, args.device)
        cache = EmbCache(args.encoder)
        Xtr, ytr, mtr = embed_items(splits["train"], enc, cache, args.max_seconds, args.augment, rng, args.embed_batch, run, "train")
        Xva, yva, mva = embed_items(splits["val"], enc, cache, args.max_seconds, 0.0, rng, args.embed_batch, run, "val")
        tests = {}
        for name, items in splits["test"].items():
            if items:
                tests[name] = embed_items(items, enc, cache, args.max_seconds, 0.0, rng, args.embed_batch, run, name)
        run.split("train", len(ytr), int(ytr.sum()), augmented=int(mtr["augmentation"].notna().sum()),
                  by_source=mtr.groupby("source")["label"].agg(["count", "sum"]).to_dict("index"))
        run.split("val", len(yva), int(yva.sum()), by_source=mva.groupby("source")["label"].agg(["count", "sum"]).to_dict("index"))
        for name, (_, y, m) in tests.items():
            run.split(f"test: {name}", len(y), int(y.sum()), by_segment=m["segment"].value_counts().head(25).to_dict())
        for name, meta in [("train", mtr), ("val", mva)] + [(f"test: {k}", v[2]) for k, v in tests.items()]:
            run.samples(name, meta.sample(min(len(meta), 60), random_state=1).to_dict("records"))

        head, predict, best_ep = train_head(Xtr, ytr, Xva, yva, args, run)
        sv = predict(Xva)
        sets = {}
        own_val = mva["source"].str.startswith("own").to_numpy()
        for name, (X, y, m) in tests.items():
            vm = own_val if name == "own" else (~own_val if name == "asvspoof_eval" else None)
            sets[name] = {"scores": predict(X), "y": y, "segments": m["segment"].to_numpy(),
                          "cells": m["cell"].fillna("").to_numpy() if name == "own" else None,
                          "val": (sv[vm], yva[vm]) if vm is not None else None, "val_name": f"{name} validation slice"}
        run.change("thresholds calibrated per source (own clones vs ASVspoof): each test set uses its own validation slice")
        rep, per, adv = evaluate_sets(run, sets, sv, yva, primary, held_cells if "own" in sets else None)

        import torch
        reg_domain = "voice" + ("__smoke" if args.smoke else "")
        vdir = registry.version_dir(reg_domain)
        stem = f"{run.id}"
        torch.save(head.state_dict(), vdir / f"{stem}.head.pt")
        (vdir / f"{stem}.config.json").write_text(json.dumps({"encoder": args.encoder, "max_seconds": args.max_seconds,
                                                              "hidden": args.hidden, "layers": int(Xtr.shape[1]),
                                                              "dim": int(Xtr.shape[2]), "threshold_val_1pct_fpr": run.rec["metrics"]["threshold_val_1pct_fpr"]}, indent=2))
        run.artifact("head", vdir / f"{stem}.head.pt")
        if args.note:
            run.change(args.note)
        test_ids = list(tests[primary][2]["id"]) if primary in tests else []
        register_media(run, "voice", "ssl_head", args.encoder, rep, per, adv, sources, len(ytr), int(ytr.sum()),
                       dict(params, best_epoch=best_ep), test_ids, note=args.note, smoke=args.smoke,
                       artifacts={"head": f"{stem}.head.pt"})

    if args.compare_v1:
        compare_v1(splits, tests, mva, yva, primary, held_cells, args, sources)


def compare_v1(splits, tests, mva, yva, primary, held_cells, args, sources):
    """Score the v1 pretrained detector on the SAME validation and test clips and register it."""
    sys.path.insert(0, str(REPO_ROOT / "backend"))
    from defend.pretrained.voice_spoof_detector import VoiceSpoofDetector, MODEL_ID
    det = VoiceSpoofDetector()
    with Run(kind="eval", domain="voice" + ("__smoke" if args.smoke else ""), name=f"v1 baseline {MODEL_ID}",
             model_family="v1_pretrained", tags=["deepfake", "voice", "baseline"]) as run:
        run.params(model_id=MODEL_ID, max_seconds=args.max_seconds)
        for s in sources:
            run.data_source(**s)

        det._ensure_loaded()
        torch = det._torch

        def score(items):
            # Decode in-process and feed the model directly. The old path wrote every clip to a
            # NamedTemporaryFile that was still open and re-read it with librosa; on Windows that
            # run died with a native access violation (exit -1073741819, 2026-12-11).
            out = []
            for it in items:
                w = crop(decode(it["audio"]), args.max_seconds)
                inp = det._feature_extractor(w, sampling_rate=SR, return_tensors="pt", padding=True)
                inp = {k: v.to(det.device) for k, v in inp.items()}
                with torch.no_grad():
                    pr = torch.nn.functional.softmax(det._model(**inp).logits, dim=-1)
                out.append(float(pr[0, det._spoof_class_index].cpu()))
            return np.array(out, dtype=float)
        sv = score(splits["val"])
        sets = {name: {"scores": score(splits["test"][name]), "y": y, "segments": m["segment"].to_numpy(),
                       "cells": m["cell"].fillna("").to_numpy() if name == "own" else None}
                for name, (_, y, m) in tests.items()}
        rep, per, adv = evaluate_sets(run, sets, sv, np.array([i["label"] for i in splits["val"]]), primary,
                                      held_cells if "own" in sets else None)
        test_ids = list(tests[primary][2]["id"]) if primary in tests else []
        register_media(run, "voice", "v1_pretrained", MODEL_ID, rep, per, adv, sources, 0, 0, {"model_id": MODEL_ID},
                       test_ids, note="v1 baseline on identical clips", smoke=args.smoke)


if __name__ == "__main__":
    main()
