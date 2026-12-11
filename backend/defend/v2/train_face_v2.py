"""
FraudShield v2 -- synthetic / deepfake face detector for video-KYC.

What v1 does and does not do: v1's video-KYC detector (FaceNet) checks IDENTITY:
does the face on the call match the customer's reference photo (n=12). It cannot
tell that the face itself is machine-generated. This detector covers that gap:
"is this face a real photograph?". The two are complementary and both feed fusion.

Design: frozen CLIP ViT image encoder; features = CLS token of the last
--n-layers transformer layers (intermediate layers carry the low-level generation
artefacts that the final, semantic layer discards) -> layer-weighted MLP head.

Data:
  faces140k   140k Real and Fake Faces (70k FFHQ photos vs 70k StyleGAN faces):
              local Kaggle layout data/raw/faces_140k/**/real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}
              or streamed from Hugging Face (TheKernel01/140k-Real-and-Fake-Faces) with --hf.
  own_kyc     frames from our bonafide video-KYC clips (data/generated/video_kyc_bonafide/*.mp4):
              REAL faces captured on a webcam -> measures the false-alarm rate on genuine
              customers (a StyleGAN-only training set can mistake webcam artefacts for fakes).
Red-team robustness: the test set is also "laundered" (JPEG 50-75, 0.5-0.8x resize,
then upscaled), the way a face looks after a video call; scored separately.

Known limitation, stated: StyleGAN faces are one generator family. Face-swap and
diffusion faces are different; the held-out generalisation test for those needs a
face-swap set (e.g. DF40 / Celeb-DF) added as another --extra-test folder.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from media_common import EMB_CACHE, GEN, RAW, evaluate_sets, register_media  # noqa: E402
import registry  # noqa: E402
from tracker import Run  # noqa: E402
from train_voice_v2 import train_head  # noqa: E402  (same layer-weighted MLP head)

HF_FACES = "TheKernel01/140k-Real-and-Fake-Faces"
SPLIT_NAMES = {"train": ("train", "train"), "val": ("valid", "validation"), "test": ("test", "test")}


def faces_items(split: str, n_max: int, use_hf: bool, seed: int):
    local_name, hf_name = SPLIT_NAMES[split]
    roots = list((RAW / "faces_140k").rglob(f"real-vs-fake/{local_name}"))
    rng = np.random.default_rng(seed)
    if roots:
        items = []
        for lab, sub in ((0, "real"), (1, "fake")):
            files = sorted((roots[0] / sub).glob("*.jpg"))
            pick = rng.choice(len(files), min(len(files), n_max // 2), replace=False) if files else []
            items += [{"id": f"f140k:{local_name}/{sub}/{files[i].name}", "label": lab, "image": str(files[i]),
                       "segment": sub, "source": f"faces140k/{local_name}"} for i in pick]
        return items, "local"
    if not use_hf:
        return [], None
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{HF_FACES}/data/{hf_name}-*.parquet"))
    items = []
    for f in files:
        pf = pq.ParquetFile(fs.open(f))
        groups = rng.permutation(pf.metadata.num_row_groups)
        for g in groups:
            if len(items) >= n_max:
                break
            t = pf.read_row_group(int(g)).to_pandas().sample(frac=1, random_state=int(g)).head(max(8, n_max // 6))
            for i, r in enumerate(t.itertuples()):
                items.append({"id": f"f140k:{hf_name}:{f.split('/')[-1]}:{g}:{i}", "label": int(r.label),
                              "image": r.image["bytes"], "segment": "fake_stylegan" if r.label else "real_ffhq",
                              "source": f"faces140k/{hf_name} (hf)"})
        if len(items) >= n_max:
            break
    return items[:n_max], "huggingface (streamed)"


def own_kyc_items(frames_per_video: int):
    import cv2
    out = []
    for v in sorted((GEN / "video_kyc_bonafide").glob("*.mp4")):
        cap = cv2.VideoCapture(str(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        for k, idx in enumerate(np.linspace(0, n - 1, frames_per_video).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok:
                ok2, buf = cv2.imencode(".jpg", fr)
                out.append({"id": f"kyc:{v.stem}:{k}", "label": 0, "image": buf.tobytes(), "segment": v.stem,
                            "source": "own video_kyc_bonafide"})
        cap.release()
    return out


def load_image(x):
    from PIL import Image
    return Image.open(io.BytesIO(x) if isinstance(x, (bytes, bytearray)) else x).convert("RGB")


def launder(img, rng):
    from PIL import Image
    w, h = img.size
    s = rng.uniform(0.5, 0.8)
    small = img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=int(rng.integers(50, 76)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((w, h), Image.BILINEAR)


class ClipEncoder:
    def __init__(self, model_id, n_layers, device=None):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModel
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        from media_common import hf_safetensors_dir
        path = hf_safetensors_dir(model_id)      # transformers 5 + torch 2.2 cannot read .bin weights
        self.proc = CLIPImageProcessor.from_pretrained(path)
        self.model = CLIPVisionModel.from_pretrained(path, use_safetensors=True).to(self.dev).eval()
        self.n_layers = n_layers
        self.model_id = model_id

    def embed(self, imgs):
        with self.torch.no_grad():
            x = self.proc(images=imgs, return_tensors="pt")["pixel_values"].to(self.dev)
            hs = self.model(pixel_values=x, output_hidden_states=True).hidden_states
        cls = self.torch.stack([h[:, 0] for h in hs[-self.n_layers:]], dim=1)  # B, L, D
        return cls.cpu().numpy().astype(np.float16)


def embed_items(items, enc, seed_launder, run, tag, batch=32):
    cache_p = EMB_CACHE / "face" / f"{enc.model_id.replace('/', '__')}_L{enc.n_layers}.npz"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_p.exists():
        z = np.load(cache_p)
        cache = dict(zip(z["ids"].tolist(), z["emb"]))
    rng = np.random.default_rng(seed_launder or 0)
    keys = [hashlib.sha1(f"{it['id']}|{seed_launder}".encode()).hexdigest() for it in items]
    todo = [(k, it) for k, it in zip(keys, items) if k not in cache]
    t0 = time.time()
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        imgs = [load_image(it["image"]) for _, it in chunk]
        if seed_launder is not None:
            imgs = [launder(im, rng) for im in imgs]
        for (k, _), e in zip(chunk, enc.embed(imgs)):
            cache[k] = e
        if (i // batch) % 10 == 0:
            print(f"   [{tag}] embedded {min(i + batch, len(todo)):,}/{len(todo):,} ({time.time() - t0:.0f}s)")
    if todo:
        np.savez(cache_p, ids=np.array(list(cache)), emb=np.stack(list(cache.values())))
        run.change(f"embedded {len(todo):,} new {tag} images with {enc.model_id} (cached)")
    meta = pd.DataFrame([{k: v for k, v in it.items() if k != "image"} for it in items])
    return np.stack([cache[k] for k in keys]).astype(np.float32), meta["label"].to_numpy(), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="openai/clip-vit-base-patch32")
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--hf", action="store_true", help="stream 140k faces from Hugging Face if not on disk")
    ap.add_argument("--max-train", type=int, default=20000)
    ap.add_argument("--max-val", type=int, default=4000)
    ap.add_argument("--max-test", type=int, default=6000)
    ap.add_argument("--launder-train", type=float, default=0.5, help="fraction of training images also added laundered")
    ap.add_argument("--kyc-frames", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    dom = "face" + ("__smoke" if args.smoke else "")
    with Run(kind="smoke" if args.smoke else "train", domain=dom, name=f"{args.encoder.split('/')[-1]} last-{args.n_layers} CLS + MLP",
             model_family="clip_head", tags=["deepfake", "face", "kyc"]) as run:
        run.params(**{k: v for k, v in vars(args).items() if k != "note"})
        enc = ClipEncoder(args.encoder, args.n_layers)
        sources, data = [], {}
        for sp, n in (("train", args.max_train), ("val", args.max_val), ("test", args.max_test)):
            items, where = faces_items(sp, n, args.hf, seed=11)
            if not items:
                raise SystemExit("140k faces not found: run acquire_media.py --only faces140k, or pass --hf")
            data[sp] = items
            sources.append({"kind": "real", "name": f"140k Real and Fake Faces / {sp}", "where": where, "rows": len(items),
                            "fraud_rows": int(sum(i["label"] for i in items)), "fingerprint": f"faces140k:{sp}:{n}"})
        kyc = own_kyc_items(args.kyc_frames)
        if kyc:
            sources.append({"kind": "own_generated", "name": "own video-KYC bonafide frames (genuine webcam faces)",
                            "rows": len(kyc), "fraud_rows": 0, "fingerprint": f"kyc_frames:{len(kyc)}"})
        for s in sources:
            run.data_source(**s)
        Xtr, ytr, mtr = embed_items(data["train"], enc, None, run, "train")
        if args.launder_train > 0:
            k = int(len(data["train"]) * args.launder_train)
            Xl, yl, ml = embed_items(data["train"][:k], enc, 7, run, "train (laundered)")
            Xtr, ytr, mtr = np.concatenate([Xtr, Xl]), np.concatenate([ytr, yl]), pd.concat([mtr, ml.assign(segment=ml["segment"] + "+laundered")])
            run.change(f"added {k:,} laundered training faces (JPEG 50-75, 0.5-0.8x down/up-scale) to mimic a video call")
        Xva, yva, mva = embed_items(data["val"], enc, None, run, "val")
        tests = {"faces140k_test": embed_items(data["test"], enc, None, run, "test"),
                 "faces140k_laundered": embed_items(data["test"], enc, 99, run, "test (laundered)")}
        if kyc:
            tests["own_kyc_real"] = embed_items(kyc, enc, None, run, "own KYC frames")
        run.split("train", len(ytr), int(ytr.sum()))
        run.split("val", len(yva), int(yva.sum()))
        for k, (_, y, m) in tests.items():
            run.split(f"test: {k}", len(y), int(y.sum()))
            run.samples(f"test: {k}", m.head(40).to_dict("records"))
        run.samples("train", mtr.sample(min(len(mtr), 40), random_state=1).to_dict("records"))
        head, predict, best_ep = train_head(Xtr, ytr, Xva, yva, args, run)
        sets = {k: {"scores": predict(X), "y": y, "segments": m["segment"].to_numpy()} for k, (X, y, m) in tests.items()}
        rep, per, adv = evaluate_sets(run, sets, predict(Xva), yva, "faces140k_test")
        import torch
        path = registry.version_dir(dom) / f"{run.id}.head.pt"
        torch.save(head.state_dict(), path)
        run.artifact("head", path)
        if args.note:
            run.change(args.note)
        register_media(run, "face", "clip_head", args.encoder, rep, per, adv, sources, len(ytr), int(ytr.sum()),
                       dict(vars(args), best_epoch=best_ep), list(tests["faces140k_test"][2]["id"]), note=args.note, smoke=args.smoke)


if __name__ == "__main__":
    main()
