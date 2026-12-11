"""
FraudShield v2 -- video-KYC identity-swap detection (face verification).

The question for an identity swap is "is the person on the call the customer on file?",
which is face VERIFICATION, not fake-face detection: an impostor shows a real face, just
the wrong one. So the detector compares the face in the KYC video with the customer's
reference photo:

  encoder     FaceNet InceptionResnetV1 pretrained on VGGFace2 (facenet-pytorch, already in
              the project's venv for v1) -> 512-d identity embedding
  face crop   MTCNN (facenet-pytorch) when torchvision is available, else OpenCV's Haar
              cascade, else a centre crop
  score       mismatch score = 1 - max cosine similarity between the reference photo and the
              faces in up to --frames frames of the video (an attacker only needs to be
              mistaken for the customer in one frame, so we take the best match)
  threshold   chosen on LFW *train* pairs (2,200 labelled same / different-person pairs);
              never on test
  tests       LFW test pairs (1,000), the same pairs "laundered" to video-call quality
              (downscale, blur, JPEG), and our own video-KYC cases from Supabase
              (reference photo + call video; impostor = fraud)

What this does NOT catch: a face-swap deepfake of the customer (the face matches by
construction). That needs a manipulation detector trained on face-swap data such as
FaceForensics++ or Celeb-DF, which are released on request only.

  python backend/defend/v2/train_kyc_v2.py
  python backend/defend/v2/train_kyc_v2.py --smoke --max-lfw 300
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402
from media_common import evaluate_sets, register_media  # noqa: E402
from tracker import Run  # noqa: E402

CACHE = REPO_ROOT / "data" / "generated" / "kyc_v2"


class FaceEncoder:
    def __init__(self, device=None):
        import torch
        from facenet_pytorch.models.inception_resnet_v1 import InceptionResnetV1
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.dev)
        self.mtcnn = None
        try:
            import os
            if os.environ.get("FS_KYC_CROPPER") == "haar":
                raise ImportError("forced Haar cropper")
            from facenet_pytorch import MTCNN
            self.mtcnn = MTCNN(image_size=160, margin=14, post_process=False, device=self.dev)
            self.cropper = "mtcnn"
        except Exception:
            import cv2
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self.cropper = "haar" if not self.haar.empty() else "centre crop (no face detector available)"

    def crop(self, img: np.ndarray) -> np.ndarray | None:
        """img: HxWx3 uint8 RGB -> 160x160x3 float face crop, or None if no face."""
        from PIL import Image
        if self.mtcnn is not None:
            t = self.mtcnn(Image.fromarray(img))
            if t is None:
                return None
            return t.permute(1, 2, 0).cpu().numpy()
        import cv2
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = self.haar.detectMultiScale(g, 1.1, 4, minSize=(40, 40)) if not self.haar.empty() else []
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            m = int(0.15 * w)
            img = img[max(0, y - m): y + h + m, max(0, x - m): x + w + m]
        else:
            h, w = img.shape[:2]
            s = min(h, w)
            img = img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
        return np.asarray(Image.fromarray(img).resize((160, 160)), np.float32)

    def embed(self, faces: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        x = torch.tensor(np.stack(faces), dtype=torch.float32).permute(0, 3, 1, 2)
        x = (x - 127.5) / 128.0
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 64):
                out.append(self.model(x[i:i + 64].to(self.dev)).cpu().numpy())
        e = np.concatenate(out)
        return e / np.linalg.norm(e, axis=1, keepdims=True)


def launder(img: np.ndarray, rng) -> np.ndarray:
    """Video-call quality: downscale, blur, JPEG."""
    from PIL import Image, ImageFilter
    im = Image.fromarray(img)
    w, h = im.size
    f = rng.uniform(0.35, 0.6)
    im = im.resize((max(16, int(w * f)), max(16, int(h * f)))).resize((w, h))
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(rng.integers(35, 65)))
    return np.asarray(Image.open(buf).convert("RGB"))


def lfw_scores(enc, subset, max_pairs, rng, laundered=False):
    from sklearn.datasets import fetch_lfw_pairs
    d = fetch_lfw_pairs(subset=subset, color=True, resize=1.0, data_home=str(CACHE / "lfw"))
    idx = np.arange(len(d.target))
    if max_pairs and len(idx) > max_pairs:
        idx = rng.choice(idx, max_pairs, replace=False)
    a_faces, b_faces, y = [], [], []
    scale = 255.0 if float(d.pairs.max()) <= 1.0 else 1.0
    for i in idx:
        a = np.clip(d.pairs[i, 0] * scale, 0, 255).astype(np.uint8)
        b = np.clip(d.pairs[i, 1] * scale, 0, 255).astype(np.uint8)
        if laundered:
            b = launder(b, rng)
        fa, fb = enc.crop(a), enc.crop(b)
        if fa is None or fb is None:                     # LFW pairs are already face-centred
            from PIL import Image
            fa = fa if fa is not None else np.asarray(Image.fromarray(a).resize((160, 160)), np.float32)
            fb = fb if fb is not None else np.asarray(Image.fromarray(b).resize((160, 160)), np.float32)
        a_faces.append(fa); b_faces.append(fb)
        y.append(0 if d.target[i] == 1 else 1)             # 1 = different person = identity swap
    ea, eb = enc.embed(a_faces), enc.embed(b_faces)
    return 1.0 - (ea * eb).sum(1), np.array(y), [f"lfw_{subset}_{i}" for i in idx]


def own_cases(enc, frames: int, run):
    """Our video-KYC cases from Supabase: reference photo vs faces in the call video."""
    import cv2
    import requests
    from PIL import Image
    try:
        import supabase_data as sb
        rows = sb.rest("attack_cases", {"select": "id,is_fraud,split_portion,artifacts,mutation_params",
                                        "attack_family": "eq.video_kyc_impersonation"})
    except Exception as e:
        run.data_note(f"own video-KYC cases not loaded: {e}")
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    scores, ys, ids, cells = [], [], [], []
    for r in rows:
        a = r.get("artifacts") or {}
        vu, pu = a.get("video_url"), a.get("reference_photo_url")
        if not vu or not pu:
            continue
        try:
            ref = np.asarray(Image.open(io.BytesIO(requests.get(pu, timeout=60).content)).convert("RGB"))
            vpath = CACHE / f"{r['id']}.mp4"
            if not vpath.exists():
                vpath.write_bytes(requests.get(vu, timeout=120).content)
        except Exception as e:
            run.data_note(f"case {r['id']}: download failed ({e})")
            continue
        cap = cv2.VideoCapture(str(vpath))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        faces = []
        for k in np.linspace(0, max(0, n - 1), frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, fr = cap.read()
            if ok:
                f = enc.crop(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                if f is not None:
                    faces.append(f)
        cap.release()
        fr_ = enc.crop(ref)
        if fr_ is None or not faces:
            run.data_note(f"case {r['id']}: no face found ({'reference' if fr_ is None else 'video'})")
            continue
        e = enc.embed([fr_] + faces)
        scores.append(float(1.0 - (e[1:] @ e[0]).max()))
        ys.append(int(bool(r["is_fraud"])))
        ids.append(r["id"])
        cells.append(str((r.get("mutation_params") or {}).get("impostor_pairing", "genuine" if not r["is_fraud"] else "impostor")))
    if not ys:
        return None
    return np.array(scores), np.array(ys), ids, np.array(cells, dtype=object)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--max-lfw", type=int, default=None, help="cap pairs per LFW split (smoke tests)")
    ap.add_argument("--no-own", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    dom = "kyc_identity"
    with Run(kind="smoke" if args.smoke else "train", domain=dom + ("__smoke" if args.smoke else ""),
             name="video-KYC identity swap: FaceNet verification vs reference photo", model_family="facenet_verification",
             tags=["kyc", "identity", "face"]) as run:
        run.params(**vars(args))
        t0 = time.time()
        enc = FaceEncoder(args.device)
        run.params(encoder="facenet-pytorch InceptionResnetV1 (VGGFace2)", face_cropper=enc.cropper, device=enc.dev)
        run.change(f"identity check = 1 - cosine similarity of FaceNet embeddings (reference photo vs best video frame); "
                   f"face crops by {enc.cropper}")
        sv, yv, _ = lfw_scores(enc, "train", args.max_lfw, rng)
        st, yt, ids_t = lfw_scores(enc, "test", args.max_lfw, rng)
        sl, yl, _ = lfw_scores(enc, "test", args.max_lfw, np.random.default_rng(args.seed), laundered=True)
        sources = [dict(kind="real", name="LFW pairs (sklearn fetch_lfw_pairs)", rows=int(len(yv) + len(yt)))]
        run.data_source(**sources[0])
        run.split("val (LFW train pairs: threshold only)", int(len(yv)), int(yv.sum()))
        run.split("test (LFW test pairs)", int(len(yt)), int(yt.sum()))
        sets = {"lfw_test": {"scores": st, "y": yt, "segments": None, "cells": None},
                "lfw_laundered": {"scores": sl, "y": yl, "segments": None, "cells": None}}
        if not args.no_own:
            own = own_cases(enc, args.frames, run)
            if own is not None:
                so, yo, ido, co = own
                sets["own_kyc"] = {"scores": so, "y": yo, "segments": co, "cells": None}
                run.data_source(kind="synthetic", name="own video-KYC cases (Supabase attack_cases)", rows=int(len(yo)),
                                fraud_rows=int(yo.sum()))
                run.samples("own_kyc", [{"id": i, "label": int(l), "mismatch_score": round(float(s), 4)} for i, s, l in zip(ido, so, yo)])
                run.data_note(f"own video-KYC set has only {len(yo)} cases ({int(yo.sum())} impostors): read its numbers as anecdotes")
        rep, per, adv = evaluate_sets(run, sets, sv, yv, "lfw_test", None)
        run.metrics(seconds=round(time.time() - t0, 1))
        register_media(run, dom, "facenet_verification", "reference-vs-video cosine", rep, per, adv, sources,
                       int(len(yv)), int(yv.sum()), {"encoder": "InceptionResnetV1-vggface2", "frames": args.frames,
                                                     "cropper": enc.cropper}, ids_t, note=args.note, smoke=args.smoke)


if __name__ == "__main__":
    main()
