"""
FraudShield v2 -- document (invoice) tampering detector.

v1 (rapidocr + QR cross-check) reads printed fields and compares them with the
QR payload: P 0.938 / R 1.000 on n=680. Its weak spot is structural: a forger who
edits the printed field AND regenerates a matching QR defeats a pure consistency
check, and OCR degrades on re-photographed or recompressed documents.

v2 adds image forensics that look at HOW the image was made, not what it says:
  ela_*      error-level analysis: resave as JPEG q90, block-wise difference statistics
             (edited regions recompress differently from the rest)
  noise_*    high-pass noise residual, block variance statistics (pasted regions carry a
             different noise fingerprint)
  edge_*     edge density statistics per block (re-typed text has different sharpness)
  copymove_* ORB keypoints matched against themselves at a spatial offset (cloned regions)
  content_*  (default on; --no-content to disable) what the document SAYS, read with OCR:
             printed fields vs QR payload (per field), totals arithmetic
             (subtotal + CGST + SGST = grand total, CGST = SGST, line items qty x rate),
             GSTIN / IFSC format validity, and a VENDOR-MASTER check: is this bank
             account on file for this beneficiary (vendor master = accounts read from
             TRAINING-split genuine invoices only, the way a bank keeps payee records).
-> LightGBM, early stopping on validation PR-AUC, curves logged.

Why content features are not optional (smoke-test finding, 2026-12-10): the red team
renders every forged invoice from scratch, so there are no pixel-level edit traces --
forensics alone scored ROC-AUC 0.61 on held-out cells. Held-out cells are exactly the
forger-regenerates-the-QR attacks, which a printed-vs-QR comparison cannot see either.

Red-team robustness set: every test image is also "laundered" (JPEG q 60-80 +
0.7-0.9x downscale + slight blur), the cheapest thing a forger does to hide edits,
and scored as a separate test set ("own_laundered").

Splits: our generated train-portion tampering cells may be trained on; held-out
cells are test only. Bonafide invoices are split 70/15/15 by hash.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from media_common import evaluate_sets, own_cases, register_media  # noqa: E402
from common import REPO_ROOT  # noqa: E402
import registry  # noqa: E402
from tracker import Run, feature_stats  # noqa: E402

BLOCK = 32


def _blocks(a: np.ndarray, f=np.mean) -> np.ndarray:
    h, w = a.shape[:2]
    hh, ww = h // BLOCK, w // BLOCK
    a = a[: hh * BLOCK, : ww * BLOCK]
    return f(f(a.reshape(hh, BLOCK, ww, BLOCK), axis=3), axis=1) if a.ndim == 2 else None


def _stats(prefix: str, v: np.ndarray) -> dict:
    v = v.ravel().astype(np.float64)
    med = np.median(v) + 1e-6
    return {f"{prefix}_mean": v.mean(), f"{prefix}_std": v.std(), f"{prefix}_p99": np.percentile(v, 99),
            f"{prefix}_max": v.max(), f"{prefix}_max_over_median": v.max() / med,
            f"{prefix}_top1pct_over_median": np.sort(v)[-max(1, len(v) // 100):].mean() / med}


def launder(img, rng):
    from PIL import Image, ImageFilter
    w, h = img.size
    s = rng.uniform(0.7, 0.9)
    img = img.resize((int(w * s), int(h * s)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.8)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(rng.integers(60, 81)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def forensic_features(img) -> dict:
    import cv2
    from PIL import Image
    img = img.convert("RGB")
    if max(img.size) > 1600:
        r = 1600 / max(img.size)
        img = img.resize((int(img.size[0] * r), int(img.size[1] * r)), Image.BILINEAR)
    a = np.asarray(img).astype(np.float32)
    g = a.mean(axis=2)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    re = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).astype(np.float32)
    ela = np.abs(a - re).mean(axis=2)
    f = {}
    f.update(_stats("ela_block", _blocks(ela)))
    f["ela_global_mean"] = float(ela.mean())
    resid = g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32)
    f.update(_stats("noise_block_var", _blocks(resid ** 2)))
    edges = cv2.Canny(g.astype(np.uint8), 80, 160).astype(np.float32) / 255
    f.update(_stats("edge_block", _blocks(edges)))
    orb = cv2.ORB_create(nfeatures=1500)
    kp, des = orb.detectAndCompute(g.astype(np.uint8), None)
    n_clone = 0
    if des is not None and len(kp) > 10:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        for m in bf.knnMatch(des, des, k=3):
            for x in m[1:]:
                if x.distance < 25:
                    p, q = np.array(kp[x.queryIdx].pt), np.array(kp[x.trainIdx].pt)
                    if np.linalg.norm(p - q) > 40:
                        n_clone += 1
    f["copymove_matches"] = n_clone
    f["copymove_per_kp"] = n_clone / max(1, len(kp))
    f["img_w"], f["img_h"] = img.size
    return {k: float(v) for k, v in f.items()}


# ------------------------------------------------------------ content (OCR)
import json as _json
import re as _re

_OCR = None
_NUM = r"([0-9][0-9,]*\.?[0-9]*)"


CONTENT_VERSION = "v2-preproc"   # part of the cache key: changing preprocessing invalidates cached OCR


def _prep_for_ocr(img):
    """Robustness fix (2026-12-10): laundered invoices (JPEG 60-80, 0.7-0.9x) lost most OCR
    fields. Upscale small images back to ~1600 px wide and unsharp-mask before reading."""
    from PIL import ImageFilter, ImageOps
    w, h = img.size
    if w < 1500:
        s = 1600 / w
        img = img.resize((int(w * s), int(h * s)), 3)  # bicubic
    img = ImageOps.autocontrast(img.convert("L")).convert("RGB")
    return img.filter(ImageFilter.UnsharpMask(radius=2, percent=160, threshold=2))


def _ocr_lines(img) -> list[str]:
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    res, _ = _OCR(np.asarray(_prep_for_ocr(img))[:, :, ::-1])
    return [r[1] for r in (res or [])]


def _qr(img) -> dict | None:
    import cv2
    a = np.asarray(img)[:, :, ::-1]
    det = cv2.QRCodeDetector()
    for scale in (1.0, 2.0, 1.5, 0.5):
        b = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else a
        g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        bins = [cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5),
                cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]]
        for c in (b, g, *bins):
            try:
                d, _, _ = det.detectAndDecode(c)
            except cv2.error:      # OpenCV 4.10 throws on degenerate (zero-area) QR corners
                continue
            if d:
                try:
                    return _json.loads(d)
                except Exception:
                    return {"raw": d}
    return None


def _f(x):
    try:
        return float(str(x).replace(",", ""))
    except Exception:
        return None


def parse_fields(lines: list[str]) -> dict:
    t = "\n".join(lines)
    g = lambda pat: (_re.search(pat, t, _re.I).group(1).strip() if _re.search(pat, t, _re.I) else None)  # noqa: E731
    f = {"invoice_number": g(r"(INV-\d+)"), "gstin": g(r"GSTIN[:\s]*([0-9A-Z]{15})"),
         "ifsc": g(r"IFSC[:\s]*([A-Z0-9]{11})"), "bank_account": g(r"A/?C\s*No\.?[:\s]*([0-9]{6,20})"),
         "beneficiary": g(r"Payable to[:\s]*(.+)"), "subtotal": _f(g(r"Subtotal[:\s]*" + _NUM)),
         "cgst": _f(g(r"CGST[^:]*[:\s]*" + _NUM)), "sgst": _f(g(r"SGST[^:]*[:\s]*" + _NUM)),
         "amount": _f(g(r"GRAND\s*TOTAL[:\s]*" + _NUM))}
    # line items: numbers between the "Amount" header and "Subtotal"
    try:
        i0 = next(i for i, l in enumerate(lines) if l.strip().lower() == "amount")
        i1 = next(i for i, l in enumerate(lines) if l.lower().startswith("subtotal"))
        nums = [_f(l) for l in lines[i0 + 1:i1] if _re.fullmatch(r"[0-9][0-9,]*\.?[0-9]*", l.strip())]
        f["item_numbers"] = [n for n in nums if n is not None]
    except StopIteration:
        f["item_numbers"] = []
    return f


def gstin_ok(g):
    return float(bool(g and _re.fullmatch(r"[0-3][0-9][A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]", g)))


def content_features(img, vendor_master: dict | None) -> tuple[dict, dict]:
    lines = _ocr_lines(img)
    p = parse_fields(lines)
    q = _qr(img)
    f = {"content_n_lines": len(lines), "content_qr_decoded": float(q is not None and "raw" not in q)}
    for k in ("invoice_number", "beneficiary", "amount", "bank_account"):
        pv, qv = p.get(k), (q or {}).get(k)
        if pv is None or qv is None:
            f[f"content_mismatch_{k}"] = np.nan
        elif k == "amount":
            f[f"content_mismatch_{k}"] = float(abs(float(pv) - float(qv)) > 0.02)
        else:
            f[f"content_mismatch_{k}"] = float(str(pv).strip().lower() != str(qv).strip().lower())
    sub, c, s_, tot = p.get("subtotal"), p.get("cgst"), p.get("sgst"), p.get("amount")
    f["content_total_err"] = abs(sub + c + s_ - tot) / max(tot, 1) if None not in (sub, c, s_, tot) else np.nan
    f["content_cgst_ne_sgst"] = float(abs(c - s_) > 0.02) if None not in (c, s_) else np.nan
    f["content_tax_ratio"] = (c + s_) / sub if None not in (sub, c, s_) and sub else np.nan
    nums = p.get("item_numbers") or []
    bad = tot_items = 0
    for i in range(0, len(nums) - 2, 3):
        qn, rate, amt = nums[i:i + 3]
        tot_items += amt
        bad += abs(qn * rate - amt) > 0.05
    f["content_line_errors"] = float(bad)
    f["content_items_vs_subtotal_err"] = abs(tot_items - sub) / max(sub, 1) if sub and nums else np.nan
    f["content_gstin_valid"] = gstin_ok(p.get("gstin"))
    f["content_ifsc_valid"] = float(bool(p.get("ifsc") and _re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", p["ifsc"])))
    ben, acct = (p.get("beneficiary") or "").strip().lower(), p.get("bank_account")
    if vendor_master is not None:
        known = vendor_master.get(ben)
        f["content_vendor_known"] = float(known is not None)
        f["content_vendor_account_on_file"] = (float(acct in known) if known is not None and acct else np.nan)
    return f, {"fields": {k: v for k, v in p.items() if k != "item_numbers"}, "qr": q}


def ocr_features(path: str, det) -> dict:
    try:
        score, ev = det.score_with_evidence(path)
        mism = ev.get("mismatched_fields", []) if isinstance(ev, dict) else []
        return {"ocr_v1_score": float(score), "ocr_n_mismatch": float(len(mism)),
                "ocr_qr_decoded": float(bool(ev.get("qr_decoded", True))) if isinstance(ev, dict) else np.nan}
    except Exception:
        return {"ocr_v1_score": np.nan, "ocr_n_mismatch": np.nan, "ocr_qr_decoded": np.nan}


def _cache():
    from media_common import EMB_CACHE
    p = EMB_CACHE / "document" / "content_cache.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p, (_json.loads(p.read_text()) if p.exists() else {})


def build(df: pd.DataFrame, with_ocr: bool, launder_seed=None, content=True, vendor_master=None,
          parsed_out: dict | None = None) -> pd.DataFrame:
    from PIL import Image
    cpath, ccache = _cache() if content else (None, {})
    det = None
    if with_ocr:
        sys.path.insert(0, str(REPO_ROOT / "backend"))
        from defend.pretrained.document_consistency_detector import DocumentConsistencyDetector
        det = DocumentConsistencyDetector()
    rng = np.random.default_rng(launder_seed or 0)
    rows = []
    for i, r in enumerate(df.itertuples()):
        img = Image.open(r.payload).convert("RGB")
        if launder_seed is not None:
            img = launder(img, rng)
        f = forensic_features(img)
        if content:
            key = f"{r.id}|{launder_seed}|{CONTENT_VERSION}"
            if key not in ccache:
                cf, parsed = content_features(img, None)
                ccache[key] = {"f": {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in cf.items()},
                               "parsed": parsed}
            cf = {k: (np.nan if v is None else v) for k, v in ccache[key]["f"].items()}
            parsed = ccache[key]["parsed"]
            if vendor_master is not None:
                ben = (parsed["fields"].get("beneficiary") or "").strip().lower()
                acct = parsed["fields"].get("bank_account")
                known = vendor_master.get(ben)
                cf["content_vendor_known"] = float(known is not None)
                cf["content_vendor_account_on_file"] = float(acct in known) if known is not None and acct else np.nan
            f.update(cf)
            if parsed_out is not None:
                parsed_out[r.id] = parsed
        if det is not None:
            if launder_seed is not None:
                tmp = Path(r.payload).with_suffix(".laundered.jpg")
                img.save(tmp, "JPEG", quality=95)
                f.update(ocr_features(str(tmp), det))
                tmp.unlink(missing_ok=True)
            else:
                f.update(ocr_features(r.payload, det))
        rows.append(f)
        if (i + 1) % 50 == 0:
            print(f"   features {i + 1:,}/{len(df):,}")
            if content:
                cpath.write_text(_json.dumps(ccache))
    if content:
        cpath.write_text(_json.dumps(ccache))
    return pd.DataFrame(rows, index=df.index)


def vendor_master_from(df_bonafide_train: pd.DataFrame) -> dict:
    """beneficiary -> set(bank accounts), from TRAINING-split genuine invoices only."""
    vm = {}
    parsed = {}
    build(df_bonafide_train, False, None, True, None, parsed)
    for pid, p in parsed.items():
        ben = (p["fields"].get("beneficiary") or "").strip().lower()
        if ben and p["fields"].get("bank_account"):
            vm.setdefault(ben, set()).add(p["fields"]["bank_account"])
    return vm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-ocr", action="store_true", help="add the v1 OCR/QR consistency evidence as features (slow)")
    ap.add_argument("--no-launder-train", action="store_true", help="do not add laundered copies of training images")
    ap.add_argument("--no-content", action="store_true", help="forensics only (the v2 smoke baseline)")
    ap.add_argument("--max-per-split", type=int, default=None, help="cap rows per split (smoke tests)")
    ap.add_argument("--custom", default=None, help="use a custom dataset (data/custom/<name>) instead of the generated invoices")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    import lightgbm as lgb

    if args.custom:
        from media_common import custom_cases
        df = custom_cases(args.custom, "document_fraud", "file")
    else:
        df = own_cases("document_attacks", "document_bonafide", "image_path", "*.png")
    if not len(df):
        raise SystemExit("no generated documents found under data/generated/document_*")
    df = df[df["payload"].map(lambda p: Path(p).exists())].reset_index(drop=True)
    held = set(df.loc[(df["portion"] == "held_out") & (df["label"] == 1), "cell"])
    dom = "document" + ("__smoke" if args.smoke else "")
    fam = "forensics_lgbm" + ("" if args.no_content else "+content") + ("+v1ocr" if args.with_ocr else "")
    if args.max_per_split:
        df = pd.concat([g.sample(min(len(g), args.max_per_split), random_state=0) for _, g in df.groupby("split")]).reset_index(drop=True)
    with Run(kind="smoke" if args.smoke else "train", domain=dom, name=f"{fam} (invoice tampering)", model_family=fam,
             tags=["document", "forensics"]) as run:
        src = {"kind": "own_generated", "name": "FraudShield generated invoices (attacks + bonafide)", "rows": int(len(df)),
               "fraud_rows": int(df["label"].sum()), "held_out_cells": sorted(held), "fingerprint": f"own_docs:{len(df)}"}
        run.data_source(**src)
        content = not args.no_content
        run.params(with_v1_ocr=args.with_ocr, content_features=content, launder_train=not args.no_launder_train, block=BLOCK,
                   max_per_split=args.max_per_split)
        tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
        vm = None
        if content:
            vm = vendor_master_from(tr[tr["label"] == 0])
            run.change(f"vendor master built from {int((tr['label'] == 0).sum())} TRAINING-split genuine invoices: "
                       f"{len(vm)} beneficiaries, {sum(len(v) for v in vm.values())} accounts on file")
        print(f"train {len(tr)} val {len(va)} test {len(te)}; computing features ...")
        B = lambda d, seed=None: build(d, args.with_ocr, seed, content, vm)  # noqa: E731
        Ftr, Fva, Fte = B(tr), B(va), B(te)
        Fte_l = B(te, 99)
        ytr = tr["label"].to_numpy()
        if not args.no_launder_train:
            Ftr_l = B(tr, 7)
            Ftr, ytr = pd.concat([Ftr, Ftr_l], ignore_index=True), np.concatenate([ytr, ytr])
            run.change(f"added {len(Ftr_l):,} laundered copies (JPEG 60-80, 0.7-0.9x resize, blur) of training images")
        cols = list(Ftr.columns)
        run.split("train", len(ytr), int(ytr.sum()))
        run.split("val", len(va), int(va["label"].sum()))
        run.split("test: own", len(te), int(te["label"].sum()))
        run.split("test: own_laundered", len(te), int(te["label"].sum()))
        run.features(feature_stats(Ftr, ytr))
        for k, d in (("train", tr), ("val", va), ("test: own", te)):
            run.samples(k, d.sample(min(len(d), 40), random_state=1)[["id", "label", "cell", "portion", "payload"]].to_dict("records"))
        hist = {}
        p = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=10, feature_fraction=0.8,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42, metric="average_precision")
        b = lgb.train(p, lgb.Dataset(Ftr, ytr), 3000, valid_sets=[lgb.Dataset(Ftr, ytr), lgb.Dataset(Fva, va["label"])],
                      valid_names=["train", "val"], callbacks=[lgb.early_stopping(200, verbose=False), lgb.record_evaluation(hist), lgb.log_evaluation(200)])
        run.curves_bulk("PR-AUC (average precision)", "train", hist["train"]["average_precision"])
        run.curves_bulk("PR-AUC (average precision)", "val", hist["val"]["average_precision"])
        run.params(**{f"hp.{k}": v for k, v in p.items()}, best_iteration=int(b.best_iteration))
        imp = b.feature_importance("gain")
        run.set(top_features=[{"feature": c, "importance": float(g)} for g, c in sorted(zip(imp, cols), reverse=True)[:20]])
        pr = lambda F: b.predict(F[cols], num_iteration=b.best_iteration)  # noqa: E731
        sets = {"own": {"scores": pr(Fte), "y": te["label"].to_numpy(), "segments": te["cell"].to_numpy(), "cells": te["cell"].to_numpy()},
                "own_laundered": {"scores": pr(Fte_l), "y": te["label"].to_numpy(), "segments": te["cell"].to_numpy()}}
        rep, per, adv = evaluate_sets(run, sets, pr(Fva), va["label"].to_numpy(), "own", held)
        path = registry.version_dir(dom) / f"{run.id}.lgbm.txt"
        b.save_model(str(path))
        run.artifact("model", path)
        if args.note:
            run.change(args.note)
        register_media(run, "document", fam, fam, rep, per, adv, [src], len(ytr), int(ytr.sum()), dict(p, best_epoch=int(b.best_iteration)),
                       list(te["id"]), note=args.note, smoke=args.smoke)


if __name__ == "__main__":
    main()
