# FraudShield v2 — Research Roadmap

Started 2026-12-10. The hackathon is over; FraudShield is now a research
project. v1's standing rules (`docs/SESSION_HANDOFF.md` §2) still apply in
full: no number without a real run, `score()` never sees labels, thresholds
are picked on validation only, and results that got worse are published too.

## Thesis

> **Cross-modal evidence accumulation over a scam *episode* detects attacks that
> every single-modality detector misses, and an adaptive red team that is
> rewarded for finding blind spots makes every detector measurably better
> round over round.**

Two parts, both measurable:
1. **Episode-level detection lift:** on held-out kill-chain mutations,
   PR-AUC / recall@1%FPR of the episode accumulator − the best single
   detector. If that lift is ~0, the thesis is wrong and we say so.
2. **Adaptive improvement:** the co-evolution curve, i.e. detector PR-AUC on
   a *frozen* held-out set after each red-team/retrain round, with the
   held-out mutation cells never trained on.

A closed red/blue loop by itself is **not** the novelty: generator–detector
co-evolution already exists in published work (fraud and phishing). The
contribution is the episode-level, cross-modal framing plus blind-spot-driven
adaptation with a leakage-proof evaluation.

---

## P0 — Fix the core models (in progress)

Diagnosis, from the repo as it stood on 2026-12-10:

| Problem | Evidence | v2 fix |
|---|---|---|
| One model across PaySim + IEEE-CIS | `features.parquet` = 26 cols; IEEE-CIS kept ~4 of ~430 | One model per domain (`backend/defend/v2/`) |
| Random split + whole-timeline velocity features | `dataset.py` `train_test_split(stratify=y)` | Chronological 70/15/15; every engineered feature causal |
| Real-data recall 0.42, PR-AUC 0.61 at threshold 0.98 | `models/metrics.json` | Early stopping on val PR-AUC; operating points at fixed FPR |
| Uncalibrated thresholds don't transfer | phishing FPR 39%, GNN collapse | Isotonic calibration on val; fusion consumes probabilities |
| GNN trained on IBM AML, tested on our rings | recall 0.0745 vs 0.0019 | Retrain on our own topology + PaySim receiver graph (P1-D) |

**Smoke-test evidence (head samples, NOT final; full runs pending on laptop):**

| Domain / feature set | Test PR-AUC | Recall @ val-best-F1 |
|---|---:|---:|
| PaySim v1-equivalent | 0.858 | 0.684 |
| PaySim no balance artifacts (core + causal receiver/sender) | 0.912 | 0.807 |
| PaySim full (incl. balance bookkeeping — simulator artifact) | 0.993 | 0.981 |
| IEEE-CIS v1-equivalent | 0.060 | 0.146 |
| IEEE-CIS raw columns | 0.416 | 0.380 |
| IEEE-CIS raw + causal UID aggregates | 0.461 | 0.380 |

The PaySim "full" number leans on balance-bookkeeping columns that are partly
a simulator artifact; the headline PaySim number is `no_balance_artifacts`.

### Built 2026-12-10 (second pass)

- **All six research datasets as separate domains** (`backend/defend/v2/domains.py`):
  PaySim, IEEE-CIS, ULB European cards, Bank Account Fraud (NeurIPS 2022),
  Elliptic Bitcoin graph, IBM AMLworld HI-Small (successor to AMLSim). Each has
  a causal feature builder, a time-based split with boundaries from real rows
  only, feature-set ablations, and a segment axis for per-segment recall.
  Download: `acquire_v2.py`.
- **Model registry + improvement ledger** (`registry.py`): every run is a
  version; challenger vs champion on the same frozen test (fingerprint-checked);
  explicit two-objective promotion rule (real quality guardrails + gain on real
  PR-AUC or on red-team probe recall); ledger entry lists what the system
  changed (data sources, synthetic rows, features, params) and the effect
  (metrics, per-segment recall, per-attack-type recall).
- **Adaptive red team for PaySim** (`redteam_paysim.py`, `adaptive_loop.py`):
  48 attack cells (4 typologies × 3 amount bands × 2 timings × 2 balance
  modes), 5 held out; a frozen probe set in the test period; Thompson-sampling
  bandit allocates each round's budget to the cells the model misses.
  Smoke evidence (time-contiguous head sample, steps ≤ 200): probe recall @0.1%
  FPR 0.458 → 0.894 → 0.969 over two rounds; held-out cells 0.433 → 0.878 →
  0.938; real-test PR-AUC 0.921 → 0.908 → 0.919. The bandit put round 1
  almost entirely into camouflage attacks, the weakest cells.
- **Local API** `backend/api/v2_routes.py` and **desktop app** `desktop/`
  (Tauri 2, Eagle Eye design system): Model Lab, Adaptive loop, Blind-spot map,
  Training jobs, Datasets, System.

### Built 2026-12-10 (third pass) — runs, baselines, red teams, media models

- **Run tracker** (`tracker.py`): every training run, evaluation, red-team round,
  dataset download and smoke test is a run under `backend/defend/models/v2/runs/`
  with: data sources (file, size, fingerprint), every split (rows, positives, time
  range, synthetic rows), per-feature statistics on the training split (incl. fraud
  vs legit means), preview rows (raw input rows and model-input rows per split) or
  sample files for media, all hyperparameters, environment (Python, packages,
  CPU/GPU, git commit + dirty flag, exact command), training curves (per boosting
  round / epoch, train and validation), metrics, runtime changes, an automatic diff
  against the previous run of the same kind, the registry version and decision,
  and the full log. Failed runs are kept. Desktop app: **Runs** page + run detail
  (Overview / Data / Hyperparameters / Training curves / Results / Log).
- **Model families** in `train_v2.py`: LightGBM, XGBoost, CatBoost, logistic
  regression (`--all-models`), same split, all registered. Smoke evidence (PaySim
  head, steps ≤ 200, no balance artifacts): PR-AUC CatBoost 0.930, XGBoost 0.923,
  LightGBM 0.922, logistic regression 0.104.
- **Red teams for IBM AML and IEEE-CIS** (`redteam_ibm.py`: fan-out, fan-in,
  cycle, scatter-gather, bipartite × amount × timing × banks, 60 cells, 6 held out;
  `redteam_ieee.py`: card testing, account takeover, bust-out from real legitimate
  templates, 36 cells, 4 held out), shared bandit core (`redteam.py`),
  `adaptive_loop.py --domain`. Smoke evidence (IEEE-CIS head, 120k rows): probe
  recall 0.00 → 0.77 after one round (held-out cells 0.79); real PR-AUC −0.008, so
  the guardrail kept the champion.
- **Media detectors** (`train_voice_v2.py`, `train_face_v2.py`, `train_text_v2.py`,
  `train_document_v2.py`, `acquire_media.py`), each logged + registered:
  * voice deepfake: frozen WavLM (or XLS-R) + learned layer weighting + MLP;
    ASVspoof 2019 LA (streamable from Hugging Face), In-the-Wild cross-domain test,
    own Chatterbox clones with held-out cells; telephony / μ-law / noise / pitch-shift
    "voice modulation" augmentation; `--compare-v1` scores the v1 model on the same clips.
  * synthetic face (KYC): frozen CLIP, last-N-layer CLS + head; 140k Real/Fake faces;
    laundered (video-call) robustness test; false-alarm rate on our genuine KYC frames.
  * phishing / scam text: TF-IDF+LR, multilingual MiniLM+LR, hybrid LightGBM with scam
    cues; difraud + UCI SMS spam + own cases with held-out cells (incl. employer_hr).
  * invoice tampering: image forensics + content checks (OCR fields vs QR, totals
    arithmetic, GSTIN/IFSC format, vendor master) and a laundered robustness test.
    Finding: forensics alone ROC-AUC 0.61 on held-out cells, because the red team
    renders forgeries from scratch (no pixel edits); content features are required.
    Generator limitation found: genuine invoices for the same beneficiary use random
    accounts, so the vendor-master feature cannot work on this data yet.

Media smoke findings (cloud sandbox, small samples, logged as runs):
- Voice (600 ASVspoof train clips + own clones): ASVspoof eval ROC-AUC 0.943 / EER 10.7%;
  own clones ROC-AUC 0.971 / EER 9.6%, but the ASVspoof-dominated validation threshold
  catches only 2.5% of own clones -> threshold transfer again; next: per-channel
  calibration and more own bonafide in validation.
- Text: TF-IDF+LR best (difraud test ROC-AUC 0.995; own held-out 0.986); MiniLM and hybrid
  generalise worse to own cells (0.77 / 0.80). employer_hr (low urgency, no link) is
  caught 0% by every model -> a generator gap, not a model gap: the red team must
  generate low-urgency/no-link and high-urgency/link-free TRAIN cells.
- Documents with content features: own held-out ROC-AUC 0.998, recall 94.8% at 0 false
  alarms; laundered (JPEG + resize) 0.926 / 44% -> OCR robustness is the next weakness.

Remaining P0 items:
- [ ] Full-data runs on the laptop (`train_v2.py --all --all-models`, `adaptive_loop.py --domain paysim|ibm_aml|ieee_cis --rounds 3`)
- [x] Red-team generators for IEEE-CIS and IBM AML
- [x] XGBoost + CatBoost + logistic-regression baselines per domain, same split
- [ ] Rules baseline (ENGINEERING_ROADMAP §2.1)
- [ ] Full media runs: `train_voice_v2.py --asvspoof-hf --compare-v1`, `train_face_v2.py --hf`, `train_text_v2.py --all-models`, `train_document_v2.py`
- [ ] Phishing red team: low-urgency / link-free and high-urgency / link train cells
- [ ] Autoencoder v2: train on legitimate rows of the TRAIN period only, per domain
- [ ] Wire v2 models into `fusion.py` behind a flag; v1 stays until v2 beats it

## P1 — Capabilities

Every capability follows the same contract: `score(input) -> {probability,
evidence[]}`, where each evidence item has a stable `evidence_id`, a
calibrated likelihood ratio, and a human-readable fact. No labels in.

### Upgrades to existing detectors
| Capability | Today | v2 upgrade |
|---|---|---|
| Transaction (PaySim/IEEE) | merged LightGBM/XGB/AE | P0 above |
| Voice deepfake / voice modulation | `mo-thecreator/Deepfake-audio-detection`, n=204, bonafide from LibriSpeech (channel confound) | Bonafide recorded through the *same* channel as spoofs; codec/telephony augmentation (8 kHz, μ-law, packet loss); pitch/formant-shift "modulation" attacks; compare against an AASIST-style model; per-attack-type recall |
| Document AI | rapidocr + QR cross-check | Add error-level analysis + copy-move detection, font/layout consistency, field-arithmetic checks (totals, GST), template drift |
| Phishing / SMS | TF-IDF + LogReg; urgency×URL confound | Generate the two missing cells first; then a small multilingual (Hinglish) transformer; calibrate |
| Video KYC | FaceNet, n=12 | Complete Colab section C; liveness / replay cues; n ≥ 300 before any claim |
| Mule GNN | GraphSAGE, experimental | See D below |

### New capabilities
- **A. Scam kill-chain episode graph.** Heterogeneous temporal graph per
  episode: customer, device, session, call, message, document, transaction,
  accounts. Red team generates whole chains (SMS → spoofed "bank/police"
  call → fake notice → coerced UPI transfer → mule hops) for typologies:
  digital arrest, fake KYC update, job/task scam, investment scam, refund scam.
- **B. Blind-spot cartographer.** For each detector, search the mutation
  space for cells where fraud ranks *below* legitimate traffic (the
  `employer_hr` phishing finding, generalised). Output: a per-cell map with
  recall, mean-score gap and a conformal interval.
- **C. Coercion / APP detector.** Victim-authorised push payments: genuine
  device and login, so tx models see nothing. Signals: active call during
  the transfer, first-time payee, amount ÷ balance, recent urgency messages,
  unusual hesitation/typing, screen-share apps.
- **D. Mule receiver detection.** Score receiving accounts, not transactions.
  Causal receiver features already exist in v2 PaySim; then a heterophily-aware
  temporal GNN trained on our own ring topology + the PaySim receiver graph,
  evaluated on held-out ring mutations.
- **E. Scam-call detector.** On-device ASR (faster-whisper tiny/base) →
  scam-script classifier (authority claim, urgency, secrecy, payment ask)
  + voice-spoof score + caller-ID context → call risk, streamed per window.
- **F. Evidence accumulator.** Bayesian combination of calibrated likelihood
  ratios across an episode with correlation discounting; replaces
  single-detector thresholds. Decision bands stay in `fusion.py`.
- **G. Evidence-locked investigator agent.** Local Ollama model, ≤ 2B params
  (e.g. `qwen2.5:1.5b` / `gemma2:2b`), installed on D:. It may only state facts
  that cite an `evidence_id`; a deterministic verifier strips any uncited
  sentence and any number not present in the evidence. It never sets scores
  or actions.

## P2 — Adaptive loop (the "RL" part)

- **Red-team policy = contextual bandit** (Thompson sampling) over mutation
  cells × typologies. Reward = detector miss rate on that cell, minus a
  realism penalty from the validators. This replaces the current
  "attack the weakest family" heuristic in `mutation_engine.py`.
- **Blue-team update = hard-example curriculum.** Misses from TRAIN-allowed
  cells join the next round's training set; HELD-OUT cells never do
  (`split_policy.py` enforces it, and a pytest asserts it).
- **Stopping rule:** stop a detector's rounds when held-out PR-AUC stops
  improving for 2 rounds; publish the curve either way.
- Optional later: PPO over generator parameters once the bandit plateaus.

## P3 — Local end-to-end runtime

One command starts everything on the laptop, with nothing deployed:
`python -m backend.runtime.local` → FastAPI + detectors loaded once + Ollama.
An **event router** receives an event (transaction, call audio chunk, SMS,
document, KYC video), attaches it to an open episode, runs only the relevant
detectors, updates the accumulator, and — when the episode crosses REVIEW —
asks the investigator for an evidence-locked case report. The war room
streams the episode timeline live.

## P4 — Evaluation & paper

- Per-detector tables: PR-AUC, recall@1%/0.1% FPR, Brier, with n.
- Episode lift table vs best single modality on held-out chains.
- Blind-spot maps before/after adaptation; co-evolution curves.
- Investigator: % sentences with valid evidence citations, unsupported-claim
  rate, analyst time per case (small user study).

## Where things run
- Tree models, feature building, inference: laptop (i5-12450HX, 16 GB).
- GNN, voice-model fine-tuning, video KYC: Colab GPU; artifacts are files,
  downloaded or synced via `tools/storage_sync.py` into `backend/defend/models/`.
- LLM: Ollama on the laptop, models stored on D:.

## Pass 6 (2026-12-10): data picker, pipeline, audit trail, one-script setup

**Where the data lives.** Supabase (free tier) holds the generated attack cases (`attack_cases`, 27,745 rows across 8 families, with mutation cells and a train / held-out portion), their media in the `attack-artifacts` bucket (invoice PNGs, voice WAVs, KYC MP4s), and the v1 evaluation history. The public datasets (PaySim, IEEE-CIS, ULB, BAF, Elliptic, IBM AML, ASVspoof, In-the-Wild, 140k faces) stay on the laptop in `data\raw` because they do not fit the free tier; trainers read them from disk.

**New code**
- `supabase_data.py`: read-only catalog of `attack_cases` grouped family → split → label → mutation cell (cached as parquet), row previews with artifact URLs, table previews, storage browsing.
- `build_dataset.py`: turns a selection of groups into `data\custom\<name>\` (manifest, cases.jsonl, downloaded media). Options: shuffle + seed, cap per group, split strategy. The default `keep_portion` keeps held-out attack cells test-only and hashes legitimate cases 70/15/15, so every split has negatives (the first version put all legitimate cases in train, which left a single-class test; the trainer correctly refused to register it). Logged as run kind `dataset`.
- `--custom <name>` on the text, voice and document trainers, plus a `custom_tx` tabular domain: picked transaction-style cases as positives, legitimate rows from `features.parquet` of the same source (10:1) as negatives.
- API: `/v2/data/*` (catalog, preview, table, storage, local, custom), `/v2/jobs/dataset`, `/v2/pipeline`, `/v2/audit`, `/v2/improvement`. Jobs launched from the app are appended to `jobs_v2/index.jsonl` so the audit trail survives restarts.
- App pages: **Pick data** (attack cases with image / audio / video / text previews, storage, tables, local datasets, built datasets with "Train" buttons), **Pipeline** (every stage with status, latest run vs the run before it, champions), **Audit trail** (runs + promotion decisions + jobs, search, CSV export), **Improvement** (per model: PR-AUC and attack recall across versions, verdict champion vs first comparable version; versions on a different test set are shown grey and never counted).
- `setup_and_run.ps1`: prerequisites (winget), reuses `backend\red`, packages, `.env` checks, optional Ollama in `D:\Ollama`, data, red team, every training stage, Tauri build. Resumable via markers; `-Quick` for smoke sizes.

**Verified in the cloud sandbox (smoke):** catalog of 27,745 cases built from Supabase in 54 s; a 591-case mixed dataset (5 families, shuffled) built with 231/231 media downloaded; the text trainer ran on it; all new endpoints return 200; the four pages render against real data. Not verified: the PS1 on Windows (no PowerShell here) and the Windows installer build.

**Document OCR robustness (smoke, 150 per split):** upscaling to ~1600 px with autocontrast and unsharp before OCR, plus QR decoding at more scales with adaptive / Otsu binarisation. On the laundered test (JPEG 60-80, resize, blur) ROC-AUC went from 0.926 to 0.984 and recall at the validation 1%-FPR threshold went from 44% to 69%. The clean held-out test stayed at ROC 1.000 / recall 100%. Cost: feature extraction is about 3x slower (the run took 39 min on the sandbox CPU). The run is registered as not comparable, because the earlier champion used a different test sample.
