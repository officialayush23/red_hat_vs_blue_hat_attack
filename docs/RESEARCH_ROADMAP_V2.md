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

## Pass 7 (2026-12-11): hybrid graph transformer (`train_gnn_v2.py`)

**Status before this pass:** no GNN in v2. The v1 GraphSAGE (IBM AML recall 0.075, our rings 5/2,580) stays experimental and out of fusion.

**What the literature says (read 2026-12-11)**
- *FraudGT* (Lin, Guo, Zhu, Mitchell, Altman, Shun; ICAIF 2024; code github.com/junhongmit/FraudGT): a graph transformer whose attention covers graph neighbours only. It adds a learned edge-feature attention bias, a sigmoid edge gate on every message and edge-representation updates, plus Multi-GNN's reverse message passing, ports and ego IDs. Reported minority F1 on IBM AML HI-Small: Multi-FraudGT 76.1, PE-FraudGT 76.4, Multi-PNA 68.2, XGBoost + graph features 63.2. It also needs smaller sampled neighbourhoods than Multi-PNA.
- *Multi-GNN* (Egressy et al., AAAI 2024): reverse message passing, port numbering and ego IDs make GNNs provably more expressive on directed multigraphs.
- *ST-CGNN* (Shi & Tang, Scientific Reports 16:25068, June 2026): a continuous-time heterogeneous graph with relation-specific temporal decay, a hard-negative contrastive regulariser and an evidential (Dirichlet) triage head, which turn screening into risk-managed triage. The full text could not be fetched (fetch-service limit), so the exact loss weights are not known; our versions of the three parts follow the abstract and standard EDL (Sensoy et al. 2018).
- *BlazingAML* (2026) notes that feature mining + XGBoost is still far cheaper. The honest comparison is therefore GNN *on top of* trees, not GNN instead of trees.

**What `train_gnn_v2.py` does**
- Edge-gated graph transformer layers (FraudGT) with reverse MP and ports (Multi-GNN), per-relation learnable temporal decay on attention (ST-CGNN; relation = payment format), an evidential head giving p(fraud) and uncertainty u = 2/S, and a hard-negative supervised contrastive loss (anchors = fraud, negatives = the legitimate items the model currently scores highest).
- IBM AML: edge classification, chronological 60/20/20 by edge time (the FraudGT/Multi-GNN protocol). Mini-batches are time windows: target edges plus every edge in the previous `--lookback-hours`, never a later edge. Pure torch, no torch-scatter/pyg-lib needed (Windows-friendly). Elliptic: node classification, steps 1-30 train, 31-34 val, 35-49 test.
- Same run: a LightGBM on tabular + causal account features, the graph transformer, and a late-fusion **hybrid** (logistic regression on both logits + uncertainty, fitted on the earlier half of validation). All three are registered on the same frozen test set, so the Improvement page shows baseline → GNN → hybrid.
- Ablation flags: `--no-decay --no-contrastive --no-evidential --no-reverse --no-ports --no-hybrid`.
- Not implemented: ego IDs (they need per-target subgraphs, not time windows).

**Verified:** functional test on mock data only (cloud sandbox CPU). The full pipeline runs, logs and registers. Mock numbers mean nothing. Real results need the laptop run: `train_gnn_v2.py --dataset ibm_aml` (expected 30-60 min on the RTX 3050) and `--dataset elliptic`.

## Pass 8 (2026-12-11): graph-pattern trees and behaviour drift as the primary path

- **Decision (user):** the primary graph path is graph-pattern features + gradient-boosted trees, not a GNN. `train_gnn_v2.py` stays in the repo as a challenger that the registry can compare.
- **Evidence:** on IBM AML HI-Small, IBM's Graph Feature Preprocessor + XGBoost reached minority F1 64.8, vs 56.8 for PNA, the best GNN in that paper (Blanuša et al., ICAIF 2024). FraudGT (76.1) is higher still, so trees are not best in every comparison. The registry decides on our own runs.
- **`graph_features.py`** (numba, causal, verified exactly against brute force on 82 random edges; 2M edges in 1.5 s):
  - GFP-style pattern features: fan-in/out, gather-scatter, scatter-gather paths, temporal 2- and 3-cycles, window flow statistics, pass-through ratio, time since the sender last received money;
  - dual-timescale behaviour-drift features per entity: amount drift, regime shift, own z-score, gap vs usual, velocity shift, hour deviation, new counterparty;
  - a population-drift monitor (PSI per feature and on the score), now logged by every `train_v2.py` run.
- **Wired into** PaySim (graph on nameOrig→nameDest plus sender/receiver drift), IBM AML (graph plus sender/receiver drift) and IEEE-CIS (drift per card uid). New feature sets `<base>+graph+drift`, `<base>+graph` and `<base>+drift` are each an ablation; the old sets are unchanged.
- **Finding (mock data):** cumulative-count features (`*_n_prev`, `n_prior`) show major PSI drift by construction, because they grow over time. Windowed features do not. Watch this on real data.
- **Coverage gap found in the generated data:** the transaction-style families in Supabase (transaction_fraud, account_takeover, synthetic_identity, mule_network) contain fraud rows only, with 21 customers. Their rows carry no timestamp beyond hour, no device, no location and no beneficiary. The account-takeover attributes `device=new`, `location=new` and `beneficiary_change` exist only as labels in `mutation_params`, not as fields a detector can see. These attacks cannot be detected *as designed* until the generator emits customer histories (legitimate baseline + attack) with those fields.

## Pass 9 (2026-12-11): behaviour generator, identity-swap check, "why missed", coverage

- **`redteam_behaviour.py`** (the generator fix):
  - customers with 90 days of legitimate history built from their stored baselines (12 of the 21 Supabase customers have one; the rest are sampled to the same shape);
  - legitimate change included on purpose: new phones, new payees, occasional gift cards / travel / big purchases, accounts opened mid-period;
  - the 4 transaction families are injected with every mutation cell of the v1 split policy (68 cells), with raw device / location / beneficiary / timestamp fields and nothing pre-engineered;
  - held-out cells occur only in the test period, asserted in code.
- **Behaviour model** (`train_v2.py --domain behaviour`), first smoke run:
  - all features PR-AUC 0.996; raw fields only 0.841;
  - recall at the 0.1% false-alarm operating point: account takeover 74% (held-out cell "trusted location + gradual ramp", run half the time from the victim's own device: 67%), the other three families 100% in this sample.
  - **Caveat:** we wrote the generator and the detector. The test that matters is the held-out cells and the adaptive loop making them harder.
- **`train_kyc_v2.py`:** identity swap = face verification (FaceNet / VGGFace2) of the reference photo against the best-matching frame of the call. Threshold set on LFW train pairs.
  - Smoke results (400 pairs, no face detector in the sandbox): LFW test ROC-AUC 0.995, laundered 0.998.
  - Own KYC: 12 cases, ROC-AUC 1.0, but only 1 of 6 impostors caught at the LFW-derived threshold. This is a calibration problem, not a separation problem.
  - Does not catch face-swap deepfakes of the customer; that needs FaceForensics++ / Celeb-DF (released on request).
- **`explain_misses.py`:** rule-based "why it was missed" for every run (threshold vs separation problem, small validation, unseen variants, weakest cells). Shown on each run's Results tab and on the new **Coverage** page.
- **Coverage page and `/v2/coverage`:** all 8 families, every variant, caught / partly / missed / untested, from the newest test set of each detector.

## Pass 10 (2026-12-11): adaptive red team vs the behaviour model

- **Generator:** an evasion knob (0 to 1) per attack. A patient attacker uses the victim's own device more often, stays inside normal hours and amounts, ramps more slowly, and builds more camouflage history. Every scenario has its own RNG, so the base set and its frozen test period are identical across rounds. Extra rounds go into the training period only, and generating for a held-out cell is refused.
- **`adaptive_behaviour.py`:** train → per-cell recall and mean score on VALIDATION (never test) → Thompson sampling with each family's best-sampled cell guaranteed a slot → raise evasion by 0.25 on the chosen cells → generate → retrain.
- **First run** (cloud sandbox, 1,500 customers, 3 rounds; the change between rounds is small and not stable):
  - held-out recall by round: 0.869, 0.887, 0.909, 0.889;
  - the weakest held-out cell (account takeover, trusted location, gradual ramp): 52%, 58%, 66%, 58%;
  - test PR-AUC stays 0.994-0.995;
  - the registry promoted none of the rounds (best gain +0.04 on held-out, rule needs +0.05).
  - **Finding:** harder variants of the *seen* cells help the unseen one only a little. The likely missing signal is the attacker's device/location behaving like the victim's while the payee is new, i.e. features about the payee (new, just added, then the target of a ramp).
- **Registry fix:** when the data itself changes (different source fingerprints), the first version on the new test set starts a new lineage, labelled as a new baseline, not an improvement. Before this, a regenerated dataset could never be promoted again.
- **`build_app.ps1`:** stops the running app, deletes old installers and exes (`dist_app`, bundle, old exe, web build), rebuilds and copies one installer plus `FraudShield.exe`. The app version is bumped to 0.3.0.

## Pass 11 (2026-12-11): time-unit bug, and graph-pattern trees beat our GNN on IBM AML

- **Bug:** pandas 3 parses datetimes as `datetime64[us]`, so `.astype("int64") // 10**9` gave thousandths of a second. IBM AML's 18 days collapsed into ~25 minutes. This affected everything time-based on IBM AML: hour features, 1-day graph windows, the GNN's lookback and temporal decay, and red-team placement. Fixed with `common.epoch_seconds()` in `domains.py` and `train_gnn_v2.py`. **All IBM AML results before this fix are invalid**, including the first full GNN run (test PR-AUC 0.636, minority F1 0.661) and its LightGBM baseline (test ROC-AUC 0.49).
- **Second cause of the 0.49:** all-history counts (`src_out_n` etc.) drift: train ROC-AUC 0.48 vs test 0.30, and the medians differ 5×. IBM HI-Small's test period also has 2.3× the fraud rate of training (1.77 vs 0.76 per mille). The GNN-script baseline now uses windowed graph patterns + behaviour drift instead.
- **Graph-pattern trees on HI-Small (fixed time, chronological 60/20/20, cloud CPU, single run):**
  - LightGBM, no class weighting, 31 leaves, min_child_samples 200, λ 5: validation PR-AUC 0.599, **test PR-AUC 0.711, ROC-AUC 0.990, minority F1 0.708** at the validation-best-F1 threshold.
  - With scale_pos_weight 5: test PR-AUC 0.618, F1 0.661. With 50: early-stopped at iteration 2, test PR-AUC 0.48.
  - Literature on the same protocol (different code): GFP + XGBoost 64.8 (Blanuša et al.), Multi-FraudGT 76.1 (Lin et al.).
  - The GNN must be rerun with the time fix before the two can be compared.
- **Behaviour adaptive loop on the laptop** (3,000 customers): held-out recall 0.911 → 0.919 → 0.921 → 0.919; the weakest cell (account takeover, trusted location, gradual ramp) 64.8% → 68.9% → 68.0%. The gains are small and not promoted.
