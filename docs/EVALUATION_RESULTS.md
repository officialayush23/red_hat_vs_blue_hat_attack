# Evaluation Results

Recorded automatically by each training/evaluation script -- do not hand-edit
numbers here, re-run the script instead.

## XGBoost -- validation split (Stage 5, ordinary train/val, not adversarial)

- Threshold: 0.5249
- Precision: 0.9803
- Recall: 0.3834
- F1: 0.5512
- ROC-AUC: 0.9862
- PR-AUC: 0.5114
- False positive rate: 0.0038%
- Train set: 5,566,418 rows / Validation set: 1,391,605 rows (6,748 fraud)

## LightGBM -- validation split (Stage 5, ordinary train/val, not adversarial)

- Threshold: 0.9832
- Precision: 0.8950
- Recall: 0.4157
- F1: 0.5677
- ROC-AUC: 0.9903
- PR-AUC: 0.6078
- False positive rate: 0.0238%
- Train set: 5,566,418 rows / Validation set: 1,391,605 rows (6,748 fraud)

## Autoencoder -- validation split (Stage 5, ordinary train/val, not adversarial)

- Anomaly-score threshold (reconstruction MSE): 0.056916
- Precision: 0.5983
- Recall: 0.2002
- F1: 0.3000
- ROC-AUC: 0.9271
- PR-AUC: 0.2563
- False positive rate: 0.0655%
- Trained on 5,539,427 legitimate rows only / Validation set: 1,391,605 rows (6,748 fraud)

## voice_spoof_detector (garystafford/wav2vec2-deepfake-voice-detector) -- Principle 11 evidence-gate run

- Precision: 0.7143
- Recall: 0.9756
- F1: 0.8247
- ROC-AUC: 0.9095
- PR-AUC: 0.9403
- False positive rate (bonafide flagged as spoof): 50.0000%
- n_bonafide=64 (LibriSpeech sample -- small-N caveat, see script docstring), n_spoof=82
- train split recall: 0.9762 (n=42)
- held_out split recall: 0.9750 (n=40)

## document_consistency_detector (PaddleOCR-VL + QR cross-check) -- Principle 11 evidence-gate run

- Precision: 0.8507
- Recall: 0.7125
- F1: 0.7755
- ROC-AUC: 0.7969
- PR-AUC: 0.8297
- False positive rate (bonafide flagged as tampered): 25.0000%
- n_bonafide=40 (self-generated, see script docstring), n_fraud=80
- train split recall: 0.4250 (n=40)
- held_out split recall: 1.0000 (n=40)

**Note (2026-08-30, added by hand, not machine-generated -- explains the numbers above, does not alter them):**
Run on Google Colab (T4 GPU) rather than locally. Four distinct low-level
Windows errors chained on paddlepaddle-gpu locally (WinError 127 DLL
collision between torch and paddle's bundled CUDA DLLs -> cudnn 9.9-vs-9.5
version mismatch -> opencv-python/opencv-contrib-python package collision
-> CUDNN_STATUS_EXECUTION_FAILED), each fixed in turn but a new one
appearing every time -- real evidence (pagefile: 10.8GB allocated, ~2.3GB
peak used; 7.3GB RAM free) ruled out memory/commit-limit as the cause, so
Colab (Linux, no Windows DLL search-order machinery) was used instead. See
docs/FUTURE_INTEGRATIONS.md item 2 for the full trail. The detector and
metrics code that ran in Colab are byte-for-byte the same files as in this
repo (backend/defend/pretrained/document_consistency_detector.py,
backend/evaluation/metrics.py), not a reimplementation.

The train (0.4250) vs held_out (1.0000) recall gap is a real, expected
structural finding, not a bug: this detector's score is the fraction of
OCR-extracted fields that mismatch the QR payload, thresholded at 0.5.
held_out cases tamper 2 fields simultaneously (e.g. bank_account +
qr_payload), pushing the mismatched fraction at or above 0.5 reliably.
train cases tamper exactly 1 of the 4 comparable fields, so the mismatch
fraction is typically ~0.25 -- structurally below the 0.5 threshold unless
OCR also fails to extract other fields. In other words: this detector is
very reliable against multi-field tampering and comparatively weak against
a single subtly altered field, which is an honest limitation worth stating
plainly rather than only reporting the blended overall recall (0.7125).
The 25% false-positive rate (10/40 bonafide flagged) is the other real
weakness worth flagging -- likely OCR misreads on genuinely bonafide
documents creating spurious field mismatches; not investigated further
under the deadline, a candidate follow-up post-submission.

## phishing_classifier (TF-IDF + LogisticRegression) -- validation split (Stage 5, ordinary train/val, not adversarial)

- Trained on: difraud/difraud phishing + sms domains (real labeled data, MIT license)
- Threshold: 0.4808
- Precision: 0.9505
- Recall: 0.9428
- F1: 0.9466
- ROC-AUC: 0.9933
- PR-AUC: 0.9886
- False positive rate: 2.4828%
- Train set: 17,476 rows / Validation set: 2,184 rows (734 deceptive)

## phishing_classifier (TF-IDF + LogisticRegression) -- Principle 11 evidence-gate run

- Precision: 0.6989
- Recall: 0.8125
- F1: 0.7514
- ROC-AUC: 0.5922
- PR-AUC: 0.8011
- False positive rate (bonafide flagged as phishing): 70.0000%
- n_bonafide=40 (self-generated, see script docstring), n_fraud=80
- train split recall: 1.0000 (n=40)
- held_out split recall: 0.6250 (n=40)
- Caveat: classifier trains only on real difraud/difraud text (Stage 5); this scores it against our own generated phishing_scam artifacts it has never seen -- a genuine generalization test, not a data-leakage-inflated number.

## phishing_classifier (TF-IDF + LogisticRegression) -- validation split (Stage 5, ordinary train/val, not adversarial)

- Trained on: difraud/difraud phishing + sms domains (real labeled data, MIT license)
- Threshold: 0.5285
- Precision: 0.9619
- Recall: 0.9292
- F1: 0.9453
- ROC-AUC: 0.9935
- PR-AUC: 0.9887
- False positive rate: 1.8621%
- Train set: 17,476 rows / Validation set: 2,184 rows (734 deceptive)

## phishing_classifier (TF-IDF + LogisticRegression) -- Principle 11 evidence-gate run

- Precision: 0.8557
- Recall: 0.8300
- F1: 0.8426
- ROC-AUC: 0.8040
- PR-AUC: 0.9110
- False positive rate (bonafide flagged as phishing): 28.0000%
- n_bonafide=100 (self-generated, see script docstring), n_fraud=200
- train split recall: 1.0000 (n=100)
- held_out split recall: 0.6600 (n=100)
- Caveat: classifier trains only on real difraud/difraud text (Stage 5); this scores it against our own generated phishing_scam artifacts it has never seen -- a genuine generalization test, not a data-leakage-inflated number.

## phishing_classifier (TF-IDF + LogisticRegression) -- Principle 11 evidence-gate run

- Precision: 0.8557
- Recall: 0.8300
- F1: 0.8426
- ROC-AUC: 0.8040
- PR-AUC: 0.9110
- False positive rate (bonafide flagged as phishing): 28.0000%
- n_bonafide=100 (self-generated, see script docstring), n_fraud=200
- train split recall: 1.0000 (n=100)
- held_out split recall: 0.6600 (n=100)
- Caveat: classifier trains only on real difraud/difraud text (Stage 5); this scores it against our own generated phishing_scam artifacts it has never seen -- a genuine generalization test, not a data-leakage-inflated number.

## phishing_classifier (TF-IDF + LogisticRegression) -- validation split (Stage 5, ordinary train/val, not adversarial)

- Trained on: difraud/difraud phishing + sms domains (real labeled data, MIT license)
- Threshold: 0.4629
- Precision: 0.9479
- Recall: 0.9428
- F1: 0.9454
- ROC-AUC: 0.9933
- PR-AUC: 0.9885
- False positive rate: 2.6207%
- Train set: 17,476 rows / Validation set: 2,184 rows (734 deceptive)

## phishing_classifier (TF-IDF + intent/URL features + LogisticRegression) -- Principle 11 evidence-gate run

n_bonafide=100 (self-generated, negative control -- see script docstring). 'overall' = bonafide vs. all generated phishing cases; 'train' / 'held_out' = bonafide vs. just that split's phishing cases (bonafide is the shared negative class in every column, so a bare per-column precision/recall on bonafide alone isn't mathematically meaningful).

| Metric | overall | train | held-out |
|---|---|---|---|
| Precision | 0.8152 | 0.7194 | 0.6486 |
| Recall | 0.8600 | 1.0000 | 0.7200 |
| F1 | 0.8370 | 0.8368 | 0.6825 |
| ROC-AUC | 0.8334 | 0.9905 | 0.6763 |
| PR-AUC | 0.9300 | 0.9908 | 0.7461 |
| FPR (bonafide flagged as phishing) | 39.00% | 39.00% | 39.00% |
| n_positive (phishing cases in this column) | 200 | 100 | 100 |

- Caveat: classifier trains only on real difraud/difraud text (Stage 5); this scores it against our own generated phishing_scam artifacts it has never seen -- a genuine generalization test, not a data-leakage-inflated number.

## phishing_classifier (TF-IDF + intent/URL features + LogisticRegression) -- Principle 11 evidence-gate run

n_bonafide=100 (self-generated, negative control -- see script docstring). 'overall' = bonafide vs. all generated phishing cases; 'train' / 'held_out' = bonafide vs. just that split's phishing cases (bonafide is the shared negative class in every column, so a bare per-column precision/recall on bonafide alone isn't mathematically meaningful).

| Metric | overall | train | held-out |
|---|---|---|---|
| Precision | 0.8152 | 0.7194 | 0.6486 |
| Recall | 0.8600 | 1.0000 | 0.7200 |
| F1 | 0.8370 | 0.8368 | 0.6825 |
| ROC-AUC | 0.8334 | 0.9905 | 0.6763 |
| PR-AUC | 0.9300 | 0.9908 | 0.7461 |
| FPR (bonafide flagged as phishing) | 39.00% | 39.00% | 39.00% |
| n_positive (phishing cases in this column) | 200 | 100 | 100 |

- Caveat: classifier trains only on real difraud/difraud text (Stage 5); this scores it against our own generated phishing_scam artifacts it has never seen -- a genuine generalization test, not a data-leakage-inflated number.

## xgboost -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9935
- Recall: 0.9878
- F1: 0.9906
- ROC-AUC: 0.9998
- PR-AUC: 0.9877
- False positive rate (against Stage-5 validation-split legit rows): 0.0038%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 0.9592 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## lightgbm -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9606
- Recall: 1.0000
- F1: 0.9799
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (against Stage-5 validation-split legit rows): 0.0238%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## autoencoder -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.8954
- Recall: 0.9672
- F1: 0.9299
- ROC-AUC: 0.9997
- PR-AUC: 0.9674
- False positive rate (against Stage-5 validation-split legit rows): 0.0655%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 0.8242 (n_fraud_rows=1200)
- account_takeover recall: 0.9675 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## Interpretation note -- adversarial recall vs. Stage-5 validation recall (added by hand, 2026-08-30, not script-generated -- see header)

The three sections above show 0.96-1.00 recall on Section 8's held-out set. That is a real, honestly-computed number, but it should not be read as "these models got dramatically better" -- it answers a narrower question than it looks like it does. Stage-5 validation recall (see the XGBoost/LightGBM/Autoencoder sections earlier in this file) was 0.20-0.42, computed on a pool mixing genuinely hard real PaySim/IEEE-CIS fraud with generated fraud. `attacks_held_out.parquet` is 100% generated by construction (Principle 13 keeps the fraud *label* out of the model, but the mutation engine writes the *feature values* -- `hop_count`, `shared_device`, `timing_irregular`, etc. -- directly and deliberately, per attack family and combination). So high adversarial recall most likely reflects that a rule-generated attack case is structurally distinguishable from a real legitimate transaction using the same engineered features the model reads, not that these models would catch a real adversary attempting the same behavioral pattern in the wild. Both numbers are real and both are worth keeping; they measure different things.

The one number here that IS the real, actionable Section 8 step 5 finding ("identify the weakest family/combination"): **Autoencoder / transaction_fraud, recall 0.8242** -- the single meaningfully-sub-1.0 result across all three models and four families (XGBoost's synthetic_identity at 0.9592 is a distant second). That is the honest weak point to target in a step-6 mutation round, not any of the near-perfect numbers.

## xgboost -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9935
- Recall: 0.9878
- F1: 0.9906
- ROC-AUC: 0.9998
- PR-AUC: 0.9877
- False positive rate (against Stage-5 validation-split legit rows): 0.0038%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 0.9592 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## lightgbm -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9606
- Recall: 1.0000
- F1: 0.9799
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (against Stage-5 validation-split legit rows): 0.0238%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## autoencoder -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.8954
- Recall: 0.9672
- F1: 0.9299
- ROC-AUC: 0.9997
- PR-AUC: 0.9674
- False positive rate (against Stage-5 validation-split legit rows): 0.0655%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 0.8242 (n_fraud_rows=1200)
- account_takeover recall: 0.9675 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## fusion (XGBoost + LightGBM + Autoencoder, weighted by real Stage-5 ROC-AUC) -- Section 6 evidence gate, held-out combinations

- Weights: xgboost=0.3396, lightgbm=0.3411, autoencoder=0.3193
- Threshold: 0.5184 (picked on Stage-5 validation's fused scores, not on held-out data itself)
- Precision: 0.9385
- Recall: 1.0000
- F1: 0.9683
- ROC-AUC: 1.0000
- PR-AUC: 0.9999
- False positive rate: 0.0380%
- n_legit=1384857, n_fraud=8025 (held-out combinations, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Compare against the individual xgboost_adversarial_eval / lightgbm_adversarial_eval / autoencoder_adversarial_eval sections above -- same held-out rows, same legit baseline, so this is a fair apples-to-apples fusion-vs-best-single-model comparison.
- Scope: weighted multi-model combination only. Customer-behavior corroboration (defend.fusion.behavioral_adjustment) is NOT exercised here -- no real customer_id linkage exists yet for generated cases (Phase 2.5). See defend/fusion.py.

## Section 8 step 6 -- targeted mutation round: autoencoder / transaction_fraud

- Before (step 5, original held-out combo): recall=0.8242
- Original combo: {'amount': 'mid', 'velocity': 'moderate', 'merchant_category': 'new', 'time_of_day': 'off_hours'}
- Hardened combo: {'amount': 'mid', 'velocity': 'moderate', 'merchant_category': 'new', 'time_of_day': 'normal'}
- Reason: removed the off-hours timing tell (time_of_day: off_hours -> normal) -- tests whether the structural/categorical fraud signal alone, without an obvious numeric-time anomaly, evades detection even more
- After (round 2, 1,200 new rows / 400 cases): recall=0.8258, precision=0.5221, roc_auc=0.9983
- Delta: +0.0017

## GNN (Task #33, round 4) -- Colab-reported, not yet independently re-verified (added by hand, 2026-08-31, not script-generated -- see header)

Real, honestly-reported numbers from an actual Colab run of
`notebooks/train_gnn_mule_network.ipynb` after adopting reverse message
passing + port numbering (Egressy et al. AAAI 2024, arXiv:2306.11586) --
see `docs/DATASETS.md`'s round-4 entry for the full research context.
Saved verbatim to `backend/defend/models/metrics.json` under
`gnn_colab_round4_reported` / `gnn_adversarial_eval_colab_round4_reported`.
**Not yet independently re-verified** -- that requires downloading the
matching `gnn.pt` from this Colab run into `backend/defend/models/gnn.pt`
(overwriting the round-3 file currently there) and running
`backend/evaluation/eval_gnn.py`, per this file's own two-independent-runs
evidence-gate convention.

- IBM AML held-out test (n=1,015,669 edges, 1,797 real laundering edges):
  ROC-AUC=0.5669, PR-AUC=0.0026, minority-class F1=0.0079, at the
  best-F1 threshold (0.7980): precision=0.0369, recall=0.0045, FPR=0.0002%.
- **Honest comparison against the published HI-Small baselines**
  (arXiv:2306.16424 Table 2): GIN F1=28.7%, GIN+edge-updates F1=47.7%,
  PNA F1=56.8%, graph-features+XGBoost F1=63.2%. This round-4 run's
  F1=0.79% is not competitive with any of them, despite correctly
  implementing both of the paper's real, published techniques. ROC-AUC
  is essentially unchanged from round 3 (0.5669 -> 0.5669, i.e.
  identical to 4 decimal places) -- reverse message passing and port
  numbering did not move this run's IBM AML held-out performance in any
  measurable way.
- `mule_network` held-out recall (400 real generated cases, same frozen
  weights, IBM-AML-selected threshold): still 0/400 -- unchanged from
  round 3. The one real, if modest, improvement: `percentile_vs_ibm_aml_test_scores`
  rose from round 3's 0.9561 to **0.9793** -- on average a `mule_network`
  case now outscores 97.93% of real IBM AML test transactions (up from
  95.6%), so the model's *ranking* of mule cases relative to the general
  IBM AML population did improve, even though recall at this specific
  borrowed threshold did not.
- **What this means, honestly**: round 4's real published techniques
  produced a real (if small) ranking improvement on the cross-domain
  metric, but did not close anything close to the gap to the published
  GFP+XGBoost baseline (63.2% F1) that motivated checking the literature
  in the first place, nor to the July-2026 production LightGBM system
  (arXiv:2607.17586, precision 0.909/recall 0.816). This is real,
  disappointing-but-informative evidence reinforcing that decision's
  premise: for this exact task, a from-scratch GNN -- even implementing
  the specific published architectural fixes for it -- is not
  outperforming a well-featured tree model, on either the literature's
  own benchmark or this project's real numbers. See `docs/DATASETS.md`
  for the graph-feature-engineered XGBoost/LightGBM work that is the
  other half of the "do both" decision, and is expected (per the
  published GFP+XGBoost F1=63.2% result) to be the stronger path.

## XGBoost -- validation split (Stage 5, ordinary train/val, not adversarial)

- Threshold: 0.9825
- Precision: 0.8977
- Recall: 0.4133
- F1: 0.5660
- ROC-AUC: 0.9899
- PR-AUC: 0.6020
- False positive rate: 0.0230%
- Train set: 5,566,418 rows / Validation set: 1,391,605 rows (6,748 fraud)

## LightGBM -- validation split (Stage 5, ordinary train/val, not adversarial)

- Threshold: 0.9814
- Precision: 0.8589
- Recall: 0.4238
- F1: 0.5676
- ROC-AUC: 0.9903
- PR-AUC: 0.6066
- False positive rate: 0.0339%
- Train set: 5,566,418 rows / Validation set: 1,391,605 rows (6,748 fraud)

## Graph-topology features -- real before/after comparison (Task #33 "do both", tabular half)

The XGBoost/LightGBM sections immediately above are the FIRST real full-scale
(6,958,023-row) run with the seven `graph_src_*`/`graph_dst_*`/`graph_in_port`
features added (`docs/DATASETS.md`'s graph-feature entry). Comparing them
against the real pre-graph-feature baseline still recorded earlier in this
file (same real data otherwise, same 6,748 validation-fraud count, same
1,391,605-row validation split):

- **XGBoost**: PR-AUC 0.5114 -> **0.6020** (+0.0906, ~+17.7% relative --
  the largest single move in this comparison), ROC-AUC 0.9862 -> 0.9899
  (+0.0037), F1 0.5512 -> 0.5660 (+0.0148), recall 0.3834 -> 0.4133
  (+0.0299). A real, meaningful improvement, and directionally consistent
  with the published finding that motivated this work (Altman, Egressy et
  al., arXiv:2306.16424: graph-feature-engineered XGBoost beat every GNN
  baseline tested on this task's own benchmark dataset).
- **LightGBM**: PR-AUC 0.6078 -> 0.6066 (-0.0012), ROC-AUC 0.9903 -> 0.9903
  (unchanged), F1 0.5677 -> 0.5676 (unchanged), recall 0.4157 -> 0.4238
  (+0.0081, small). Essentially flat -- the new features did not
  meaningfully help LightGBM on this validation split, in contrast to
  XGBoost's real gain from the same seven columns on the same data.
- **Honest read**: a mixed, not uniform, result -- worth stating plainly
  rather than rounding up. One real hypothesis for the split, not yet
  tested: XGBoost's default tree-growth policy may be finding sparser,
  more targeted splits on ~50%-null features (paysim-only,
  three-of-four-generated-families-null) than LightGBM's leaf-wise growth
  does with its own default settings -- untested, flagged for a future
  pass rather than acted on here. Precision dropped for XGBoost (0.9803
  -> 0.8977) because its own best-F1 threshold moved (0.5249 -> 0.9825,
  automatically re-selected by the same script both times) -- not a
  like-for-like precision comparison at a fixed threshold, PR-AUC is the
  threshold-independent number to trust here.
- Not yet re-run: `train_autoencoder.py` (unaffected by these tabular
  features, but should be re-run so `defend/models/metrics.json` reflects
  the same real data snapshot across all three models before the next
  Section 8 adversarial-evaluation pass), and Section 8's
  `run_adversarial_eval.py` itself (Stage 7) -- these Stage-5 validation
  numbers are not the adversarial held-out numbers; see this file's own
  "Interpretation note" above for why the two should not be conflated.

## Autoencoder -- validation split (Stage 5, ordinary train/val, not adversarial)

- Anomaly-score threshold (reconstruction MSE): 0.119589
- Precision: 0.4736
- Recall: 0.1649
- F1: 0.2447
- ROC-AUC: 0.9425
- PR-AUC: 0.2150
- False positive rate: 0.0893%
- Trained on 5,539,427 legitimate rows only / Validation set: 1,391,605 rows (6,748 fraud)

## xgboost -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9565
- Recall: 0.8713
- F1: 0.9119
- ROC-AUC: 0.9987
- PR-AUC: 0.9262
- False positive rate (against Stage-5 validation-split legit rows): 0.0230%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 0.9133 (n_fraud_rows=2400)
- mule_network recall: 0.7080 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## lightgbm -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9447
- Recall: 1.0000
- F1: 0.9715
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (against Stage-5 validation-split legit rows): 0.0339%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## autoencoder -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.8417
- Recall: 0.8196
- F1: 0.8305
- ROC-AUC: 0.9991
- PR-AUC: 0.9166
- False positive rate (against Stage-5 validation-split legit rows): 0.0893%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 0.4300 (n_fraud_rows=1200)
- account_takeover recall: 0.5225 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## fusion (XGBoost + LightGBM + Autoencoder, weighted by real Stage-5 ROC-AUC) -- Section 6 evidence gate, held-out combinations

- Weights: xgboost=0.3387, lightgbm=0.3388, autoencoder=0.3225
- Threshold: 0.6756 (picked on Stage-5 validation's fused scores, not on held-out data itself)
- Precision: 0.9621
- Recall: 1.0000
- F1: 0.9807
- ROC-AUC: 1.0000
- PR-AUC: 0.9994
- False positive rate: 0.0228%
- n_legit=1384857, n_fraud=8025 (held-out combinations, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Compare against the individual xgboost_adversarial_eval / lightgbm_adversarial_eval / autoencoder_adversarial_eval sections above -- same held-out rows, same legit baseline, so this is a fair apples-to-apples fusion-vs-best-single-model comparison.
- Scope: weighted multi-model combination only. Customer-behavior corroboration (defend.fusion.behavioral_adjustment) is NOT exercised here -- no real customer_id linkage exists yet for generated cases (Phase 2.5). See defend/fusion.py.

## Section 8 step 6 -- targeted mutation round: autoencoder / transaction_fraud

- Before (step 5, original held-out combo): recall=0.4300
- Original combo: {'amount': 'mid', 'velocity': 'moderate', 'merchant_category': 'new', 'time_of_day': 'off_hours'}
- Hardened combo: {'amount': 'mid', 'velocity': 'moderate', 'merchant_category': 'new', 'time_of_day': 'normal'}
- Reason: removed the off-hours timing tell (time_of_day: off_hours -> normal) -- tests whether the structural/categorical fraud signal alone, without an obvious numeric-time anomaly, evades detection even more
- After (round 2, 1,200 new rows / 400 cases): recall=0.4333, precision=0.2960, roc_auc=0.9958
- Delta: +0.0033

## Section 8 step 6 -- targeted mutation round: autoencoder / transaction_fraud

- Before (step 5, original held-out combo): recall=0.4300
- Original combo: {'amount': 'mid', 'velocity': 'moderate', 'merchant_category': 'new', 'time_of_day': 'off_hours'}
- Hardened combo: {'amount': 'mid', 'velocity': 'moderate', 'merchant_category': 'new', 'time_of_day': 'normal'}
- Reason: removed the off-hours timing tell (time_of_day: off_hours -> normal) -- tests whether the structural/categorical fraud signal alone, without an obvious numeric-time anomaly, evades detection even more
- After (round 2, 1,200 new rows / 400 cases): recall=0.4333, precision=0.2960, roc_auc=0.9958
- Delta: +0.0033

## Section 8 step 6 -- targeted mutation round: autoencoder / transaction_fraud

- Before (step 5, original held-out combo): recall=0.4300
- Original combo: {'amount': 'mid', 'velocity': 'moderate', 'merchant_category': 'new', 'time_of_day': 'off_hours'}
- Hardened combo: {'amount': 'low', 'merchant_category': 'new', 'time_of_day': 'business_hours', 'velocity': 'moderate'}
- Reason: The autoencoder's low recall (0.43) on off-hours mid-amount transactions indicates it relies on strong distribution drift to generate high reconstruction error.; Masking the transaction within standard business hours and lowering the amount reduces its baseline anomaly score, directly targeting the autoencoder's tendency to treat low-value daytime events as benign.
- After (round 2, 1,200 new rows / 400 cases): recall=0.4050, precision=0.2821, roc_auc=0.9966
- Delta: -0.0250

## GNN (Task #33) -- local re-verification of the Colab-trained model

- Independent, local re-run of the 1270 real held-out mule_network cases, using the frozen weights saved from notebooks/train_gnn_mule_network.ipynb.
- recall=0.0000 at decision_threshold=0.7980 (threshold selected on IBM AML's own held-out split, see the notebook).
- This is a second, independent check against the Colab run's own reported number in gnn_metrics_snippet.json -- see docs/DATASETS.md.

## voice_spoof_detector (garystafford/wav2vec2-deepfake-voice-detector) -- Principle 11 evidence-gate run

- Decision threshold: 0.9761 (best_f1_threshold on bonafide + train-split spoof only, then applied unchanged to held_out -- same calibrate-on-train/apply-to-held_out pattern as run_adversarial_eval.py's frozen tabular thresholds, not re-picked on held_out)
- Precision: 0.8933
- Recall: 0.8171
- F1: 0.8535
- ROC-AUC: 0.9095
- PR-AUC: 0.9403
- False positive rate (bonafide flagged as spoof): 12.5000%
- n_bonafide=64 (LibriSpeech sample -- small-N caveat, see script docstring), n_spoof=82
- train split recall: 0.8333 (n=42)
- held_out split recall: 0.8000 (n=40)

## voice_spoof_detector (garystafford/wav2vec2-deepfake-voice-detector) -- Principle 11 evidence-gate run

- Decision threshold: 0.9761 (best_f1_threshold on bonafide + train-split spoof only, then applied unchanged to held_out -- same calibrate-on-train/apply-to-held_out pattern as run_adversarial_eval.py's frozen tabular thresholds, not re-picked on held_out)
- Precision: 0.8933
- Recall: 0.8171
- F1: 0.8535
- ROC-AUC: 0.9095
- PR-AUC: 0.9403
- False positive rate (bonafide flagged as spoof): 12.5000%
- n_bonafide=64 (LibriSpeech sample -- small-N caveat, see script docstring), n_spoof=82
- train split recall: 0.8333 (n=42)
- held_out split recall: 0.8000 (n=40)

## document_consistency_detector (PaddleOCR-VL + QR cross-check) -- Principle 11 evidence-gate run (round 2)

- Run on Google Colab (T4 GPU) -- local Windows inference (paddleocr_env) hit a new, distinct
  failure this round (os error 1455, a paging-file/virtual-memory commitment-limit error at
  first inference), separate from the earlier DLL-collision class of errors. Detector and
  metrics code run unmodified from the repo; only the image-path separator bug
  (backslash-in-JSON, Windows-generated case files vs. Linux/Colab PurePosixPath) required a
  one-line fix in evaluation/eval_document_consistency.py.
- Decision threshold: 0.2500 (best_f1_threshold on bonafide + train-split fraud only, then applied unchanged to held_out -- same calibrate-on-train/apply-to-held_out pattern as run_adversarial_eval.py's frozen tabular thresholds, not re-picked on held_out -- round 1 used an uncalibrated 0.5 default)
- Precision: 0.8795
- Recall: 0.9125 (round 1: 0.7125)
- F1: 0.8957 (round 1: 0.7755)
- ROC-AUC: 0.7969
- PR-AUC: 0.8297
- False positive rate (bonafide flagged as tampered): 25.0000% (unchanged from round 1 -- the
  same 10/40 bonafide docs were misflagged at both thresholds; the field-mismatch score is
  quantized and none of them landed exactly between 0.25 and 0.5)
- n_bonafide=40 (self-generated, see script docstring), n_fraud=80
- train split recall: 0.8250 (n=40) (round 1: 0.4250)
- held_out split recall: 1.0000 (n=40) (round 1: 1.0000, unchanged)

## video_kyc_detector (facenet-pytorch MTCNN + InceptionResnetV1/VGGFace2) -- Principle 11 evidence-gate run

- Decision threshold: 0.6374 (best_f1_threshold on train-split cases only, then applied unchanged to held_out)
- n_cases=6 (dataset still growing -- see script docstring)
- Precision: 1.0000
- Recall: 1.0000
- F1: 1.0000
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (bonafide flagged as impersonation): 0.0000%
- train split (n=4, n_positive=2): recall=1.0000, precision=1.0000
- held_out split (n=2, n_positive=1): recall=1.0000, precision=1.0000

## video_kyc_detector (facenet-pytorch MTCNN + InceptionResnetV1/VGGFace2) -- Principle 11 evidence-gate run

- Decision threshold: 0.6374 (best_f1_threshold on train-split cases only, then applied unchanged to held_out)
- n_cases=6 (dataset still growing -- see script docstring)
- Precision: 1.0000
- Recall: 1.0000
- F1: 1.0000
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (bonafide flagged as impersonation): 0.0000%
- train split (n=4, n_positive=2): recall=1.0000, precision=1.0000
- held_out split (n=2, n_positive=1): recall=1.0000, precision=1.0000

## phishing_classifier (TF-IDF + intent/URL features + LogisticRegression) -- Principle 11 evidence-gate run

n_bonafide=100 (self-generated, negative control -- see script docstring). 'overall' = bonafide vs. all generated phishing cases; 'train' / 'held_out' = bonafide vs. just that split's phishing cases (bonafide is the shared negative class in every column, so a bare per-column precision/recall on bonafide alone isn't mathematically meaningful).

| Metric | overall | train | held-out |
|---|---|---|---|
| Precision | 0.8152 | 0.7194 | 0.6486 |
| Recall | 0.8600 | 1.0000 | 0.7200 |
| F1 | 0.8370 | 0.8368 | 0.6825 |
| ROC-AUC | 0.8334 | 0.9905 | 0.6763 |
| PR-AUC | 0.9300 | 0.9908 | 0.7461 |
| FPR (bonafide flagged as phishing) | 39.00% | 39.00% | 39.00% |
| n_positive (phishing cases in this column) | 200 | 100 | 100 |

- Caveat: classifier trains only on real difraud/difraud text (Stage 5); this scores it against our own generated phishing_scam artifacts it has never seen -- a genuine generalization test, not a data-leakage-inflated number.

## GNN (Task #33) -- local re-verification of the Colab-trained model

- Independent, local re-run of the 1270 real held-out mule_network cases, using the frozen weights saved from notebooks/train_gnn_mule_network.ipynb.
- recall=0.0024 at decision_threshold=0.8222 (threshold selected on IBM AML's own held-out split, see the notebook).
- This is a second, independent check against the Colab run's own reported number in gnn_metrics_snippet.json -- see docs/DATASETS.md.

## fusion (XGBoost + LightGBM + Autoencoder, weighted by real Stage-5 ROC-AUC) -- Section 6 evidence gate, held-out combinations

- Weights: xgboost=0.3387, lightgbm=0.3388, autoencoder=0.3225
- Threshold: 0.6756 (picked on Stage-5 validation's fused scores, not on held-out data itself)
- Precision: 0.9621
- Recall: 1.0000
- F1: 0.9807
- ROC-AUC: 1.0000
- PR-AUC: 0.9994
- False positive rate: 0.0228%
- n_legit=1384857, n_fraud=8025 (held-out combinations, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Compare against the individual xgboost_adversarial_eval / lightgbm_adversarial_eval / autoencoder_adversarial_eval sections above -- same held-out rows, same legit baseline, so this is a fair apples-to-apples fusion-vs-best-single-model comparison.
- Scope: weighted multi-model combination only. Customer-behavior corroboration (defend.fusion.behavioral_adjustment) is NOT exercised here -- no real customer_id linkage exists yet for generated cases (Phase 2.5). See defend/fusion.py.

## xgboost -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9565
- Recall: 0.8713
- F1: 0.9119
- ROC-AUC: 0.9987
- PR-AUC: 0.9262
- False positive rate (against Stage-5 validation-split legit rows): 0.0230%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 0.9133 (n_fraud_rows=2400)
- mule_network recall: 0.7080 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## lightgbm -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9447
- Recall: 1.0000
- F1: 0.9715
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (against Stage-5 validation-split legit rows): 0.0339%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## autoencoder -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.8417
- Recall: 0.8196
- F1: 0.8305
- ROC-AUC: 0.9991
- PR-AUC: 0.9166
- False positive rate (against Stage-5 validation-split legit rows): 0.0893%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 0.4300 (n_fraud_rows=1200)
- account_takeover recall: 0.5225 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## GNN (Task #33) -- local re-verification of the Colab-trained model

- Independent, local re-run of the 1580 real held-out mule_network cases, using the frozen weights saved from notebooks/train_gnn_mule_network.ipynb.
- recall=0.0019 at decision_threshold=0.8222 (threshold selected on IBM AML's own held-out split, see the notebook).
- This is a second, independent check against the Colab run's own reported number in gnn_metrics_snippet.json -- see docs/DATASETS.md.

## fusion (XGBoost + LightGBM + Autoencoder, weighted by real Stage-5 ROC-AUC) -- Section 6 evidence gate, held-out combinations

- Weights: xgboost=0.3387, lightgbm=0.3388, autoencoder=0.3225
- Threshold: 0.6756 (picked on Stage-5 validation's fused scores, not on held-out data itself)
- Precision: 0.9621
- Recall: 1.0000
- F1: 0.9807
- ROC-AUC: 1.0000
- PR-AUC: 0.9994
- False positive rate: 0.0228%
- n_legit=1384857, n_fraud=8025 (held-out combinations, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Compare against the individual xgboost_adversarial_eval / lightgbm_adversarial_eval / autoencoder_adversarial_eval sections above -- same held-out rows, same legit baseline, so this is a fair apples-to-apples fusion-vs-best-single-model comparison.
- Scope: weighted multi-model combination only. Customer-behavior corroboration (defend.fusion.behavioral_adjustment) is NOT exercised here -- no real customer_id linkage exists yet for generated cases (Phase 2.5). See defend/fusion.py.

## xgboost -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9565
- Recall: 0.8713
- F1: 0.9119
- ROC-AUC: 0.9987
- PR-AUC: 0.9262
- False positive rate (against Stage-5 validation-split legit rows): 0.0230%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 0.9133 (n_fraud_rows=2400)
- mule_network recall: 0.7080 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## lightgbm -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9447
- Recall: 1.0000
- F1: 0.9715
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (against Stage-5 validation-split legit rows): 0.0339%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## autoencoder -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.8417
- Recall: 0.8196
- F1: 0.8305
- ROC-AUC: 0.9991
- PR-AUC: 0.9166
- False positive rate (against Stage-5 validation-split legit rows): 0.0893%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 0.4300 (n_fraud_rows=1200)
- account_takeover recall: 0.5225 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## Section 8 step 6 -- targeted mutation round: autoencoder / transaction_fraud

- Before (step 5, original held-out combo): recall=0.4300
- Original combo: {'amount': 'mid', 'velocity': 'moderate', 'merchant_category': 'new', 'time_of_day': 'off_hours'}
- Hardened combo: {'amount': 'mid', 'merchant_category': 'new', 'time_of_day': 'business_hours', 'velocity': 'low'}
- Reason: The autoencoder relies on reconstruction error to flag anomalies, but already exhibits a low recall of 0.43 under off-hours and moderate velocity conditions.; Lowering the velocity to 'low' and moving the time to 'business_hours' significantly reduces the statistical anomaly footprint, likely decreasing reconstruction error and allowing stealthier fraudulent transactions to bypass detection.
- After (round 2, 200 new rows / 200 cases): recall=0.3150, precision=0.0485, roc_auc=0.9923
- Delta: -0.1150

## voice_spoof_detector (garystafford/wav2vec2-deepfake-voice-detector) -- Principle 11 evidence-gate run

- Decision threshold: 0.9760 (best_f1_threshold on bonafide + train-split spoof only, then applied unchanged to held_out -- same calibrate-on-train/apply-to-held_out pattern as run_adversarial_eval.py's frozen tabular thresholds, not re-picked on held_out)
- Precision: 0.8701
- Recall: 0.8171
- F1: 0.8428
- ROC-AUC: 0.9056
- PR-AUC: 0.9248
- False positive rate (bonafide flagged as spoof): 11.9048%
- n_bonafide=84 (LibriSpeech sample -- small-N caveat, see script docstring), n_spoof=82
- train split recall: 0.8333 (n=42)
- held_out split recall: 0.8000 (n=40)

## video_kyc_detector (facenet-pytorch MTCNN + InceptionResnetV1/VGGFace2) -- Principle 11 evidence-gate run

- Decision threshold: 0.4811 (best_f1_threshold on train-split cases only, then applied unchanged to held_out)
- n_cases=12 (dataset still growing -- see script docstring)
- Precision: 1.0000
- Recall: 1.0000
- F1: 1.0000
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (bonafide flagged as impersonation): 0.0000%
- train split (n=8, n_positive=4): recall=1.0000, precision=1.0000
- held_out split (n=4, n_positive=2): recall=1.0000, precision=1.0000

## phishing_classifier (TF-IDF + intent/URL features + LogisticRegression) -- Principle 11 evidence-gate run

n_bonafide=200 (self-generated, negative control -- see script docstring). 'overall' = bonafide vs. all generated phishing cases; 'train' / 'held_out' = bonafide vs. just that split's phishing cases (bonafide is the shared negative class in every column, so a bare per-column precision/recall on bonafide alone isn't mathematically meaningful).

| Metric | overall | train | held-out |
|---|---|---|---|
| Precision | 0.8824 | 0.8108 | 0.7627 |
| Recall | 0.8750 | 1.0000 | 0.7500 |
| F1 | 0.8787 | 0.8955 | 0.7563 |
| ROC-AUC | 0.8416 | 0.9895 | 0.6937 |
| PR-AUC | 0.9508 | 0.9932 | 0.8097 |
| FPR (bonafide flagged as phishing) | 35.00% | 35.00% | 35.00% |
| n_positive (phishing cases in this column) | 600 | 300 | 300 |

- Caveat: classifier trains only on real difraud/difraud text (Stage 5); this scores it against our own generated phishing_scam artifacts it has never seen -- a genuine generalization test, not a data-leakage-inflated number.

## fusion (XGBoost + LightGBM + Autoencoder, weighted by real Stage-5 ROC-AUC) -- Section 6 evidence gate, held-out combinations

- Weights: xgboost=0.3387, lightgbm=0.3388, autoencoder=0.3225
- Threshold: 0.6756 (picked on Stage-5 validation's fused scores, not on held-out data itself)
- Precision: 0.9621
- Recall: 1.0000
- F1: 0.9807
- ROC-AUC: 1.0000
- PR-AUC: 0.9994
- False positive rate: 0.0228%
- n_legit=1384857, n_fraud=8025 (held-out combinations, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Compare against the individual xgboost_adversarial_eval / lightgbm_adversarial_eval / autoencoder_adversarial_eval sections above -- same held-out rows, same legit baseline, so this is a fair apples-to-apples fusion-vs-best-single-model comparison.
- Scope: weighted multi-model combination only. Customer-behavior corroboration (defend.fusion.behavioral_adjustment) is NOT exercised here -- no real customer_id linkage exists yet for generated cases (Phase 2.5). See defend/fusion.py.

## xgboost -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9565
- Recall: 0.8713
- F1: 0.9119
- ROC-AUC: 0.9987
- PR-AUC: 0.9262
- False positive rate (against Stage-5 validation-split legit rows): 0.0230%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 0.9133 (n_fraud_rows=2400)
- mule_network recall: 0.7080 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## lightgbm -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9447
- Recall: 1.0000
- F1: 0.9715
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (against Stage-5 validation-split legit rows): 0.0339%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1200)
- account_takeover recall: 1.0000 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## autoencoder -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.8417
- Recall: 0.8196
- F1: 0.8305
- ROC-AUC: 0.9991
- PR-AUC: 0.9166
- False positive rate (against Stage-5 validation-split legit rows): 0.0893%
- n_legit=1384857, n_fraud=8025 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 0.4300 (n_fraud_rows=1200)
- account_takeover recall: 0.5225 (n_fraud_rows=1600)
- synthetic_identity recall: 1.0000 (n_fraud_rows=2400)
- mule_network recall: 1.0000 (n_fraud_rows=2825)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## fusion (XGBoost + LightGBM + Autoencoder, weighted by real Stage-5 ROC-AUC) -- Section 6 evidence gate, held-out combinations

- Weights: xgboost=0.3387, lightgbm=0.3388, autoencoder=0.3225
- Threshold: 0.6756 (picked on Stage-5 validation's fused scores, not on held-out data itself)
- Precision: 0.9693
- Recall: 1.0000
- F1: 0.9844
- ROC-AUC: 1.0000
- PR-AUC: 0.9995
- False positive rate: 0.0228%
- n_legit=1384858, n_fraud=9987 (held-out combinations, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1500)
- account_takeover recall: 1.0000 (n_fraud_rows=2000)
- synthetic_identity recall: 1.0000 (n_fraud_rows=3000)
- mule_network recall: 1.0000 (n_fraud_rows=3487)
- Compare against the individual xgboost_adversarial_eval / lightgbm_adversarial_eval / autoencoder_adversarial_eval sections above -- same held-out rows, same legit baseline, so this is a fair apples-to-apples fusion-vs-best-single-model comparison.
- Scope: weighted multi-model combination only. Customer-behavior corroboration (defend.fusion.behavioral_adjustment) is NOT exercised here -- no real customer_id linkage exists yet for generated cases (Phase 2.5). See defend/fusion.py.

## behavioral_adjustment (defend/fusion.py) -- Principle 11 evidence-gate run, account_takeover held-out

- Fixed decision threshold: 30.0 (defend/fusion.py's own 'approve' band ceiling)
- n_fraud_rows=2000, of which 2000 had a real customer_id + behavior_baseline to adjust against (0 had none -- pass through unadjusted)
- BASELINE  (fused score only):   precision=0.0184  recall=1.0000  fpr=7.7197%
- ADJUSTED  (+ behavioral_adjustment): precision=0.0184  recall=1.0000  fpr=7.7197%
- Delta: precision +0.0000, recall +0.0000, fpr +0.0000%

## xgboost -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9649
- Recall: 0.8752
- F1: 0.9179
- ROC-AUC: 0.9988
- PR-AUC: 0.9352
- False positive rate (against Stage-5 validation-split legit rows): 0.0230%
- n_legit=1384858, n_fraud=9987 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1500)
- account_takeover recall: 1.0000 (n_fraud_rows=2000)
- synthetic_identity recall: 0.9137 (n_fraud_rows=3000)
- mule_network recall: 0.7169 (n_fraud_rows=3487)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## lightgbm -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.9551
- Recall: 1.0000
- F1: 0.9770
- ROC-AUC: 1.0000
- PR-AUC: 1.0000
- False positive rate (against Stage-5 validation-split legit rows): 0.0339%
- n_legit=1384858, n_fraud=9987 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 1.0000 (n_fraud_rows=1500)
- account_takeover recall: 1.0000 (n_fraud_rows=2000)
- synthetic_identity recall: 1.0000 (n_fraud_rows=3000)
- mule_network recall: 1.0000 (n_fraud_rows=3487)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## autoencoder -- Section 8 adversarial evaluation (Stage 7, frozen model, held-out combinations)

- Precision: 0.8696
- Recall: 0.8262
- F1: 0.8473
- ROC-AUC: 0.9991
- PR-AUC: 0.9281
- False positive rate (against Stage-5 validation-split legit rows): 0.0893%
- n_legit=1384858, n_fraud=9987 (held-out combinations only, transaction-row granularity)
- transaction_fraud recall: 0.4340 (n_fraud_rows=1500)
- account_takeover recall: 0.5565 (n_fraud_rows=2000)
- synthetic_identity recall: 1.0000 (n_fraud_rows=3000)
- mule_network recall: 1.0000 (n_fraud_rows=3487)
- Caveat: legit comparison rows are the Stage-5 train_val_split's validation portion (seen by XGBoost/LightGBM's early stopping, never in a gradient update) -- see this script's module docstring for the full caveat.

## document_consistency_detector (rapidocr + QR cross-check) -- n=680, supersedes the paddlevl n=120 run

- OCR backend: rapidocr (PP-OCR ONNX via onnxruntime-gpu), Colab T4
- Decision threshold: 0.25 (calibrated via best_f1_threshold, applied unchanged)
- Precision: 0.9375
- Recall: 1.0000
- F1: 0.9677
- ROC-AUC: 0.9327
- PR-AUC: 0.9635
- False positive rate: 0.1600 (32 of 200 bonafide invoices)
- n=680 (480 fraud + 200 bonafide); TP=480 FP=32 TN=168 FN=0
- Per split: train recall 1.0000 (n_fraud=240), FPR 0.1910 (n_bonafide=89);
  held_out recall 1.0000 (n_fraud=240), FPR 0.1351 (n_bonafide=111)

Comparison against the superseded incumbent, same detector, same QR logic, different OCR:

| entry | recall | precision | FPR | n |
|---|---|---|---|---|
| rapidocr (this run) | 1.0000 | 0.9375 | 0.1600 | 680 |
| paddlevl (superseded) | 0.9125 | 0.8795 | 0.2500 | 120 |

NOT written by the eval script, and that is the point of this section. The
2026-09-01 Colab run scored all 680 cases and persisted one row per case to
Supabase `evaluation_results`, but its `metrics.json` never reached the repo --
only the notebook's A3 cell printed the result as prose. So `metrics.json`, the
`model_registry` table and the site's Model Performance page all kept reporting
the superseded paddlevl n=120 numbers, including a 25.0% false-positive rate
that a measured 16.0% had already replaced.

Every figure above is recomputed from those persisted per-case rows (run_id
`0ee2574a-1136-48e8-a45c-ea00f649d6db` = train,
`b605a39b-4c31-4096-8df8-4623a8e8d398` = held_out), which carry the real score
and ground truth for each case -- not retyped from the prose. The
recomputation reproduces A3's printed claims exactly, which is the only reason
they are trusted here. The score is quantized to {0, .25, .5, .75, 1.0} by
construction (mismatched-over-comparable across four fields), so ROC-AUC and
PR-AUC are computed over those five levels with ties counted at 0.5.

16% is still high for production. Reported as measured, not as solved.

## voice_spoof_detector -- three-model bake-off, n=204, winner promoted

Identical 204 cases (120 spoof + 84 bonafide), thresholds calibrated the same
way for each: best_f1_threshold on bonafide + train-split spoof only, then
applied unchanged to held_out.

| model | recall | precision | FPR | ROC-AUC | held_out recall |
|---|---|---|---|---|---|
| **mo-thecreator/Deepfake-audio-detection** | **0.9500** | **0.9661** | **0.0476** | **0.9836** | **0.9667** |
| garystafford/wav2vec2-deepfake-voice-detector (incumbent) | 0.8500 | 0.9107 | 0.1190 | 0.9251 | 0.9333 |
| Hemgg/Deepfake-audio-detection | did not load | | | | |

The challenger wins on every axis, and the false-positive rate matters most
here: 4 legitimate clips flagged instead of 10, on the same 84 bonafide files.
That is real customer friction more than halved. Promoted to
`voice_spoof_detector`; the incumbent is kept at
`voice_spoof_detector_garystafford_superseded`.

A challenger that fails to load is a real answer about that checkpoint, not a
gap in the bake-off.

PROVENANCE, because this entry was not written by the eval script: the Colab
run had no GITHUB_TOKEN, so its `metrics.json` never reached the repo -- only
the checkpoint cell's printed output did. The confusion matrix here is
recomputed from the persisted per-case rows (`69916bd3` = train, `a1d2bbc8` =
held_out): TP=114 FP=4 TN=80 FN=6. The 84 bonafide are the shared negative
baseline and are scored in BOTH splits, which is why 288 rows are 204 distinct
cases -- counting them twice would have inflated n and halved the FPR. That
recomputation reproduces the printed precision, recall, f1, FPR and both split
recalls exactly. ROC-AUC and PR-AUC are carried from the same run's output
(they need the continuous scores, which the persisted rows do not hold); every
field around them reconciled, which is the only reason they are trusted.

## phishing_classifier — where the generalization gap actually comes from (added by hand, 2026-09-02, not script-generated — see header)

The open question was whether the drop from 0.943 recall on difraud's own
validation split to 0.75 on our held-out portion is overfitting, distribution
shift, or a genuinely harder split. It is none of those. It is **one cue**.

Recomputed from the persisted per-case rows in `evaluation_results` (joined to
`attack_cases.mutation_params`), not from prose, and grouped by the mutation
combination each case was generated from:

| split | urgency | target | channel | language | n | mean score | flagged at 0.4629 |
|---|---|---|---|---|---:|---:|---:|
| train | high | bank_otp | sms | english | 62 | 0.985 | **100%** |
| train | high | tax_refund | email | english | 50 | 0.996 | **100%** |
| train | high | tech_support | email | english | 34 | 0.975 | **100%** |
| train | high | delivery | sms | english | 54 | 0.812 | **100%** |
| held_out | high | lottery_prize | sms | **hinglish** | 112 | 0.755 | **100%** |
| held_out | **low** | employer_hr | email | english | 88 | 0.288 | **36.4%** |

Collapsed to the one dimension that separates them:

| class | n | mean | min | max | flagged |
|---|---:|---:|---:|---:|---:|
| fraud, urgency=high | 312 | 0.873 | 0.688 | 0.997 | 100% |
| bonafide | 400 | 0.403 | 0.043 | 0.836 | 39.0% |
| fraud, urgency=low | 88 | 0.288 | 0.112 | 0.612 | 36.4% |

### What this rules out

- **Not overfitting.** `train_phishing_classifier.py` trains on difraud's
  phishing + sms domains and nothing else — it has never seen a single one of
  our generated cases. The "train" and "held_out" portions above are equally
  novel to this model, so memorization cannot explain a difference between
  them.
- **Not difraud-vs-our-generator distribution shift.** If the gap were about
  our text looking unlike difraud's, it would depress both portions. All four
  train-portion combinations are caught at 100%.
- **Not the language.** The Hinglish combination was the obvious suspect for a
  TF-IDF model built on English, and it was wrong: `lottery_prize / hinglish /
  sms` is caught at 100%, mean 0.755. Code-mixing did not defeat the
  vectorizer — the urgency and URL-shape hand features carry it.

### What it is

**The classifier is substantially an urgency detector.** Every combination
carrying `urgency: high` is caught 100% of the time regardless of channel,
impersonation target or language, with a minimum score of 0.688 — perfectly
separated from the threshold. The single combination carrying `urgency: low`
scores a mean of 0.288, which is *below the mean of the legitimate messages*
(0.403). Low-urgency phishing does not merely evade the threshold; it lands
inside the bonafide distribution, ranked as more innocuous than the average
real message.

`urgency` is one of the four split dimensions in `split_policy.FAMILIES`, and
`held_out_only` is the only place `low` appears. So the held-out split did
exactly the job Principle 7 designed it to do: it isolated a cue the model had
silently come to depend on, which no same-distribution validation split could
have surfaced — difraud's phishing corpus is overwhelmingly high-urgency, so
0.943 recall there was measuring the easy case at full strength.

### CORRECTION (same day, before anything was built on this)

The claim above -- "the classifier is substantially an urgency detector" --
**overreaches what this data can show.** Checking the artifacts rather than only
the mutation parameters:

| urgency | has a URL | n | caught |
|---|---|---:|---:|
| high | yes | 312 | 100% |
| low | no | 88 | 36.4% |

There is no third row. **In this corpus, urgency and URL presence are perfectly
confounded**: every high-urgency phishing case carries a link, every low-urgency
one carries none. Four of the classifier's ten hand-built features are URL
features (`has_url`, `url_uses_shortener`, `url_suspicious_tld`,
`url_hyphenated_domain`) and two are urgency-ish (`urgency_phrase_count`,
`currency_with_deadline`), so both hypotheses fit the numbers exactly as well.

The caught example makes the confound concrete. `phishing_scam_0556c8ce0810` is
tagged `urgency: high`, yet its body reads *"koi hurry nahi hai"* -- no hurry --
and still scores 0.755 and is caught. What it does have is `bit.ly/3xVerifyNow`.
That single case is not evidence on its own, but it is enough to show the
parameter label and the text's actual urgency can disagree, which is precisely
what a confounded design cannot resolve.

**What survives:** the detector reliably misses one region of attack space --
low-urgency, link-free messages -- and that region ranks below the average
legitimate message. The failure is real, reproducible, and was found by the
held-out split. **What does not survive:** any claim about WHICH cue causes it.

**This is a gap in the generator, not only in the detector.** `split_policy`'s
phishing dimensions are urgency / impersonation_target / channel / language;
URL presence is not a dimension at all, it rides along with the template. The
experiment that would settle it is to generate the two missing cells --
low-urgency *with* a shortened link, and high-urgency *without* one -- and
re-score. Until that runs, the honest statement is the failure region, not its
cause.

### Consequences

1. **The honest headline is per-cue, not overall.** Recall 0.875 overall is an
   average across a 100% case and a 36% case. Quoting it as one number hides
   the only failure mode this detector has.
2. **The 39% false-positive rate is likely the same mechanism, whichever it
   is.** Bonafide messages that happen to look like the caught class -- urgent
   wording, a link, or both -- are scored fraudulent, while fraud that looks
   like neither is scored benign. Same boundary, both directions. Naming the
   specific cue requires the de-confounding run above.
3. **This is the strongest argument in the project for Section 6's fusion
   design.** A signal that is excellent on one cue and inverted on another is
   dangerous alone and useful in combination — a low-urgency employer-HR
   phishing email still carries a mismatched sender domain and a beneficiary
   the Customer Universe has never seen. The fix is not a better threshold for
   this detector; no threshold exists that separates a 0.288 fraud from a
   0.403 legitimate message.
4. **The first fix is a generation change, not a retrain.** Add URL presence
   as a real mutation dimension so the two cues can be separated, re-score, and
   only then decide whether the retrain should target low-urgency text,
   link-free text, or both. Retraining now would be aiming at a cause that has
   not been established.

## GNN (Task #33) -- local re-verification of the Colab-trained model

- Independent, local re-run of the 2580 real held-out mule_network cases, using the frozen weights saved from notebooks/train_gnn_mule_network.ipynb.
- recall=0.0019 at decision_threshold=0.8222 (threshold selected on IBM AML's own held-out split, see the notebook).
- This is a second, independent check against the Colab run's own reported number in gnn_metrics_snippet.json -- see docs/DATASETS.md.

## GNN (Task #33) -- local re-verification of the Colab-trained model

- Independent, local re-run of the 2580 real held-out mule_network cases, using the frozen weights saved from notebooks/train_gnn_mule_network.ipynb.
- recall=0.0019 at decision_threshold=0.8222 (threshold selected on IBM AML's own held-out split, see the notebook).
- This is a second, independent check against the Colab run's own reported number in gnn_metrics_snippet.json -- see docs/DATASETS.md.

## GNN — the recall number understates the problem (added by hand, 2026-09-02, not script-generated — see header)

Local re-verification, `evaluation/eval_gnn.py`, frozen round-5 `gnn.pt`, all
2,580 real held-out `mule_network` cases:

```
recall 0.0019 (5/2580) at threshold=0.8222
score distribution: min=0.6113  median=0.7510  max=0.8231
```

**The distribution is the finding, not the recall.** Every one of 2,580 cases
scores between 0.61 and 0.82 — a spread of 0.21 across the entire held-out set
— and the decision threshold, 0.8222, sits essentially at the maximum (0.8231).
The five "detections" are the cases that happen to clear it by about a
thousandth.

This is a different failure from "the model is weak". A weak-but-working
detector separates fraud from non-fraud badly; this one assigns nearly the same
score to everything it is shown. **No threshold would fix it**, because there is
almost no ordering to threshold. Reporting `recall = 0.0019` invites the reading
"needs tuning", and tuning is precisely what cannot help here.

Two things follow:

- **The threshold does not transfer.** 0.8222 was calibrated on IBM AML's own
  held-out split, where the model does discriminate. Applied to our generated
  rings it lands at the top of a collapsed distribution. This is the same
  transfer failure already documented for `phishing_classifier`
  (`best_f1_threshold` on difraud → 39% FPR on our data), and it is the second
  independent instance of the pattern that TECHNICAL_SPEC §6 exists to handle.
- **It is a representation problem, in the features or the domain gap**, not a
  calibration or capacity problem. The round-5 features were built for IBM AML's
  transaction graph; our `ring_gen.py` rings are small, synthetic and
  structurally regular, and the encoder evidently finds little in them to vary
  its output over.

### Corroboration

Three independent runs agree, which is why this is stated as a property of the
model rather than a bug in one harness:

| Run | recall | n |
|---|---:|---:|
| Colab, round 5, adversarial | 0.0010 | — |
| Local re-verify (earlier corpus) | 0.0019 | 1,580 |
| Local re-verify (this run) | 0.0019 | 2,580 |

`gnn_colab_round5_reported`'s 0.0745 is a different measurement — IBM AML's own
held-out edges, not our generated cases — and the gap between 0.0745 there and
0.0019 here *is* the domain gap, stated numerically.

### Status, unchanged

The GNN remains `experimental` and contributes nothing to the fused score.
Mule-network detection rests on the sequence features in the tabular models.
Nothing here changes what the system claims; it makes the reason specific.

### What would actually be worth trying

Not threshold tuning, and not more epochs. In rough order of expected value:

1. **Check the collapse is real and not a scaling artefact.** Round 5 added
   train-period z-score normalization (`node_mean/std`, `edge_mean/std` in the
   checkpoint). If our rings sit far outside those statistics, every feature
   saturates to a similar normalized value and a flat output is the expected
   consequence. Print the normalized feature ranges for our cases against the
   training statistics — this is cheap and would either explain the whole
   finding or rule it out.
2. **Train on our own ring topology**, or fine-tune on it, rather than
   transferring an IBM-AML-trained encoder to a different graph generator.
3. **Only then** reconsider architecture.

The eval is now fast enough (36s cold, ~0.6s warm, down from 803s) that all
three are cheap to test — which is the practical reason the speedup mattered.

## v2 ledger — paysim__smoke-20261211-010028-d054 (2026-12-11T01:00:28)

Domain `paysim__smoke`, feature set `full`, frozen time-based test n=80,374 (26 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.9232 (random 0.0003) · ROC-AUC 0.9635 · recall@0.1%FPR 0.9231

What the system changed:
- model family catboost -> lightgbm
- feature set no_balance_artifacts -> full

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9302 | 0.9232 | -0.0070 |
| roc_auc | 0.9994 | 0.9635 | -0.0358 |
| recall_at_0.1pct_fpr | 0.9862 | 0.9231 | -0.0632 |


## v2 ledger — paysim__smoke-20261211-010031-a912 (2026-12-11T01:00:31)

Domain `paysim__smoke`, feature set `no_balance_artifacts`, frozen time-based test n=80,374 (26 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.4714 (random 0.0003) · ROC-AUC 0.9577 · recall@0.1%FPR 0.7308

What the system changed:
- model family catboost -> lightgbm

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9302 | 0.4714 | -0.4587 |
| roc_auc | 0.9994 | 0.9577 | -0.0416 |
| recall_at_0.1pct_fpr | 0.9862 | 0.7308 | -0.2555 |


## v2 ledger — paysim__smoke-20261211-010034-aea1 (2026-12-11T01:00:34)

Domain `paysim__smoke`, feature set `v1_equiv`, frozen time-based test n=80,374 (26 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.2418 (random 0.0003) · ROC-AUC 0.9403 · recall@0.1%FPR 0.3846

What the system changed:
- model family catboost -> lightgbm
- feature set no_balance_artifacts -> v1_equiv

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9302 | 0.2418 | -0.6884 |
| roc_auc | 0.9994 | 0.9403 | -0.0591 |
| recall_at_0.1pct_fpr | 0.9862 | 0.3846 | -0.6016 |


## v2 ledger — ieee_cis__smoke-20261211-010205-3490 (2026-12-11T01:02:05)

Domain `ieee_cis__smoke`, feature set `full`, frozen time-based test n=45,000 (1,757 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.6192 (random 0.0390) · ROC-AUC 0.9166 · recall@0.1%FPR 0.3483

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.4596 | 0.6192 | 0.1596 |
| roc_auc | 0.8990 | 0.9166 | 0.0176 |
| recall_at_0.1pct_fpr | 0.2591 | 0.3483 | 0.0892 |
| adversarial_probe_recall | 0.0000 | — | — |


## v2 ledger — ieee_cis__smoke-20261211-010255-aedf (2026-12-11T01:02:56)

Domain `ieee_cis__smoke`, feature set `raw_only`, frozen time-based test n=45,000 (1,757 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.5905 (random 0.0390) · ROC-AUC 0.9068 · recall@0.1%FPR 0.3273

What the system changed:
- feature set full -> raw_only

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.4596 | 0.5905 | 0.1309 |
| roc_auc | 0.8990 | 0.9068 | 0.0077 |
| recall_at_0.1pct_fpr | 0.2591 | 0.3273 | 0.0681 |
| adversarial_probe_recall | 0.0000 | — | — |


## v2 ledger — ieee_cis__smoke-20261211-010302-7310 (2026-12-11T01:03:02)

Domain `ieee_cis__smoke`, feature set `v1_equiv`, frozen time-based test n=45,000 (1,757 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.1390 (random 0.0390) · ROC-AUC 0.7829 · recall@0.1%FPR 0.0222

What the system changed:
- feature set full -> v1_equiv

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.4596 | 0.1390 | -0.3206 |
| roc_auc | 0.8990 | 0.7829 | -0.1162 |
| recall_at_0.1pct_fpr | 0.2591 | 0.0222 | -0.2369 |
| adversarial_probe_recall | 0.0000 | — | — |


## v2 ledger — ulb_card__smoke-20261211-010318-21f6 (2026-12-11T01:03:18)

Domain `ulb_card__smoke`, feature set `full`, frozen time-based test n=42,721 (52 positive). **first version for this domain**

PR-AUC 0.7666 (random 0.0012) · ROC-AUC 0.9823 · recall@0.1%FPR 0.7500


## v2 ledger — ulb_card__smoke-20261211-010333-10b1 (2026-12-11T01:03:33)

Domain `ulb_card__smoke`, feature set `pca_only`, frozen time-based test n=42,721 (52 positive). **kept champion: PR-AUC -0.0004, recall@0.1%FPR +0.0192 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.7661 (random 0.0012) · ROC-AUC 0.9809 · recall@0.1%FPR 0.7692

What the system changed:
- feature set full -> pca_only

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.7666 | 0.7661 | -0.0004 |
| roc_auc | 0.9823 | 0.9809 | -0.0014 |
| recall_at_0.1pct_fpr | 0.7500 | 0.7692 | 0.0192 |


## v2 ledger — elliptic__smoke-20261211-010353-468e (2026-12-11T01:03:53)

Domain `elliptic__smoke`, feature set `full`, frozen time-based test n=16,670 (1,083 positive). **first version for this domain**

PR-AUC 0.7955 (random 0.0650) · ROC-AUC 0.9357 · recall@0.1%FPR 0.6934


## v2 ledger — elliptic__smoke-20261211-010400-b4d5 (2026-12-11T01:04:00)

Domain `elliptic__smoke`, feature set `local_only`, frozen time-based test n=16,670 (1,083 positive). **kept champion: PR-AUC -0.0175, recall@0.1%FPR -0.0443 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.7780 (random 0.0650) · ROC-AUC 0.9212 · recall@0.1%FPR 0.6491

What the system changed:
- feature set full -> local_only

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.7955 | 0.7780 | -0.0175 |
| roc_auc | 0.9357 | 0.9212 | -0.0145 |
| recall_at_0.1pct_fpr | 0.6934 | 0.6491 | -0.0443 |


## v2 ledger — elliptic__smoke-20261211-010409-03f8 (2026-12-11T01:04:09)

Domain `elliptic__smoke`, feature set `local_plus_graph`, frozen time-based test n=16,670 (1,083 positive). **kept champion: PR-AUC -0.0005, recall@0.1%FPR -0.0157 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.7950 (random 0.0650) · ROC-AUC 0.9288 · recall@0.1%FPR 0.6777

What the system changed:
- feature set full -> local_plus_graph

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.7955 | 0.7950 | -0.0005 |
| roc_auc | 0.9357 | 0.9288 | -0.0069 |
| recall_at_0.1pct_fpr | 0.6934 | 0.6777 | -0.0157 |


## v2 ledger — paysim__smoke-20261211-010430-4bd9 (2026-12-11T01:04:30)

Domain `paysim__smoke`, feature set `no_balance_artifacts`, frozen time-based test n=80,374 (26 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.4714 (random 0.0003) · ROC-AUC 0.9577 · recall@0.1%FPR 0.7308

What the system changed:
- added 0 red-team training rows from rounds 1..0 and scored 10,580 frozen probe rows separately
- adaptive loop round 0: real data only, probes attached
- model family catboost -> lightgbm

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9302 | 0.4714 | -0.4587 |
| roc_auc | 0.9994 | 0.9577 | -0.0416 |
| recall_at_0.1pct_fpr | 0.9862 | 0.7308 | -0.2555 |
| adversarial_probe_recall | — | 0.5518 | — |


## v2 ledger — paysim__smoke-20261211-010444-b183 (2026-12-11T01:04:44)

Domain `paysim__smoke`, feature set `no_balance_artifacts`, frozen time-based test n=80,374 (26 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.4724 (random 0.0003) · ROC-AUC 0.9574 · recall@0.1%FPR 0.7308

What the system changed:
- added 1,711 red-team training rows from rounds 1..1 and scored 10,580 frozen probe rows separately
- adaptive loop round 1: bandit-targeted red-team batch added to training
- model family catboost -> lightgbm

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9302 | 0.4724 | -0.4577 |
| roc_auc | 0.9994 | 0.9574 | -0.0419 |
| recall_at_0.1pct_fpr | 0.9862 | 0.7308 | -0.2555 |
| adversarial_probe_recall | — | 0.5444 | — |


## v2 ledger — paysim__smoke-20261211-010458-8e93 (2026-12-11T01:04:58)

Domain `paysim__smoke`, feature set `no_balance_artifacts`, frozen time-based test n=80,374 (26 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.5061 (random 0.0003) · ROC-AUC 0.9355 · recall@0.1%FPR 0.8077

What the system changed:
- added 3,378 red-team training rows from rounds 1..2 and scored 10,580 frozen probe rows separately
- adaptive loop round 2: bandit-targeted red-team batch added to training
- model family catboost -> lightgbm

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9302 | 0.5061 | -0.4241 |
| roc_auc | 0.9994 | 0.9355 | -0.0638 |
| recall_at_0.1pct_fpr | 0.9862 | 0.8077 | -0.1785 |
| adversarial_probe_recall | — | 0.5624 | — |


## v2 ledger — paysim__smoke-20261211-010512-dfa0 (2026-12-11T01:05:12)

Domain `paysim__smoke`, feature set `no_balance_artifacts`, frozen time-based test n=80,374 (26 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.5161 (random 0.0003) · ROC-AUC 0.9563 · recall@0.1%FPR 0.8077

What the system changed:
- added 5,021 red-team training rows from rounds 1..3 and scored 10,580 frozen probe rows separately
- adaptive loop round 3: bandit-targeted red-team batch added to training
- model family catboost -> lightgbm

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9302 | 0.5161 | -0.4140 |
| roc_auc | 0.9994 | 0.9563 | -0.0431 |
| recall_at_0.1pct_fpr | 0.9862 | 0.8077 | -0.1785 |
| adversarial_probe_recall | — | 0.5524 | — |


## v2 ledger — ieee_cis__smoke-20261211-010733-2fc7 (2026-12-11T01:07:33)

Domain `ieee_cis__smoke`, feature set `full`, frozen time-based test n=45,000 (1,757 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.6195 (random 0.0390) · ROC-AUC 0.9162 · recall@0.1%FPR 0.3495

What the system changed:
- added 0 red-team training rows from rounds 1..0 and scored 8,086 frozen probe rows separately
- adaptive loop round 0: real data only, probes attached

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.4596 | 0.6195 | 0.1598 |
| roc_auc | 0.8990 | 0.9162 | 0.0171 |
| recall_at_0.1pct_fpr | 0.2591 | 0.3495 | 0.0903 |
| adversarial_probe_recall | 0.0000 | 0.0012 | 0.0012 |


## v2 ledger — ieee_cis__smoke-20261211-010914-b8f7 (2026-12-11T01:09:14)

Domain `ieee_cis__smoke`, feature set `full`, frozen time-based test n=45,000 (1,757 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.6166 (random 0.0390) · ROC-AUC 0.9151 · recall@0.1%FPR 0.3483

What the system changed:
- added 1,780 red-team training rows from rounds 1..1 and scored 8,086 frozen probe rows separately
- adaptive loop round 1: bandit-targeted red-team batch added to training

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.4596 | 0.6166 | 0.1570 |
| roc_auc | 0.8990 | 0.9151 | 0.0160 |
| recall_at_0.1pct_fpr | 0.2591 | 0.3483 | 0.0892 |
| adversarial_probe_recall | 0.0000 | 0.7994 | 0.7994 |


## v2 ledger — ieee_cis__smoke-20261211-011135-3375 (2026-12-11T01:11:35)

Domain `ieee_cis__smoke`, feature set `full`, frozen time-based test n=45,000 (1,757 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.6218 (random 0.0390) · ROC-AUC 0.9172 · recall@0.1%FPR 0.3421

What the system changed:
- added 3,480 red-team training rows from rounds 1..2 and scored 8,086 frozen probe rows separately
- adaptive loop round 2: bandit-targeted red-team batch added to training

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.4596 | 0.6218 | 0.1622 |
| roc_auc | 0.8990 | 0.9172 | 0.0181 |
| recall_at_0.1pct_fpr | 0.2591 | 0.3421 | 0.0829 |
| adversarial_probe_recall | 0.0000 | 0.8625 | 0.8625 |


## v2 ledger — ieee_cis__smoke-20261211-011513-510a (2026-12-11T01:15:13)

Domain `ieee_cis__smoke`, feature set `full`, frozen time-based test n=45,000 (1,757 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.6263 (random 0.0390) · ROC-AUC 0.9180 · recall@0.1%FPR 0.3460

What the system changed:
- added 5,249 red-team training rows from rounds 1..3 and scored 8,086 frozen probe rows separately
- adaptive loop round 3: bandit-targeted red-team batch added to training

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.4596 | 0.6263 | 0.1667 |
| roc_auc | 0.8990 | 0.9180 | 0.0190 |
| recall_at_0.1pct_fpr | 0.2591 | 0.3460 | 0.0869 |
| adversarial_probe_recall | 0.0000 | 0.8839 | 0.8839 |


## v2 ledger — text__smoke-20261211-012024-9c8c (2026-12-11T01:20:24)

Domain `text__smoke`, feature set `tfidf_lr`, frozen time-based test n=465 (300 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 1.0000 (random 0.6452) · ROC-AUC 1.0000 · recall@0.1%FPR 1.0000

What the system changed:
- added text red-team data: 1200 scams across urgency x link x channel x language cells and 800 hard legitimate look-alikes (held-out targets excluded)
- trained on 1,888 of our own train-portion scam cases (held-out cells stay test-only)
- thresholds calibrated per source: each test set uses the 1%-FPR threshold of its own validation slice

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9981 | 1.0000 | 0.0019 |
| roc_auc | 0.9856 | 1.0000 | 0.0144 |
| recall_at_0.1pct_fpr | 0.1133 | 1.0000 | 0.8867 |
| adversarial_probe_recall | 0.5467 | 1.0000 | 0.4533 |


## v2 ledger — text__smoke-20261211-012232-470d (2026-12-11T01:22:32)

Domain `text__smoke`, feature set `minilm_lr`, frozen time-based test n=465 (300 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.9236 (random 0.6452) · ROC-AUC 0.8484 · recall@0.1%FPR 0.5467

What the system changed:
- added text red-team data: 1200 scams across urgency x link x channel x language cells and 800 hard legitimate look-alikes (held-out targets excluded)
- trained on 1,888 of our own train-portion scam cases (held-out cells stay test-only)
- embedded 9,965 new texts with sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (cached)
- embedded 2,077 new texts with sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (cached)
- embedded 1,767 new texts with sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (cached)
- embedded 274 new texts with sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (cached)
- thresholds calibrated per source: each test set uses the 1%-FPR threshold of its own validation slice

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9981 | 0.9236 | -0.0745 |
| roc_auc | 0.9856 | 0.8484 | -0.1372 |
| recall_at_0.1pct_fpr | 0.1133 | 0.5467 | 0.4333 |
| adversarial_probe_recall | 0.5467 | 0.5467 | 0.0000 |


## v2 ledger — text__smoke-20261211-012241-36ff (2026-12-11T01:22:41)

Domain `text__smoke`, feature set `hybrid_lgbm`, frozen time-based test n=465 (300 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.9923 (random 0.6452) · ROC-AUC 0.9888 · recall@0.1%FPR 0.4967

What the system changed:
- added text red-team data: 1200 scams across urgency x link x channel x language cells and 800 hard legitimate look-alikes (held-out targets excluded)
- trained on 1,888 of our own train-portion scam cases (held-out cells stay test-only)
- thresholds calibrated per source: each test set uses the 1%-FPR threshold of its own validation slice

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9981 | 0.9923 | -0.0058 |
| roc_auc | 0.9856 | 0.9888 | 0.0032 |
| recall_at_0.1pct_fpr | 0.1133 | 0.4967 | 0.3833 |
| adversarial_probe_recall | 0.5467 | 0.5133 | -0.0333 |


## v2 ledger — baf__smoke-20261211-075245-a345 (2026-12-11T07:52:45)

Domain `baf__smoke`, feature set `full`, frozen time-based test n=61,256 (927 positive). **first version for this domain**

PR-AUC 0.1944 (random 0.0151) · ROC-AUC 0.8830 · recall@0.1%FPR 0.0787


## v2 ledger — baf__smoke-20261211-075255-4472 (2026-12-11T07:52:55)

Domain `baf__smoke`, feature set `no_device`, frozen time-based test n=61,256 (927 positive). **kept champion: PR-AUC -0.0330, recall@0.1%FPR -0.0119 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.1614 (random 0.0151) · ROC-AUC 0.8685 · recall@0.1%FPR 0.0669

What the system changed:
- feature set full -> no_device

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.1944 | 0.1614 | -0.0330 |
| roc_auc | 0.8830 | 0.8685 | -0.0145 |
| recall_at_0.1pct_fpr | 0.0787 | 0.0669 | -0.0119 |


## v2 ledger — ibm_aml__smoke-20261211-075318-7db2 (2026-12-11T07:53:18)

Domain `ibm_aml__smoke`, feature set `full`, frozen time-based test n=45,377 (99 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.1266 (random 0.0022) · ROC-AUC 0.9655 · recall@0.1%FPR 0.1717

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.0301 | 0.1266 | 0.0965 |
| roc_auc | 0.4830 | 0.9655 | 0.4825 |
| recall_at_0.1pct_fpr | 0.0122 | 0.1717 | 0.1595 |
| adversarial_probe_recall | 1.0000 | — | — |


## v2 ledger — ibm_aml__smoke-20261211-075322-abb0 (2026-12-11T07:53:22)

Domain `ibm_aml__smoke`, feature set `no_account_history`, frozen time-based test n=45,377 (99 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.1038 (random 0.0022) · ROC-AUC 0.9389 · recall@0.1%FPR 0.1414

What the system changed:
- feature set full -> no_account_history

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.0301 | 0.1038 | 0.0737 |
| roc_auc | 0.4830 | 0.9389 | 0.4559 |
| recall_at_0.1pct_fpr | 0.0122 | 0.1414 | 0.1292 |
| adversarial_probe_recall | 1.0000 | — | — |


## v2 ledger — ibm_aml__smoke-20261211-075348-45f0 (2026-12-11T07:53:48)

Domain `ibm_aml__smoke`, feature set `full`, frozen time-based test n=45,377 (99 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.1266 (random 0.0022) · ROC-AUC 0.9655 · recall@0.1%FPR 0.1717

What the system changed:
- added 0 red-team training rows from rounds 1..0 and scored 18,116 frozen probe rows separately
- adaptive loop round 0: real data only, probes attached

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.0301 | 0.1266 | 0.0965 |
| roc_auc | 0.4830 | 0.9655 | 0.4825 |
| recall_at_0.1pct_fpr | 0.0122 | 0.1717 | 0.1595 |
| adversarial_probe_recall | 1.0000 | 0.0066 | -0.9934 |


## v2 ledger — ibm_aml__smoke-20261211-075412-791d (2026-12-11T07:54:12)

Domain `ibm_aml__smoke`, feature set `full`, frozen time-based test n=45,377 (99 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.1144 (random 0.0022) · ROC-AUC 0.9659 · recall@0.1%FPR 0.1212

What the system changed:
- added 2,278 red-team training rows from rounds 1..1 and scored 18,116 frozen probe rows separately
- adaptive loop round 1: bandit-targeted red-team batch added to training

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.0301 | 0.1144 | 0.0842 |
| roc_auc | 0.4830 | 0.9659 | 0.4829 |
| recall_at_0.1pct_fpr | 0.0122 | 0.1212 | 0.1090 |
| adversarial_probe_recall | 1.0000 | 1.0000 | 0.0000 |


## v2 ledger — ibm_aml__smoke-20261211-075436-e130 (2026-12-11T07:54:36)

Domain `ibm_aml__smoke`, feature set `full`, frozen time-based test n=45,377 (99 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.1459 (random 0.0022) · ROC-AUC 0.9671 · recall@0.1%FPR 0.1717

What the system changed:
- added 4,476 red-team training rows from rounds 1..2 and scored 18,116 frozen probe rows separately
- adaptive loop round 2: bandit-targeted red-team batch added to training

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.0301 | 0.1459 | 0.1157 |
| roc_auc | 0.4830 | 0.9671 | 0.4841 |
| recall_at_0.1pct_fpr | 0.0122 | 0.1717 | 0.1595 |
| adversarial_probe_recall | 1.0000 | 1.0000 | 0.0000 |


## v2 ledger — ibm_aml__smoke-20261211-075501-d958 (2026-12-11T07:55:01)

Domain `ibm_aml__smoke`, feature set `full`, frozen time-based test n=45,377 (99 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.1191 (random 0.0022) · ROC-AUC 0.9665 · recall@0.1%FPR 0.1212

What the system changed:
- added 6,721 red-team training rows from rounds 1..3 and scored 18,116 frozen probe rows separately
- adaptive loop round 3: bandit-targeted red-team batch added to training

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.0301 | 0.1191 | 0.0890 |
| roc_auc | 0.4830 | 0.9665 | 0.4835 |
| recall_at_0.1pct_fpr | 0.0122 | 0.1212 | 0.1090 |
| adversarial_probe_recall | 1.0000 | 1.0000 | 0.0000 |


## v2 ledger — voice__smoke-20261211-075742-54b5 (2026-12-11T07:57:43)

Domain `voice__smoke`, feature set `microsoft/wavlm-base-plus`, frozen time-based test n=600 (542 positive). **promoted: PR-AUC +0.0008, recall@0.1%FPR +0.1181, adversarial-probe recall +0.2000 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.9937 (random 0.9033) · ROC-AUC 0.9486 · recall@0.1%FPR 0.8875

What the system changed:
- telephony/modulation augmentation on 50% of training clips: telephone_8k, mulaw, noise, gain, modulation
- embedded 1,036 new train clips with microsoft/wavlm-base-plus (cached for later runs)
- embedded 320 new val clips with microsoft/wavlm-base-plus (cached for later runs)
- embedded 600 new asvspoof_eval clips with microsoft/wavlm-base-plus (cached for later runs)
- embedded 51 new own clips with microsoft/wavlm-base-plus (cached for later runs)
- head kept epoch 17 (best val EER 0.0466); encoder layers weighted most: L0 0.08, L7 0.08, L5 0.08
- thresholds calibrated per source (own clones vs ASVspoof): each test set uses its own validation slice

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9930 | 0.9937 | 0.0008 |
| roc_auc | 0.9434 | 0.9486 | 0.0052 |
| recall_at_0.1pct_fpr | 0.7694 | 0.8875 | 0.1181 |
| adversarial_probe_recall | 0.0250 | 0.2250 | 0.2000 |


## v2 ledger — face__smoke-20261211-075942-8f8e (2026-12-11T07:59:42)

Domain `face__smoke`, feature set `openai/clip-vit-base-patch32`, frozen time-based test n=1,000 (500 positive). **first version for this domain**

PR-AUC 0.9810 (random 0.5000) · ROC-AUC 0.9829 · recall@0.1%FPR 0.5340

What the system changed:
- embedded 2,000 new train images with openai/clip-vit-base-patch32 (cached)
- embedded 1,000 new train (laundered) images with openai/clip-vit-base-patch32 (cached)
- added 1,000 laundered training faces (JPEG 50-75, 0.5-0.8x down/up-scale) to mimic a video call
- embedded 500 new val images with openai/clip-vit-base-patch32 (cached)
- embedded 1,000 new test images with openai/clip-vit-base-patch32 (cached)
- embedded 1,000 new test (laundered) images with openai/clip-vit-base-patch32 (cached)
- embedded 72 new own KYC frames images with openai/clip-vit-base-patch32 (cached)
- head kept epoch 9 (best val EER 0.0360); encoder layers weighted most: L3 0.27, L2 0.25, L1 0.24


## v2 ledger — document__smoke-20261211-080317-2cd4 (2026-12-11T08:03:17)

Domain `document__smoke`, feature set `forensics_lgbm+content`, frozen time-based test n=150 (135 positive). **test set differs from the champion's (different data range or --nrows); not comparable, champion kept**

PR-AUC 0.9994 (random 0.9000) · ROC-AUC 0.9946 · recall@0.1%FPR 0.9926

What the system changed:
- vendor master built from 62 TRAINING-split genuine invoices: 10 beneficiaries, 56 accounts on file
- added 150 laundered copies (JPEG 60-80, 0.7-0.9x resize, blur) of training images

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9196 | 0.9994 | 0.0799 |
| roc_auc | 0.6108 | 0.9946 | 0.3837 |
| recall_at_0.1pct_fpr | 0.0583 | 0.9926 | 0.9343 |
| adversarial_probe_recall | 0.0583 | 0.9926 | 0.9343 |


## v2 ledger — ibm_aml_graph-20261211-095857-2a52 (2026-12-11T09:58:57)

Domain `ibm_aml_graph`, feature set `tabular+causal`, frozen time-based test n=1,015,669 (1,796 positive). **first version for this domain**

PR-AUC 0.0713 (random 0.0018) · ROC-AUC 0.4894 · recall@0.1%FPR 0.2038

What the system changed:
- graph model: 2 edge-gated graph-transformer layers, 4 heads, hidden 64; components: temporal decay, contrastive, evidential head, reverse MP, ports


## v2 ledger — ibm_aml_graph-20261211-095857-07bd (2026-12-11T09:58:57)

Domain `ibm_aml_graph`, feature set `graph`, frozen time-based test n=1,015,669 (1,796 positive). **promoted: PR-AUC +0.5651, recall@0.1%FPR +0.4894 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.6364 (random 0.0018) · ROC-AUC 0.9872 · recall@0.1%FPR 0.6932

What the system changed:
- graph model: 2 edge-gated graph-transformer layers, 4 heads, hidden 64; components: temporal decay, contrastive, evidential head, reverse MP, ports

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.0713 | 0.6364 | 0.5651 |
| roc_auc | 0.4894 | 0.9872 | 0.4978 |
| recall_at_0.1pct_fpr | 0.2038 | 0.6932 | 0.4894 |


## v2 ledger — ibm_aml_graph-20261211-095857-352f (2026-12-11T09:58:57)

Domain `ibm_aml_graph`, feature set `tabular+graph late fusion`, frozen time-based test n=1,015,669 (1,796 positive). **kept champion: PR-AUC -0.0985, recall@0.1%FPR -0.0161 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.5379 (random 0.0018) · ROC-AUC 0.9863 · recall@0.1%FPR 0.6771

What the system changed:
- graph model: 2 edge-gated graph-transformer layers, 4 heads, hidden 64; components: temporal decay, contrastive, evidential head, reverse MP, ports

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.6364 | 0.5379 | -0.0985 |
| roc_auc | 0.9872 | 0.9863 | -0.0009 |
| recall_at_0.1pct_fpr | 0.6932 | 0.6771 | -0.0161 |


## v2 ledger — behaviour-20261211-100849-8c88 (2026-12-11T10:08:49)

Domain `behaviour`, feature set `full`, frozen time-based test n=69,445 (1,441 positive). **first version for this domain**

PR-AUC 0.9945 (random 0.0208) · ROC-AUC 0.9998 · recall@0.1%FPR 0.9695


## v2 ledger — behaviour-20261211-100914-8216 (2026-12-11T10:09:15)

Domain `behaviour`, feature set `full`, frozen time-based test n=69,445 (1,441 positive). **kept champion: PR-AUC +0.0005, recall@0.1%FPR +0.0028, adversarial-probe recall +0.0083 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.9950 (random 0.0208) · ROC-AUC 0.9998 · recall@0.1%FPR 0.9722

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9945 | 0.9950 | 0.0005 |
| roc_auc | 0.9998 | 0.9998 | 0.0000 |
| recall_at_0.1pct_fpr | 0.9695 | 0.9722 | 0.0028 |
| adversarial_probe_recall | 0.9112 | 0.9194 | 0.0083 |


## v2 ledger — behaviour-20261211-100940-4f01 (2026-12-11T10:09:40)

Domain `behaviour`, feature set `full`, frozen time-based test n=69,445 (1,441 positive). **kept champion: PR-AUC +0.0001, recall@0.1%FPR +0.0042, adversarial-probe recall +0.0103 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.9946 (random 0.0208) · ROC-AUC 0.9998 · recall@0.1%FPR 0.9736

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9945 | 0.9946 | 0.0001 |
| roc_auc | 0.9998 | 0.9998 | 0.0000 |
| recall_at_0.1pct_fpr | 0.9695 | 0.9736 | 0.0042 |
| adversarial_probe_recall | 0.9112 | 0.9215 | 0.0103 |


## v2 ledger — behaviour-20261211-101007-b533 (2026-12-11T10:10:07)

Domain `behaviour`, feature set `full`, frozen time-based test n=69,445 (1,441 positive). **kept champion: PR-AUC -0.0011, recall@0.1%FPR +0.0035, adversarial-probe recall +0.0083 (rule: guardrails PR-AUC drop <= 0.005, recall drop <= 0.01, adversarial drop <= 0.02; gain PR-AUC >= +0.002 or adversarial >= +0.05)**

PR-AUC 0.9934 (random 0.0208) · ROC-AUC 0.9998 · recall@0.1%FPR 0.9729

| Metric | Champion | This run | Δ |
|---|---:|---:|---:|
| pr_auc | 0.9945 | 0.9934 | -0.0011 |
| roc_auc | 0.9998 | 0.9998 | -0.0000 |
| recall_at_0.1pct_fpr | 0.9695 | 0.9729 | 0.0035 |
| adversarial_probe_recall | 0.9112 | 0.9194 | 0.0083 |

