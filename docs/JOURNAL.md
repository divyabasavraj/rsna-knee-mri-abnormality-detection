# RSNA Knee Abnormality Detection — Project Log

My learning log for this Kaggle competition. Updated every working session.
Written so that I can re-read it later and explain every decision in an interview.

- Competition: https://www.kaggle.com/competitions/rsna-knee-abnormality-detection (deadline 2026-10-22)
- Task: given one knee MRI study, output a probability for each of 12 abnormalities
  (ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA,
  Effusion, Synovitis, Baker's cyst, Contusion, Fracture)
- Metric: macro ROC AUC (average AUC over the 12 targets)
- Data: 4,407 training studies with a radiologist report each; only 58 have hand-checked labels.
  Hidden test set ≈ 1,300 studies, scored by Kaggle from a notebook that runs offline.
- Final: **public leaderboard 0.916** (two convnext_tiny seeds × 4 folds; earlier 0.915 one seed, 0.874 resnet18 4-fold, 0.852 one model)

---

## 1. The pipeline in one picture

```
reports (text)  --LLM reads--> soft labels (labels.csv)  ─┐
                                                          ├─> train.py (Kaggle GPU) -> fold0..3.pt
DICOM MRIs  --preprocess.py--> 3 planes x 32 x 256 x 256 ─┘            │
                                                                       v
                        hidden test DICOMs --preprocess--> predict.py --> submission.csv
```

Five stages. Everything heavy runs on Kaggle's free machines; my Mac only edits code and pushes it.

### 1.1 Labels — `src/labels.py`
- **Problem:** only 58 of 4,407 studies have real labels. The rest have a free-text radiologist report.
- **Choice:** use a public set of labels that an LLM extracted from each report
  (github.com/TranBaDat2607). Zero cost. Validated against the 58 gold studies: AUC 0.8–0.97 per
  target, except Synovitis 0.62 (the reports rarely mention it clearly).
- **Detail that matters:** the LLM output 0.5 for "not mentioned". I mapped that to 0.1, because in
  the gold set 91% of studies are negative for any given finding — "not mentioned" almost always
  means "normal". 71 studies where the LLM produced nothing useful are masked out entirely.
- **Also:** gold labels override LLM labels; every study is assigned a fold (0–3) for cross-validation.
- *Interview angle:* weak supervision / label noise. Know why 0.5→0.1 (prior), why masking beats guessing.

### 1.2 Preprocessing — `src/preprocess.py`, `src/dicom_utils.py`
- Each study has ~5.5 MRI series. I keep **one per anatomical plane** (sagittal, coronal, axial),
  preferring fluid-sensitive, then fat-suppressed, then the one with most slices — fluid-sensitive
  fat-sat sequences are where tears and bone bruising show brightest.
- Each series → sort slices by position → percentile-normalise intensity to uint8 → resample to
  32 slices × 256 × 256. Saved as a compressed `.npz` (~4 MB per study, 18 GB total).
- Ran once for all 4,407 studies on a Kaggle CPU notebook (`kaggle/preprocess/`).
- *Interview angle:* why fixed-size volumes (batchable, tiny vs 40 MB raw), why uint8 (4× smaller than
  float32, no accuracy loss for a CNN), why percentile normalisation (MRI intensities have no absolute
  scale, unlike CT).

### 1.3 Model — `src/model.py`
- **Backbone:** a pretrained 2D CNN from `timm` (resnet18 to start). Pretrained on natural images,
  fine-tuned here — standard transfer learning.
- **2.5D:** each slice is fed as a 3-channel image made of (slice-1, slice, slice+1). Gives a 2D
  network a little depth context at almost no cost, and reuses the pretrained 3-channel input layer.
- **Attention-MIL pooling:** the backbone produces one feature vector per slice. An attention layer
  learns a weight per slice and takes a weighted sum → one vector per plane. Multiple-instance
  learning: the label is for the whole study, nobody tells the model which slice has the tear, so the
  model learns where to look.
- **Head:** concatenate the 3 plane vectors → dropout → linear → 12 logits.
- **Loss:** binary cross-entropy with a mask so unknown (NaN) labels contribute nothing.
- *Interview angle:* why not 3D CNN (memory, few pretrained weights, 30 slices is thin), why MIL
  (study-level labels), why per-plane attention (planes look nothing alike).

### 1.4 Training — `src/train.py`
- 4-fold CV: train on 3 folds, validate on the 4th, keep the epoch with the best validation macro AUC.
- AdamW, lr 2e-4, 5% linear warmup then cosine decay to 0, gradient clipping at 2.0.
- Augmentation: random left-right flip, ±10% intensity gain. Kept cheap because the dataset is small
  and loading is the bottleneck.
- Mixed precision (fp16 autocast + GradScaler) on CUDA — see the OOM story below.
- Saves `fold{k}.pt` (weights + backbone name + val AUC) and out-of-fold predictions `oof_fold{k}.csv`.
- Also reports AUC on the gold-only subset — the honest number, but only ~15 studies per fold so noisy.

### 1.5 Inference — `src/predict.py`, `kaggle/infer/`
- Kaggle re-runs the submission notebook on the hidden set with **internet off**, so the model is
  rebuilt from the backbone name stored in the checkpoint (no pretrained download).
- Every `fold*.pt` found is used; each study is scored as-is and mirrored left-right (test-time
  augmentation); all predictions averaged.
- Studies whose DICOMs fail preprocessing get the training-set prevalence per target, so
  `submission.csv` is always complete and valid.
- Runs can have different image sizes (256 / 384 px): the notebook reads each run's size from its
  checkpoint, preprocesses the test set once per size, and gives each run its own folder (since 10-08).

---

## 2. Results

| Date | Run | Setup | Val AUC | Public LB | Notes |
|---|---|---|---|---|---|
| 2026-10-05 | train v10 | **convnext_tiny 384 px rerun**: same as v9 but the OOM retry is now batch 2 × **gradient accumulation 2** (effective batch 4, like v7/v8); `ABORT_AUC 0.60` checked after epoch **0** | fold 0 **0.549**, fold 1 **0.507** (collapsed again) | – | Batch 4 OOM'd again → batch 2 × accum 2. Epoch 0 took 101 min; abort switch stopped both folds after epoch 0 (~1.7 h quota). Healthy 256 px convnext epoch 0: 0.71–0.78. So accumulation did NOT fix it → "batch 2 is the culprit" is not proven. See Day 16 |
| 2026-10-06 | train v11 | **Diagnostic, 256 px, fold 0, stops after epoch 0** (`MAX_MINUTES 70`). GPU 0: convnext batch 2 × accum 2 (the test). GPU 1: batch 4, exactly like v7 (the control) | test (b2×a2) **0.722**, control (b4) **0.590** (collapsed) | – | Pushed 06:04 UTC (user confirmed), 45 min. **Backwards from both guesses:** batch 2 × accum 2 learned like v7, the exact v7 setup collapsed (prediction spread 0.0007 vs 0.11). So batch size isn't the cause. The same settings sometimes collapse: luck in the first steps, maybe made likelier by a Kaggle library change. See Days 17+18 |
| 2026-10-08 | train v12 | **convnext 384 px folds 0+1 again**, batch 2 × accum 2, with **seed retry**: a fold the abort switch stops (exit code 3) reruns with the next seed in `[42, 1, 2]`. `train.py` now logs versions, fp16 skipped steps, prediction spread | **lost** (status ERROR, empty log, no files) | – | Code dataset pushed 05:19 UTC, notebook **pushed 05:24 UTC 10-08** (user confirmed). Found 10-09: ERROR with an empty log and zero output files, which is what a session killed at Kaggle's 12 h limit looks like. Likely cause: the 660-min budget was counted from the training cell, so the ~39 GB SSD copy + setup came on top. Fixed 10-09 (budget counts from session start). No 384 px answer yet. See Day 19 |
| 2026-10-09 | train v13 | **efficientnet_b0, 256 px, all 4 folds** (`PLAN = "b0_256"`; GPU 0 folds 0+2, GPU 1 folds 1+3), lr 2e-4, 5 epochs, batch 4 (OOM retry 2 × accum 2), seed retry, budget now counted from session start | folds 0.833 / 0.837 / 0.827 / 0.840, **4-fold OOF 0.831** (gold 0.848) | – | COMPLETE in 243 min, no collapse, every fold best at epoch 3 (4th of 5). Alone it's below convnext (0.846), but **blended 0.6 convnext + 0.4 b0 = OOF 0.857** (gold 0.884), up on all 4 folds (+0.008 to +0.011) and all 12 targets (ACL +0.025). Pulled to `models/kaggle_train_v13/`; in models dataset v3 as `efficientnet_b0_4fold`. See Days 20–22 |
| 2026-10-11 | train v14 | **convnext 384 px folds 0+1 again** (`PLAN = "384_folds01"` = v12's recipe: lr 5e-5, 6 epochs, batch 2 × accum 2, seed retry), now with the budget counted from session start | fold 0 **0.855** (gold 0.967, n=7; seed 2, stopped by the time limit after epoch 3, still rising) · fold 1 **collapsed with all 3 seeds** (0.506 / 0.504 / 0.519) | – | COMPLETE, 651 min, ~11 h quota. **5 of 6 tries collapsed** (fold 0 seeds 42 and 1, fold 1 all three); each collapsed try cost a full ~105-min epoch before the abort switch. Fold 0 at 384 vs 256 px: +0.004 macro, Synovitis +0.022, **Lateral Meniscus +0.018**, Medial Meniscus +0.013, but PF OA −0.023, Contusion −0.019. Averaging the 256 and 384 fold-0 models: **0.864** (+0.013; predictions correlate 0.87). Weights saved to `models/kaggle_train_v14/` (fold0.pt has `size` 384). See Day 23 |
| 2026-10-11 | infer v8 | **blend: convnext_tiny 4-fold × 0.6 + efficientnet_b0 4-fold × 0.4**, flip TTA, 256 px | OOF 0.857 | **0.912** | Submission **57064562**, submitted 06:15 UTC 10-11. **Below convnext alone (0.915)**, and also below the resnet18 blend (0.914). The OOF gain was +0.011 (gold +0.007) and the LB moved −0.003, which is within public-LB noise (±0.005). So the public LB can't confirm it either way. convnext alone stays the best-LB pick; the blend becomes the best-CV pick for Day 30. See Day 23 |
| 2026-10-19 | infer v10 | **2 convnext seeds 0.5 / 0.5** (no b0), 256 px, flip TTA | OOF 0.856 | **0.916** | Sub 57397495, submitted 13:17 UTC 10-19. **New best LB** (convnext alone 0.915, 3-run blend 0.914). Same model family twice = the safest kind of ensemble. Final pick #1 (best LB) |
| 2026-10-19 | infer v9 | **3-run blend 0.35 convnext + 0.35 convnext seed 7 + 0.30 b0** (models dataset v4), 256 px, flip TTA | OOF 0.861 | **0.914** | Sub 57389497. Same as the other blends (0.912–0.914), just under convnext alone 0.915 → LB can't tell them apart. Submitted 08:25 UTC via CLI (4 left today). Log checked: 12 fold models loaded, weights right, valid 3-row submission |
| 2026-10-19 | OOF blend test (no GPU) | 3-run probability average: convnext_tiny_4fold, convnext seed 7 (v15), efficientnet_b0 (v13); weight grid 0.1 steps | **0.861** (gold 0.892) at 0.35/0.35/0.30 vs best single 0.846 | – | Top of the grid flat (0.860–0.861 for any weights 0.3–0.4) → round weights, not the exact max. Up on all 4 folds (+0.002…+0.017). Two seeds alone (0.5/0.5) = 0.856, gold 0.892, every target up (LM +0.022) |
| 2026-10-17 | train v15 | **convnext_tiny 256 px, second seed, all 4 folds** (`PLAN = "convnext_256_seed7"`): the LB-0.915 recipe (lr 5e-5, batch 4, grad checkpointing) with seed 7 (collapse retries 8, 9), **5 epochs** (v8 peaked at epoch 4); GPU 0 folds 0+2, GPU 1 folds 1+3 | folds **0.845 / 0.853 / 0.845 / 0.835**, 4-fold **OOF 0.843** (gold 0.881) — alone ≈ convnext_tiny_4fold (0.846); **averaged with it 0.856**, with both + b0 **0.861** | see infer v9/v10 | COMPLETE, 575 min. Collapse retry needed twice: fold 1 (seed 7 → 8 ok), fold 3 (seeds 7, 8 collapsed → 9 ok); checkpoints verified = the good retries. Pushed 06:43 UTC 10-17 (user chose option b). ~8.3 h expected (~50 min/epoch). Run folder `convnext_tiny_lr5e-05_e5_s7`. Code dataset not re-pushed (10-08 version already has the current `train.py`). Goal: an extra ensemble member, test on OOF vs convnext alone 0.846 |
| 2026-10-03 | train v9 | **convnext_tiny 384 px**, lr 5e-5, 6 epochs: GPU 0 fold 0, GPU 1 fold 1 (`MAX_MINUTES = 660`), inputs = 3 shard notebooks | **fold 0 0.531, fold 1 0.503 — collapsed** | gold 0.55 / 0.49 | Batch 4 ran out of memory at 384 px → retry at batch 2. The model then gave the **same output for every knee** (spread < 0.0002, just the base rates), aborted after epoch 1 at 196 min. Data checked and fine (see Day 14+15). | Pushed 16:43 UTC (22:13 IST), still RUNNING 12 min later, so it got past the first-minute crash that hit v6. Only the image size differs from v7/v8. Baselines at 256 px: fold 0 **0.851**, fold 1 **0.843**; watch Lateral Meniscus. Run folder `convnext_tiny_lr5e-05_e6_px384` |
| 2026-10-02 | preprocess384 s0/s1/s2 (CPU) | **384 px** npz, studies split into 3 shards (`--shard k/3`), one notebook each | – | – | Pushed 12:24 IST (code dataset pushed first, for `train.py --max-minutes`). ~7–9 MB per study locally (2.2× the 256 px files) → ~39 GB total, ~13 GB per shard (cap 20 GB). Feeds train v9 on Day 13. **COMPLETE** (checked 10-03): 1469 studies each = all 4407, 12.7 GB per shard (8.7 MB/study), 34–41 min each, no errors |
| 2026-10-01 | infer v7 | **blend 0.7 × convnext_tiny 4-fold + 0.3 × resnet18 4-fold** (`RUN_WEIGHTS`, `predict.py --weights`), flip TTA | OOF 0.852 (from 09-29) | **0.914** | Submission **56754363**. Log checked: all 8 folds loaded, weights 0.7/0.3, valid 3-row file. Pushed 15:45 → submitted 15:48 UTC. **No gain over convnext alone (0.915)**: the OOF +0.006 did not show up on the public LB, so the blend is dropped. convnext alone stays the main submission |
| 2026-09-29 | OOF blend test (no GPU) | `src/blend_oof.py`: convnext_tiny 4-fold + resnet18 4-fold, probability average, weight 0.7 on convnext | **0.852** (gold 0.880) vs convnext alone 0.846 (0.877) | – | +0.006, **higher on all 4 folds** (+0.004…+0.007) and 11 of 12 targets (Contusion −0.002). Plain equal average (w 0.5, what `predict.py` does with all 8 folds today) = 0.850. Rank averaging slightly worse than probability averaging at every weight |
| 2026-09-28 | infer v6 | **convnext_tiny 4-fold** (models dataset v2, `RUNS=["convnext_tiny_4fold"]`), flip TTA | – | **0.915** | +0.041 over resnet18's 0.874 (OOF gap was +0.034). COMPLETE 12:27→~12:35 IST, all 4 convnext folds loaded, valid 3-row submission.csv (log in `models/kaggle_infer_v6/`). **Not on the submissions list as of 09-29**: Kaggle still shows only 0.852 and 0.874, so the Submit click never registered. **Submitted 09-29 from the terminal** (submission **56669573**), scored 0.915 (seen 10-01) |
| 2026-09-27 | train v8 | **convnext_tiny lr 5e-5, folds 1–3, 6 epochs** (GPU 0: folds 1 then 3, GPU 1: fold 2) | folds **0.843 / 0.842 / 0.859**; with v7's fold 0 → 4-fold **OOF 0.846** (gold 0.877, n=58) | see infer v6 | COMPLETE, 552 min (~46 min/epoch). vs resnet18 4-fold OOF 0.812 / gold 0.824: **+0.034, better on all 12 targets**. Best epoch 4 on every fold (6-epoch cut was right) |
| 2026-09-26 | train v7 | same two jobs as v6 (b0 lr 2e-4 on GPU 0, convnext_tiny lr 5e-5 on GPU 1, fold 0, 10 ep) + **preflight flag check** | **convnext 0.851** (gold 0.933, n=7) · b0 0.827 (gold 0.818) | – | COMPLETE, 426 min. **Both beat resnet18 fold 0 (0.809); convnext wins.** convnext best at epoch 4 (then slowly overfits), 42 min/epoch; b0 best at epoch 3, 23.5 min/epoch. Lower lr fixed convnext (v5 at lr 2e-4 was at chance). Weights saved in `models/kaggle_train_v7/` |
| 2026-09-25 | train v6 | **two jobs at once**: GPU 0 efficientnet_b0 (grad ckpt, lr 2e-4) + GPU 1 convnext_tiny (grad ckpt, **lr 5e-5**), fold 0, 10 epochs, abort if < 0.65 after epoch 1 | **failed** (nothing trained) | – | pushed 14 s after the code-dataset upload → Kaggle mounted the *previous* version, whose `train.py` had no `--abort-auc` → every job died on "unrecognized arguments". ~3 min lost |
| 2026-09-24 | relabel v3 (holdout) | Qwen2.5-7B, v2 prompt, **38 untouched gold** reports (label quality, not a model) | labels vs gold: **0.810** (old GPT 0.858, average 0.857) | – | Decides it: new labels worse, averaging no gain → **re-labelling dropped**. 8.4 s/report |
| 2026-09-24 | relabel v2 | Qwen2.5-7B, prompt fix (mild only with a smallness word), 20 tune gold | labels vs gold: 0.840 (old GPT 0.863, average 0.874) | – | Effusion/Contusion/Synovitis up, ACL/MCL down (model reads wrong sentence). Average's 0.874 turned out to be noise |
| 2026-09-24 | relabel v1 | Qwen2.5-7B graded labels, 20 tune gold | labels vs gold: 0.842 after parser fix (0.741 before) | – | Key-name bug (`Medial_Meniscus`) blanked grades; Effusion graded "mild" almost always |
| 2026-09-23 | train-exp v1 | resnet18, fold 0, 10 epochs, trained on **calibrated labels** (val still on labels.csv) | 0.803 (gold 0.852, n=7) | – (not submitted) | COMPLETE, 114 min, ~670 s/epoch. **No gain on val** vs 0.809 — but val labels are the *un*calibrated LLM ones, so this can't show a calibration win; only the LB (radiologist gold) can. MM +0.022, Baker's +0.018, Contusion −0.033, LM −0.021 |
| 2026-09-23 | train v5 | convnext_tiny, folds 0+1 in parallel (one per T4), 12 epochs, batch 4, **gradient checkpointing** | **stopped** (epoch 0: 0.561 / 0.502) | – | ~41 min/epoch; chance-level after 1 epoch (resnet18: 0.737) → cancelled 11:20 via API |
| 2026-09-23 | train-canon v1 | resnet18, fold 0, 10 epochs, CANONICAL orientation + slice-position embedding | 0.807 (gold 0.864, n=7) | – (not submitted) | **no gain** vs baseline fold 0 0.809. LM 0.743 (was 0.740), which-meniscus 0.567 (was 0.594). 963 s/epoch (DP), best at epoch 3 |
| 2026-09-23 | train v4 | convnext_tiny, folds 0–1, 12 epochs, DataParallel 2×T4 | **failed** | – | CUDA OOM at batch 4 and at batch 2 (1 study/GPU); ~70 min lost → gradient checkpointing |
| 2026-09-22 | train v3 → infer v3 | resnet18, folds 0–3, 10 epochs, npz on SSD | **0.812** OOF (gold 0.824) | **0.874** | submission 56468236. COMPLETE, 406 min. Folds: 0.809 / 0.813 / 0.815 / 0.825. Infer v3 ran 20:53, all 4 folds loaded |
| 2026-09-22 | train v2 → infer v2 | resnet18, fold 0, 8 epochs, batch 4, fp16 | 0.808 | 0.852 | 92 min; submission 56455823 |
| 2026-09-22 | train v1 | resnet18, batch 8, fp32 | crashed | – | CUDA out of memory |

Fold-0 per-target validation AUC, weakest first: Lateral Meniscus 0.73, MCL 0.73, Lateral OA 0.79,
ACL 0.79, Contusion 0.81, PF OA 0.81, Baker's 0.82, Effusion 0.83, Medial Meniscus 0.84,
Synovitis 0.84, Medial OA 0.86, Fracture 0.86.

Fold-0 per-target AUC by backbone (train v7, 2026-09-27) — convnext is best or tied on all 12, and
gains most on the weakest targets:

| Target | resnet18 | eff.net-b0 | convnext_tiny |
|---|---|---|---|
| MCL | 0.723 | 0.723 | **0.787** |
| Lateral OA | 0.783 | 0.776 | **0.822** |
| Lateral Meniscus | 0.740 | 0.745 | **0.829** |
| PF OA | 0.815 | 0.824 | **0.834** |
| ACL | 0.806 | 0.837 | **0.841** |
| Synovitis | 0.831 | **0.855** | 0.854 |
| Effusion | 0.842 | 0.851 | **0.856** |
| Medial OA | 0.858 | 0.850 | **0.864** |
| Baker's | 0.790 | 0.850 | **0.864** |
| Contusion | 0.824 | 0.856 | **0.867** |
| Medial Meniscus | 0.847 | 0.870 | **0.891** |
| Fracture | 0.849 | 0.888 | **0.905** |
| **Macro** | 0.809 | 0.827 | **0.851** |

4-fold OOF (all 4,407 studies) per-target AUC, weakest first: Lateral Meniscus 0.73, MCL 0.76,
Lateral OA 0.79, PF OA 0.80, ACL 0.81, Contusion 0.81, Baker's 0.82, Synovitis 0.83, Effusion 0.84,
Fracture 0.85, Medial Meniscus 0.85, Medial OA 0.87. Macro **0.812**, gold-only 0.824 (n=58).
This OOF number is *not* comparable to fold 0's 0.808 in a good way — it is the average model quality
across folds, not the ensemble. The ensemble (averaging the 4 models on the same study) should score
higher; that only shows up on the leaderboard.

4-fold OOF per-target AUC, resnet18 vs convnext_tiny (2026-09-28) — convnext gains everywhere, most
on the weak targets:

| Target | resnet18 | convnext_tiny | gain |
|---|---|---|---|
| Lateral Meniscus | 0.728 | 0.798 | **+0.070** |
| Baker's | 0.823 | 0.874 | +0.051 |
| Contusion | 0.808 | 0.859 | +0.051 |
| MCL | 0.756 | 0.805 | +0.048 |
| Fracture | 0.849 | 0.886 | +0.038 |
| Medial Meniscus | 0.851 | 0.884 | +0.032 |
| PF OA | 0.796 | 0.824 | +0.028 |
| Synovitis | 0.829 | 0.857 | +0.028 |
| ACL | 0.807 | 0.828 | +0.021 |
| Effusion | 0.835 | 0.857 | +0.022 |
| Lateral OA | 0.791 | 0.811 | +0.020 |
| Medial OA | 0.867 | 0.870 | +0.003 |
| **Macro** | **0.812** | **0.846** | **+0.034** |

**Why is the leaderboard (0.852) higher than validation (0.808)?** The leaderboard is graded against
radiologist labels; my validation is graded against noisy LLM labels. Some of my "errors" in
validation are the label being wrong, not the model. Expect the LB to run a few points above val.

---

## 3. Day-by-day

### 2026-09-21 (Day 1) — build everything locally
- Set up `.venv` (Python 3.12, PyTorch with Apple-GPU/MPS), CSV-level EDA, a slice montage to eyeball
  the images.
- Wrote every `src/` module and a smoke test that trains end-to-end on 3 studies.
- Tried to download a 200-study subset with the Kaggle API. Rate-limited so hard that only 3 studies
  ever landed. Left it running overnight.
- **Lesson:** a smoke test on 3 studies caught shape/dtype bugs in minutes; never wait for full data to
  find out the code doesn't run.

### 2026-09-22 (Day 2) — move to Kaggle, first score
- Overnight download had done nothing: the Mac slept, and the progress bar had counted rate-limit
  failures as successes. **Decision:** stop downloading; run everything on Kaggle notebooks where the
  data is already mounted.
- Added `src/paths.py` (paths overridable by env vars) so the same code runs locally and on Kaggle.
- Pushed `src/` + `labels.csv` as a private Kaggle dataset so notebooks can import it.
- Preprocess notebook: v1/v2 failed — Kaggle mounts inputs at `/kaggle/input/competitions/<slug>`
  and `/kaggle/input/datasets/<user>/<name>`, not the paths in the docs. Fix: search for the files.
  v3 processed all 4,407 studies.
- **Train v1 — CUDA out of memory.** Batch of 8 studies = 8 × 3 planes × 32 slices = 768 images of
  256² through resnet18 with gradients stored → >15 GB. Fix: fp16 mixed precision (halves activation
  memory, ~2× faster on a T4) + batch 4. Also fixed a bug where multi-fold runs would overwrite each
  other's `oof.csv`.
- **Train v2:** fold 0, 8 epochs, 92 min, val AUC 0.808, still rising at the last epoch.
  Each epoch 11.5 min — the GPU was mostly waiting for npz files from Kaggle's network-mounted input.
- Built `src/predict.py` + inference notebook. v1 took >20 min on 3 studies: it used `rglob` over
  `/kaggle/input`, which walks all 350k DICOM files. Fix: only glob a few levels deep → v2 ran in 4 min.
- `kaggle competitions submit -k` returns 403 for this competition; submitted via the website button.
- **Public LB 0.852.**
- Pushed train v3: all 4 folds, 10 epochs, npz copied to the machine's local SSD first (with a
  disk-space guard) to fix the loading bottleneck.
- 16:10 check of the v3 log: 610 s/epoch vs 690 s before — the SSD copy bought only ~12%, so the
  network disk was not the main bottleneck. Likely CPU (4 cores decompressing 6 MB npz per study)
  plus GPU compute. Kaggle gave the run **two** T4s and our code uses one → try `DataParallel`
  next; also try saving npz uncompressed to remove the zlib cost.
- Afternoon: wrote this log (`PROJECT_LOG.md`) and a project `CLAUDE.md` so every future session keeps it
  updated automatically.
- **Lessons:** (1) find the bottleneck before optimising — it was disk, not the model; (2) every crash
  today was an environment assumption (mount paths, GPU memory, file counts), not the ML; (3) cheap
  baseline on the leaderboard first, then improve — it calibrates what validation numbers mean.
- **Evening (20:30): train v3 finished** — all 4 folds, 10 epochs each, 406 minutes total.
  Per-fold best val AUC: 0.809 / 0.813 / 0.815 / 0.825; combined OOF macro **0.812** (gold-only 0.824).
  Output has `fold0..3.pt` + `oof_fold0..3.csv`; the CSVs and the run log are saved locally in
  `models/kaggle_resnet18_e10_4fold/` (the `.pt` weights stay in the Kaggle notebook output — the infer
  notebook reads them from there, so they never need to come down to the laptop).
- **20:45 — timing analysis before choosing the next run.** Two findings that changed the plan:
  (1) `predict.py` loads each batch **once** and runs every fold × flip over that same batch, so going
  from 1 model to 4 costs only extra GPU forwards — an ensemble is nearly free at inference time;
  (2) because the SSD copy bought only 12%, the training run is **compute-bound, not data-bound**, so a
  `convnext_tiny` 4-fold run would take ~16–20 h — over Kaggle's 12 h/session limit. Conclusion: make
  the code use both T4s (`DataParallel`) *before* paying for a bigger backbone, or use `efficientnet_b0`.
- **20:50 — infer v3 pushed and COMPLETE (128 s).** No code change; re-pushing re-mounts the *latest*
  train output, so `model_hits` picked up `models/resnet18_e10` and `predict.py` loaded all four
  checkpoints (val_auc 0.809 / 0.813 / 0.815 / 0.825 — matching train v3 exactly, which is how I
  verified it took the right run). Valid 3-row `submission.csv`.
- **20:55 — submitted the 4-fold ensemble** via the website button (submission **56468236**, PENDING
  at end of session; the previous one took 40 min to score). Baseline to beat: 0.852.
- **21:05 — staged but NOT pushed:** `kaggle/train/train_notebook.ipynb` is edited and ready for the
  next run — `BACKBONE="convnext_tiny"`, `FOLDS=[0,1]`, `EPOCHS=12`, batch 4, plus a retry that drops
  to batch 2 if convnext runs out of memory (it holds more activations than resnet18 and batch 4 is
  untested with it). `src/` is unchanged, so the code dataset does **not** need re-pushing.
  One command starts it: `kaggle kernels push -p kaggle/train`.
- **Decision — do NOT launch DataParallel unsupervised.** Untested code in an 8-hour unattended window
  risks crashing at minute two and wasting the night; a backbone swap uses the code path that has
  already run successfully three times. Speed work is worth doing, but while awake to watch epoch 1.
- **Still open at end of session:** (1) submission 56468236 unscored; (2) convnext probe not launched.

### 2026-09-23 (Day 3)
- **Morning check: the 4-fold ensemble scored public LB 0.874** (submission 56468236), up from 0.852
  with one model — **+0.022 for zero extra training**, just averaging four models that were each
  trained on a different 3/4 of the data. Individual models are ~0.81 on validation, so the gain comes
  from their mistakes partly cancelling out. New baseline to beat: **0.874**.
- **DataParallel added to `src/train.py`.** Kaggle gives 2× T4 GPUs but training used one.
  Now, when >1 GPU is visible, the model is wrapped in `torch.nn.DataParallel`: each batch of 4 is
  split 2 + 2, both GPUs run the model, gradients are summed on GPU 0. Same maths as before (same
  batch size), just ~2× the hardware. Two gotchas handled:
  (1) the wrapper renames every weight to `module.xxx`, so checkpoints now save the *unwrapped* model —
  otherwise `predict.py` couldn't load them (checked: saved keys have no `module.` prefix);
  (2) mixed precision is switched on per *thread* and DataParallel runs one thread per GPU — checked
  the PyTorch source (`parallel_apply.py`) and it copies the autocast setting into each thread.
  Also turned on `cudnn.benchmark` (input shape never changes, so let cuDNN pick its fastest kernels).
- **Measured before building: data loading is NOT the bottleneck, so "uncompressed npz" is dropped.**
  One study loads + augments in 16 ms locally (maybe ~50 ms on Kaggle's slower CPUs); 4 workers can
  feed ~80 studies/s, training eats ~5.4/s. Lesson: time the suspected bottleneck before optimising it.
- **06:25 — code dataset re-versioned** (verified by downloading it back: Kaggle's `train.py` has the
  DataParallel lines) and **train v4 pushed**: convnext_tiny, folds 0+1, 12 epochs, batch 4, both GPUs.
  Found `kaggle kernels logs <kernel>` (and `-f` to follow) shows the log *while it runs* — no more
  waiting for the end to see epoch times. Watching epoch 0: target ≈ 610 s (resnet18 on one GPU).
- **06:30 — error analysis on the resnet18 OOF predictions** (`src/error_analysis.py`, new; CPU only).
  **Finding: the model can tell *a* meniscus is torn but not *which* one.**
  - When exactly one meniscus is torn (1,827 studies), `pred_Lateral Meniscus` separates "it's the
    lateral one" at AUC **0.585** — close to a coin flip. Predicted LM and MM correlate 0.44; the labels
    only 0.13. Same pattern for Medial vs Lateral OA.
  - Read the 16 most confident Lateral Meniscus mistakes myself: **the labels were right in all 16**
    (incl. two bucket-handle tears the model scored 0.07/0.08); 5 of 8 false alarms were knees with a
    *medial* meniscus tear. So this is a model problem, not a label problem. (Synovitis and Fracture
    are the opposite: LLM-vs-gold AUC 0.62 / 0.82 and 7/27, 5/18 gold positives the report never
    mentioned — those are label problems.)
  - **Why (hypothesis):** two blind spots in the architecture. (1) Attention-MIL treats the 32 slices
    as an unordered bag, so in the sagittal plane — where medial vs lateral is *which slice* — position
    is thrown away. (2) Left and right knees are mixed, and the random left-right flip augmentation
    mixes them even more, so in coronal/axial "medial" can be either side of the image.
  - **Fix is cheap:** the DICOM `Laterality` tag says L/R (checked 4 local studies; one had it blank,
    but the slice x-coordinate sign also gives it: left knee x>0, right knee x<0). With that plus
    `ImageOrientationPatient`, every volume can be put in a canonical "medial side = fixed direction"
    layout, then add a learned slice-position embedding before the attention pool.
  - Language groups differ (English 0.825 vs Russian 0.747 macro) — but the image model never reads
    the report, so this is most likely *hospital/scanner* differences (language ≈ site), plus label
    noise in some languages.
- **06:50 — convnext (train v4) hit CUDA out-of-memory at batch 4** even split over 2 GPUs (2 scans
  per GPU = 192 slice-images through convnext at once). The retry-at-batch-2 safety net worked, so it's
  training at batch 2 (1 scan per GPU). DataParallel confirmed ("DataParallel over 2 GPUs").
  Caveat for comparing it with resnet18: different batch size too, not only a different backbone.
  Lesson: the `kaggle kernels logs` command without `-f` prints nothing while a run is going — use `-f`.
- **07:00 — built the orientation fix** (all local tests pass):
  - `src/orientation.py` (new): reads one DICOM header per series → left/right knee (tag, or x-position
    fallback) → for each plane, which axis runs left-right and whether to flip it so the **medial side is
    always at the high-index end**. Visual check on 3 local knees (1 left, 2 right): consistent after flip.
  - `dataset.py`: `orient=` switches on canonical mode and turns OFF the random left-right flip
    (it would swap medial and lateral again). `model.py`: optional slice-position embedding (starts at 0).
    `train.py --canonical`; checkpoint stores `canonical` so `predict.py` knows. `predict.py` handles a
    mix of old + canonical models (canonical ones get the flipped view, no mirror TTA) and refuses to run
    canonical models without test orientation. Tested: train-time flip == predict-time flip, exactly.
  - Kaggle: new `kaggle/orient/` CPU notebook (builds `orientation_train.csv`), new `kaggle/train_canon/`
    (separate notebook so it can't overwrite convnext's output), infer notebook computes test orientation.
  - **Experiment = resnet18, fold 0, 10 epochs, CANONICAL=True.** Baseline to beat (resnet18_e10 fold 0):
    Lateral Meniscus 0.740, Medial Meniscus 0.847, Lateral OA 0.783, macro 0.809,
    "which meniscus" AUC 0.594 (n=444). (Not a perfectly clean A/B: it also runs on 2 GPUs, so batch-norm
    sees 2 scans per GPU instead of 4 — small effect expected.)
- **07:00–07:05 — orientation table built on Kaggle** (`rsna-knee-orient`, CPU, <1 min for 4,407 studies).
  Bug on the first run: 19 scanners write the tag as `RIGHT`/`LEFT`, one as `B` → those 20 were left
  unoriented. Fixed (normalise the words; `B` → position rule) and re-ran: **all 4,407 oriented**.
  Surprise: **half the studies (2,217) have no Laterality tag**, so they rely on the x-position rule.
  Where both exist, the rule agrees with the tag **97.5%** of the time; its misses are knees scanned near
  the scanner centre (median |x| 21 mm vs 85 mm overall) → ~55 untagged knees probably flipped wrong.
  Possible later upgrade: detect the fibula (always lateral) in the image for those.
- **07:06 — pushed `rsna-knee-train-canon`** (resnet18 fold 0, 10 epochs, CANONICAL). Kaggle ran it
  **in parallel** with convnext — two GPU notebooks at once is allowed (both count against the weekly quota).
- **07:23 — DataParallel made resnet18 SLOWER: 970 s/epoch on 2×T4 vs 607 s on 1×T4 yesterday.**
  Epoch-0 AUC identical (0.737 vs 0.736), so the maths is fine — only speed is worse. Yesterday I
  *reasoned* "SSD copy gave only 12% → compute-bound → 2 GPUs ≈ 2× faster". The measurement says no.
  Likely causes (not yet proven): DataParallel re-copies the model to GPU 1 and splits/gathers the batch
  on *every* step — for a small network that overhead beats the saved compute; and the Kaggle box has
  only 4 CPU cores shared by 4 data-loader workers + the per-GPU threads.
  **Lesson: a speed-up plan is a hypothesis — benchmark one epoch before relying on it.**
  Decision: let the canonical run finish (still a valid experiment, ~2.7 h instead of ~1.7 h). Wait for
  convnext's epoch time (heavier model → overhead matters less) before choosing. Alternative for 2 GPUs:
  train **two folds at once, one process per GPU** — no per-step overhead.
- **07:37 — convnext (train v4) FAILED: out of memory even at batch 2 = one study per GPU.** One study is
  96 slice-images (3 planes × 32); convnext stores so many activations for the backward pass that one
  study fills a 15 GB T4. ~70 min of GPU session lost, no model.
  **Fix measured locally:** gradient checkpointing (timm `set_grad_checkpointing`) — keep fewer
  activations, recompute them during backward. One convnext study (fp32, Mac): **14.4 GB → 3.5 GB**.
  With fp16 on the T4, batch 4 should now fit on ONE GPU. New flag `train.py --grad-checkpoint`.
- **New 2-GPU strategy in both training notebooks: one fold per GPU, in parallel** (separate processes,
  `CUDA_VISIBLE_DEVICES=0` / `=1`, 2 loader workers each). `train.py` now writes `oof_fold{k}.csv` itself
  (two folds finishing together can't clobber one `oof.csv`) and tags epoch lines with `[fold k]`.
  Not yet used on Kaggle. Next run once the canonical result is in: convnext_tiny + grad-checkpoint
  (+ canonical if it wins), folds 0 and 1 side by side.
- **10:03 — canonical run COMPLETE: the orientation fix did NOT fix medial/lateral confusion.**
  Fold 0, same split as the baseline:

  | | macro | Lat. meniscus | Med. meniscus | MCL | "which meniscus?" (LM score only) | corr(pred LM, pred MM) |
  |---|---|---|---|---|---|---|
  | baseline | 0.809 | 0.740 | 0.847 | 0.723 | 0.594 | 0.52 |
  | canonical | 0.807 | 0.743 | 0.861 | 0.743 | 0.567 | 0.60 |

  Small wins on MM/MCL, but the thing we targeted (telling *which* meniscus is torn) got no better, and
  the two meniscus predictions became *more* correlated. With n≈1,100 val studies, ±0.01 AUC is noise.
  Best epoch was 3 of 10 → the model overfits the noisy labels early.
  Honest read: the hypothesis "the model is confused because left and right knees are mixed" is not
  supported. More likely: at 256 px with one pooled vector per plane, the network can see "a meniscus
  looks torn" but not *where*; or the LLM labels mix up medial/lateral more than the 16-study spot-check showed.
  **Lesson: a clean, targeted experiment that fails is still a result — it rules a cause out.**
  Decision: keep the canonical code (it's harmless and switchable) but don't make it the default.
  Next: push convnext_tiny + grad-checkpoint, one fold per GPU (non-canonical).
- **10:09 — pushed code dataset (grad-checkpoint + per-fold OOF) and train v5** (convnext_tiny, folds 0
  and 1 side by side, one per GPU). Caught before pushing: the notebook still had `GRAD_CHECKPOINT = False`,
  which would have repeated the v4 OOM. **Lesson: re-read the knobs cell before every push.** Also waited
  for the dataset version to show "ready" before pushing the notebook, so it mounts the new code.
- **10:24 — fixed the `lr_scheduler.step() before optimizer.step()` warning** (local only; ships with the
  next code push — the running v5 already has the old code mounted). Why it happened: mixed precision's
  GradScaler starts with a huge scale factor, so the first step or two produce inf gradients; the scaler
  then *silently skips* `opt.step()` and halves the scale. Our code still called `sched.step()` every time,
  so PyTorch complained. Harmless (the LR schedule was just 1–2 steps ahead), but the fix is simple: if the
  scale shrank, the step was skipped → skip the scheduler step too. Tested with a forced inf on step 1.
- **10:35 — LABEL AUDIT (`src/label_audit.py`): LLM labels vs the 58 gold studies.**
  - **137 of 696 labels wrong (19.7%)**: 34 missed findings, **103 false alarms**.
  - Reading the false alarms: mostly the LLM read the report *correctly* ("small joint effusion",
    "low-grade MCL sprain", "subchondral bone edema") but the radiologists labelling the *images* said 0.
    Gold seems to count only clear or significant findings. Biggest: Contusion 17, Effusion 16, MCL 10.
  - **The LLM's confidence already encodes this.** P(gold = 1) by LLM score, pooled over targets:
    "no" 0.09 · "not mentioned" 0.09 · "yes, 0.55–0.75" **0.46 (a coin flip)** · "yes, 0.8–0.85" 0.64 · "yes, 0.9+" 0.83.
  - **Synovitis labels are close to useless**: when the LLM says "no", gold is positive **60%** of the time;
    "not mentioned" → 24% (we train on 0.1). Reports often don't mention synovitis that radiologists see on
    the images, so no report-reader can fully fix this target.
  - **Medial ↔ lateral swaps in labels: ~0** (0 meniscus swaps in 25 one-sided cases, 1 in 14 for OA).
    → Combined with this morning's canonical result: the meniscus confusion is a **model** problem
    (not seeing *where* at 256 px / pooled features), not a label or orientation problem.
  - The 0.5 → 0.1 "not mentioned" mapping is fine overall (true rate 0.09) but too low for Synovitis 0.24,
    Fracture 0.18, Medial Meniscus 0.14.
  - Caveat: n = 58, so each bucket has 5–30 studies; and the gold set is also our evaluation set, so
    anything tuned on it must be judged on the leaderboard, not on gold AUC.
  **Lesson: look at the wrong examples, not just the error count. "103 false alarms" sounded like a bad
  labeller; the examples showed a disagreement about severity thresholds between report and image.**
- **10:40 — built the calibration switch** (local only, not pushed):
  - `python src/labels.py --calibrate` → `data/labels_calibrated.csv`: every LLM score is replaced by
    P(gold = 1) for its target and score bucket, blended with the pooled rate as if we'd seen 5 extra
    studies (each cell has only 1–30 gold studies, so raw rates would be too jumpy). Gold rows, folds and
    masked rows are unchanged (verified). E.g. Effusion "yes, unsure" 0.7 → 0.56, Synovitis "not mentioned"
    0.1 → 0.22, MCL "yes, unsure" → 0.33.
  - `train.py --train-labels labels_calibrated.csv`: trains on the calibrated labels but still **scores
    validation against the original labels.csv**. Otherwise the rounding in `macro_auc` would change the
    answer key (0.46 rounds to 0, 0.7 rounded to 1) and scores couldn't be compared with the baseline.
  - New notebook `kaggle/train_exp/` (slug `rsna-knee-train-exp`): resnet18 fold 0, 10 epochs, identical to
    the baseline except `TRAIN_LABELS`. A new slug so the canonical run's output (mounted by infer) isn't
    overwritten. `push_code_dataset.sh` now bundles `labels_calibrated.csv`.
  - How we'll judge it: fold-0 val AUC vs 0.809 is only a rough guide (the val labels are the noisy
    ones); gold AUC is slightly biased because calibration was fitted on gold. **The leaderboard decides.**
- **10:52 — convnext v5 epoch 0: val AUC 0.561 (fold 0) / 0.502 (fold 1), 2,410–2,522 s per epoch (~41 min).**
  No OOM (gradient checkpointing worked), but resnet18's epoch 0 was 0.737 — 0.50 is chance level, i.e.
  the model is predicting roughly the same thing for every knee (train loss 0.59 = just the base rates).
  At 41 min/epoch the 12 epochs would take ~8.5 h of GPU quota.
  Local check (Mac, fp32): gradients DO reach every convnext stage with checkpointing on, and features
  vary across slices → the wiring is fine. Suspects left: learning rate 2e-4 too high for convnext
  (collapse), or fp16 overflow making the GradScaler skip most steps (only happens on the GPU).
- Also found: `kaggle kernels output <slug>/<version>` returns **nothing** for old versions (tried v2–v4),
  so the resnet18 checkpoints behind LB 0.874 are only reachable through the web UI's version picker. If
  the infer notebook mounts the *latest* train output, a finished v5 would replace them.
  **Lesson: keep the best model's weights somewhere you control (a dataset), not only in a notebook output.**
- **11:05 — decided to stop convnext v5** (asked the user to cancel it in the web UI; the CLI has no cancel
  and the SDK's cancel call needs a session id the API doesn't expose). Code dataset re-pushed (ready 11:04:
  `labels_calibrated.csv`, `--train-labels`, scheduler-warning fix). The calibrated resnet18 experiment
  (`rsna-knee-train-exp`) launches as soon as convnext stops.
  GPU quota API: `timeUsed` ≈ 49,934 s (≈ 13.9 h), `totalTimeAllowed` 21,600 s, refresh 2026-09-26 — the
  allowance figure doesn't match the 30 h/week we assumed, so watch for a refused push.
- **11:20 — stopped convnext from the terminal after all.** The web UI didn't work for me, so we dug into the
  SDK: output-file URLs look like `kaggleusercontent.com/kf/<session id>/...`, which gave the running session's
  id (352029867). Checked it was really v5 (its log had `--grad-checkpoint` and the 2,410 s epoch line), then
  `cancel_kernel_session` → CANCEL_ACKNOWLEDGED. Total convnext cost ≈ 1 h 10 min of GPU, no usable model.
- **Pushed `rsna-knee-train-exp` v1** (resnet18 fold 0, calibrated labels) → RUNNING, so quota wasn't a blocker.
- **Rescued the LB-0.874 weights:** `list_kernel_session_output` with `version_label="v3"` (not "3") lists an
  old version's files → downloaded `resnet18_e10/fold0–3.pt` (43 MB each) to
  `models/kaggle_resnet18_e10_4fold/models/resnet18_e10/`; stored AUCs 0.809/0.813/0.815/0.825 match.
  **Warning:** the infer notebook mounts the *latest* `rsna-knee-train` output, which is now the cancelled
  convnext run (half-trained fold0/1.pt). Don't re-run infer until it reads from a models dataset.
- **14:24 — train-exp v1 (calibrated labels) COMPLETE**: fold 0 val macro AUC **0.803** vs baseline 0.809
  (gold-only 0.852, n=7). Best epoch 9, curve flat from epoch 3 (0.803). Per target vs baseline: Medial Meniscus
  +0.022, Baker's +0.018, ACL +0.011; Contusion −0.033, Lateral Meniscus −0.021, PF OA −0.018, Effusion/Synovitis
  −0.016. Logs + OOF in `models/kaggle_resnet18_cal_e10_fold0/`.
  **Why this isn't a verdict:** validation still scores against the *uncalibrated* LLM labels. A model trained to
  match gold-like rates will naturally disagree a bit more with the LLM labels — so a small drop on val is
  expected even if it's better on radiologist labels. The only fair judge is the leaderboard (gold labels).
  **Lesson: when you change the training targets, your validation labels must be at least as good as the new
  targets, or the metric measures agreement with the old labels, not correctness.**

- **15:40 — Day 3 closed: best models saved to a fixed dataset.** New script `kaggle/push_models_dataset.sh`
  uploads trained weights as the private dataset `divyabasavraj25/rsna-knee-models` (now: `resnet18_e10`
  folds 0–3 + args + OOF, the LB 0.874 models). `kaggle/infer` now reads models from this dataset instead of
  the latest training-notebook output (which held the cancelled convnext half-models).
  Checked locally first (all 4 folds load, sensible predictions), then infer v5 on Kaggle: COMPLETE, all 4
  folds loaded, valid `submission.csv` (3, 13).
  **Bug on the way (infer v4):** "no models/*/fold*.pt found". Kaggle mounted the dataset *directly* at
  `/kaggle/input/rsna-knee-models/resnet18_e10/` — no `models/` folder (the zip upload drops it) and no
  `datasets/<user>/` prefix. The notebook's search started one folder deep. Fix: search from depth 0 and accept
  both layouts. **Lesson: don't assume where Kaggle mounts things — print the input tree (the first cell
  already does) and test the path logic on a fake copy of that tree before re-pushing.**
  Also set up the day-by-day plan (section 4) through the 10-22 deadline.

### 2026-09-24 (Day 4) — re-labelling the reports with an open LLM
- **Where to run it.** First idea was testing the prompt on the Mac with Ollama; user preferred not to run
  anything locally → everything runs on Kaggle, driven from the terminal (Colab kept as a backup; it
  would need clicking through cells by hand). Labelling only needs the report text, so it can run anywhere
  and the result is one small CSV.
- **Quota check** (API): used ~15.9 h, "allowed" 21,600 s = 6 h, resets Sat 09-26 00:00 UTC. The numbers
  contradicted each other — and Kaggle then *accepted* a GPU push, so the 6 h figure is not a hard limit.
  **Lesson: when a number doesn't add up, a cheap real test (one small push) beats arguing about the number.**
- **New notebook `kaggle/relabel/`** (`divyabasavraj25/rsna-knee-relabel`, GPU + internet, self-contained —
  no code dataset, so a prompt change is one push). Qwen2.5-7B-Instruct split over both T4s (fp16).
  Design choices:
  - **Grades, not yes/no**: `not_mentioned / absent / possible / mild / present` + a short quote. The audit
    showed the old labels fail on *mild* findings that radiologists scored 0; with grades, the gold studies
    decide later which grades count as positive, instead of the prompt guessing the threshold.
  - Medial/lateral words in each language spelled out (interno = medial, externo = lateral…).
  - **Tune set vs holdout**: tune the prompt on 20 gold studies, keep the other 38 for one final honest
    check. Tuning and scoring on the same 58 would flatter the prompt (overfitting the prompt).
  - Saves the CSV after every batch, so a crash keeps finished work.
- Dry-ran all cells on the Mac with a *fake model* (canned answers, incl. deliberate garbage) — caught
  nothing, but it's seconds versus a wasted push. **v1 pushed (MODE=tune), running on GPU.**
- **06:44 — v1 COMPLETE** (~5 min for 20 reports; I thought I'd stopped it mid-session — I hadn't, Kaggle
  runs on its own once pushed). Output pulled to `data/relabel_v1/`. First score looked terrible
  (macro 0.741 vs old GPT labels 0.863; Medial Meniscus 0.60).
- **Bug: key-name mismatch, not a bad model.** Qwen sometimes wrote `"Medial_Meniscus"` / `"PF_OA"` instead
  of `"Medial Meniscus"`, and the parser looked names up exactly → those grades silently became blank →
  scored as "not mentioned". 15 of 20 Medial Meniscus grades were blank. Fix: match keys ignoring
  case/spaces/underscores (`key_of` in the notebook; local only, not pushed). Missing grades 9/240 after
  the fix (the rest are free-text grades like "buckethandle tear").
  **Lesson: when a result is surprisingly bad, count the blanks before blaming the model.** `parsed=True`
  hid it — the JSON parsed fine, only the per-finding lookup failed.
- **Corrected tune-set score (20 gold, rough grade→score map):** Qwen macro **0.829** vs old GPT 0.863.
  Better on Synovitis (0.63 vs 0.53) and ACL (0.99 vs 0.97); clearly worse on **Effusion (0.65 vs 0.88)**,
  Contusion, MCL. Next: look at the Effusion misses and tighten the prompt, re-push tune.
- **Effusion diagnosis:** Qwen graded 16/20 effusions "mild", including plain "joint effusion" / "Derrame"
  with no size word, so the grade carried no information. The prompt said present = "moderate, large,
  severe", so an unqualified mention fell to mild. Also invented grades ("large", "high-grade").
- **v2 prompt:** mild only if the report *uses* a smallness word; plainly stated = present; keys and grades
  must be spelled exactly. Parser maps stray grades to the nearest allowed one. New `src/score_relabel.py`
  scores any relabel CSV the same way (re-parses raw answers, so old runs benefit from parser fixes).
- **v2 result (tune 20): macro 0.840 vs v1 0.842 — flat.** Effusion 0.71→0.82, Contusion 0.80→0.89,
  Synovitis 0.63→0.70, but ACL 0.99→0.89, MCL 0.78→0.69. The quotes show why: **the 7B model attributes
  sentences to the wrong finding** (ACL graded from an MCL sentence, MCL graded "present" from "PCL…
  continuity preserved", PF OA from an effusion sentence). That's a model-capacity limit, not a wording one.
- **Two sobering facts:** (1) with only 5–7 positives per finding, one study flipping moves an AUC by
  ~0.07, so v1 vs v2 differences are mostly noise; tuning further on 20 studies would be overfitting the
  prompt. (2) Speed 9.5 s/report → all 4,407 ≈ 11.6 h, too close to Kaggle's 12 h session limit.
- **Cheap win:** averaging the Qwen score with the old GPT label → macro **0.874**, beating both
  (0.840, 0.863). Two labellers make *different* mistakes, so the average cancels some out — same idea as
  a model ensemble. Must confirm on the 38 holdout studies before trusting it.
- **Holdout check (v3 = v2 prompt on the 38 untouched gold studies, 8.4 s/report):**
  Qwen **0.810**, old GPT **0.858**, average **0.857**. The averaging "win" on the tune set was noise — it
  vanished on fresh studies. Qwen only beat the old labels on Synovitis (0.72 vs 0.68) and Lateral OA
  (0.80 vs 0.74), and that is small-sample too.
  **Decision: stop the re-labelling track. Keep the old GPT labels.** The Saturday relabel run (~10 GPU h)
  is cancelled and those hours go to image-model experiments instead (plan table updated).
  **Lesson: this is exactly why we kept a holdout.** On the 20 tune reports the averaged labels looked like
  +0.011; on 38 fresh ones it was −0.001. Without the holdout I'd have spent 10 GPU hours on nothing.
- **Day 4 DONE.** Built: `kaggle/relabel/` (graded open-LLM labelling, tune/holdout modes),
  `src/score_relabel.py`. Result: a clear, cheap "no" — about 20 min of GPU total.

### 2026-09-25 (Day 5) — getting two new backbones ready for the quota reset
- **Smoke tests on the Mac** (3 local studies, 1 epoch, all 4 folds, then `predict.py` loading both runs
  and writing an ensembled submission). convnext_tiny at lr 5e-5 passed first time.
- **efficientnet_b0 ran out of memory on the Mac** (19 GB at batch 4). Measured the training memory for
  one study (32 slices × 3 planes), per backbone:

  | backbone | memory / study | speed vs resnet18 |
  |---|---|---|
  | resnet18 (fits on T4) | 2.6 GB | 1× |
  | efficientnet_b0 | **11.1 GB** | — |
  | efficientnet_b0 + gradient checkpointing | 1.0 GB | ~1.3× |
  | convnext_tiny + gradient checkpointing | 1.8 GB | ~2.8× |

  EfficientNet is *small in parameters* (5 M vs resnet18's 11 M) but *big in activations*: it keeps
  many wide feature maps at high resolution. Parameters ≠ memory. Without this check, tomorrow's run
  would have repeated the convnext v4 OOM crash. **b0 always runs with `--grad-checkpoint`.**
  **Lesson: measure memory per sample on a new architecture before paying for GPU time.**
- **Why a lower LR for convnext:** v5 at lr 2e-4 was at chance (0.56) after epoch 0 while resnet18 was
  at 0.74. ConvNeXt-style networks (LayerNorm, transformer-like training recipe) are usually fine-tuned
  with smaller learning rates; a too-big step can wreck the pretrained features in the first epoch.
  New config: lr 5e-5 (4× lower), everything else the same.
- **New safety switch `train.py --abort-auc X`** (checked after epoch 1, `--abort-epoch`): if val AUC
  is still below X, the fold stops and keeps its best checkpoint. Set to 0.65 on Kaggle. A dud convnext
  run then costs ~1.5 h instead of ~7 h.
- **Plan change: run both experiments at once.** The train notebook now takes a `JOBS` list, one config
  per GPU: GPU 0 = efficientnet_b0 fold 0 (lr 2e-4, 10 epochs), GPU 1 = convnext_tiny fold 0
  (lr 5e-5, 10 epochs). Kaggle charges quota per *session*, not per GPU, so two experiments in
  parallel cost the hours of the longer one (~7 h) instead of both (~9.5 h). Each job still changes one
  thing, and both are compared with resnet18 fold 0 = 0.809. Run folders are named
  `<backbone>_lr<lr>_e<epochs>`.
- Dry-ran the notebook cells on the Mac with a fake `train.py` (records its arguments, writes a
  results file): both jobs get the right flags, and the results cell prints both runs side by side.
- **21:06 IST (15:36 UTC) — pushed early** instead of waiting for the reset: code dataset new version
  (new `train.py`) → waited for "ready" → **train v6 pushed, accepted on GPU, RUNNING.** Most of the
  ~7 h run falls before Saturday's 00:00 UTC reset. b0 should finish in ~2–2.5 h; convnext in ~7 h,
  or ~1.5 h if the abort switch fires.

### 2026-09-26 (Day 6) — the overnight run that never started
- **What broke:** train v6 said COMPLETE, but its log showed both jobs dying in the first minute with
  `train.py: error: unrecognized arguments: --abort-auc 0.65`. The notebook's retry loop then read
  that crash as "out of memory", retried at batch 2, died again, and reported `FAILED even at batch 2`.
  Nothing trained; only ~3 minutes of GPU were used.
- **Why:** the code dataset's copy of `train.py` *does* have `--abort-auc` (downloaded it: same size
  and contents as my local file). The timestamps explain it: dataset version 11 finished uploading at
  15:37:08 UTC and the notebook was pushed at 15:37:22 — **14 seconds later**. Kaggle hadn't finished
  switching "latest version" over, so the notebook mounted version 10 (the old `train.py`). "Status =
  ready" isn't enough; the new version needs a few minutes before notebooks pick it up.
- **Fix:** a **preflight check** in the train notebook. Before any training, it runs `train.py --help`
  and checks that every flag it is about to pass is listed. If one is missing, it stops at once and
  says "mounted train.py is an old version — missing [...]". Tested on the Mac both ways: the current
  `train.py` passes, and a copy with `--abort-auc` removed stops with that message. Also removed a stray
  `outputs` key from the markdown cells (the "Notebook JSON is invalid" warning in the log).
- Code dataset didn't need a new version (nothing in `src/` had changed since v11), so only the notebook
  was re-pushed: **train v7, 05:56 UTC, RUNNING** — SSD copy 1.2 min, preflight ok, efficientnet_b0 on
  GPU 0 and convnext_tiny on GPU 1 both started.
- **Lesson:** when a run fails, read the *first* error, not the summary line. "Failed even at batch 2"
  pointed at memory; the real cause was two lines up. A retry loop that treats *every* failure as OOM
  hides bugs, so check your inputs are what you expect before spending GPU hours.
- **Result (read on Day 7):** v7 completed in 426 min. **convnext_tiny at lr 5e-5 = 0.851** on fold 0,
  efficientnet_b0 = 0.827, both above resnet18's 0.809. Day 6 done.

### 2026-09-27 (Day 7) — convnext wins, launch its other 3 folds
- **Reading v7:** convnext beat resnet18 on every one of the 12 targets. The biggest gains were on the
  two weakest: Lateral Meniscus 0.74 → 0.83 and MCL 0.72 → 0.79. Same backbone, same data as the failed
  v5; the only change was the learning rate (2e-4 → 5e-5). v5 was at chance after one epoch; v7 was at 0.72
  after one epoch and 0.85 by epoch 4.
- **Overfitting after the peak:** convnext's val AUC went 0.717 → 0.797 → 0.825 → 0.834 → **0.851**
  (epoch 4) → 0.849 → 0.841 → … → 0.829, while training loss kept falling (0.59 → 0.37). That's the classic
  sign: after epoch 4 it memorises the training set rather than learning things that carry over.
  `train.py` keeps the best epoch, so the saved model is the epoch-4 one.
- **Planning the 4-fold run around the 12 h limit:** 42 min/epoch × 10 epochs = 7 h per fold. Two GPUs
  in parallel can't fit 3 folds × 7 h into one 12 h Kaggle session. Since the peak came at epoch 4, I
  cut to **6 epochs** (the cosine schedule still finishes its decay, just sooner): GPU 0 runs folds 1
  then 3 (~8.5 h), GPU 1 runs fold 2 (~4.3 h). Fold 0 is kept from v7 (a 10-epoch schedule). Mixing the
  two is fine for an ensemble.
- Saved convnext `fold0.pt` locally (`models/kaggle_train_v7/…/fold0.pt`, 113 MB) before pushing,
  because a new notebook version becomes the "latest output". No code-dataset change was needed
  (`src/` untouched since v11), so only the notebook was pushed: **train v8, 15:44 UTC**. Quota this
  week: ~7 h (v7) + ~9 h (v8) ≈ 16 of 30 h.
- **Lesson:** a "failed" architecture can just be the wrong learning rate. Before dropping a model,
  try a smaller step size. Pretrained transformers-style nets like ConvNeXt get knocked out of their good
  starting weights by steps that suit a ResNet.

### 2026-09-28 (Day 8) — first 4-fold convnext, into a submission
- **Reading v8:** all three folds trained cleanly in one session (552 min): 0.843 / 0.842 / 0.859, each
  peaking at epoch 4 — so cutting to 6 epochs lost nothing. Combined with v7's fold 0 (0.851), the
  4-fold OOF is **0.846 vs resnet18's 0.812**, gold-only 0.877 vs 0.824. Better on all 12 targets;
  Lateral Meniscus (my worst target all along) gained the most, +0.07.
- Pulled logs/OOF with `--file-pattern '.*\.(csv|json|log|txt)$'`, then the three `fold*.pt` (113 MB each)
  with `'.*\.pt$'`. Assembled `models/convnext_tiny_4fold/` = fold 0 (v7) + folds 1–3 (v8).
- **Checked inference before uploading:** `predict.py` rebuilds each model from the backbone name stored
  in the checkpoint, and gradient checkpointing only matters for training, so nothing had to change.
  Ran it locally on 3 preprocessed studies — all 4 checkpoints load, predictions vary sensibly.
- **Models dataset v2** (`kaggle/push_models_dataset.sh update`, 562 MB): resnet18_e10 + convnext_tiny_4fold.
  resnet18 stays in for tomorrow's blend test. Infer notebook got a `RUNS` knob so this submission is
  convnext only (change one thing at a time).
- **Stale-version trap again:** right after upload, `datasets status` said "ready" but
  `datasets files` still listed only the old resnet18 files. So "ready" ≠ "the new version is what
  notebooks will mount". Now I wait until the listing shows the new files before pushing the notebook.

### 2026-09-29 (Day 9) — does blending two backbones help? (yes, a little)
- **Yesterday's submission is missing.** `kaggle competitions submissions` lists only the two resnet18
  submissions (0.852, 0.874). infer v6 ran fine, but its Submit click didn't register, so the convnext
  4-fold LB score is still unknown. Lesson: after submitting, check the submissions list to confirm it's there.
- **Submitted it from the terminal instead of the website:** `kaggle competitions submit -k <notebook> -v 6
  -f submission.csv -m ...` submits a finished notebook version to a code competition. It showed up
  right away as PENDING (submission 56669573), so there's no doubt it registered. No more web-UI clicking.
- **Blend test on out-of-fold predictions, no GPU needed.** Wrote `src/blend_oof.py`: it loads both runs'
  `oof_fold*.csv` (same 4,407 studies, same folds) and scores `w·convnext + (1−w)·resnet18` for
  w = 0…1, two ways: averaging probabilities, and averaging ranks.
- **Result:** best at w = 0.7 (probability average): OOF **0.852 vs 0.846** convnext alone, gold 0.880 vs
  0.877. Small, but it holds on **every fold** (+0.004 to +0.007), which makes it believable. Anything
  from 0.6 to 0.8 scores about the same, so the exact weight doesn't matter. Biggest per-target gains
  were ACL and Medial/Lateral OA (+0.012). Contusion is the one target that dipped (−0.002).
- **Why a weaker model helps:** resnet18 is worse on its own, but its mistakes are different from
  convnext's. When the two disagree, averaging cancels some of each one's errors. When they agree, nothing
  changes. This works only because the resnet18 errors are not simply a copy of convnext's.
- **Rank vs probability averaging:** rank averaging was slightly worse at every weight. The two
  models' probabilities are already on similar scales, and turning them into ranks throws away how
  confident each model is.
- **What inference does today:** `predict.py` weights every fold equally. `RUNS=None` (all 8 folds)
  would therefore be w = 0.5, OOF 0.850, which already beats convnext alone. Getting to w = 0.7 needs a
  small `--weights` option in `predict.py`, which means a code-dataset push (Day 10).

### 2026-10-01 (Days 10 + 11) — convnext scores 0.915; does the blend help on the LB?
Two plan days done in one session (09-30 was skipped).

**Day 10: scores and the weighted blend**
- **convnext 4-fold scored public LB 0.915** (submission 56669573), up from 0.874. The LB gain
  (+0.041) is a bit bigger than the OOF gain (+0.034), so OOF is a fair guide to what the LB will do.
- `src/predict.py --weights`: one weight per `--models` folder. The folds inside a run are averaged
  first, then the runs are mixed with the weights (rescaled to add up to 1). No `--weights` = equal,
  so older notebooks behave the same. Checked on the 3 local studies: the 0.7/0.3 output equals
  0.7 × convnext-alone + 0.3 × resnet18-alone to within 3e-8 (float rounding).
  Lesson on the way: my first check used `test.csv`, whose studies aren't preprocessed locally, so
  every row was the fallback prior and the check passed while proving nothing. A test has to use
  inputs where the two models actually disagree (here up to 0.28).
- Shipped: code dataset pushed 15:40 UTC → waited for "ready" + 5 min → infer v7 pushed 15:45 → log
  checked (8 folds loaded, weights 0.7/0.3) → submitted from the terminal 15:48 as **56754363**.
  Kaggle replied "4 submissions remaining today", so the limit is **5 per day**.
- `kaggle/infer` notebook: the `RUNS` list became `RUN_WEIGHTS = {"convnext_tiny_4fold": 0.7,
  "resnet18_e10": 0.3}`. A dict keeps each weight next to its run's name, so the order can't get mixed up.

**Day 11: per-target error analysis of convnext** (`src/error_analysis.py` gained two sections)
- **Medial vs lateral meniscus mostly fixed by the bigger backbone.** Among 1,827 knees with exactly one
  torn meniscus, how well the LM prediction alone picks the lateral one: resnet18 **0.585** →
  convnext **0.747**. Using LM − MM: 0.803 → 0.902. LM/MM predictions now move together far less
  (correlation 0.44 → 0.26; the labels themselves: 0.13). On Day 3 I blamed this on mixed left/right
  knees and built an orientation fix that didn't help. The real cause was model capacity.
- **Still weakest on the gold set: Lateral Meniscus (gold AUC 0.75, 23 positives)** and Synovitis
  (0.69, but its LLM labels are only 0.62 vs gold, so that one is a label problem). LM is a small
  structure on 256 px images, which supports trying **384 px on Day 13**.
- **Sagittal series:** 257 studies have no fluid-sensitive or fat-sat sagittal series. Their macro
  AUC is lower (0.821 vs 0.847), but their LM AUC isn't (0.811 vs 0.797). So the series type isn't what
  hurts LM.
- **Report language:** Russian (0.788), Croatian (0.796) and Turkish (0.822) are below English (0.857).
  Croatian labels are 38% positive while the model predicts 34%, so either the LLM over-labels those
  reports or that hospital sees sicker knees. Only 4 gold studies, so I can't tell which. Language
  is also a stand-in for hospital/scanner. Logged, low priority.
- Top confident LM mistakes include a gold study whose report says "Lateral meniscus tear", where the
  model says 0.06. That's a real model miss, not a label error.

### 2026-10-02 (Day 12) — the blend doesn't help on the LB; 384 px gets ready for the quota reset
**The blend scored 0.914 on the public LB, vs 0.915 for convnext alone.** On OOF it was +0.006 (all 4
folds up), but on the leaderboard it made no difference. Why: the public LB is a sample of only a few
hundred test studies, so ±0.005 is about its noise level, and a +0.006 OOF gain is too small to show up
there. Decision: **drop the blend, keep convnext alone** as the main submission; the blend can still be
one of the 2 final picks on Day 30 if CV still favours it then. Lesson: a gain smaller than the LB's noise
can't be checked on the LB. Only clearly bigger changes (like resnet → convnext, +0.04) show up there.

**Plan for week 2: 384 px images** (aimed at the Lateral Meniscus, gold AUC 0.75). Three facts set the plan:
1. **Storage.** At 384 px each study's npz is ~2.2× bigger (measured on the 3 local studies: 7–9 MB vs
   3–4 MB) → ~39 GB in total. A Kaggle notebook can save only ~20 GB of output, so one preprocess
   notebook can't hold it all. Fix: run 3 notebooks, each doing every 3rd study (`--shard 0/3`, `1/3`,
   `2/3`, ~13 GB each). The train notebook lists all 3 as inputs and merges them on its SSD (1.2 TB free).
2. **Is 384 real detail or just upscaling?** The raw series are 320–800 px wide (local studies: 320,
   528, 640, 800), so for most studies 384 keeps detail that 256 throws away.
3. **Time and memory.** Measured one convnext training step on the Mac: 384 px takes **2.0×** the time
   of 256 px and 1.45× the memory. So ~90 min/epoch on a T4 (v8: 46) → a 6-epoch fold ≈ 9 h. Plan:
   fold 0 on GPU 0 and fold 1 on GPU 1 in one session, same settings as v8 (convnext lr 5e-5, 6 epochs),
   only the size changes. Compare with 256 px: fold 0 = 0.851, fold 1 = 0.843.

**Built today:**
- `kaggle/preprocess` notebook: `SIZE` and `SHARD` knobs (defaults 256 / "0/1" = old behaviour) and a check
  that the saved images really are `SIZE` px.
- NEW `kaggle/push_preprocess_shards.sh 384 3`: makes `kaggle/preprocess384_s0..s2/` (same notebook,
  knobs changed) and pushes them as 3 CPU notebooks. CPU only, so **no GPU quota used**.
- `src/train.py --max-minutes`: before each new epoch, if (time used + one average epoch) would pass the
  budget, stop and keep the best epoch so far. Why: if Kaggle kills a session at 12 h, **nothing** is saved,
  and a 384 px fold sits close to that limit. Tested on the Mac: it fired after epoch 0 with a tiny budget
  and still saved `fold*.pt` + `oof.csv`.
- `kaggle/train` notebook (not pushed yet, quota resets tomorrow): JOBS = convnext fold 0 / fold 1 at 384,
  `SIZE = 384` checked against the inputs, `MAX_MINUTES = 660`, run name `..._px384`, finds and merges
  any number of `processed/` inputs (copy to SSD, or symlinks if there's no room), inputs switched to the 3
  shard notebooks. Simulated locally with fake `/kaggle/input` folders: both branches (copy, symlink) and
  the preflight flag check pass.
- Pushed: code dataset (12:20 IST, ready 12:22) → 3 preprocess shard notebooks (12:24), all RUNNING.

**Not yet handled:** the infer notebook still preprocesses the test set at 256 px. It needs a SIZE knob
(and two preprocess passes if 256 and 384 models are ever mixed) before Day 17.

### 2026-10-03 (Day 13) — 384 px shards done, train v9 launched
**All 3 preprocess shards COMPLETE.** Each log ends with "1469 / 1469 studies processed, 12.7 GB" → 3 × 1469
= 4407, every training study, ~38 GB total. Each shard was under the 20 GB output cap, as planned, and took
only 34–41 min on CPU (the ETA guess was 0.5–0.8 h).

**How I checked (and a slow way not to):** first I tried `kaggle kernels output ... --file-pattern
'.*\.(log|csv|txt|json)$'`, expecting it to fetch just the log. But each shard also writes a small `.json`
per study, so the pattern matched ~1,500 files per shard, downloading at ~1.6 files/s (~45 min). Even a
`.log`-only pattern took >2 min, because the CLI still has to list every output file before filtering.
**Fix: `kaggle kernels logs <notebook>`** prints the run log directly, with no file listing, and it was
enough to read the study counts. Lesson: for notebooks with thousands of outputs, read the log with
`kernels logs` and only download what you really need.

**Small fix before pushing:** both 384 px jobs use the same run name, so fold 0 and fold 1 land in one
folder (`oof_fold0.csv`, `oof_fold1.csv`). The Results cell globbed `oof*.csv`, so each job would have
reported the *combined* AUC of both folds, twice. Now it reads only `oof_fold{k}.csv` for that job's own folds.

**Pushed train v9** (16:43 UTC, user confirmed): convnext_tiny, 384 px, lr 5e-5, 6 epochs, fold 0 on GPU 0 +
fold 1 on GPU 1. The code dataset was already current (local `train.py` = pushed copy, status ready since
yesterday), so no stale-mount risk this time. It was still RUNNING 12 min in, past the point where v6 died. Kaggle doesn't
return logs while a run is in progress, so the preflight result shows up only once it finishes. Expected
~9–10 h (≈90 min/epoch). If an epoch would end after 660 min, `--max-minutes` stops the fold and keeps
its best epoch.

**Tomorrow (Day 14):** when COMPLETE, fetch only the log + OOF (`--file-pattern '.*\.(log|csv)$'`; the train
notebook has few outputs, so that's fast) and `fold*.pt`. Compare fold 0 vs 0.851 and fold 1 vs 0.843, overall
and on Lateral Meniscus. Decision rule: if both folds gain ≳ +0.005, run folds 2 + 3 at 384 (Days 15–16);
if not, 384 px is dropped and week 3 goes to the 48-slice idea.

---

### 2026-10-04/05 (Days 14 + 15) — 384 px collapsed; suspect batch 2, not the pixels (Day 16: accumulation didn't fix it)
**Result of train v9: nothing learned.** Fold 0 val AUC 0.531, fold 1 0.503 (256 px: 0.851 / 0.843), and
`--abort-auc` stopped both after epoch 1 (196 min, so the safety switch saved ~6 h of quota). Looking at
the OOF file, every knee got *exactly* the same prediction (std < 0.0002): just the base rate of each finding
(ACL 0.26, Fracture 0.11, …). The model had learned "always guess the average" and ignored the images.
That's called **collapse**: it's what a model does when it can't get any signal out of its input.

**Two suspects, checked one at a time:**
1. *The 384 px data is broken* (e.g. shards mixed up so pictures don't match their labels). Test: download
   one study from shard 2 (`kernels output --file-pattern '<UID>\.npz'`), shrink it back to 256 px and compare
   with my local 256 px copy of the same study. Correlation **0.999** on all three planes, same brightness.
   The data is fine.
2. *Batch size.* At 384 px, batch 4 ran out of GPU memory, so the notebook's retry ran **batch 2**. Looking
   back: every convnext run at batch 2 collapsed (v5 on 09-23 at 256 px, AUC 0.50; v9 now), and every
   convnext run at batch 4 learned (v7 fold 0, v8 folds 1–3). The pixel size is not the common factor;
   batch 2 is. (Why exactly batch 2 breaks convnext here I can't fully prove yet. Very noisy updates
   from 2 knees at a time are the likely story. The v10 run tests it.)

**Fix: gradient accumulation.** Run batch 2 (fits in memory), but add up the gradients of 2 batches before
taking one optimizer step. Mathematically that's the same update as batch 4. `train.py --accum N` (written
on Day 14, tested today): on a small test model, batch 4 vs batch 2 × accum 2 gave the same weight update
to 3e-8; a `--smoke` run with accum works end-to-end. The train notebook's OOM retry now goes
(batch 4, accum 1) → (batch 2, accum 2), so the effective batch never changes behind my back. The
preflight check now also requires `--accum` and `--abort-epoch`.

**Cheaper safety switch:** `ABORT_AUC` 0.60 checked after epoch **0** (was 0.65 after epoch 1). Healthy
convnext runs were at ~0.72 after epoch 0, collapsed ones at 0.50–0.53, so 0.60 separates them cleanly
and a dud now costs ~95 min instead of ~3 h.

**Pushed** (user confirmed): code dataset 06:23 UTC (new `train.py` confirmed live 06:24), then waited 5
min and pushed **train v10** (same as v9 + accumulation). Week quota so far: ~3.3 h of ~30.

**Lesson:** an automatic "retry smaller" fallback silently changed an experiment setting. The run looked
like a 384 px experiment but was really a batch-2 experiment. Fallbacks should keep what matters
(here, the effective batch) constant, and the log should shout when they kick in.

**Next (Day 16, 10-06):** check v10 ~1.6 h after start: epoch-0 AUC around 0.7 means the fix worked.
When COMPLETE, compare fold 0 vs 0.851 and fold 1 vs 0.843 (esp. Lateral Meniscus). Meanwhile: add the `SIZE`
knob to the infer notebook. Plan rows 15–17 slip by one day.

---

### 2026-10-07/08 (Days 17 + 18) — the control collapsed, so it's luck, not batch size

(No session on 10-07; v11 had finished by then, so I read it on 10-08.)

**Result of train v11 (the diagnostic), and it went the opposite way from both guesses:**

| GPU | Setup (256 px, fold 0, epoch 0) | val AUC | prediction spread |
|---|---|---|---|
| 0 (test) | batch 2 × accum 2 | **0.722** (gold 0.724) | 0.11 |
| 1 (control) | batch 4, **exactly v7** (v7 got 0.717 here on 09-27) | **0.590** (gold 0.48), aborted | 0.0007 |

"Prediction spread" is how much the predictions differ from knee to knee. 0.0007 means every knee got
the same answer, which is the same collapse as v9/v10.

**What this tells me.** The batch-2 run learned, and a run identical to one that learned on 09-27
collapsed. So the collapse **isn't caused by batch size**, and probably not by 384 px either. The same
settings sometimes work and sometimes don't. The tally:

| When | convnext runs | collapsed |
|---|---|---|
| 09-27/28 (v7, v8) | 4 (all 256 px, batch 4) | 0 |
| 10-03 → 10-06 (v9, v10, v11) | 6 (4 at 384 px, 2 at 256 px) | 5 |

Two explanations fit, and I can't tell them apart yet:
1. **Bad luck in the first steps.** Early in training (fp16, warmup), the model can fall into "predict the
   base rate for everyone" and never get out. Whether it does depends on the random start (new-layer
   weights, data order, augmentation).
2. **Kaggle changed something** (PyTorch/timm version) after 09-28 and made that much more likely. The
   logs didn't record versions, so I can't check.

**What I built (Day 18):**
- `train.py --seed` (was fixed at 42). An abort now exits with **code 3**, so the notebook can tell
  "collapsed" apart from "crashed / out of memory".
- `train.py` logging: torch/timm/CUDA versions + GPU at start; after each training epoch,
  `fp16: N/M optimizer steps skipped, final loss scale S` (if fp16 overflow is the cause, this shows lots
  of skipped steps); `spread` on every epoch line.
- Train notebook → **train v12, pushed 05:24 UTC 10-08 (user said yes), RUNNING**: convnext 384 px, fold 0 on GPU 0, fold 1 on GPU 1,
  batch 2 × accum 2. If a fold collapses, it reruns with the next seed in `SEEDS = [42, 1, 2]`. The 660-min
  budget covers the whole job, retries included (each retry is told only the minutes left).
  `kernel_sources` points at the 3 384-px shards again.
- Checked locally: smoke run OK with the new log lines, `--abort-auc 0.99` exits with code 3, and the
  notebook's retry loop, run against a fake train.py, moves to the next seed and gives up cleanly when
  every seed collapses.

**Why spend the quota on 384 px again:** v11 removed the reason I had paused it. The week's quota
(~6 h used of ~30) resets on 10-10 and unused hours don't carry over. A collapse at 384 px costs ~100 min,
then the retry starts. If folds 0/1 beat 0.851/0.843 (especially Lateral Meniscus), folds 2+3 go after
the reset.

**Lesson:** the control run was the most useful part of the experiment. Without it I'd have read
"batch 2 × accum 2 learned" as "384 px is the problem" and dropped a good idea. When a failure is
intermittent, one success or one failure proves little. Count across runs, and plan for retries.

---

### 2026-10-08 (Day 19, started a day early) — inference ready for 384 px models

train v12 was still running (Kaggle shows no logs for a running notebook; results come when it ends,
~16:30 UTC). So I did the prep that Day 19 needs either way.

**The problem:** the infer notebook preprocessed the test set only at 256 px. A 384 px model fed 256 px
images would still run (a CNN accepts any size) and give quietly worse predictions. No error, just a
lower score.

**What I changed in `kaggle/infer/infer_notebook.ipynb`:**
- `RUN_WEIGHTS` moved up to the preprocessing cell, so a misspelled run name fails in seconds instead of
  after the DICOM preprocessing.
- Each run's image size is read from its own checkpoint (`train.py` saves `size` since 10-08; older
  checkpoints don't, and they were all 256 px).
- The test set is preprocessed **once per distinct size** into `processed_test_256/`, `processed_test_384/`,
  and each run is passed its own folder (`predict.py --processed`, which already existed).
- Orientation is read from the 256 folder's `.json` files (which series was chosen doesn't depend on size).

**Checked locally** with a fake Kaggle layout (2 training studies posing as test, the real convnext
4-fold run plus a fake "384 px" run = one convnext fold re-saved with `size=384`): both sizes preprocessed
(32×256×256 and 32×384×384), each run read its own folder, the 0.6/0.4 blend wrote a valid file, and
`predict.py` refuses to run a 384 px checkpoint on 256 px volumes. Not pushed (nothing to submit yet).

**Catch:** the `train.py` change that stores `size` in checkpoints, and `predict.py --processed`, were
made locally *after* the code dataset was pushed for v12. So **v12's 384 px checkpoints won't know their
size**, and "no size ⇒ 256" would have quietly fed them 256 px test images. Fix: when a checkpoint has no
`size`, the notebook reads it from a `px<N>` tag in the run folder name (`convnext_tiny_lr5e-05_e6_px384`
→ 384), else 256. Tested on all three cases. `train.py --smoke` passes and the checkpoint has `size 256`.
**Before the next infer push:** push the code dataset (new `predict.py`), and keep `px384` in the folder
name of any 384 px run in the models dataset.

**Lesson:** a safety check only protects files written *after* it existed. Old files need their own
fallback, or they skip the check without telling you.

**Day 20 prep (same session): one knob to launch either branch.** Day 20 needs the 10-10 quota reset
and v12's answer, so it can't run today. But both possible runs are now ready in the train notebook:
- `PLAN = "384_folds23"` (if v12 beats 0.851 / 0.843): convnext 384 px folds 2 and 3, the exact v12
  recipe, written to v12's own run folder (`convnext_tiny_lr5e-05_e6_px384`), so the 4 folds form one run.
- `PLAN = "b0_256"` (if it doesn't): **efficientnet_b0** at 256 px, all 4 folds (two per GPU), lr 2e-4,
  **5 epochs**. Why b0: it's the only other backbone already proven on this data (fold 0 0.827 in v7,
  epoch 0 already 0.78, so the 0.60 collapse switch won't trip it), it peaked at epoch 3, and at ~24
  min/epoch the 4 folds take ~4 h, so a second seed or retries still fit in the quota.
- `kernel_sources` now attaches **all four** preprocess outputs (256 px + three 384 px shards). The notebook
  checks each one's image size and uses only those matching the plan. Switching plans no longer means
  editing `kernel-metadata.json`.
- Checked locally with a fake `/kaggle/input` holding one 256 and one 384 output: each plan copies only its
  own size to the SSD folder, run names are right, and the flag preflight passes against the local
  `train.py`. Backup of the v12 notebook in the session scratchpad.

To launch on 10-10: set `PLAN`, push the code dataset first (it's stale, see above), wait ~5 min, push
the notebook (ask first).

**Update:** launching tonight instead of 10-10, right after v12 ends, so the ~13 h of this week's quota that
expire on 10-10 aren't wasted (user said go). **Code dataset pushed 10:55 UTC and checked live** (downloaded
files match the local `predict.py` / `train.py`).

---

### 2026-10-09 (Day 19) — v12 vanished; efficientnet_b0 launched instead

**What happened:** train v12 (convnext 384 px folds 0+1, pushed 10-08) ended with status **ERROR**, an
**empty log** (`[]`), and **no output files** at all. No AUC, no checkpoints, no error message. A crash
inside `train.py` would have left a log with a traceback. Nothing at all is what you get when Kaggle
kills the session at its 12-hour limit and throws away everything.

**Why it probably ran out of time:** the notebook's `MAX_MINUTES = 660` budget was meant to stop training
an hour before the 12 h (720 min) kill. But the clock (`t0`) started in the *training* cell, after the
~39 GB copy of the 384 px data to the local SSD. So the copy and setup came on top of the 660 minutes.
At 384 px an epoch is ~90 min, and if one fold collapsed and was retried with a new seed, the session
easily reached 12 h. I can't prove it, because the log is gone. But it's the only explanation that
fits "ERROR + empty log + no files".

**Fix (`kaggle/train/train_notebook.ipynb`):** `SESSION_T0 = time.time()` at the very top of the knobs
cell, and the budget handed to each `train.py` try is now `MAX_MINUTES − (time since SESSION_T0)`, so the
copy counts. The training cell's own `t0` is now only used for printing timings.

**Decision:** with no 384 px answer, the `b0_256` plan (prepared 10-08) was the useful thing to run on the
quota that expires at the 10-10 reset. We need a second backbone for the Day 23 ensemble either way.
**train v13 pushed 00:57 UTC 10-09** (user chose it): efficientnet_b0, 256 px, all 4 folds, 5 epochs,
~4 h. The code dataset didn't need a re-push (the 10-08 10:55 UTC version already has the latest
`train.py`/`predict.py`). 384 px gets one more try after the reset, with the fixed budget.

**Lesson:** a time limit only protects you if the clock starts when the *session* starts. My "stop
before the 12 h kill" guard was there, but it measured from the wrong moment. Also: an empty log with
status ERROR means the session was killed from outside, not that the code crashed.

### 2026-10-22 (after the competition) — a 3D viewer for the portfolio

Built an interactive 3D page of three training knees (two with radiologist gold labels, one with an
LLM report label): https://claude.ai/artifact/KGGomEccMEVcSFanQMny7D (private until I share it).
- It shows the **exact model input** (32 × 256 × 256 npz per plane), not the raw DICOM, so it explains
  what the network actually sees.
- Each slice sits at its **true position in the scanner**. From the DICOM headers: ImagePositionPatient
  (top-left corner), ImageOrientationPatient (row and column directions), PixelSpacing × Rows/Cols
  (field of view). The corners are resampled to 32 slices with the same linear interpolation
  `resize_volume` uses. So the sagittal, coronal and axial series line up as one knee (their centres
  land within ~15 mm of each other).
- Volume mode: all 96 slices drawn as see-through planes with additive blending, where brightness above a
  threshold sets opacity. Fat-suppressed PD makes fluid brightest, so effusions glow. Slice stack mode:
  the frames plus one opaque slice per plane, with a "spread" slider that fans the stack apart.
- The side panel shows convnext_tiny_4fold **out-of-fold** probabilities against the label for each knee,
  plus the preprocessing pipeline with that study's real raw shapes and series names.
- Build script (scratchpad, not in the repo): writes 8 × 4 JPEG atlases per plane + geometry JSON.

- **Network view (added the same day):** the page also draws the model as a 3D CNN diagram, using the
  real forward pass. For each knee I loaded the fold model that held it out, then used forward hooks to
  record the 4 ConvNeXt stage outputs and the softmax attention weights. The probabilities matched the
  saved OOF csv exactly, which proves the replay is faithful. One lane per plane: 32-slice stack (each
  slice lit by its attention) → 2.5D input (k−1, k, k+1) → stage 1–4 feature maps (8 most active
  channels of the top-attention slice; 96×64² → 768×8²) → 32 attention bars → 768-d vector → concat
  2304 → 12 outputs.
- What it showed: attention piles onto the middle slices (the joint line). The outer slices usually get under 1% each.

**Lesson:** LPS patient coordinates (x = Left, y = Posterior, z = Superior) map to a y-up 3D scene as
(x, z, −y). That's a proper rotation, so left and right don't get mirrored.

### 2026-10-20 (Day 30) — two seeds win the public LB

**infer v10 (two convnext seeds, 0.5 / 0.5) scored LB 0.916**, the best so far (convnext alone 0.915,
3-run blend with b0 0.914). So the final two picks are:

1. **v10, sub 57397495**: best LB (0.916), OOF 0.856.
2. **v9, sub 57389497**: best CV (OOF 0.861), LB 0.914.

They hedge each other: if the private LB agrees with the public one, v10 holds up; if it agrees with
our own cross-validation, v9 does. (Kaggle scores the final ranking on the private LB, which we can't see.)

**Lesson:** b0 raised OOF every time (+0.005 to +0.011) but never raised the public LB. Either the public
test set is too small to show it (noise ±0.005), or b0 really helps less on new hospitals/scanners. Two seeds
of the same strong model is the low-risk choice.

**Left to do:** select both on the Kaggle website (Submissions → tick "Select" on the two rows) before the
deadline 10-22. Nothing else trains or submits.

*Check later on 10-20:* the submissions list also shows **57424355** (05:45 UTC 10-20, no description,
LB 0.916). It's most likely a re-submit of v10 from the website. Final picks stay the same. The CLI
can't show which rows are ticked "Select", so that still has to be checked on the website.
Later the same day another website submit (57429306, a v10 rerun, pending) came in. Lesson: **Submit** reruns
the notebook on the hidden test set. **Select** is the separate checkbox that picks the 2 finals.
**User selected v10 (57397495) + v9 (57389497) on the website on 10-20. Competition work DONE.**

*Also 10-20:* put the project on GitHub (private until the 10-22 deadline, then public):
github.com/divyabasavraj/rsna-knee-mri-abnormality-detection. Added a README (approach, results,
what didn't work), requirements, MIT license, `.gitignore`. Left out: competition data, labels,
model weights and the sample MRI image (Kaggle rules forbid redistributing competition data).
This log moved from `PROJECT_LOG.md` to `docs/JOURNAL.md`, and the pipeline scripts moved to `scripts/`.

---

### 2026-10-19 (Days 27–30 in one session) — the second seed pays off on OOF; two submissions

**v15 finished** (575 min): convnext 256 px, new seed. Folds 0.845 / 0.853 / 0.845 / 0.835, OOF **0.843**,
the same quality as the first convnext (0.846). Two folds collapsed first and the auto-retry saved them
(fold 1: seed 8; fold 3: seeds 7 and 8 failed, 9 worked). I checked that the saved weights are the good retries:
each checkpoint stores its own val AUC.

**Blends on OOF:** two convnext seeds averaged = **0.856** (every target up; Lateral Meniscus +0.022).
Both seeds + b0 = **0.861**, with weights 0.35 / 0.35 / 0.30. The grid was flat at the top, so I used round
weights instead of the exact best cell.

**Pushed (user approved):** models dataset v4 (adds `convnext_tiny_s7_4fold`), infer v9 = the 3-run
blend → **submitted**, infer v10 = two seeds only → pushed, to be submitted when done. Running both answers
a question from Day 23: on the LB, does b0 help or not? (Last time the b0 blend scored 0.912 vs 0.915.)

**Small snag:** the local test DICOMs are gone (only `train_series/` is left after the move), so the local
check of the 3-run inference ran on 3 *training* studies instead. It's the same code path, so it's a fair check.

**Later the same day:** infer v9 scored **LB 0.914** (best CV, OOF 0.861; best LB is still convnext alone 0.915, a 0.001 gap = noise).
infer v10 submitted 13:17 UTC (sub 57397495), score pending. User chose to finish Days 30–32 today.

**Next (Days 30–32):** submit v10, record its LB. Final 2 picks (Kaggle website → Submissions → "Select"): the best
LB and the best CV (v9, OOF 0.861). Unless one of the new ones beats it, best LB = convnext alone 0.915.

---

### 2026-10-17 (Days 24–27) — catch-up: quota reset, venv repaired, decision still open

**No training or submissions between 10-13 and 10-17.** The Day 24 decision (early collapse check +
384 px, or an extra 256 px seed) was never made, so the **19 h of last week's GPU quota expired unused**.
The weekly reset came today: `kaggle quota` shows **30.00 h free, next refresh 10-24**, after the 10-22
deadline. So this is the last GPU budget of the competition.

**Kaggle state (checked today):** train and infer notebooks both COMPLETE and idle. Submissions are
unchanged: best LB is still **0.915** (convnext alone), and the blend scored 0.912.

**What broke: the project folder moved** (`~/Desktop/RSNA competetion ` → `~/Desktop/ALL PROJECTS /RSNA
competetion `), and `kaggle` stopped working: *"…/Desktop/RSNA competetion /.venv/bin/python: No such
file or directory"*. **Why:** when a venv installs a command-line tool such as `kaggle`, it writes a small
launcher script whose first line is the **absolute path** to the venv's Python. Move the folder and every
launcher points at a path that no longer exists. The Python itself was fine (it's a link to uv's shared
copy). **Fix:** rewrote the old path to the new one in the 33 launcher files in `.venv/bin/`. Nothing in
`src/` or `kaggle/` had the old path. `kaggle --version` and `kernel_status.sh` work again. Claude's
memory files were also stored under the old path, so they were copied to the new project's memory
folder.

**Lesson:** a venv isn't portable. It stores absolute paths. After moving a project, either fix the
paths or rebuild the venv (`uv venv` + reinstall). A lost week of quota is a planning lesson too:
a decision marked "user's call" blocks everything after it, so when the deadline is close, give it a
default ("if no answer by X, do option b").

**Decision (Day 24, made today): option (b), drop 384 px.** 384 px collapsed in 9 of 10 tries at ~105 min
per epoch. Three more folds won't reliably fit in 5 days, and a model that exists for only 1 of 4
folds can't be used for test predictions. Instead: **train v15 = convnext 256 px again with a different
seed** (7), all 4 folds, 5 epochs, pushed 06:43 UTC.

*Why a second seed helps:* the same recipe with a different random start ends up at a slightly different
solution. Its mistakes overlap with the first model's but don't match them, so averaging the two cancels
some errors. It's the cheapest kind of ensemble: no new code, and a recipe that's known to work at
256 px. The gain is usually smaller than from a different backbone (b0 gave +0.011), because two
convnexts are more alike.

*Why 5 epochs, not 6:* v8's folds peaked at epoch 4 (fold 1: 0.8432 at epoch 4, 0.8430 at epoch 5).
The saved ~50 min per GPU is room for one collapse retry inside the 11 h budget.

**Days left:** 6 counting today (Sat 10-17 → Thu 10-22), but only ~3 short working sessions:

| When | Work |
|---|---|
| 10-17 night / 10-18 | Read v15. If averaging it with convnext scores higher on OOF, submit that average |
| 10-18/19 | Optional: one more run with the ~21 h of GPU left, only if v15 shows it's worth it |
| Tue 10-20 | Pick the 2 final submissions (best LB + best CV) |
| Wed 10-21 | Check both run cleanly |
| Thu 10-22 | Deadline, confirm the selection |

v15 is likely the last big training run. After it, the work is choosing and submitting.

---

### 2026-10-12 (Day 23) — 384 px finally learns on one fold; the blend scores 0.912

**infer v8 (blend convnext 0.6 + b0 0.4): LB 0.912.** convnext alone scored 0.915. This is the second
time an OOF gain didn't show on the public LB (resnet18 blend: OOF +0.006, LB −0.001; b0 blend: OOF +0.011,
LB −0.003). Both LB drops are within the ±0.005 noise of a public LB scored on a few hundred studies. So
the LB says "no proof", not "worse". The OOF evidence covers 4,407 studies; the public LB covers a small
slice of the test set. **Plan for Day 30:** submit one of each, the best LB (convnext alone) and the best
CV (the blend). That way one bad guess about the private LB can't sink both.

**train v14 (convnext 384 px folds 0+1): COMPLETE in 651 min.** The 12 h-kill fix worked: the run
finished with logs and files saved.
- **Fold 0** collapsed with seeds 42 and 1, then learned with seed 2: 0.745 → 0.824 → 0.846 → **0.855**
  after 4 epochs. The time budget stopped it there while it was still improving. 256 px fold 0 was 0.851,
  and it peaked at epoch 4.
- **Fold 1** collapsed with all three seeds (0.506, 0.504, 0.519). No 384 model for fold 1.
- Each epoch at 384 px takes ~105 min (256 px: ~42 min). A collapsed try burns a full epoch before
  the abort switch fires.

**Per-target, fold 0, 256 vs 384 px:** 384 helps the small structures, as hoped: Synovitis +0.022,
**Lateral Meniscus +0.018** (0.829 → 0.846), Medial Meniscus +0.013, Lateral OA +0.013. It hurts PF OA
(−0.023) and Contusion (−0.019). Averaging the 256 and 384 models gives **0.864** (+0.013), and their
predictions correlate 0.87 (a more different partner than b0 was).

**The collapse count at 384 px is now 9 of 10 tries** (v9 2/2, v10 2/2, v14 5/6). At 256 px convnext it was 0 of 4
in September and 1 of 2 in the 10-06 test (v11). Seeds don't fix it. Folds 2+3 at 384 would need ~4 good epochs
each (~7 h per fold) plus several collapsed tries at ~1.75 h each. 19 h of quota are left this week, so
that doesn't fit.

**Saved:** fold 0's 384 px weights (`fold0.pt`, `size` 384) are downloaded to
`models/kaggle_train_v14/models/convnext_tiny_lr5e-05_e6_px384/`. The next train push overwrites the
notebook output (the Day 3 lesson).

**Nothing pushed today.** Quota: 10.96 h used, **19.04 h left** until the 10-17 reset (`kaggle quota`).

**Lesson:** when a run fails 9 times out of 10, don't keep rerunning it. Make each failure cheap to
detect, or find the cause. The abort check runs once per epoch, and at 384 px that's 105 min. A
check after ~200 steps (prediction spread near 0 means collapse) would cut the cost of a failed try
from 1.75 h to ~25 min.

---

### 2026-10-11 (Days 20–22) — efficientnet_b0 is the partner convnext needed

**What v13 showed:** efficientnet_b0 at 256 px trained cleanly on all 4 folds (0.833 / 0.837 / 0.827 /
0.840, 4-fold OOF **0.831**). No collapse, no OOM, 243 min. On its own it's weaker than convnext (0.846).

**The blend test (`src/blend_oof.py`):** 0.6 × convnext + 0.4 × b0 gives OOF **0.857** (gold 0.884). That's
+0.011, and it's up on every fold (+0.008 to +0.011) and every one of the 12 targets. ACL gained most
(+0.025), Lateral Meniscus +0.012. Plain probability averaging beat rank averaging again.
Compare the resnet18 blend from Day 9: +0.006 on OOF, then −0.001 on the LB. This gain is about twice as
big. b0 and resnet18 are both weaker than convnext, so b0 must be making *different* mistakes, not
just being better. On the 3 local studies the two models' predictions correlate at 0.94: close, but not
the same.

**Small fix:** `blend_oof.py` crashed when given a relative path (`--b models/...`); it now resolves paths
first.

**Checks before uploading:** `predict.py` with both runs on 3 locally preprocessed studies. b0 loads fine at
inference (gradient checkpointing only matters in training), and the blend equals exactly
0.6·convnext + 0.4·b0 (max difference 6e-8). The local "test" studies were never downloaded, so this used
train studies; that's fine for a "does it run and weight correctly" check.

**Pushed (user confirmed all three):**
1. **train v14** at 06:04 UTC: convnext 384 px folds 0+1, v12's recipe (`PLAN = "384_folds01"`). The
   12 h-kill fix from Day 19 is in, so this is a fair second try at the 384 px question.
2. **models dataset v3** at 06:05 UTC: resnet18 + convnext + `efficientnet_b0_4fold`.
3. **infer v8** with `RUN_WEIGHTS = {convnext_tiny_4fold: 0.6, efficientnet_b0_4fold: 0.4}`, then submit.

The code dataset didn't need a re-push (the 10-08 version already has the current `train.py`/`predict.py`).

**Lesson:** a second model helps an ensemble when its mistakes differ from the first one's, even if it's
weaker alone. One way to check: compare the blend gain on each fold. A gain on all 4 folds and all
12 targets is much more convincing than one lucky fold.

---

### 2026-10-06 (Day 16) — accumulation didn't save 384 px

**Result of train v10: collapsed again.** Fold 0 val AUC 0.549, fold 1 0.507 after epoch 0, so the new
abort switch (0.60 after epoch 0) stopped both after ~101 min. That cost ~1.7 h of quota where v9 cost 3.3 h,
so the cheaper switch paid off. Batch 4 ran out of memory again, so the run used batch 2 × accum 2.
For comparison, every healthy 256 px convnext run (v7, v8) was at 0.71–0.78 after epoch 0.

**What this tells me.** Yesterday's story was "batch 2 = updates too noisy → collapse". Gradient
accumulation gives the *same averaged gradient* as batch 4, and it still collapsed. So noisy updates
alone aren't the explanation. (There's no BatchNorm in the model, which is the usual way batch size can
matter beyond noise. ConvNeXt uses LayerNorm.) What's left:
1. **Something specific to 384 px.** The likeliest is fp16 (mixed precision) going unstable on the bigger
   feature maps. Values overflow, the GradScaler keeps skipping steps or the features die, and only the
   output bias learns the base rates. That matches "every knee gets the same prediction".
2. **Something about running at batch 2 at all.** v5 (256 px, batch 2) also collapsed, but it had a higher
   learning rate too, so it doesn't settle this.

I can't tell these apart from the logs. A cheap test does it: **convnext 256 px, batch 2 × accum 2,
fold 0, 1 epoch (~45 min)**. If it reaches ~0.72 like v7, batch 2 is fine and 384 px itself is the
problem. If it collapses, batch 2 is the problem, and that also rules out 48 slices (same memory squeeze).

**Decision:** stop spending full sessions on 384 px. Two runs (~5 h of quota) produced nothing. The model
we have (LB 0.915) is good, and 16 days are left. Run the 45-min test above. Only come back to 384 px if
it points to a fix that is clearly fp16-only (e.g. keeping the norm layers in fp32).

**Also today:** the infer notebook's `RUN_WEIGHTS` was still the dropped 0.7/0.3 blend. It is now
`{"convnext_tiny_4fold": 1.0}` (the LB-0.915 setup), so the next submission doesn't silently use the blend.
Not pushed.

**Lesson:** a fix that makes the math identical (batch 4 vs batch 2 × accum 2) but doesn't fix the
symptom tells you the cause is somewhere else. Write down that the hypothesis was wrong, not just that
the run failed.

**Pulled forward the same day (user said yes): train v11** = the diagnostic, pushed 06:04 UTC. Both GPUs are
used at no extra quota: GPU 0 runs the test (256 px, batch 2 × accum 2) and GPU 1 runs a **control**
(256 px, batch 4, exactly v7's setup). The control matters because v9/v10 ran a week after v7/v8, and if
Kaggle updated a library in between, the control collapses too and the batch-size question is moot. Jobs
can now fix their own batch in the notebook (`batch=`/`accum=` keys, no OOM retry); the 384 px notebook
is backed up in the session scratchpad and `kernel_sources` points back at the 256 px `rsna-knee-preprocess`.

**Next (Day 17, 10-07):** read v11. Then either (a) try fp32 norm layers at 384 px, or (b) drop 384 and spend the 10-10 quota
reset on a second backbone / more data ideas. Week quota so far: ~5 h of ~30.

---

## 4. Plan — day by day to the deadline (set 2026-09-23)

Rules: one experiment at a time, change one thing per run. Kaggle GPU quota (~30 h/week) resets on
**09-26, 10-03, 10-10, 10-17**, so GPU-heavy days sit right after a reset and prep days sit before it.
Every day also includes ~15 min of interview practice (explain one part of the pipeline out loud).
At the end of each day Claude reports: what got done, the scores, and what's next.

Earlier (Days 1–3): pipeline built, 4-fold resnet18 ensemble **LB 0.874**, DataParallel, error analysis,
label audit (~20% LLM labels wrong), calibrated-label test (inconclusive), convnext v5 stopped.

| Day | Date | Work | Done when |
|---|---|---|---|
| 3 ✅ | Wed 09-23 | ~~Build private dataset `rsna-knee-models` (rescued resnet18 4-fold weights); point `kaggle/infer` at it~~ DONE | Infer runs from the models dataset on the 3 local test studies |
| 4 ✅ | Thu 09-24 | ~~Re-labelling notebook, tune on 20 gold + holdout check on 38~~ DONE — Qwen-7B labels worse than old GPT labels (holdout 0.810 vs 0.858) → **re-labelling dropped** | — |
| 5 ✅ | Fri 09-25 | ~~Prepare `efficientnet_b0` + lower-LR `convnext_tiny` configs, smoke-tested~~ DONE — b0 needs grad checkpointing (11 GB/study without); notebook runs one job per GPU; `--abort-auc` safety switch | — |
| 6 ✅ | Sat 09-26 | **Quota reset** → push code dataset + train notebook: `efficientnet_b0` fold 0 (GPU 0) **and** lr-5e-5 `convnext_tiny` fold 0 (GPU 1) in one session (~7 h). v6 (Fri night) mounted stale code → nothing trained; preflight check added, **v7 running since 05:56 UTC** | DONE: convnext **0.851**, b0 0.827 (vs 0.809) |
| 7 ✅ | Sun 09-27 | ~~Winner: all 4 folds of it~~ DONE — convnext won; folds 1–3 at 6 epochs (train v8, ~8.7 h, pushed 15:44 UTC) | Training running |
| 8 ✅ | Mon 09-28 | (v8 OOF: convnext 4-fold **0.846** vs resnet18 0.812; models dataset v2 pushed) Read v8 CV; build models dataset v2 (convnext fold0 from v7 + folds 1–3 from v8); point infer at it (convnext + grad-ckpt off at inference); submit | ~~LB score recorded~~ infer v6 ran, but the submission never registered → moved to Day 10 |
| 9 ✅ | Tue 09-29 | ~~Ensemble test on OOF~~ DONE — blend 0.7·convnext + 0.3·resnet18 = **0.852** vs 0.846 alone, up on all 4 folds (`src/blend_oof.py`) | — |
| 10 ✅ | Wed 09-30 → done Thu 10-01 | (1) ~~Submit infer v6~~ submitted 09-29 (56669573): **LB 0.915**. (2) Add `predict.py --weights` (per-run weight), push code dataset, infer with `RUNS=None` + weights 0.7/0.3, submit. Two submissions, so the blend's LB gain is measured on its own | Both LB scores recorded |
| 11 ✅ | Thu 10-01 | ~~Per-target error analysis~~ DONE — convnext mostly fixed medial/lateral (which-side 0.585 → 0.747); Lateral Meniscus still weakest on gold (0.75) → supports 384 px | Notes in Day 10+11 entry |
| 12 ✅ | Fri 10-02 | ~~Light day: plan week 2~~ DONE — blend LB 0.914 = no gain (dropped); 384 px preprocessing running as 3 CPU shard notebooks; train notebook + `--max-minutes` ready | Shards COMPLETE (check tomorrow) |
| 13 ✅–14 | 10-03/04 | ~~Check shards~~ DONE (4407 studies, 12.7 GB × 3) → ~~push train v9~~ pushed 10-03 16:43 UTC, running → convnext 384 px, fold 0 (GPU 0) + fold 1 (GPU 1), 6 epochs, ~9–10 h | Fold 0/1 AUC vs 0.851 / 0.843 at 256 px, esp. Lateral Meniscus |
| 14–15 ✅ | 10-04/05 | ~~Read v9~~ v9 **collapsed** (AUC 0.50: batch-2 OOM retry, data verified fine) → `--accum` fix, **train v10 pushed 10-05** (384 px folds 0+1, batch 2 × accum 2) | — |
| 16 ✅ | Tue 10-06 | ~~Read v10~~ v10 **collapsed again** (0.549 / 0.507 after epoch 0) even with accum → batch-2-noise theory not proven; 384 px paused. Infer `RUN_WEIGHTS` set back to convnext only | — |
| 17 ✅ | Wed 10-07 | (pushed early, 10-06 06:04 UTC as train v11, with a batch-4 control on GPU 1) Diagnostic: convnext **256 px batch 2 × accum 2**, fold 0, 1 epoch (~45 min). ~0.72 ⇒ 384 px is the problem (try fp32 norms); collapse ⇒ batch 2 is the problem (rules out 48 slices too). **Result: test 0.722, control (= v7) 0.590 collapsed → it's luck, not batch size** | Epoch-0 AUC |
| 18 ✅ | Thu 10-08 | ~~Depending on Day 17~~ `train.py --seed` + abort exit code 3 + fp16/version/spread logging; train notebook → **v12** = 384 px folds 0+1, batch 2 × accum 2, retry a collapsed fold with seeds 42 → 1 → 2 (**pushed 05:24 UTC, running**) | v12 running |
| 19 ✅ | Fri 10-09 (started 10-08) | ~~Read v12~~ v12 **lost**: ERROR, empty log, no files (likely the 12 h kill: budget didn't count the SSD copy → fixed). No 384 answer → **train v13 = `b0_256` pushed 00:57 UTC** (efficientnet_b0, 4 folds, ~4 h). ~~Infer notebook: per-run image size~~ DONE 10-08 (tested locally, not pushed) | v13 running |
| (19) | 10-09 | (moved: more slices 32 → 48 only if 384 px fails) | — |
| 20–22 ✅ | 10-10..12 (done 10-11) | ~~Read v13~~ b0 4-fold OOF **0.831**; ~~blend test~~ 0.6 convnext + 0.4 b0 = **0.857** (all folds/targets up). ~~Rerun 384 px folds 0+1~~ **train v14 pushed 06:04 UTC 10-11**. Blend submission moved up from Day 23: models dataset v3 + **infer v8** pushed and submitted | b0 OOF ✅; 384 fold 0/1 AUC (v14 running) |
| 23 ✅ | Mon 10-12 | ~~Read v14~~ 384 px fold 0 **0.855** (+0.004 vs 256; LM +0.018; 256+384 average 0.864), fold 1 collapsed with all 3 seeds; 384 px collapses 9 of 10 tries. ~~Record infer v8 LB~~ **0.912** (convnext alone 0.915: within noise). Weights saved locally. 19 h quota left | — |
| 24 ✅ | Tue 10-13 → done 10-17 | Decide how to use the quota (now **30 h, the last before the deadline**; last week's 19 h expired unused) (user's call): (a) early collapse check after ~200 steps (spread ≈ 0 → abort), so 384 retries cost ~25 min, then 384 folds 1–3; or (b) drop 384 and use the quota on a 256 px convnext with another seed (a cheap extra ensemble member) | **(b) chosen 10-17 → train v15 pushed** (convnext 256 px seed 7, 4 folds) |
| 25–26 ❌ | 10-14..16 | ~~Buffer~~ not used (no work these days; folder move broke the venv, fixed 10-17) | — |
| 27–29 ✅ | 10-17..19 (done 10-19) | **Quota reset ✅ (30 h free, refresh 10-24)** → read v15 (~15:00 UTC 10-17): OOF alone + averaged with convnext_tiny_4fold (and with b0) via `blend_oof.py`; if better, add to models dataset + infer + submit | Final models saved to a dataset |
| 30 | Tue 10-20 | Choose 2 final submissions (one = best CV, one = best LB). **Recorded 10-20: v10 LB 0.916 = best LB; v9 OOF 0.861 = best CV (LB 0.914)** → select 57397495 + 57389497 on the website (user does this) | Both selected on Kaggle ✅ (10-20) |
| 31 | Wed 10-21 | Buffer: check both notebooks run cleanly | — |
| 32 | Thu 10-22 | **Deadline** — confirm selection | Done |
| After | 10-23+ | Hugging Face Spaces demo + GitHub README (check data/weights licence first) | Public demo link |

Budget: ~30 GPU hours/week on Kaggle. A 4-fold resnet18 run ≈ 5–8 h; convnext ≈ 2×.

---

## 5. Concepts (plain-English glossary)

| Term | Meaning | Where it showed up |
|---|---|---|
| DICOM | Hospital image format; one file per slice + metadata | Raw data, 350k files |
| Series / plane | One scan = several series; each a stack of slices in one orientation (sagittal = side, coronal = front, axial = top-down) | One series kept per plane |
| Fluid-sensitive / fat-sat | MRI settings where fluid is bright and fat dimmed — injuries stand out | Series selection |
| npz | Compressed NumPy arrays in one file | 4 MB per study |
| Collapse (to the prior) | Model outputs the same numbers for every input (just the average rate of each label) because it gets no usable signal; AUC = 0.50 | train v9 at batch 2 |
| Random seed | The starting number for every "random" choice (new-layer weights, data order, augmentation). Same seed = same run; a new seed = a different roll of the dice with the same settings | `train.py --seed`; collapsed folds retry with seeds 1, 2 |
| Control run | Rerun a setup that is known to work next to the experiment. If the control fails too, the problem isn't the thing you changed | v11: the v7 setup collapsed, so batch size was cleared |
| Intermittent failure | Fails sometimes with identical settings. One run proves nothing either way; count across runs and add an automatic retry | Collapse: 0/4 runs before 10-03, 5/6 after |
| Seed ensemble | Train the same recipe again with a different random seed and average the two. The models land in slightly different places, so some of their mistakes cancel out. Cheap (no new code), but usually a smaller gain than adding a different architecture | v15: convnext seed 7 alone 0.843, averaged with the first convnext 0.856 |
| Virtual environment (venv) | A project folder's private Python + packages. Its command launchers (e.g. `.venv/bin/kaggle`) store the venv's **absolute path**, so moving the project folder breaks them | 10-17: folder moved into `ALL PROJECTS`, `kaggle` stopped working |
| Gradient accumulation | Run small batches, add up their gradients, and step the optimizer only every N batches: same update as an N-times bigger batch, at the small batch's memory cost | `train.py --accum`, train v10 |
| Soft label | A probability (0.8) instead of 0/1, when the source is uncertain | LLM labels |
| Gold label | Radiologist-verified | 58 studies |
| Masked loss | Ignore outputs where the label is unknown | `masked_bce` |
| Fold / cross-validation | Split into 4; train on 3, validate on 1, rotate | `fold` column |
| Epoch | One pass over the training data | ~11.5 min each |
| Batch | Studies per GPU step; bigger = faster but more memory | 8 crashed, 4 works |
| Backbone | The pretrained CNN inside the model | resnet18 |
| Transfer learning | Start from weights trained on ImageNet, fine-tune on MRI | `timm` pretrained |
| Calibration | Making a score mean what it says: of all studies labelled 0.7, ~70% should be positive. Our LLM's 0.7 is really ~0.46 | `label_audit.py` |
| 2.5D | Slice + its two neighbours as 3 channels → 2D CNN gets depth context | `to_2p5d` |
| MIL / attention pooling | Model learns which slices matter; label is per study | One per plane |
| ROC AUC | P(random positive ranked above random negative); 0.5 chance, 1.0 perfect. Macro = mean over targets | The metric |
| Public / private leaderboard (LB) | Kaggle scores your submission on a hidden test set scored against radiologist labels. The public LB uses one part of it and is visible now; the private LB uses the rest and is only revealed at the end — it decides the final ranking | Our best: public 0.874 |
| OOF predictions | Each study predicted by the one model that never trained on it | `oof_fold*.csv` |
| Overfitting | Train loss falls, val stops improving | Not seen yet |
| Warmup + cosine LR | Small steps first, ramp up, fade to zero | `train.py` |
| Mixed precision (AMP) | 16-bit maths: half memory, ~2× speed on T4; GradScaler prevents tiny gradients underflowing. Big activations can also *overflow* fp16, a suspect for the 384 px collapse | After the OOM; Day 16 |
| DataParallel | Copy the model onto every GPU, split each batch between them, combine gradients. Has per-step overhead — made resnet18 *slower* here | 2× T4 on Kaggle |
| Bottleneck | The slowest stage sets the speed; speeding up anything else does nothing | Loading 16 ms vs GPU ~1 s/step → GPU-bound |
| OOF (out-of-fold) predictions | Each study predicted by the fold model that did *not* train on it — honest predictions for every study | Error analysis |
| Laterality | Left or right knee; stored in the DICOM `Laterality` tag | Medial/lateral fix |
| Permutation-invariant | Output doesn't change if you shuffle the inputs — attention-MIL is, so it ignores slice order | Why LM vs MM is confused |
| Positional embedding | A learned vector added per position so the model knows *where* an item sits | Proposed fix |
| Gradient checkpointing | Save memory by throwing away intermediate results in the forward pass and recomputing them in backward | convnext: 14.4 → 3.5 GB per study |
| CUDA OOM | GPU out of memory | Train v1 |
| TTA | Predict on image + mirrored copy, average | `predict.py` |
| Ensemble | Average several models | 4 folds |
| Public / private LB | Kaggle scores part of the test set now, the rest at the end | 0.852 is public |
| Holdout set | Data kept aside and looked at only once, after all tuning is finished — an honest final check | 38 gold reports: showed the tune-set gain was noise |
| Overfitting the prompt | Tweaking a prompt until it scores well on the few examples you test it on; the gain doesn't carry over to new data | Why the tune/holdout split exists |
| Parameters vs activations | Parameters = the weights (fixed size). Activations = the intermediate results kept for the backward pass (grow with image size × batch). Training memory is mostly activations | efficientnet_b0: fewer weights than resnet18 but 4× the training memory |
| Early abort | Stop a run early when it is clearly failing, to save compute | `train.py --abort-auc 0.65` |
| Overfitting (after the peak epoch) | Training loss keeps falling but validation score starts dropping: the model memorises the training set | convnext peaked at epoch 4 of 10 |
| Blending (weighted ensemble) | Average two different models' predictions, giving the better one more weight. Helps when their mistakes differ | 0.7·convnext + 0.3·resnet18: OOF 0.846 → 0.852 |
| Confounder | A hidden factor tied to both the thing you group by and the result. Report language goes with hospital, scanner and patient mix, so "worse on Croatian reports" can't be blamed on language alone | Per-language AUC (Day 11) |
| Rank averaging | Replace each model's scores by their rank (position when sorted) before averaging. Protects against one model's probabilities being on a wider scale | Slightly worse than plain averaging here |
| Leaderboard noise | The public LB scores a sample of only a few hundred test studies, so scores move by about ±0.005 by chance. A smaller gain can't be confirmed there | Blend: OOF +0.006, LB −0.001 (Day 12) |
| Sharding | Splitting one big job into k pieces (here: every 3rd study) so each piece fits a limit | 384 px npz = 39 GB, over the 20 GB output cap → 3 notebooks |
| Upsampling | Resizing an image to more pixels than it really has. Adds no information, only cost | Checked raw series are 320–800 px, so 384 is mostly real detail |
| Architecture-specific learning rate | Different network families fine-tune best at different step sizes; ConvNeXt usually wants a smaller one than ResNet | convnext lr 2e-4 → 5e-5 |
| Model diversity (ensembles) | An ensemble gains when its models make *different* mistakes. A weaker model can still help if its errors aren't the same as the stronger one's | b0 (0.831) + convnext (0.846) → 0.857 (Days 20–22) |
| Early stopping a failed run (fail fast) | Check for a known failure as soon as it can be seen, not at the end of the epoch. Here a collapse shows as near-zero prediction spread long before the epoch ends | 384 px: a collapsed try costs a whole 105-min epoch (Day 23) |
| Hedged final selection | Kaggle lets you pick 2 final submissions. Picking two that disagree (best LB + best CV) means one wrong guess about the private LB can't sink both | convnext alone (LB 0.915) + blend (OOF 0.857) |
| Session timeout (hard kill) | The platform stops a notebook at its time limit (Kaggle: 12 h) from outside. Nothing is saved: no log, no files. A code crash, in contrast, leaves a traceback in the log | v12: ERROR + empty log (Day 19) |

---

## 6. Interview talking points (how I'd explain this project)

- **"Can you show me the data?"** I open my 3D viewer: the three MRI planes of one knee, each slice placed
  in scanner space from its DICOM geometry, next to the model's 12 out-of-fold probabilities. It shows that
  I understand the input as physical anatomy (mm, orientation, slice spacing), not only as tensors.
  Then I switch to the network view: the same knee going through the real model, layer by layer, with
  the attention weights showing which slices it relied on.
- **"Walk me through it."** Weak labels from reports → compact 3-plane volumes → 2.5D CNN with
  attention-MIL per plane → 4-fold CV → offline ensemble inference. First submission 0.852 AUC.
- **"Tell me about a run that failed."** My 384 px run scored 0.50 (pure guessing). I didn't assume the
  higher resolution was bad. I checked the data first (one study downsampled matched the 256 px copy at r=0.999),
  then found that an out-of-memory fallback had quietly halved the batch to 2, and every batch-2 run had collapsed.
  Fixed with gradient accumulation (batch 2 × 2 = same update as batch 4, verified numerically) and made the
  fallback keep the effective batch constant.
- **"Biggest challenge?"** Labels. 1.3% of studies had real labels. I used LLM-extracted labels,
  validated them against the gold set per target, and mapped "not mentioned" to the empirical prior
  instead of 0.5. I keep a gold-only AUC alongside the main one to know when label noise is fooling me.
- **"Why 2.5D + MIL instead of 3D?"** ~30 slices is thin for 3D kernels, 3D pretrained weights are
  scarce, and memory on a 15 GB T4 is tight. 2.5D reuses ImageNet weights; attention pooling handles
  the fact that labels are study-level, and its weights are interpretable (which slices mattered).
- **"A bug you fixed?"** CUDA OOM: I worked out the activation footprint (768 images per step),
  halved it with fp16 autocast + GradScaler, and halved the batch. Then found the real bottleneck was
  disk I/O (11.5 min/epoch with the GPU idle), so I stage data on local SSD.
- **"How do you know your validation is trustworthy?"** 4-fold OOF predictions on all 4,407 studies;
  a gold-only subset as a noise check; and I compare val to public LB to calibrate (LB ran ~4 pts higher
  because its labels are cleaner).
- **"What would you do with more time/compute?"** Better labels (a 7B open LLM wasn't enough —
  a stronger one, e.g. 14B+, might be), bigger backbone, higher resolution for small structures, pseudo-labelling the noisiest studies
  from a strong ensemble.
- **"Engineering lessons?"** Smoke-test on 3 samples before scaling; make paths configurable so one
  codebase runs everywhere; never `rglob` a 350k-file network mount; log everything so a 92-minute run
  is never wasted.
- **"How do you decide what to run next when compute is limited?"** I price the experiment first.
  A 4-fold ensemble at inference is nearly free because the loader reads each batch once and every
  model scores that same batch — so it ships immediately. A bigger backbone is not free: I measured
  610 s/epoch and that staging data on SSD changed it by only 12%, which says compute-bound, so
  `convnext_tiny` × 4 folds would overrun Kaggle's 12 h session limit. The cheaper move is to use the
  second T4 the session already gives me. Measure, then spend.
- **"Tell me about an experiment that failed."** I tried replacing the GPT report labels with an open
  LLM (Qwen 7B) that grades each finding. I tuned the prompt on 20 gold studies and kept 38 aside. On
  the 20, averaging the two labellers looked like a gain (0.874 vs 0.863); on the 38 untouched ones it
  was zero (0.857 vs 0.858), and Qwen alone was worse (0.810). So I dropped it before spending ~10 GPU
  hours labelling everything. On the way I also caught a silent parsing bug — the model wrote
  `Medial_Meniscus`, my lookup expected `Medial Meniscus`, and a "parsed OK" flag hid it. Lessons: keep
  a holdout, and when a result is surprisingly bad, count the blanks before blaming the model.
- **"How do you use limited compute?"** Before each GPU run I smoke-test locally and measure memory
  per sample. EfficientNet-B0 has half resnet18's weights but needs 4× the training memory, so it runs
  with gradient checkpointing. I run two experiments at once, one per GPU (quota is per session), and
  runs abort themselves if they're still near chance after two epochs.
- **"A pipeline bug that wasn't in the model?"** An overnight run "completed" having trained nothing.
  The summary said "failed even at batch 2", which looked like memory, but the first error was
  "unrecognized argument". I had pushed the notebook 14 seconds after uploading new code, and the
  platform mounted the previous code version. I fixed it with a preflight check: before training, the
  notebook asks the mounted script which flags it supports and stops if one is missing. The failure now
  shows up in one minute with an exact message instead of a misleading one the next morning.
- **"Tell me about an experiment that failed and then worked."** ConvNeXt-tiny was at chance level
  after an epoch, so I stopped it. Instead of dropping the architecture I changed one thing, the
  learning rate (2e-4 → 5e-5), because modern pretrained nets are easily knocked out of their good
  starting weights. It became my best model: fold-0 AUC 0.851 vs 0.809 for ResNet18, with the largest
  gains on the hardest targets (lateral meniscus +0.09, MCL +0.06). It peaked at epoch 4, so I trained the
  other folds for 6 epochs, which also fit them into one 12-hour GPU session.
- **"How did you pick ensemble weights without overfitting?"** On out-of-fold predictions, which
  no model saw during training, so it cost no GPU time. I checked one number (the weight) on 4,407 studies
  and required the gain to appear on every fold separately: +0.004 to +0.007 on each, 0.846 → 0.852
  overall. The best weights (0.6 to 0.8) all scored about the same, so the exact choice wasn't something
  I tuned to fit the validation data. The weaker ResNet18 still helped because its errors differ from ConvNeXt's.
- **"Did you ever have the wrong explanation for a problem?"** Yes. My ResNet18 couldn't tell which
  meniscus was torn (0.585, near chance). I guessed the cause was left and right knees being mixed, built
  an orientation fix, and it didn't help. Later a bigger backbone (ConvNeXt) raised the same number to
  0.747 with no orientation trick. The cause was capacity, not orientation. Now I re-run old diagnostics
  every time the model changes, because they tell me whether an old problem still exists.
- **"Your validation said X helps. Did the leaderboard agree?"** Not always. A 0.7/0.3 blend was +0.006 on
  out-of-fold predictions and up on every fold, but the public LB gave 0.914 vs 0.915 without it. The public
  LB is a few hundred studies, so ±0.005 is its noise level: it can confirm big changes (resnet → convnext
  was +0.04 on both) but not small ones. I kept the simpler single model and don't chase small LB moves.
- **"Tell me about a bug you had to debug carefully."** Some ConvNeXt runs collapsed and gave every knee the
  same prediction. I thought small batches caused it, so I added gradient accumulation. It still collapsed.
  Then I ran a test with a control: batch 2 next to the exact setup that had worked a week earlier. The
  batch-2 run learned and the control collapsed. So it wasn't batch size. The same settings sometimes fail.
  I stopped trying to "fix" one cause. I made collapses cheap to detect (abort after the first epoch), retry
  automatically with a new random seed, and log the clues (library versions, fp16 skipped steps) so the
  next failure tells me more.
- **"How did you work within Kaggle's limits?"** Higher-resolution data (39 GB) didn't fit the 20 GB output
  cap, so I sharded preprocessing over 3 CPU notebooks and merged them on the GPU machine's SSD. CPU
  notebooks don't use GPU quota, so the data was ready before the weekly reset. I added a time guard
  that stops training before the 12-hour kill, because a killed session saves nothing. The first version
  had a hole: its clock started after the 39 GB data copy, so one 384 px run still hit the limit and lost
  everything. Now the clock starts when the session starts. Lesson: check *where* a timer starts, not
  just that it exists.
- **"How did you choose ensemble members?"** On out-of-fold predictions, not the leaderboard. resnet18
  added +0.006 OOF to convnext and nothing on the LB (that's within LB noise). efficientnet_b0 added
  +0.011, on all 4 folds and all 12 targets, so it was worth a submission. I picked the weight on OOF
  (0.6/0.4) and kept it simple: one global weight, not per-target, because only 58 studies have
  radiologist labels.
- **"Your blend scored lower on the leaderboard. Why keep it?"** It scored 0.912 vs 0.915. The public LB
  uses a few hundred studies, so ±0.005 is noise. The OOF gain covers 4,407 studies, every fold and every
  target. Neither number proves the other wrong, so I'll submit both as my two finals: the best-LB model
  and the best-CV blend.
- **"Was higher resolution worth it?"** On the one fold that trained, yes for small structures: lateral
  meniscus +0.018, synovitis +0.022, and averaging 256 + 384 gave +0.013. But at 384 px training
  collapsed in 9 of 10 tries, and each try cost almost 2 GPU-hours to detect. A good idea that
  can't be trained reliably within the compute budget isn't a good idea yet.

- **"Why did you train so many times?"** 15 training pushes sounds like a lot, but they did four
  different jobs. (1) **Every recipe trains 4 times:** cross-validation trains on 3/4 of the knees and
  tests on the other 1/4, rotating so every knee is tested once. That's the only honest score without
  spending a leaderboard submission, and the 4 models are averaged for the test predictions. When the
  4 folds didn't fit in one 12 h session, one recipe took 2 runs (v7 + v8 for convnext).
  (2) **Every idea needs its own run:** convnext vs resnet18, efficientnet_b0, 384 px. Most ideas don't
  pan out, which is normal. The ones that did took the LB from 0.874 to 0.915. (3) **Some runs were lost
  and redone:** v6 ran stale code, v9/v10 collapsed, v12 hit the 12 h kill. Most of the waste was the 384 px
  experiment, which is why I dropped it. (4) **Ensembles need more models:** each extra member (b0,
  a second convnext seed in v15) is another run, because averaging models that make different
  mistakes beats any single one.
- **"How did you pick the blend weights?"** A grid over weights on out-of-fold predictions. The top of
  the grid was flat: any weights between 0.3 and 0.4 per model scored 0.860–0.861. So I took round
  weights (0.35 / 0.35 / 0.30) instead of the exact best cell. The difference between cells was smaller
  than the noise, and picking the exact maximum just fits that noise. Each model alone scored ≈0.845;
  the three together scored 0.861, and the gain showed up on every fold.

---

## 7. Cheat sheet

From the project folder with `source .venv/bin/activate`:

| I want to… | Command |
|---|---|
| Check a notebook's status | `./kaggle/kernel_status.sh rsna-knee-train` (or `-preprocess`, `-infer`) |
| See submissions & scores | `kaggle competitions submissions rsna-knee-abnormality-detection` |
| Ship a code change | edit `src/` → `./kaggle/push_code_dataset.sh update` → wait for `kaggle datasets status divyabasavraj25/rsna-knee-code` = ready → **wait ~5 more min** before pushing a notebook (v6 mounted the old version when pushed 14 s after) |
| Grab ONE file from a notebook with thousands of outputs | `kaggle kernels output <slug> -p <dir> --file-pattern '<UID>\.npz'` (still lists everything first: a few min per shard) |
| Start a training run | edit knobs in `kaggle/train/train_notebook.ipynb` → `kaggle kernels push -p kaggle/train` |
| Make a submission | `kaggle kernels push -p kaggle/infer` → wait COMPLETE → `kaggle competitions submit rsna-knee-abnormality-detection -k divyabasavraj25/rsna-knee-infer -v <version> -f submission.csv -m "<what changed>"` → check it's listed in `kaggle competitions submissions ...` |
| Fetch a run's log/results only | `kaggle kernels output divyabasavraj25/rsna-knee-train -p <dir> --file-pattern '\.(log\|csv\|json)$'` |
| Read a finished notebook's log (no file download, fast even with thousands of outputs) | `kaggle kernels logs divyabasavraj25/<notebook>` (JSON list of `{stream_name, data}`; only works once the run is finished) |
| Preprocess at another size, split in shards (CPU) | `./kaggle/push_preprocess_shards.sh 384 3` (add `--dry-run` to only build the folders) → notebooks `rsna-knee-preprocess384-s0/1/2` |
| Run ended ERROR with an empty log? | Session was killed (12 h limit), not a code crash. Check whether `MAX_MINUTES` + copy time fits under 720 min |
| How much GPU quota is left this week | `kaggle quota` |
| Local smoke test | `python src/train.py --smoke` |
| Test a blend of two runs on OOF (no GPU) | `python src/blend_oof.py --a models/<runA> --b models/<runB>` |
| Submit a weighted blend | set `RUN_WEIGHTS = {"<run>": w, ...}` in `kaggle/infer/infer_notebook.ipynb` cell 5 (runs = folders in the models dataset) |
| Error analysis of a run (no GPU) | `python src/error_analysis.py --oof-dir models/<run> --show 3 --target "MCL"` |
| `kaggle`: "No such file or directory" after moving the folder | the venv launchers hold the old path: `grep -rl '<old path>' .venv/bin \| while IFS= read -r f; do LC_ALL=C sed -i '' 's#<old path>#<new path>#g' "$f"; done` (or rebuild the venv) |

Links: [train notebook](https://www.kaggle.com/code/divyabasavraj25/rsna-knee-train) ·
[infer notebook](https://www.kaggle.com/code/divyabasavraj25/rsna-knee-infer) ·
[preprocess notebook](https://www.kaggle.com/code/divyabasavraj25/rsna-knee-preprocess) ·
[code dataset](https://www.kaggle.com/datasets/divyabasavraj25/rsna-knee-code) ·
[leaderboard](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/leaderboard)

Gotchas: the project folder name ends with a space (and it now lives inside `ALL PROJECTS ` — also ends with a space); never run `kaggle kernels output` without
`--file-pattern` on a notebook with thousands of output files; Kaggle mounts inputs under
`/kaggle/input/competitions/`, `/kaggle/input/datasets/<user>/`, `/kaggle/input/notebooks/<user>/`.

- **"Tell me about a time a fix didn't work."** My 384 px runs collapsed (the model predicted the average for
  every knee). The runs had silently fallen back to batch 2, so I blamed noisy updates and added gradient
  accumulation, which gives exactly the same update as batch 4 (checked to 3e-8). It still collapsed. That
  ruled out my explanation, and I said so in the log. Then I designed a 45-minute test (batch 2 at the old
  resolution) that separates the two remaining causes. An early-abort switch kept each failed run to ~1.7 h.

---

## 8. Ideas backlog
- [ ] Use both T4 GPUs (`torch.nn.DataParallel`) and save npz uncompressed — speed, not accuracy
- [ ] Weight the 58 gold studies more in the loss
- [ ] Use all series per plane, not one
- [x] ~~384 px~~ dropped 10-17 (collapses 9/10; no time left) — was: 384 px for small structures (menisci, MCL) — data ready; v9 + v10 collapsed, but v11 (10-08) showed the collapse is luck, not batch/pixels → train v12 with seed retry was lost to the 12 h kill (10-09; budget fixed) → train v14 (10-11): fold 0 **0.855** (+0.004, LM +0.018), fold 1 collapsed ×3 seeds. 9/10 tries at 384 collapse → needs a cheap early collapse check before more 384 runs
- [ ] Per-target ensemble weights chosen on OOF (one global weight tested 09-29: +0.006; per-target is riskier with only 58 gold)
- [x] `efficientnet_b0` as a second backbone — v13 4-fold OOF 0.831; blend with convnext 0.857 → infer v8 (10-11)
- [ ] Early collapse check in `train.py`: after ~200 steps, abort if val-subset prediction spread ≈ 0 (makes a failed try cost ~25 min, not a full epoch)
- [ ] Find the collapse cause: LR warmup? head-bias init at base rates? (collapse = model outputs base rates for every knee)
- [ ] Pseudo-label the noisiest LLM labels from a strong ensemble
- [ ] Read top public notebooks' discussion threads

Open questions: ~~did the SSD copy speed up epochs?~~ (only 12%: 690→610 s). Does a 4-fold convnext
run fit in 12 h? Would 2×T4 with DataParallel and uncompressed npz get an epoch under 5 min?
~~How many submissions per day does the competition allow?~~ 5 per day (seen 10-01).
