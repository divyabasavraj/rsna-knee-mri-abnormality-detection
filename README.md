# Knee MRI Abnormality Detection (RSNA, Kaggle)

Multi-label classification of 12 knee abnormalities from full MRI studies, built for the
[RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection)
competition on Kaggle (Sept–Oct 2026).

**Final public leaderboard: 0.916 macro ROC AUC.** That's an ensemble of two ConvNeXt-Tiny models
trained with different random seeds, each with 4 cross-validation folds.

<p align="center">
  <img src="docs/images/knee-mri-pipeline.svg" width="100%" alt="Animated model pipeline: knee MRI slices are scanned, pass through a ConvNeXt CNN and attention pooling, and become probabilities for 12 knee abnormalities" />
</p>

| | |
|---|---|
| **Input** | one knee MRI study (~5 DICOM series: sagittal, coronal and axial sequences) |
| **Output** | a probability for each of 12 findings: ACL, MCL, medial / lateral meniscus, medial / lateral / patellofemoral OA, effusion, synovitis, Baker's cyst, bone contusion, fracture |
| **Metric** | macro ROC AUC over the 12 targets |
| **Data** | 4,407 training studies with free-text radiology reports. Only 58 have radiologist-verified labels |
| **Compute** | free Kaggle notebooks (2× T4 GPU, 12 h per session, ~30 GPU-hours per week), driven from the command line |

---

## Approach

```mermaid
flowchart LR
    R[Radiology reports] -->|LLM-extracted soft labels| L[labels.csv]
    D[DICOM studies] -->|preprocess.py| V["3 planes × 32 slices × 256²<br/>uint8 .npz"]
    L --> T["train.py<br/>4-fold CV on Kaggle GPUs"]
    V --> T
    T --> W["fold0–3.pt<br/>per run"]
    W --> P["predict.py<br/>flip TTA + weighted blend"]
    H[Hidden test DICOMs] -->|preprocess.py| P
    P --> S[submission.csv]
```

**Weak labels.** Only 58 studies carry verified labels, so training uses soft labels extracted
from each report by an LLM ([TranBaDat2607](https://github.com/TranBaDat2607)'s public label set).
Checked against the 58 verified studies they score AUC 0.80–0.97 per finding (Synovitis is the
exception at 0.62). "Not mentioned" is mapped to 0.1 rather than 0.5, because 91 % of verified
findings are negative. Studies with no usable labels are masked out of the loss.
([`src/labels.py`](src/labels.py))

**Preprocessing.** One series per anatomical plane is kept, preferring fluid-sensitive and
fat-suppressed sequences. Slices are sorted by position, percentile-normalised (MRI intensities
have no absolute scale) and resampled to 32 × 256 × 256 uint8. The result is about 4 MB per study
instead of 40 MB of DICOM. ([`src/preprocess.py`](src/preprocess.py), [`src/dicom_utils.py`](src/dicom_utils.py))

**Model: 2.5D CNN + attention MIL.** Each slice goes through a pretrained 2D backbone from `timm`
as a 3-channel image of (slice − 1, slice, slice + 1), which gives some depth context for free.
Per plane, an attention layer learns a weight for each slice and pools them into one vector. The
labels are study-level, so the model has to learn *where* to look (multiple-instance learning).
The three plane vectors are concatenated and mapped to 12 logits. Unknown labels are masked out
of the loss. ([`src/model.py`](src/model.py))

**Training.** 4-fold cross-validation with the best epoch selected on validation macro AUC. It uses
AdamW with warmup + cosine decay, fp16 mixed precision, gradient checkpointing (ConvNeXt doesn't
fit on a T4 without it) and one job per GPU. Each fold also reports AUC on its verified-label
subset as a sanity check. ([`src/train.py`](src/train.py))

**Inference.** Kaggle re-runs the submission notebook offline on the hidden test set. The model
is rebuilt from the backbone name stored in each checkpoint, every fold is scored with
left-right flip test-time augmentation, and runs are blended with per-run weights. A study that
fails preprocessing gets the training prevalence, so the submission is always valid.
([`src/predict.py`](src/predict.py), [`kaggle/infer/`](kaggle/infer/))

---

## Results

| Model | Out-of-fold AUC (4-fold CV) | Public LB |
|---|---|---|
| ResNet18, 1 fold | 0.808 (fold 0) | 0.852 |
| ResNet18, 4 folds | 0.812 | 0.874 |
| EfficientNet-B0, 4 folds | 0.831 | — |
| ConvNeXt-Tiny, 4 folds | 0.846 | 0.915 |
| ConvNeXt-Tiny 0.7 + ResNet18 0.3 | 0.852 | 0.914 |
| ConvNeXt-Tiny 0.6 + EfficientNet-B0 0.4 | 0.857 | 0.912 |
| **ConvNeXt-Tiny × 2 seeds (final #1)** | 0.856 | **0.916** |
| **ConvNeXt × 2 seeds + EfficientNet-B0 (final #2)** | **0.861** | 0.914 |

ConvNeXt-Tiny beat ResNet18 on all 12 findings. The biggest gains were on the hardest ones
(lateral meniscus +0.09 and MCL +0.06 on fold 0). Lateral meniscus and MCL stayed the weakest
targets throughout.

The two final submissions hedge each other. The best public-LB entry is a same-architecture seed
ensemble, and the best-CV entry adds a second architecture. Blends always improved out-of-fold
AUC (+0.006 to +0.015), but the public leaderboard moved by no more than about ±0.003, which is
within its noise. So the final pick covers both possibilities.

## What didn't work (and why that was useful)

| Idea | Result |
|---|---|
| Re-label all reports with an open LLM (Qwen2.5-7B, graded prompt) | 0.810 AUC vs verified labels against 0.858 for the existing labels. Dropped after a held-out check, because an apparent gain on the tuning set was noise |
| Calibrate soft labels against the verified subset | no validation gain (0.803 vs 0.809) |
| Canonical medial/lateral orientation + slice-position embedding | 0.807 vs 0.809, and no improvement on lateral-vs-medial meniscus |
| 384 px instead of 256 px | one fold reached 0.855 vs 0.851, but 9 of 10 training runs collapsed to constant predictions, at ~105 min per epoch |

**Debugging the training collapse.** ConvNeXt runs sometimes collapsed to predicting the base
rate for every knee. Batch size looked like the cause, because every collapsed run had used
batch 2. A controlled experiment ruled that out: batch 2 with gradient accumulation trained
normally, while the exact batch-4 setup that had worked before collapsed. The fix was cheap
detection instead of a guess. `train.py` aborts a fold when validation AUC is near chance after
epoch 0 (exit code 3), and the notebook retries that fold with a new seed.

**Other engineering fixes:**
- A *preflight* check that the code dataset Kaggle mounted actually has the expected CLI flags.
  One overnight run died because the notebook was pushed seconds after the dataset upload and
  picked up the previous version.
- A time budget counted from session start, after a 384 px run was killed at Kaggle's 12 h limit
  and lost all its output.

The full day-by-day record of every experiment, bug and decision is in
[`docs/JOURNAL.md`](docs/JOURNAL.md).

---

## Repository layout

```
src/
  labels.py          build labels.csv from LLM-extracted labels + verified subset, assign folds
  dicom_utils.py     DICOM reading, series selection, slice ordering
  preprocess.py      DICOM study -> 3-plane uint8 volume (.npz)
  dataset.py         PyTorch dataset, 2.5D slice stacking, augmentation
  model.py           timm backbone + per-plane attention-MIL pooling + head
  train.py           k-fold training, collapse abort, seed retry, time budget
  predict.py         multi-run, multi-size ensemble inference -> submission.csv
  blend_oof.py       search blend weights on out-of-fold predictions
  error_analysis.py  per-target / per-series error breakdowns
  orientation.py     medial/lateral orientation (canonical-orientation experiment)
  ...                data download / listing / audit helpers
kaggle/
  preprocess*/       CPU notebooks: preprocess all studies (384 px split into 3 shards)
  train/             GPU training notebook (plans selected by a PLAN knob)
  infer/             offline submission notebook
  relabel/           LLM re-labelling experiment
  push_*.sh          bundle code / weights into private Kaggle datasets
scripts/             local data pipeline helpers
docs/JOURNAL.md      experiment log
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/train.py --smoke                       # 1 tiny epoch, checks the pipeline end to end
python src/preprocess.py --workers 4              # needs competition data under data/raw/
python src/train.py --backbone convnext_tiny --lr 5e-5 --epochs 5 --grad-checkpoint
python src/predict.py --models models/<run> --studies data/raw/test.csv --out submission.csv
```

Full-scale runs happen on Kaggle. `kaggle/push_code_dataset.sh update` uploads `src/` as a
dataset, then `kaggle kernels push -p kaggle/train` starts training. Paths switch between local
and Kaggle through environment variables ([`src/paths.py`](src/paths.py)).

Competition data and trained weights are not included, per Kaggle's data rules.

## Acknowledgements

- RSNA and Kaggle for the dataset and competition.
- [TranBaDat2607](https://github.com/TranBaDat2607) for the public LLM-extracted report labels.
- [`timm`](https://github.com/huggingface/pytorch-image-models) for pretrained backbones.
