"""Does blending two models beat the better one alone? Checked on out-of-fold (OOF) predictions.

Needs no GPU: it only reads the oof_fold*.csv files each training run saved. Every study was
predicted by a model that never trained on it, so the OOF score is a fair preview of new data.

Two ways to blend, for weights w = 0.0, 0.1, ..., 1.0 on model A (1 - w on model B):
  prob  — average the probabilities
  rank  — turn each model's scores into ranks first, then average. AUC only cares about the
          order of the scores, and ranks stop a model with "wider" probabilities from dominating.

Scores are macro AUC vs our training labels (all 4,407 studies) and vs radiologist gold (58).
The per-fold columns show whether a gain is steady across folds or just one lucky fold.

Usage:
  python src/blend_oof.py                                      # convnext_tiny vs resnet18 (defaults)
  python src/blend_oof.py --a models/<runA> --b models/<runB>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from dataset import TARGETS  # noqa: E402
from train import macro_auc  # noqa: E402  (same AUC code as training, so numbers match the logs)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_A = ROOT / "models" / "convnext_tiny_4fold"
DEFAULT_B = ROOT / "models" / "kaggle_resnet18_e10_4fold" / "models" / "resnet18_e10"


def load_oof(run_dir: Path) -> pd.DataFrame:
    files = sorted(run_dir.glob("oof_fold*.csv"))
    assert len(files) == 4, f"expected 4 oof_fold*.csv in {run_dir}, found {len(files)}"
    return pd.concat(pd.read_csv(f) for f in files).set_index("StudyInstanceUID").sort_index()


def score(pred: pd.DataFrame, labels: np.ndarray, gold: np.ndarray, folds: np.ndarray) -> dict:
    p = pred[TARGETS].values
    out = {"all": macro_auc(labels, p, ~np.isnan(labels))[0],
           "gold": macro_auc(gold, p, ~np.isnan(gold))[0]}
    for k in range(4):
        m = folds == k
        out[f"fold{k}"] = macro_auc(labels[m], p[m], ~np.isnan(labels[m]))[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, default=DEFAULT_A, help="model A (weight w)")
    ap.add_argument("--b", type=Path, default=DEFAULT_B, help="model B (weight 1 - w)")
    args = ap.parse_args()
    # Accept relative paths too (relative to where you run it), so the printout below works.
    args.a, args.b = args.a.resolve(), args.b.resolve()

    a, b = load_oof(args.a), load_oof(args.b)
    assert a.index.equals(b.index), "the two runs must cover exactly the same studies"
    assert (a["fold"] == b["fold"]).all(), "the two runs must use the same fold split"

    labels = pd.read_csv(ROOT / "data" / "labels.csv").set_index("StudyInstanceUID").loc[a.index]
    gold = pd.read_csv(ROOT / "data" / "raw" / "train.csv").set_index("StudyInstanceUID").loc[a.index]
    y, g, folds = labels[TARGETS].values, gold[TARGETS].values.astype(float), a["fold"].values

    # Ranks scaled to 0..1 so the two models' numbers live on the same scale.
    ra, rb = a[TARGETS].rank(pct=True), b[TARGETS].rank(pct=True)

    rows = []
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        for kind, (pa, pb) in {"prob": (a[TARGETS], b[TARGETS]), "rank": (ra, rb)}.items():
            if kind == "rank" and w in (0.0, 1.0):
                continue  # ranking one model alone doesn't change its AUC — same as prob
            rows.append({"blend": kind, "w_A": w, **score(w * pa + (1 - w) * pb, y, g, folds)})
    res = pd.DataFrame(rows)

    print(f"A = {args.a.relative_to(ROOT)}\nB = {args.b.relative_to(ROOT)}\n")
    print(res.to_string(index=False, float_format="%.4f"))

    alone = res[(res.blend == "prob") & (res.w_A == 1.0)].iloc[0]
    best = res.loc[res["all"].idxmax()]
    print(f"\nA alone        : all {alone['all']:.4f}  gold {alone.gold:.4f}")
    print(f"best blend     : {best.blend} w_A={best.w_A}  all {best['all']:.4f}  gold {best.gold:.4f}")
    gains = [best[f"fold{k}"] - alone[f"fold{k}"] for k in range(4)]
    print(f"gain per fold  : " + "  ".join(f"{d:+.4f}" for d in gains))

    # Per-target: where does the blend help or hurt?
    pa, pb = (ra, rb) if best.blend == "rank" else (a[TARGETS], b[TARGETS])
    mix = best.w_A * pa + (1 - best.w_A) * pb
    _, t_alone = macro_auc(y, a[TARGETS].values, ~np.isnan(y))
    _, t_mix = macro_auc(y, mix.values, ~np.isnan(y))
    print("\nper-target AUC (all studies): A alone -> best blend")
    for t in sorted(TARGETS, key=lambda t: t_mix[t] - t_alone[t], reverse=True):
        print(f"  {t:18s} {t_alone[t]:.4f} -> {t_mix[t]:.4f}  ({t_mix[t] - t_alone[t]:+.4f})")


if __name__ == "__main__":
    main()
