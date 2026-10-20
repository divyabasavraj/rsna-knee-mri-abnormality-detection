"""Build data/labels.csv: one row per train study with 12 soft labels in [0, 1].

Sources, in priority order:
  1. Gold labels from train.csv (58 studies, image-verified by radiologists) - used as-is.
  2. Public LLM-extracted report labels (data/external/llm_labels_full.csv,
     from github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection). These are
     soft probabilities; exactly 0.5 means "report didn't mention it", which in
     the gold set turns out negative ~91% of the time, so we map 0.5 -> 0.1.
     Studies where all 12 are 0.5 (parse failures) are set to NaN = masked in loss.

`--calibrate` also writes data/labels_calibrated.csv: same studies, folds and gold rows, but every LLM
score is replaced by "how often a score like this is really positive" on the 58 gold studies
(see src/label_audit.py - e.g. an LLM 0.7 turns out positive only ~46% of the time). Train on it with
`train.py --train-labels labels_calibrated.csv`; validation is still scored against labels.csv.

Also writes a 'fold' column (4-fold, stratified on ACL so folds have similar
positive rates) and 'is_gold' so we can evaluate on the trustworthy subset.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LLM_CSV = ROOT / "data" / "external" / "llm_labels_full.csv"
OUT = ROOT / "data" / "labels.csv"
NOT_MENTIONED_VALUE = 0.1
CAL_OUT = ROOT / "data" / "labels_calibrated.csv"

# LLM score buckets used for calibration: (lower, upper] edges and a readable name
BUCKET_EDGES = [-0.01, 0.45, 0.5, 0.75, 0.85, 1.01]
BUCKET_NAMES = ["no", "not mentioned", "yes (unsure)", "yes (fairly sure)", "yes (sure)"]
# Shrinkage: each target/bucket cell has only 1-30 gold studies, so blend its own rate with the rate
# pooled over all 12 targets, as if we'd seen PRIOR_STRENGTH extra studies at the pooled rate.
PRIOR_STRENGTH = 5


def build_labels() -> pd.DataFrame:
    train = pd.read_csv(RAW / "train.csv")
    targets = list(train.columns[2:])
    gold = train.set_index("StudyInstanceUID")[targets]
    is_gold = gold.notna().all(axis=1)

    llm = pd.read_csv(LLM_CSV).set_index("StudyInstanceUID")[targets].astype(float)
    llm = llm.reindex(gold.index)
    unparsed = (llm == 0.5).all(axis=1)
    llm = llm.replace(0.5, NOT_MENTIONED_VALUE)
    llm[unparsed] = np.nan

    labels = llm.copy()
    labels[is_gold] = gold[is_gold]  # gold wins wherever it exists

    out = labels.reset_index()
    out["is_gold"] = is_gold.values
    out["source"] = np.where(is_gold, "gold", np.where(unparsed, "none", "llm"))
    # stratify on rounded ACL (NaN -> its own bucket) to keep folds balanced
    strat = out["ACL"].fillna(-1).round().astype(int)
    out["fold"] = -1
    for k, (_, idx) in enumerate(StratifiedKFold(4, shuffle=True, random_state=42).split(out, strat)):
        out.loc[idx, "fold"] = k
    return out


def calibration_table(train: pd.DataFrame, llm: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """P(gold = 1) for every (target, LLM-score bucket), shrunk toward the pooled rate of that bucket."""
    gold = train.set_index("StudyInstanceUID")[targets]
    gold = gold[gold.notna().all(axis=1)]
    raw = llm.loc[gold.index, targets]
    buckets = raw.apply(lambda col: pd.cut(col, BUCKET_EDGES, labels=BUCKET_NAMES))
    y, b = gold.values.ravel(), buckets.values.ravel()
    pooled = pd.Series(y).groupby(pd.Series(b)).mean()
    table = pd.DataFrame(index=targets, columns=BUCKET_NAMES, dtype=float)
    for t in targets:
        for name in BUCKET_NAMES:
            hit = buckets[t] == name
            n, k = int(hit.sum()), float(gold.loc[hit, t].sum())
            table.loc[t, name] = (k + PRIOR_STRENGTH * pooled[name]) / (n + PRIOR_STRENGTH)
    return table


def build_calibrated(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same rows/folds as labels.csv; LLM-sourced labels mapped through the calibration table."""
    train = pd.read_csv(RAW / "train.csv")
    targets = list(train.columns[2:])
    llm = pd.read_csv(LLM_CSV).set_index("StudyInstanceUID")[targets].astype(float)
    table = calibration_table(train, llm, targets)

    cal = labels.copy().set_index("StudyInstanceUID")
    from_llm = cal.source == "llm"  # gold rows stay gold, unparsed rows stay NaN
    raw = llm.loc[cal.index[from_llm], targets]
    for t in targets:
        bucket = pd.cut(raw[t], BUCKET_EDGES, labels=BUCKET_NAMES)
        cal.loc[from_llm, t] = bucket.map(table.loc[t]).astype(float).values
    return cal.reset_index(), table


if __name__ == "__main__":
    import sys
    df = build_labels()
    df.to_csv(OUT, index=False)
    print(df.source.value_counts().to_string())
    print("\nmean soft label per target:")
    print(df[df.columns[1:13]].mean().round(2).to_string())
    print("\nfold sizes:", df.fold.value_counts().sort_index().tolist())

    if "--calibrate" in sys.argv:
        cal, table = build_calibrated(df)
        cal.to_csv(CAL_OUT, index=False)
        print(f"\nP(gold = 1) per LLM bucket (shrunk, strength {PRIOR_STRENGTH}) -> {CAL_OUT.name}:")
        print(table.round(2).to_string())
