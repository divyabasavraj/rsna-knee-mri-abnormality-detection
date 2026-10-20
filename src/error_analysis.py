"""Where does the model go wrong? Error analysis on out-of-fold (OOF) predictions.

Needs no GPU: it only reads CSVs. For every target it answers
  1. How much signal is in the labels?  (# positives, % "report didn't mention it")
  2. How good are the LLM labels?        (AUC of the LLM label vs radiologist gold, 58 studies)
  3. Where is the model weak?            (AUC on all studies vs only studies where the report
                                          explicitly mentioned the finding vs gold-only)
  4. Does it depend on report language?  (the LLM read reports in ~6 languages)
  5. Can it tell medial from lateral?    (studies with exactly one torn meniscus)
  6. Does the sagittal series matter?    (fluid-sensitive / fat-sat sagittal available or not)
and prints the most confident mistakes so we can read the reports behind them.

Usage:
  python src/error_analysis.py                                   # latest resnet18 4-fold run
  python src/error_analysis.py --oof-dir models/<run>            # any run with oof_fold*.csv
  python src/error_analysis.py --target "Lateral Meniscus" --show 5
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from dataset import TARGETS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OOF = ROOT / "models" / "kaggle_resnet18_e10_4fold" / "models" / "resnet18_e10"

# Tiny language guesser: count very common words of each language and take the winner.
# Good enough to split ~4,400 radiology reports into groups; no extra library needed.
STOPWORDS = {
    "english": {"the", "and", "with", "of", "is", "no", "there", "normal", "intact"},
    "spanish": {"de", "la", "el", "con", "sin", "del", "los", "las", "y", "se"},
    "dutch": {"het", "een", "van", "geen", "met", "is", "de", "en", "niet"},
    "french": {"le", "les", "des", "du", "une", "avec", "pas", "et", "est"},
    "german": {"der", "die", "das", "und", "mit", "kein", "keine", "ist", "im"},
    "portuguese": {"do", "da", "com", "sem", "os", "as", "em", "não", "e"},
    "italian": {"il", "della", "con", "non", "del", "e", "di", "si"},
    "turkish": {"ve", "ile", "izlendi", "izlenmektedir", "bulgular", "olarak", "bir", "diz", "mrg"},
    "croatian": {"je", "se", "na", "su", "bez", "nalazi", "koljena", "uredan", "vidi", "lijevo", "desnog"},
}


def guess_language(text: str) -> str:
    text = str(text).lower()
    letters = re.findall(r"[^\W\d_]", text)
    # non-Latin alphabets are easy: just look at which script most letters are in
    for lang, lo, hi in [("greek", "\u0370", "\u03ff"), ("russian", "\u0400", "\u04ff")]:
        if letters and sum(lo <= c <= hi for c in letters) > 0.5 * len(letters):
            return lang
    words = re.findall(r"[^\W\d_]+", text)
    if not words:
        return "unknown"
    scores = {lang: sum(w in sw for w in words) / len(words) for lang, sw in STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0.03 else "other"


def auc(y, p):
    """AUC after rounding soft labels to 0/1; NaN when only one class is present."""
    y = np.round(np.asarray(y, dtype=float))
    ok = ~np.isnan(y)
    y, p = y[ok], np.asarray(p)[ok]
    return roc_auc_score(y, p) if len(y) > 1 and y.min() != y.max() else np.nan


def load(oof_dir: Path) -> pd.DataFrame:
    """One row per study: model predictions (pred_*), our training labels, raw LLM labels, gold, report."""
    oof = pd.concat(pd.read_csv(f) for f in sorted(oof_dir.glob("oof*.csv")))
    labels = pd.read_csv(ROOT / "data" / "labels.csv").set_index("StudyInstanceUID")
    raw_llm = pd.read_csv(ROOT / "data" / "external" / "llm_labels_full.csv").set_index("StudyInstanceUID")
    train = pd.read_csv(ROOT / "data" / "raw" / "train.csv").set_index("StudyInstanceUID")

    df = oof.set_index("StudyInstanceUID")[TARGETS].add_prefix("pred_")
    df = df.join(labels[TARGETS + ["source"]])                 # what we trained on
    df = df.join(raw_llm[TARGETS].add_prefix("llm_"))          # 0.5 = "not mentioned"
    df = df.join(train[TARGETS].add_prefix("gold_"))           # NaN except 58 studies
    df["report"] = train["Report"]
    df["lang"] = df.report.map(guess_language)
    return df


def per_target_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    gold = df[df.source == "gold"]
    for t in TARGETS:
        y, p, raw = df[t], df[f"pred_{t}"], df[f"llm_{t}"]
        mentioned = raw != 0.5          # the report explicitly said yes or no
        rows.append({
            "target": t,
            "positives": int((y >= 0.5).sum()),
            "pos_%": 100 * (y >= 0.5).mean(),
            "not_mentioned_%": 100 * (~mentioned).mean(),
            "auc_all": auc(y, p),
            "auc_mentioned": auc(y[mentioned], p[mentioned]),
            "auc_gold": auc(gold[f"gold_{t}"], gold[f"pred_{t}"]),
            "llm_vs_gold": auc(gold[f"gold_{t}"], gold[f"llm_{t}"]),
            "gold_pos": int((gold[f"gold_{t}"] == 1).sum()),
            # gold says positive but the LLM label says "not mentioned" -> we trained it as negative
            "gold_pos_llm_silent": int(((gold[f"gold_{t}"] == 1) & (gold[f"llm_{t}"] == 0.5)).sum()),
        })
    return pd.DataFrame(rows).set_index("target").sort_values("auc_all")


def by_language(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lang, g in df.groupby("lang"):
        aucs = [auc(g[t], g[f"pred_{t}"]) for t in TARGETS]
        rows.append({"lang": lang, "studies": len(g), "macro_auc": np.nanmean(aucs),
                     "lat_meniscus": auc(g["Lateral Meniscus"], g["pred_Lateral Meniscus"]),
                     "mcl": auc(g["MCL"], g["pred_MCL"]),
                     "gold_studies": int((g.source == "gold").sum())})
    return pd.DataFrame(rows).set_index("lang").sort_values("studies", ascending=False)


def meniscus_side_check(df: pd.DataFrame) -> dict:
    """Among knees with exactly ONE torn meniscus, does the model put the tear on the right side?

    score = pred_LM - pred_MM; AUC of that score for "the torn one is lateral". 0.5 = can't tell the
    sides apart, 1.0 = always right. Also: how correlated the two predictions are vs the two labels -
    a model that just learns "some meniscus is torn" makes LM and MM predictions move together."""
    lm, mm = np.round(df["Lateral Meniscus"]), np.round(df["Medial Meniscus"])
    one = df[(lm + mm) == 1]
    is_lat = np.round(one["Lateral Meniscus"])
    side = auc(is_lat, one["pred_Lateral Meniscus"] - one["pred_Medial Meniscus"])
    lm_only = auc(is_lat, one["pred_Lateral Meniscus"])  # stricter: the LM prediction on its own (Day 3 metric)
    both = df[["Lateral Meniscus", "Medial Meniscus"]].notna().all(axis=1)
    d = df[both]
    return {"studies_one_tear": len(one), "which_side_auc": side, "lm_pred_alone_auc": lm_only,
            "corr_pred": d["pred_Lateral Meniscus"].corr(d["pred_Medial Meniscus"]),
            "corr_label": d["Lateral Meniscus"].corr(d["Medial Meniscus"])}


def by_sagittal_series(df: pd.DataFrame) -> pd.DataFrame:
    """Macro / meniscus / MCL AUC split by the best sagittal series the study offers.
    preprocess.py picks fluid-sensitive > fat-suppressed > most slices, so this is what the model saw."""
    series = pd.read_csv(ROOT / "data" / "raw" / "train_series.csv")
    sag = series[series.Anatomical_Plane == "Sagittal"].groupby("StudyInstanceUID")[["Fluid_Sensitive", "Fat_Suppression"]].max()
    kind = np.where(sag.Fluid_Sensitive == 1, "fluid-sensitive",
                    np.where(sag.Fat_Suppression == 1, "fat-sat only", "neither"))
    d = df.join(pd.Series(kind, index=sag.index, name="sag_kind"))
    rows = []
    for k, g in d.groupby("sag_kind"):
        rows.append({"sagittal": k, "studies": len(g),
                     "macro_auc": np.nanmean([auc(g[t], g[f"pred_{t}"]) for t in TARGETS]),
                     "lat_meniscus": auc(g["Lateral Meniscus"], g["pred_Lateral Meniscus"]),
                     "med_meniscus": auc(g["Medial Meniscus"], g["pred_Medial Meniscus"]),
                     "acl": auc(g["ACL"], g["pred_ACL"])})
    return pd.DataFrame(rows).set_index("sagittal")


def show_mistakes(df: pd.DataFrame, target: str, n: int):
    """Most confident false positives and false negatives, with the start of the report."""
    d = df[df[target].notna()].copy()
    d["err"] = d[f"pred_{target}"] - np.round(d[target])
    for title, part in [("model says YES, label says no", d.nlargest(n, "err")),
                        ("model says NO, label says yes", d.nsmallest(n, "err"))]:
        print(f"\n--- {target}: {title} ---")
        for uid, r in part.iterrows():
            print(f"pred {r[f'pred_{target}']:.2f}  label {r[target]:.2f}  raw-llm {r[f'llm_{target}']:.2f}  "
                  f"[{r.lang}]  {uid[-12:]}")
            print("   ", re.sub(r"\s+", " ", str(r.report))[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF)
    ap.add_argument("--target", default="Lateral Meniscus", help="target to print mistakes for")
    ap.add_argument("--show", type=int, default=3, help="mistakes to print per direction (0 = none)")
    args = ap.parse_args()

    df = load(args.oof_dir)
    df = df[df.source != "none"]  # 71 studies with no usable label at all
    pd.set_option("display.width", 200)
    print(f"{len(df)} studies from {args.oof_dir}\n")
    print("== per target (weakest first) ==")
    print(per_target_table(df).round(3).to_string())
    print("\n== by report language ==")
    print(by_language(df).round(3).to_string())
    print("\n== medial vs lateral meniscus (exactly one torn) ==")
    print({k: round(float(v), 3) if k != "studies_one_tear" else v for k, v in meniscus_side_check(df).items()})
    print("\n== by sagittal series type ==")
    print(by_sagittal_series(df).round(3).to_string())
    if args.show:
        show_mistakes(df, args.target, args.show)


if __name__ == "__main__":
    main()
