"""How trustworthy are our training labels? Compare the public LLM labels with the 58 gold studies.

The LLM read each report and gave a soft score per target:
  > 0.5  = "report says it's there" (0.6 .. 0.95 = how sure)
  = 0.5  = "report doesn't mention it"   (labels.py turns this into 0.1)
  < 0.5  = "report says it's absent"
The gold labels are radiologists looking at the *images*, so they are the truth we're scored against.

Sections:
  1. per-target table: prevalence, AUC, and the two ways a label can be wrong
     (missed = gold positive but LLM said no / not mentioned; false alarm = gold negative, LLM said yes)
  2. medial <-> lateral swaps (menisci and OA): did the LLM put the finding on the wrong side?
  3. errors by report language
  4. every wrong label with the report text, so we can see WHY (--show N per target)

Usage:
  python src/label_audit.py                 # tables only
  python src/label_audit.py --show 3        # + up to 3 example reports per target
  python src/label_audit.py --target Synovitis --show 10
"""
import argparse
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "raw" / "train.csv"
LLM_CSV = ROOT / "data" / "external" / "llm_labels_full.csv"

# Words that are common in each language's radiology reports - crude, but good enough to group reports.
LANG_WORDS = {
    "es": ["rodilla", "menisco", "derrame", "ligamento cruzado", "rotura", "resultados"],
    "nl": ["knie", "meniscus", "vocht", "kruisband", "geen", "conclusie"],
    "de": ["kniegelenk", "innenmeniskus", "außenmeniskus", "erguss", "kreuzband", "kein"],
    "fr": ["genou", "ménisque", "épanchement", "ligament croisé", "pas de"],
    "en": ["knee", "meniscus", "effusion", "ligament", "tear", "impression"],
}


def guess_language(text: str) -> str:
    t = text.lower()
    scores = {lang: sum(w in t for w in words) for lang, words in LANG_WORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "other"


def llm_call(score: float) -> str:
    """Turn the LLM's soft score into its 'verdict'."""
    if score > 0.5:
        return "yes"
    if score < 0.5:
        return "no"
    return "not mentioned"


def per_target_table(gold: pd.DataFrame, llm: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    rows = []
    for t in targets:
        y, s = gold[t].astype(int), llm[t]
        pos, neg = y == 1, y == 0
        said_yes = s > 0.5
        rows.append({
            "target": t,
            "gold_pos": int(pos.sum()),
            "AUC": roc_auc_score(y, s) if y.nunique() > 1 else np.nan,
            # of the real positives, how many did the LLM miss, and how (said 'no' vs never mentioned)?
            "missed": int((pos & ~said_yes).sum()),
            "  of which not-mentioned": int((pos & (s == 0.5)).sum()),
            # of the real negatives, how many did the LLM call positive?
            "false_alarm": int((neg & said_yes).sum()),
            "wrong_total": int((pos & ~said_yes).sum() + (neg & said_yes).sum()),
        })
    df = pd.DataFrame(rows).set_index("target")
    df["recall"] = 1 - df["missed"] / df["gold_pos"]
    return df.sort_values("AUC")


def side_swaps(gold: pd.DataFrame, llm: pd.DataFrame, med: str, lat: str) -> dict:
    """Among studies where gold has exactly one side positive, what did the LLM say for each side?"""
    out = {}
    for truth, other in [(med, lat), (lat, med)]:
        only = (gold[truth] == 1) & (gold[other] == 0)
        n = int(only.sum())
        right_side = (llm.loc[only, truth] > 0.5)
        wrong_side = (llm.loc[only, other] > 0.5)
        out[f"only {truth} (n={n})"] = {
            "LLM said correct side": int(right_side.sum()),
            "LLM ALSO/ONLY said other side": int(wrong_side.sum()),
            "LLM said wrong side ONLY (swap)": int((wrong_side & ~right_side).sum()),
        }
    return out


def show_errors(gold, llm, reports, t: str, n: int) -> None:
    y, s = gold[t], llm[t]
    wrong = ((y == 1) & (s <= 0.5)) | ((y == 0) & (s > 0.5))
    ids = wrong[wrong].index[:n]
    if len(ids) == 0:
        return
    print(f"\n----- {t}: {int(wrong.sum())} wrong, showing {len(ids)} -----")
    for uid in ids:
        kind = "MISSED" if y[uid] == 1 else "FALSE ALARM"
        print(f"\n[{kind}] gold={int(y[uid])}  LLM={s[uid]:.2f} ({llm_call(s[uid])})  lang={guess_language(reports[uid])}  {uid[-12:]}")
        # highlight sentences that mention the target's key word, then show the start of the report
        key = {"Medial Meniscus": r"menis|menisk", "Lateral Meniscus": r"menis|menisk", "ACL": r"cruz|kruis|kreuz|crois|acl|cruciate",
               "MCL": r"colateral|collateral|collat|mcl|innenband", "Synovitis": r"sinov|synov", "Effusion": r"derrame|vocht|erguss|épanch|effusion|hydrops",
               "Baker's": r"baker|popl", "Contusion": r"contus|edema|oedem|ödem|bone bruise|kneuz", "Fracture": r"fract|fraktur|breuk",
               "Medial OA": r"condro|chondr|artros|arthros|gonart", "Lateral OA": r"condro|chondr|artros|arthros|gonart",
               "PF OA": r"rotul|patel|femoropat|retropat"}.get(t, t.lower())
        sentences = re.split(r"(?<=[.;:\n])\s+", reports[uid])
        hits = [x for x in sentences if re.search(key, x, re.I)]
        for h in hits[:4]:
            print(textwrap.fill("  > " + h.strip(), 110, subsequent_indent="    "))
        if not hits:
            print(textwrap.fill("  (no sentence matches; start of report) " + reports[uid][:300], 110, subsequent_indent="    "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0, help="example wrong labels to print per target")
    ap.add_argument("--target", default=None, help="only show examples for this target")
    args = ap.parse_args()

    train = pd.read_csv(TRAIN).set_index("StudyInstanceUID")
    targets = list(train.columns[1:])
    gold = train[train[targets].notna().all(axis=1)][targets]
    reports = train["Report"]
    llm = pd.read_csv(LLM_CSV).set_index("StudyInstanceUID").loc[gold.index, targets]
    pd.set_option("display.width", 160)

    print(f"=== 1. LLM labels vs gold, {len(gold)} studies (worst AUC first) ===")
    tab = per_target_table(gold, llm, targets)
    print(tab.round(3).to_string())
    tot = tab[["missed", "false_alarm", "wrong_total"]].sum()
    print(f"\ntotal wrong labels: {tot.wrong_total} of {gold.size} ({tot.wrong_total / gold.size:.1%})"
          f"  = {tot.missed} missed + {tot.false_alarm} false alarms")
    nm = (llm == 0.5)
    print(f"'not mentioned' cells: {int(nm.values.sum())}; truly negative {(gold[nm] == 0).sum().sum()}"
          f" / positive {(gold[nm] == 1).sum().sum()}")

    print("\n=== 2. medial <-> lateral: studies where only ONE side is positive in gold ===")
    for med, lat in [("Medial Meniscus", "Lateral Meniscus"), ("Medial OA", "Lateral OA")]:
        for k, v in side_swaps(gold, llm, med, lat).items():
            print(f"  {k:32s} " + "   ".join(f"{a}: {b}" for a, b in v.items()))

    print("\n=== 3. by report language ===")
    lang = gold.index.map(lambda u: guess_language(reports[u]))
    wrong = ((gold == 1) & (llm <= 0.5)) | ((gold == 0) & (llm > 0.5))
    by = pd.DataFrame({"lang": lang, "wrong": wrong.sum(axis=1).values}).groupby("lang")["wrong"]
    print(pd.DataFrame({"studies": by.size(), "wrong labels / study": by.mean().round(2)}).to_string())
    all_lang = reports.map(guess_language).value_counts(normalize=True).round(2)
    print("(whole train set language mix: " + ", ".join(f"{k} {v:.0%}" for k, v in all_lang.items()) + ")")

    if args.show:
        for t in ([args.target] if args.target else tab.index):
            show_errors(gold, llm, reports, t, args.show)


if __name__ == "__main__":
    main()
