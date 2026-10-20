"""Score a relabel_*.csv (from the kaggle/relabel notebook) against the gold labels.

Compares, study by study, the open-LLM grades with the radiologists' gold labels and with the
old public GPT labels, so each prompt version gets judged the same way.

    python src/score_relabel.py data/relabel_v2/relabel_tune.csv
    python src/score_relabel.py data/relabel_v2/relabel_tune.csv --show Effusion
"""
import argparse
import json
import re

import pandas as pd
from sklearn.metrics import roc_auc_score

TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
           "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
GRADES = ["not_mentioned", "absent", "possible", "mild", "present"]
# rough first-guess score per grade, only to get an AUC; the real mapping gets fitted on gold later
SCORE = {"not_mentioned": 0.05, "absent": 0.0, "possible": 0.4, "mild": 0.6, "present": 1.0}


def key_of(name):
    """'Medial_Meniscus' / 'medial meniscus' -> same key."""
    return re.sub(r"[\s_]+", " ", str(name)).strip().lower()


def grades_from_raw(raw):
    """Re-parse the model's raw answer, so old CSVs benefit from parser fixes too."""
    m = re.search(r"\{.*\}", str(raw), re.S)
    try:
        js = {key_of(k): v for k, v in json.loads(m.group(0)).items()} if m else {}
    except json.JSONDecodeError:
        js = {}
    out = {}
    for t in TARGETS:
        v = js.get(key_of(t), "")
        g = str((v.get("grade") if isinstance(v, dict) else v) or "").strip().lower().replace(" ", "_")
        if g not in GRADES:
            if re.search(r"small|mild|minimal|trace|slight|low|partial|leve|gering", g):
                g = "mild"
            elif re.search(r"large|moderate|severe|high|complete|extensive|tear|contusion|present", g):
                g = "present"
            else:
                g = "not_mentioned"
        out[t] = g
        out[t + "_quote"] = v.get("quote", "") if isinstance(v, dict) else ""
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--show", help="print grade vs gold for one target")
    a = ap.parse_args()

    r = pd.read_csv(a.csv)
    q = pd.DataFrame([grades_from_raw(x) for x in r.raw], index=r.StudyInstanceUID)
    gold = pd.read_csv("data/labels.csv").set_index("StudyInstanceUID").loc[q.index]
    old = pd.read_csv("data/external/llm_labels_full.csv")
    old = old.set_index(old.columns[0]).loc[q.index]

    rows = []
    for t in TARGETS:
        y = gold[t]
        ok = 0 < y.sum() < len(y)  # AUC needs both classes
        rows.append({"target": t, "n_pos": int(y.sum()),
                     "new": roc_auc_score(y, q[t].map(SCORE)) if ok else float("nan"),
                     "old_gpt": roc_auc_score(y, old[t]) if ok else float("nan"),
                     # two labellers averaged: their mistakes differ, so some cancel out
                     "avg": roc_auc_score(y, (q[t].map(SCORE) + old[t]) / 2) if ok else float("nan")})
    df = pd.DataFrame(rows).round(3)
    print(f"{len(q)} studies\n" + df.to_string(index=False))
    print(f"macro  new {df.new.mean():.3f}   old_gpt {df.old_gpt.mean():.3f}   avg {df.avg.mean():.3f}")

    print("\nHow often each grade is really positive (all findings pooled):")
    long = pd.DataFrame({"grade": q[TARGETS].values.ravel(), "gold": gold[TARGETS].values.ravel()})
    print(long.groupby("grade").gold.agg(n="size", positive_rate="mean").reindex(GRADES).round(2))

    if a.show:
        t = a.show
        print(f"\n{t}:\n", pd.crosstab(q[t], gold[t]))
        print(pd.DataFrame({"grade": q[t], "quote": q[t + "_quote"].str[:60], "gold": gold[t]})
              .sort_values("gold").to_string())


if __name__ == "__main__":
    main()
