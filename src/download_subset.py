"""Download a small subset of training studies for local development.

Picks: every gold-labelled study (they have real labels, ~58) plus N random
report-only studies. Files are fetched in parallel from the manifest built by
list_files.py and written under data/raw/train_series/<study>/<series>/.
Re-running skips files that are already present, so it is safe to interrupt.

Usage: python src/download_subset.py --n-random 150 --workers 8
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from tqdm import tqdm

COMP = "rsna-knee-abnormality-detection"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SUBSET_FILE = RAW / "subset_studies.csv"  # which studies are local; used by later steps


def pick_studies(n_random: int, seed: int) -> pd.DataFrame:
    train = pd.read_csv(RAW / "train.csv")
    targets = train.columns[2:]
    is_gold = train[targets].notna().all(axis=1)
    gold = train[is_gold]
    rest = train[~is_gold].sample(n=n_random, random_state=seed)
    picked = pd.concat([gold, rest])[["StudyInstanceUID"]].copy()
    picked["is_gold"] = [True] * len(gold) + [False] * len(rest)
    return picked


def download_one(api, name: str) -> tuple[str, bool, str]:
    # name looks like train_series/<study>/<series>/<sop>.dcm ; API saves basename into `path`
    dest_dir = RAW / os.path.dirname(name)
    dest = RAW / name
    if dest.exists():
        return name, True, "cached"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            api.competition_download_file(COMP, name, path=str(dest_dir), force=True, quiet=True)
            return name, True, ""
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    return name, False, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=150)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest = pd.read_csv(RAW / "file_manifest.csv")
    manifest = manifest[manifest.name.str.startswith("train_series/")].copy()
    manifest["study"] = manifest.name.str.split("/").str[1]

    if SUBSET_FILE.exists():  # keep the same subset across re-runs
        picked = pd.read_csv(SUBSET_FILE)
    else:
        picked = pick_studies(args.n_random, args.seed)
        picked.to_csv(SUBSET_FILE, index=False)

    # the manifest may still be being built (alphabetical); only studies strictly before the
    # last listed one are guaranteed complete. Re-run later to pick up the rest.
    last_listed = manifest.study.max()
    ready = picked[picked.StudyInstanceUID < last_listed]
    files = manifest[manifest.study.isin(ready.StudyInstanceUID)]
    print(f"{len(ready)}/{len(picked)} studies listed so far, {len(files)} files, {files.bytes.sum() / 1e9:.1f} GB")

    api = KaggleApi()
    api.authenticate()
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(download_one, api, n) for n in files.name]
        for fut in tqdm(as_completed(futs), total=len(futs), unit="file"):
            name, ok, msg = fut.result()
            if not ok:
                failed.append((name, msg))
    print(f"done, {len(failed)} failed")
    for name, msg in failed[:10]:
        print("  ", name, msg)


if __name__ == "__main__":
    main()
