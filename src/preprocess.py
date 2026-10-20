"""Turn raw DICOM studies into small fixed-size uint8 volumes.

For each study we pick ONE series per plane (Sagittal / Coronal / Axial),
preferring fluid-sensitive + fat-suppressed sequences (where tears and bone
marrow edema show up brightest), then resize to DEPTH x SIZE x SIZE uint8 and
save data/processed/<StudyUID>.npz with keys 'sag', 'cor', 'ax'.

Usage: python src/preprocess.py [--size 256] [--depth 32] [--workers 6] [--shard 0/4] [--split test]

Already-processed studies are skipped, so it is safe to stop and re-run. --shard k/n
processes only every n-th study (offset k) so a big run can be split across several
Kaggle sessions.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from dicom_utils import load_series, normalize_to_uint8, resize_volume

from paths import RAW, PROCESSED as OUT  # overridable via RSNA_RAW / RSNA_PROCESSED

PLANES = {"Sagittal": "sag", "Coronal": "cor", "Axial": "ax"}


def pick_series(series_df: pd.DataFrame, study_dir: Path) -> dict[str, str]:
    """Return {plane_key: SeriesInstanceUID} choosing the best available series per plane."""
    chosen = {}
    for plane, key in PLANES.items():
        cands = series_df[series_df.Anatomical_Plane == plane].copy()
        cands = cands[cands.SeriesInstanceUID.map(lambda s: (study_dir / s).is_dir())]
        if cands.empty:
            continue
        cands["n_slices"] = cands.SeriesInstanceUID.map(lambda s: len(list((study_dir / s).glob("*.dcm"))))
        # rank: fluid-sensitive first, then fat-sat, then most slices
        cands = cands.sort_values(["Fluid_Sensitive", "Fat_Suppression", "n_slices"], ascending=False)
        chosen[key] = cands.SeriesInstanceUID.iloc[0]
    return chosen


def process_study(args) -> dict:
    study_uid, series_df, size, depth, split = args
    study_dir = RAW / f"{split}_series" / study_uid
    out_path = OUT / f"{study_uid}.npz"
    if out_path.exists():
        return {"study": study_uid, "status": "cached"}
    try:
        chosen = pick_series(series_df, study_dir)
        arrays, meta = {}, {}
        for key, series_uid in chosen.items():
            vol = load_series(study_dir / series_uid)
            meta[key] = {"series": series_uid, "raw_shape": list(vol.shape)}
            arrays[key] = resize_volume(normalize_to_uint8(vol), size, depth)
        np.savez_compressed(out_path, **arrays)
        (OUT / f"{study_uid}.json").write_text(json.dumps(meta))
        return {"study": study_uid, "status": "ok", "planes": sorted(arrays)}
    except Exception as e:  # noqa: BLE001
        return {"study": study_uid, "status": f"error: {e!r}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--depth", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th study starting at k")
    ap.add_argument("--limit", type=int, default=None, help="only the first N studies (for testing)")
    ap.add_argument("--split", default="train", choices=["train", "test"],
                    help="train -> train_series.csv + train_series/; test -> test_series.csv + test_series/")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    series = pd.read_csv(RAW / f"{args.split}_series.csv")
    studies = sorted(p.name for p in (RAW / f"{args.split}_series").iterdir() if p.is_dir())

    # Local partial downloads only: skip studies whose file count doesn't match the
    # manifest yet. On Kaggle the full data is mounted and there is no manifest.
    manifest_path = RAW / "file_manifest.csv"
    if manifest_path.exists() and args.split == "train":
        manifest = pd.read_csv(manifest_path)
        manifest = manifest[manifest.name.str.startswith("train_series/")]
        expected = manifest.name.str.split("/").str[1].value_counts()
        complete = [s for s in studies if len(list((RAW / "train_series" / s).rglob("*.dcm"))) >= expected.get(s, 1e9)]
        print(f"{len(complete)}/{len(studies)} studies fully downloaded")
        studies = complete

    k, n = map(int, args.shard.split("/"))
    studies = studies[k::n]
    if args.limit:
        studies = studies[: args.limit]
    todo = [s for s in studies if not (OUT / f"{s}.npz").exists()]
    print(f"shard {k}/{n}: {len(studies)} studies, {len(studies) - len(todo)} already done, {len(todo)} to do")

    by_study = dict(tuple(series.groupby("StudyInstanceUID")))
    jobs = [(s, by_study.get(s, series.iloc[0:0]), args.size, args.depth, args.split) for s in todo]

    with Pool(args.workers) as pool:
        results = list(tqdm(pool.imap_unordered(process_study, jobs), total=len(jobs)))
    status = pd.Series([r["status"].split(":")[0] for r in results]).value_counts()
    print(status.to_string())
    for r in results:
        if r["status"].startswith("error"):
            print(r)


if __name__ == "__main__":
    main()
