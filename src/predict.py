"""Predict the 12 abnormalities for a set of preprocessed studies and write submission.csv.

Usage: python src/predict.py --models models/<run> [models/<run2> ...] [--weights 0.7 0.3]
                             [--processed <npz folder per run>] --studies data/raw/test.csv --out submission.csv

* Loads every fold*.pt in each --models folder (the backbone name is stored in the
  checkpoint, so no internet / pretrained download is needed).
* Folds of one run are averaged first; then the runs are blended with --weights (one number
  per --models folder, same order). No --weights = every run counts equally. Example: a
  0.7/0.3 convnext/resnet18 blend scored best on out-of-fold predictions (src/blend_oof.py).
* Test-time augmentation: each study is scored as-is and mirrored left-right, then averaged.
  Exception: "canonical" models (trained with --canonical) see the knee flipped to the
  standard medial-side layout from --orientation, and are NOT mirrored (a mirror would swap
  medial and lateral). Old and canonical models can be mixed in one ensemble.
* Image size: each run reads its test volumes from its own --processed folder (default: PROCESSED
  for every run), so a 256 px run and a 384 px run can be blended - preprocess the test set once
  per size. Checkpoints that store their training size (train.py from 2026-10-08) are checked
  against the volumes, because a CNN would happily run a 384 px model on 256 px images.
* Studies with no .npz (preprocessing failed) get the training-set prevalence per target,
  so the file is always complete and valid.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from dataset import TARGETS, KneeDataset  # noqa: E402
from model import KneeModel  # noqa: E402
from orientation import PLANES, load_orientation  # noqa: E402
from paths import PROCESSED  # noqa: E402

# fraction positive in the labelled training data - used only as a fallback for missing studies
PRIOR = {
         "ACL": 0.280,
         "MCL": 0.205,
         "Medial Meniscus": 0.466,
         "Lateral Meniscus": 0.248,
         "Medial OA": 0.338,
         "Lateral OA": 0.237,
         "PF OA": 0.416,
         "Effusion": 0.463,
         "Synovitis": 0.196,
         "Baker's": 0.294,
         "Contusion": 0.273,
         "Fracture": 0.134}


def load_models(model_dirs, device):
    """Returns a list of (model, canonical, run_index, size) - run_index says which --models folder it came
    from, size is the training image size (None for checkpoints older than 2026-10-08)."""
    models = []
    for run_i, d in enumerate(model_dirs):
        for ck_path in sorted(Path(d).glob("fold*.pt")):
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            canonical = ck.get("canonical", False)  # older checkpoints don't have the key
            m = KneeModel(ck["backbone"], pretrained=False, pos_embed=canonical)
            m.load_state_dict(ck["state_dict"])
            models.append((m.to(device).eval(), canonical, run_i, ck.get("size")))
            print(f"loaded {ck_path}  (val_auc {ck.get('auc', float('nan')):.4f}, canonical={canonical}, "
                  f"size={ck.get('size', '?')})")
    if not models:
        raise SystemExit("no fold*.pt files found in " + ", ".join(map(str, model_dirs)))
    return models


def to_canonical(x, uids, orient):
    """Flip each study's planes into the standard medial-side layout (same rule as training)."""
    x = x.clone()
    for b, uid in enumerate(uids):
        for p, plane in enumerate(PLANES):
            axis, flip = orient.get(uid, {}).get(plane, (-1, 0))
            if flip and axis >= 0:
                x[b, p] = torch.flip(x[b, p], dims=[axis])  # x[b, p] is (D, H, W)
    return x


@torch.no_grad()
def run_sums(models, df, root, device, n_runs, batch_size=4, workers=2, tta=True, orient=None):
    """One pass over the npz files in `root` with the given models (all read the same folder).
    Returns per-run prediction sums (n_runs, N, 12) and how many predictions went into each sum."""
    # shuffle=False, so batch i holds rows i*batch_size ... of df - that's how we know each study's id
    loader = DataLoader(KneeDataset(df, root=root), batch_size=batch_size, num_workers=workers)
    uids = df.StudyInstanceUID.tolist()
    use_amp = device.type == "cuda"
    sums, n = [], torch.zeros(n_runs, device=device)
    for i, (x, _, _) in enumerate(loader):
        x = x.to(device)
        views = {False: [x, torch.flip(x, dims=[-1])] if tta else [x]}  # old models: as-is + mirror
        if any(c for _, c, _, _ in models):
            views[True] = [to_canonical(x, uids[i * batch_size:i * batch_size + len(x)], orient)]
        s = torch.zeros(n_runs, x.shape[0], len(TARGETS), device=device)
        n.zero_()  # same count for every batch, so keeping the last batch's count is enough
        for m, canonical, r, _ in models:
            for v in views[canonical]:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    s[r] += torch.sigmoid(m(v).float())
                n[r] += 1
        sums.append(s)
    return torch.cat(sums, dim=1), n


def predict(models, df, device, batch_size=4, workers=2, tta=True, orient=None, weights=None, roots=None):
    """roots: npz folder per run (index = run); None = PROCESSED for every run."""
    n_runs = max(r for _, _, r, _ in models) + 1
    roots = [PROCESSED] * n_runs if roots is None else [Path(r) for r in roots]
    weights = np.ones(n_runs) if weights is None else np.asarray(weights, dtype=float)
    weights = torch.tensor(weights / weights.sum(), dtype=torch.float32, device=device)  # make them sum to 1
    run_sum = torch.zeros(n_runs, len(df), len(TARGETS), device=device)
    run_n = torch.zeros(n_runs, device=device)
    # one pass per distinct folder (= per image size); runs that share a folder share the pass
    for root in dict.fromkeys(roots):
        group = [mod for mod in models if roots[mod[2]] == root]
        s, n = run_sums(group, df, root, device, n_runs, batch_size, workers, tta, orient)
        run_sum += s
        run_n += n
    # each run's folds (and TTA views) are averaged on their own first, then the runs are blended
    run_mean = run_sum / run_n[:, None, None]
    probs = (weights[:, None, None] * run_mean).sum(0)
    return probs.cpu().numpy()


def check_sizes(models, roots, uid):
    """Stop if a checkpoint that knows its training size would see test volumes of another size."""
    for _, _, r, size in models:
        got = int(np.load(Path(roots[r]) / f"{uid}.npz")["sag"].shape[-1])
        if size is not None and size != got:
            raise SystemExit(f"run {r} was trained at {size} px but {roots[r]} holds {got} px volumes - "
                             f"preprocess the test set with --size {size} and pass that folder via --processed")
    for r, root in enumerate(roots):
        print(f"run {r}: test volumes from {root} "
              f"({int(np.load(Path(root) / f'{uid}.npz')['sag'].shape[-1])} px)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="one or more models/<run> folders")
    ap.add_argument("--weights", nargs="+", type=float, default=None,
                    help="one blend weight per --models folder (same order); default = equal")
    ap.add_argument("--processed", nargs="+", default=None,
                    help="npz folder per --models folder (same order), e.g. 256 px and 384 px test volumes; "
                         "default = PROCESSED (RSNA_PROCESSED) for every run")
    ap.add_argument("--studies", required=True, help="csv with a StudyInstanceUID column (test.csv)")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--orientation", default=None,
                    help="orientation csv for these studies (src/orientation.py --split test); required by canonical models")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("device", device)
    if args.weights is not None and len(args.weights) != len(args.models):
        raise SystemExit(f"--weights has {len(args.weights)} numbers but --models has {len(args.models)} folders")
    if args.processed is not None and len(args.processed) != len(args.models):
        raise SystemExit(f"--processed has {len(args.processed)} folders but --models has {len(args.models)}")
    roots = [Path(p) for p in args.processed] if args.processed else [PROCESSED] * len(args.models)
    models = load_models(args.models, device)
    if args.weights is not None:
        print("blend weights:", dict(zip(args.models, args.weights)))
    orient = load_orientation(args.orientation) if args.orientation else {}
    if any(c for _, c, _, _ in models) and not orient:
        raise SystemExit("canonical models need --orientation <csv> (run src/orientation.py --split test)")

    studies = pd.read_csv(args.studies)[["StudyInstanceUID"]].drop_duplicates()
    # a study counts as preprocessed only if every run's folder has it
    have = studies.StudyInstanceUID.map(lambda s: all((r / f"{s}.npz").exists() for r in roots))
    print(f"{have.sum()}/{len(studies)} studies preprocessed; {(~have).sum()} will get prior values")

    # KneeDataset expects the target columns to exist; NaN = unknown, which is fine for inference
    df = studies[have].copy()
    for t in TARGETS:
        df[t] = np.nan
    if orient:
        print(f"orientation known for {df.StudyInstanceUID.isin(orient).sum()}/{len(df)} studies")
    if len(df):
        check_sizes(models, roots, df.StudyInstanceUID.iloc[0])
    probs = predict(models, df, device, args.batch_size, args.workers, tta=not args.no_tta, orient=orient,
                    weights=args.weights, roots=roots) if len(df) else np.zeros((0, len(TARGETS)))

    sub = studies.copy()
    for j, t in enumerate(TARGETS):
        sub[t] = PRIOR[t]
    sub.loc[have.values, TARGETS] = probs
    sub.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(sub)} rows\n{sub[TARGETS].describe().loc[['mean', 'min', 'max']].round(3).to_string()}")


if __name__ == "__main__":
    main()
