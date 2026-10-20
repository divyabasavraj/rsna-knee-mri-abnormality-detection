"""Train the 2.5D attention-MIL model with 4-fold cross-validation.

Only studies that have been preprocessed (data/processed/<uid>.npz) are used,
so this works on the local subset now and the full set later. For each fold:
train on the other 3 folds, validate on this one, keep the epoch with the best
macro AUC, save models/<run>/fold{k}.pt and out-of-fold predictions.

Usage:
  python src/train.py --epochs 8 --backbone resnet18            # all 4 folds
  python src/train.py --fold 0                                   # one fold
  python src/train.py --smoke                                    # 1 epoch, tiny, just to check it runs
  python src/train.py --canonical ...                            # medial side fixed + slice-position embedding

Exit code 3 = the --abort-auc safety switch fired (the run collapsed). The Kaggle notebook
uses that to retry the fold with a different --seed instead of treating it as a crash.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from dataset import TARGETS, KneeDataset  # noqa: E402
from model import KneeModel, masked_bce  # noqa: E402
from orientation import load_orientation  # noqa: E402
from paths import LABELS, MODELS, ORIENT, PROCESSED  # noqa: E402

EXIT_ABORTED = 3  # see docstring


def get_device():
    # Kaggle/Colab GPU first, then Apple Silicon, then CPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def macro_auc(y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray) -> tuple[float, dict]:
    """Mean AUC over targets, skipping targets with only one class present. Soft labels are rounded."""
    per_target = {}
    for j, name in enumerate(TARGETS):
        m = mask[:, j]
        y = np.round(y_true[m, j])
        if len(y) > 1 and y.min() != y.max():
            per_target[name] = roc_auc_score(y, y_prob[m, j])
    return (float(np.mean(list(per_target.values()))) if per_target else float("nan")), per_target


def run_epoch(model, loader, device, opt=None, sched=None, scaler=None, accum: int = 1):
    # accum = gradient accumulation: add up the gradients of `accum` batches before taking one
    # optimizer step. batch 2 x accum 2 behaves like batch 4 but only needs batch-2 memory.
    train = opt is not None
    model.train(train)
    # Mixed precision on CUDA: run the network in 16-bit floats (half the memory,
    # ~2x faster on T4/P100). The GradScaler keeps tiny gradients from underflowing.
    use_amp = device.type == "cuda"
    losses, probs, ys, masks = [], [], [], []
    n_steps, n_skipped = 0, 0
    with torch.set_grad_enabled(train):
        n_batches = len(loader)
        if train:
            opt.zero_grad()
        for i, (x, y, m) in enumerate(loader):
            x, y, m = x.to(device), y.to(device), m.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = masked_bce(logits.float(), y, m)  # loss in full precision
            if train:
                # divide so the summed gradient is the *average* over the accum batches
                part = loss / accum
                if scaler is not None:
                    scaler.scale(part).backward()
                else:
                    part.backward()
                # only step every `accum` batches (and on the last batch, so nothing is left over)
                if (i + 1) % accum == 0 or (i + 1) == n_batches:
                    if scaler is not None:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        # In the first few steps the scaler may find inf/NaN gradients (its starting
                        # scale is too big), skip opt.step() and shrink the scale. A shrunk scale =
                        # "that step was skipped", so skip the LR schedule step too, keeping them in sync.
                        scale_before = scaler.get_scale()
                        scaler.step(opt)
                        scaler.update()
                        stepped = scaler.get_scale() >= scale_before
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                        stepped = True
                    n_steps += 1
                    n_skipped += not stepped
                    if stepped:
                        sched.step()
                    opt.zero_grad()
            losses.append(loss.item())
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            ys.append(y.cpu().numpy())
            masks.append(m.cpu().numpy())
    if train and scaler is not None:
        # Diagnostic for the collapses (v9-v11): if fp16 overflows, the scaler skips many steps and
        # its scale keeps shrinking. A healthy run skips only a handful at the very start.
        print(f"  fp16: {n_skipped}/{n_steps} optimizer steps skipped, final loss scale {scaler.get_scale():g}", flush=True)
    return float(np.mean(losses)), np.concatenate(probs), np.concatenate(ys), np.concatenate(masks)


def train_fold(fold: int, df: pd.DataFrame, args, device, run_dir: Path, orient: dict | None,
               train_targets: pd.DataFrame | None = None) -> pd.DataFrame:
    if args.smoke:  # use everything for both so it works with a handful of studies
        tr_df, va_df = df, df
    else:
        tr_df, va_df = df[df.fold != fold], df[df.fold == fold]
    if train_targets is not None:
        # learn from the alternative labels, but keep va_df on the original ones so val AUC stays
        # comparable with every earlier run (the answer key must not change between experiments)
        tr_df = tr_df.copy()
        tr_df[TARGETS] = train_targets.loc[tr_df.StudyInstanceUID, TARGETS].values
    print(f"\n=== fold {fold}: train {len(tr_df)} studies, val {len(va_df)} ({va_df.is_gold.sum()} gold)")

    tr_loader = DataLoader(KneeDataset(tr_df, augment=True, orient=orient), batch_size=args.batch_size, shuffle=True,
                           num_workers=args.workers, drop_last=len(tr_df) > args.batch_size)
    va_loader = DataLoader(KneeDataset(va_df, orient=orient), batch_size=args.batch_size, num_workers=args.workers)

    core = KneeModel(args.backbone, pos_embed=args.canonical, grad_checkpoint=args.grad_checkpoint).to(device)  # the real network; always save *this* one's weights
    model = core
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        # DataParallel: each batch is split across the GPUs (batch 4 on 2 GPUs -> 2 studies each),
        # every GPU runs a copy of the model on its half, and the gradients are summed back on GPU 0.
        # Same maths as one GPU with the same batch size, ~2x faster. Kaggle gives us 2x T4.
        model = torch.nn.DataParallel(core)
        print(f"DataParallel over {torch.cuda.device_count()} GPUs")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * math.ceil(len(tr_loader) / args.accum)  # optimizer steps, not batches
    warmup = max(1, int(0.05 * total_steps))
    # linear warmup then cosine decay to 0 - a standard, robust schedule
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))

    scaler = torch.amp.GradScaler() if device.type == "cuda" else None  # only used with mixed precision

    best_score, best_auc, best_probs = -np.inf, float("nan"), None
    aborted = False
    fold_t0 = time.time()
    for epoch in range(args.epochs):
        t0 = time.time()
        tr_loss, *_ = run_epoch(model, tr_loader, device, opt, sched, scaler, accum=args.accum)
        va_loss, probs, ys, masks = run_epoch(model, va_loader, device)
        auc, per_target = macro_auc(ys, probs, masks)
        # how different are the predictions from knee to knee? healthy ~0.1-0.2, collapsed ~0.001
        spread = float(probs.std(axis=0).mean())
        gold = va_df.is_gold.values
        gold_auc, _ = macro_auc(ys[gold], probs[gold], masks[gold]) if gold.sum() > 1 else (float("nan"), {})
        print(f"epoch {epoch:2d}  train_loss {tr_loss:.4f}  val_loss {va_loss:.4f}  "
              f"val_auc {auc:.4f}  gold_auc {gold_auc:.4f}  spread {spread:.4f}  {time.time() - t0:.0f}s  [fold {fold}]", flush=True)
        score = auc if not math.isnan(auc) else -va_loss  # AUC undefined on tiny sets -> pick by loss
        if score > best_score:
            best_score, best_auc, best_probs = score, auc, probs
            # core, not model: a DataParallel wrapper would prefix every key with "module.",
            # and predict.py (single GPU) would then fail to load the checkpoint
            torch.save({"state_dict": core.state_dict(), "backbone": args.backbone, "auc": auc,
                        "canonical": args.canonical,  # predict.py must orient test knees the same way
                        "size": args.size,  # predict.py checks the test volumes have this size
                        "per_target": per_target}, run_dir / f"fold{fold}.pt")
        if args.abort_auc and epoch == args.abort_epoch and not auc >= args.abort_auc:
            # safety switch: a run that is still near chance after a couple of epochs is not going to
            # catch up (resnet18 was 0.74 after ONE epoch) - stop it instead of burning hours of GPU quota
            print(f"ABORT: val_auc {auc:.4f} < {args.abort_auc} after epoch {epoch} - giving up on this run", flush=True)
            aborted = True
            break
        if args.max_minutes and epoch + 1 < args.epochs:
            # time guard: Kaggle kills a session at 12 h and then saves NOTHING, so stop cleanly if the
            # next epoch (assumed as long as the average so far) would run past the budget
            used = (time.time() - fold_t0) / 60
            if used + used / (epoch + 1) > args.max_minutes:
                print(f"TIME: {used:.0f} min used, next epoch would pass --max-minutes {args.max_minutes:g} - stopping", flush=True)
                break
    print(f"fold {fold} best val_auc {best_auc:.4f}")

    oof = va_df[["StudyInstanceUID", "fold", "is_gold"]].copy()
    oof[TARGETS] = best_probs
    return oof, aborted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None, help="run a single fold (default: all 4)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation steps (batch 2 + --accum 2 = effective batch 4)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--run", default=None, help="name for models/<run>/ (default: backbone + timestamp)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true", help="trade ~30%% speed for much less GPU memory")
    ap.add_argument("--train-labels", default=None,
                    help="train on this labels file instead (e.g. labels_calibrated.csv, looked up next to labels.csv); "
                         "validation is still scored against labels.csv")
    ap.add_argument("--canonical", action="store_true",
                    help="flip every knee so medial is on the same side (needs orientation csv) + slice-position embedding")
    ap.add_argument("--abort-auc", type=float, default=None,
                    help="stop the fold early if val AUC is below this after --abort-epoch (saves GPU quota on a dud run)")
    ap.add_argument("--abort-epoch", type=int, default=1, help="epoch (0-based) at which --abort-auc is checked")
    ap.add_argument("--seed", type=int, default=42,
                    help="random seed (weights of the new layers, data order, augmentation). Collapses seem to be "
                         "bad luck in the first steps, so the notebook retries a collapsed fold with another seed")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="time budget for one fold: stop before an epoch that would not finish in time (keeps the best so far)")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 1

    device = get_device()
    # every batch has the same shape, so let cuDNN time its conv algorithms once and keep the fastest
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    # log the environment: v7/v8 (09-27/28) never collapsed, v9-v11 (10-03+) mostly did with the same
    # settings, so a silent Kaggle library update is a suspect - next time the versions are in the log
    import timm
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type
    print(f"torch {torch.__version__}, timm {timm.__version__}, cuda {torch.version.cuda}, {gpu}; seed {args.seed}")

    df = pd.read_csv(LABELS)
    have_npz = {p.stem for p in PROCESSED.glob("*.npz")}
    df = df[df.StudyInstanceUID.isin(have_npz) & (df.source != "none")].reset_index(drop=True)
    print(f"device {device}; {len(df)} preprocessed studies with labels ({df.is_gold.sum()} gold)")
    # image size of the npz files (256 or 384) - stored in every checkpoint so predict.py can refuse
    # to feed a 384 px model 256 px test volumes (a CNN would run on either size without complaining)
    args.size = int(np.load(PROCESSED / f"{df.StudyInstanceUID.iloc[0]}.npz")["sag"].shape[-1])
    print(f"image size {args.size} px")

    run_name = args.run or f"{args.backbone}_{time.strftime('%m%d_%H%M')}"
    run_dir = MODELS / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    orient = None
    if args.canonical:
        orient = load_orientation(ORIENT)
        if not orient:
            raise SystemExit(f"--canonical needs {ORIENT} (run src/orientation.py first)")
        print(f"canonical orientation for {df.StudyInstanceUID.isin(orient).sum()}/{len(df)} studies")

    train_targets = None
    if args.train_labels:
        path = Path(args.train_labels)
        path = path if path.exists() else LABELS.parent / args.train_labels
        train_targets = pd.read_csv(path).set_index("StudyInstanceUID")[TARGETS]
        print(f"training on {path.name}; validating on {LABELS.name}")

    folds = [args.fold] if args.fold is not None else range(4)
    results = [train_fold(k, df, args, device, run_dir, orient, train_targets) for k in folds]
    oof = pd.concat(r[0] for r in results)
    aborted = any(r[1] for r in results)
    # one file per fold when running a single fold, so two folds training at once can't overwrite each other
    oof.to_csv(run_dir / (f"oof_fold{args.fold}.csv" if args.fold is not None else "oof.csv"), index=False)

    y = df.set_index("StudyInstanceUID").loc[oof.StudyInstanceUID, TARGETS].values
    auc, per_target = macro_auc(y, oof[TARGETS].values, ~np.isnan(y))
    print(f"\nOOF macro AUC {auc:.4f}")
    for k, v in sorted(per_target.items(), key=lambda kv: kv[1]):
        print(f"  {k:17s} {v:.3f}")
    if aborted:
        sys.exit(EXIT_ABORTED)  # outputs are saved; the exit code tells the notebook "collapsed, retry"


if __name__ == "__main__":
    main()
