"""PyTorch Dataset that serves preprocessed studies as (3 planes, depth, H, W) tensors."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from orientation import apply_orientation  # noqa: E402
from paths import PROCESSED  # noqa: E402  (overridable via RSNA_PROCESSED env var)

PLANES = ["sag", "cor", "ax"]
TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


class KneeDataset(Dataset):
    """labels_df: columns StudyInstanceUID + the 12 targets (0/1, NaN allowed = unknown).

    orient: None = old behaviour (volumes as stored, random left-right flip augmentation).
            A dict from orientation.load_orientation() = "canonical" mode: every knee is
            flipped so the medial side is at the high-index end, and the random flip is
            switched OFF (it would undo exactly the information we just added).
    root:   folder with the <StudyUID>.npz files (default: PROCESSED). predict.py passes a
            different folder per run, so 256 px and 384 px models can share one ensemble.
    """

    def __init__(self, labels_df: pd.DataFrame, augment: bool = False, orient: dict | None = None,
                 root: Path | None = None):
        self.df = labels_df.reset_index(drop=True)
        self.augment = augment
        self.orient = orient
        self.root = Path(root) if root is not None else PROCESSED

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        z = np.load(self.root / f"{row.StudyInstanceUID}.npz")
        vols = np.stack([z[p] for p in PLANES])  # (3, depth, H, W) uint8
        if self.orient is not None:
            vols = apply_orientation(vols, self.orient.get(row.StudyInstanceUID))
        if self.augment:
            vols = self._augment(vols, allow_flip=self.orient is None)
        x = torch.from_numpy(vols).float() / 255.0
        # NaN label -> mask out of the loss; keep a 0 placeholder so tensors stay dense
        y = torch.tensor(row[TARGETS].astype(float).values, dtype=torch.float32)
        mask = ~torch.isnan(y)
        return x, torch.nan_to_num(y), mask

    @staticmethod
    def _augment(vols, allow_flip: bool = True):
        # cheap augmentations: random flip left/right (only when orientation is NOT canonical,
        # because flipping swaps medial and lateral) and small intensity jitter
        if allow_flip and np.random.rand() < 0.5:
            vols = vols[..., ::-1]
        gain = np.random.uniform(0.9, 1.1)
        vols = np.clip(vols.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(vols)
