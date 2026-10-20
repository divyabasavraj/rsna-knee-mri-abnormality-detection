"""Helpers for turning a folder of DICOM slices into a clean numpy volume."""
from pathlib import Path

import cv2
import numpy as np
import pydicom


def _slice_position(ds) -> float:
    """Where this slice sits along the stack normal (used for ordering).

    ImagePositionPatient is the 3D location of the slice's top-left pixel and
    ImageOrientationPatient gives the row/col direction vectors; their cross
    product is the stack normal. Projecting the position onto it gives a scalar
    that increases through the stack. Falls back to InstanceNumber if missing.
    """
    try:
        pos = np.array(ds.ImagePositionPatient, dtype=float)
        ori = np.array(ds.ImageOrientationPatient, dtype=float)
        normal = np.cross(ori[:3], ori[3:])
        return float(np.dot(pos, normal))
    except Exception:  # noqa: BLE001
        return float(ds.get("InstanceNumber", 0))


def load_series(series_dir: Path) -> np.ndarray:
    """Read every .dcm in a folder and return a (depth, H, W) float32 volume, slices in spatial order."""
    slices = [pydicom.dcmread(f) for f in Path(series_dir).glob("*.dcm")]
    slices.sort(key=_slice_position)
    vol = []
    for ds in slices:
        img = ds.pixel_array.astype(np.float32)
        # RescaleSlope/Intercept map stored values to real intensities (usually identity for MR)
        img = img * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
        vol.append(img)
    return np.stack(vol)


def normalize_to_uint8(vol: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """Clip to robust percentiles and rescale to 0..255. Done per volume because MR intensity is not calibrated."""
    lo, hi = np.percentile(vol, [lo_pct, hi_pct])
    vol = np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1)
    return (vol * 255).astype(np.uint8)


def resize_volume(vol: np.ndarray, size: int, depth: int) -> np.ndarray:
    """Resize every slice to size x size, then resample the slice axis to `depth` slices.

    Depth resampling is linear interpolation between neighbouring slices so a
    36-slice series and a 24-slice series both become `depth` slices.
    """
    resized = np.stack([cv2.resize(s, (size, size), interpolation=cv2.INTER_AREA) for s in vol])
    d = resized.shape[0]
    if d == depth:
        return resized
    # positions in the original stack we want to sample at
    src = np.linspace(0, d - 1, depth)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, d - 1)
    w = (src - lo)[:, None, None].astype(np.float32)
    out = resized[lo] * (1 - w) + resized[hi] * w
    return out.astype(resized.dtype)
