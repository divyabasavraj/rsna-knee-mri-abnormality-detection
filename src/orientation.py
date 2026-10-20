"""Put every knee in the same orientation: MEDIAL side always at the high-index end.

Why: error analysis showed the model can't tell the medial from the lateral meniscus
(AUC 0.585 when only one is torn). Left and right knees are mirror images, and scanners
store slices in patient coordinates, so "medial" is sometimes slice 0 and sometimes
slice 31 (sagittal), sometimes the left and sometimes the right of the image
(coronal / axial). After this step, for every study and plane, the axis that runs
left-right through the patient is ordered lateral -> medial.

How (DICOM geometry, all from headers - no pixels needed):
  * Patient coordinates (LPS): +x points to the patient's LEFT.
  * Right knee: medial side faces the other leg = patient's left = +x.
    Left knee:  medial = -x.
  * Laterality comes from the DICOM `Laterality` tag ("L"/"R"). If it's blank, the
    knee's x position decides: the right leg lies at x < 0, the left at x > 0.
  * Our stored volume axes are (slice, row, col) = (D, H, W). Their directions in
    patient space: slices are sorted along the stack normal (row_dir x col_dir),
    H runs along the column direction, W along the row direction
    (ImageOrientationPatient = [row_dir, col_dir]).
  * The axis with the largest x-component is the left-right axis. If its x-direction
    points away from medial, we flip it.

Usage:
  python src/orientation.py --split train --out data/orientation.csv   # needs RAW DICOMs + PROCESSED json
Output columns: StudyInstanceUID, laterality, lat_source, and per plane p in (sag, cor, ax):
  p_axis (0/1/2 = D/H/W, -1 unknown), p_flip (0/1), p_xcomp (how aligned that axis is with x).
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).parent))
from paths import PROCESSED, RAW  # noqa: E402

PLANES = ["sag", "cor", "ax"]


def series_geometry(series_dir: Path) -> dict | None:
    """Read ONE slice header of a series: laterality tag, axis directions, x of the image centre."""
    first = next(iter(sorted(Path(series_dir).glob("*.dcm"))), None)
    if first is None:
        return None
    ds = pydicom.dcmread(first, stop_before_pixels=True)
    ori = np.array(ds.ImageOrientationPatient, dtype=float)
    row_dir, col_dir = ori[:3], ori[3:]
    normal = np.cross(row_dir, col_dir)
    pos = np.array(ds.ImagePositionPatient, dtype=float)
    # centre of the image = top-left corner + half the width along row_dir + half the height along col_dir
    try:
        sp_r, sp_c = (float(v) for v in ds.PixelSpacing)  # (between rows, between columns)
        pos = pos + row_dir * ds.Columns * sp_c / 2 + col_dir * ds.Rows * sp_r / 2
    except Exception:  # noqa: BLE001 - corner is good enough for the sign
        pass
    return {"tag": str(ds.get("Laterality", "") or "").strip().upper(),
            "x_center": float(pos[0]),
            # x-component of the direction each stored axis (D, H, W) increases along
            "xcomp": [float(normal[0]), float(col_dir[0]), float(row_dir[0])]}


def canonical_flip(xcomp: list[float], laterality: str) -> tuple[int, int, float]:
    """Which axis is left-right, and must it be flipped so its index increases toward medial?"""
    axis = int(np.argmax(np.abs(xcomp)))
    strength = abs(xcomp[axis])
    if strength < 0.5 or laterality not in ("L", "R"):  # oblique or unknown - leave it alone
        return -1, 0, strength
    medial_sign = 1.0 if laterality == "R" else -1.0
    flip = int(np.sign(xcomp[axis]) != medial_sign)
    return axis, flip, strength


def study_orientation(study_uid: str, split: str) -> dict:
    meta_path = PROCESSED / f"{study_uid}.json"
    row = {"StudyInstanceUID": study_uid, "laterality": "", "lat_source": "none"}
    if not meta_path.exists():
        return row
    meta = json.loads(meta_path.read_text())
    geo = {p: series_geometry(RAW / f"{split}_series" / study_uid / meta[p]["series"])
           for p in PLANES if p in meta}
    geo = {p: g for p, g in geo.items() if g}
    # scanners write "R"/"L" or "RIGHT"/"LEFT"; anything else ("B" = both, blank) -> use x position
    tags = {{"RIGHT": "R", "LEFT": "L"}.get(g["tag"], g["tag"]) for g in geo.values()} & {"R", "L"}
    x_vote = np.mean([g["x_center"] for g in geo.values()]) if geo else 0.0
    x_lat = "R" if x_vote < 0 else "L" if x_vote > 0 else ""
    if len(tags) == 1:
        row.update(laterality=tags.pop(), lat_source="tag")
    elif x_lat:
        row.update(laterality=x_lat, lat_source="xpos")
    row["x_lat"] = x_lat  # kept separately so we can measure how often the x-rule agrees with the tag
    row["x_center"] = round(float(x_vote), 1)  # mm; near 0 = knee at the scanner centre = x-rule unreliable
    for p in PLANES:
        axis, flip, strength = canonical_flip(geo[p]["xcomp"], row["laterality"]) if p in geo else (-1, 0, 0.0)
        row.update({f"{p}_axis": axis, f"{p}_flip": flip, f"{p}_xcomp": round(strength, 3)})
    return row


def load_orientation(path) -> dict:
    """{study_uid: {plane: (axis, flip)}} for the dataset. Missing file/study -> no flips."""
    path = Path(path)
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {r.StudyInstanceUID: {p: (int(getattr(r, f"{p}_axis")), int(getattr(r, f"{p}_flip"))) for p in PLANES}
            for r in df.itertuples()}


def apply_orientation(vols: np.ndarray, flips: dict | None) -> np.ndarray:
    """vols: (3 planes, D, H, W) in PLANES order. Flip each plane's left-right axis where needed."""
    if not flips:
        return vols
    out = []
    for p, v in zip(PLANES, vols):
        axis, flip = flips.get(p, (-1, 0))
        out.append(np.flip(v, axis=axis) if flip and axis >= 0 else v)
    return np.ascontiguousarray(np.stack(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--out", default=None, help="default: data/orientation_<split>.csv")
    ap.add_argument("--workers", type=int, default=16, help="parallel header reads (I/O bound)")
    args = ap.parse_args()
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "data" / f"orientation_{args.split}.csv"

    studies = sorted(p.stem for p in PROCESSED.glob("*.json"))
    print(f"{len(studies)} preprocessed studies in {PROCESSED}")
    with ThreadPoolExecutor(args.workers) as ex:
        rows = list(ex.map(lambda s: study_orientation(s, args.split), studies))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)

    # sanity report
    print(f"wrote {out}")
    print("laterality source:", df.lat_source.value_counts().to_dict())
    bad = df[(df.lat_source == "tag") & (df.x_lat != "") & (df.laterality != df.x_lat)]
    if len(bad):
        print(f"|x_center| (mm) where the x-rule disagrees with the tag: median {bad.x_center.abs().median():.0f}, "
              f"vs {df.x_center.abs().median():.0f} overall")
    print("laterality:", df.laterality.value_counts().to_dict())
    both = df[(df.lat_source == "tag") & (df.x_lat != "")]
    if len(both):
        print(f"x-position rule agrees with the DICOM tag on {100 * (both.laterality == both.x_lat).mean():.1f}% "
              f"of {len(both)} studies (this is how much to trust it when the tag is blank)")
    for p in PLANES:
        print(f"{p}: left-right axis = " + str(df[f"{p}_axis"].map({-1: "unknown", 0: "D", 1: "H", 2: "W"}).value_counts().to_dict())
              + f", flipped {100 * df[f'{p}_flip'].mean():.0f}%")


if __name__ == "__main__":
    main()
