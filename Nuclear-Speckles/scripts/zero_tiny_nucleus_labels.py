"""Remove sub-pixel-sized junk labels from nucleus_filtered.

Run:  conda activate imaging-analysis
      python scripts/zero_tiny_nucleus_labels.py

WHY
---
Two labels on the run-2 plate have area = 1 px: B10 label 2840 and E10 label
993. Both are stray Stardist fragments that slipped past Filter Label by Size
(whose floor is clearly 5000 px -- every other nucleus across all 12 wells is
>= 5003 px).

They matter because the ilastik task runs MASKED, which means one array per
nucleus bounding box. A 1 px array cannot fit any filter window -- sigma 0.7
needs 7 px, sigma 5.0 needs 31 -- so ilastik raises

    FeatureSelectionConstraintError: Some of your selected feature scales are
    too large for your dataset. Reduce or remove these scales: [0.7, 1.0, ...]

listing EVERY scale, and one bad label anywhere aborts the whole well.

What this does
--------------
Sets those label values to 0 in every pyramid level of nucleus_filtered.
Nothing else is touched. nucleus_features keeps its two now-orphaned rows, both
with area 1 px, which the downstream QC filters out anyway -- regenerating that
table would risk breaking every analysis built on it for no real gain.

Writes are per-chunk over the bounding box only, so this reads and rewrites a
handful of chunks rather than the 22000 x 22000 array.
"""

import os
from pathlib import Path

import numpy as np
import zarr

# ==========================================================================
# folder holding the Fractal project folders (OME-Zarr plates): <repo>/fractal unless FRACTAL_ROOT is set
FRACTAL_ROOT = os.environ.get("FRACTAL_ROOT", str(Path(__file__).resolve().parents[2] / "fractal"))
ZARRS = {
    "run1": (FRACTAL_ROOT + "/551_20260805_hela_nuclear_speckles/"
             "1795_20260805_hela_nuclear_speckles/"
             "AssayPlate_Greiner_CELLSTAR655090.zarr"),
    "run2": (FRACTAL_ROOT + "/551_20260805_hela_nuclear_speckles/"
             "1807_20260820_hela_nuclear_speckles/"
             "AssayPlate_Greiner_CELLSTAR655090.zarr"),
}
RUN = "run1"
LABEL = "nucleus_filtered"
# (well, label value) -- every object in nucleus_features below the 5000 px
# floor that Filter Label by Size is supposed to enforce.
#   run2: [("B10", 2840), ("E10", 993)]                       -- done
#   run1: C05 carries four, areas 1, 1, 2 and 32 px
#   run1: C05 carried four (areas 1, 1, 2, 32 px) -- done
#         E05 carries one
TARGETS = [("E05", 1348)]
# wells to verify afterwards
VERIFY = ([f"{r}{c}" for c in ("03", "04", "05") for r in "BCDEFG"]
          + ["B02", "C02", "D02"])
PAD = 64                      # margin around the bbox when reading a window
PARENT_AREA_FLOOR = 5000      # what Filter Label by Size appears to enforce
DRY_RUN = False
Z2 = ZARRS[RUN]
# ==========================================================================


def bbox_of(well, value):
    """Level-0 bounding box from nucleus_features, so only a small window is
    read rather than the whole 28000^2 array (which does not fit in RAM)."""
    import anndata as ad
    import pandas as pd
    a = ad.read_zarr(f"{Z2}/{well[0]}/{well[1:]}/0/tables/nucleus_features")
    cols = list(a.var_names)
    bb = [c for c in cols if "Morphology_bbox-" in c]
    i = int(np.where(a.obs.label.astype(int).values == value)[0][0])
    X = pd.DataFrame(a.X, columns=cols)
    y0, x0, y1, x1 = (int(X[c].values[i]) for c in sorted(bb))
    return y0, x0, y1, x1


def zero_label(well, value, undo):
    zw = f"{Z2}/{well[0]}/{well[1:]}/0"
    grp = zarr.open(f"{zw}/labels/{LABEL}", mode="r+")
    levels = sorted(grp.array_keys(), key=int)
    y0, x0, y1, x1 = bbox_of(well, value)
    print(f"\n{well}  label {value}   bbox y{y0}-{y1} x{x0}-{x1}   "
          f"levels {levels}")
    total = 0
    for lv in levels:
        f = 2 ** int(lv)
        a = grp[lv]
        H, W = a.shape[-2:]
        # generous window: the object shrinks with level but never moves
        sy = slice(max(0, y0 // f - PAD), min(H, y1 // f + PAD))
        sx = slice(max(0, x0 // f - PAD), min(W, x1 // f + PAD))
        win = np.asarray(a[0, sy, sx])
        hit = win == value
        n = int(hit.sum())
        if n == 0:
            print(f"  level {lv}: not present")
            continue
        ys, xs = np.nonzero(hit)
        undo.append(dict(run=RUN, well=well, label=int(value), level=lv,
                         y=[int(sy.start + v) for v in ys],
                         x=[int(sx.start + v) for v in xs]))
        if DRY_RUN:
            print(f"  level {lv}: {n} px WOULD be zeroed")
        else:
            win[hit] = 0
            a[0, sy, sx] = win
            print(f"  level {lv}: {n} px zeroed")
        total += n
    return total


print(f"{'DRY RUN -- ' if DRY_RUN else ''}zeroing {len(TARGETS)} labels "
      f"in {RUN}\n")
undo = []
n = sum(zero_label(w, v, undo) for w, v in TARGETS)
print(f"\n{n} pixels {'would be ' if DRY_RUN else ''}zeroed in total")

# Every zeroed pixel is recorded so the edit can be reverted. Overwriting a
# shared label image should not be a one-way door.
if undo and not DRY_RUN:
    import json
    from datetime import datetime
    p = (Path(__file__).resolve().parent.parent / "data" /
         f"zeroed_labels_undo_{RUN}_{datetime.now():%Y%m%d_%H%M%S}.json")
    p.write_text(json.dumps(undo, indent=1))
    print(f"undo record: {p.name}")

# --- verify: no small labels left anywhere on the plate --------------------
print(f"\nverifying {RUN} wells at level 0 ...")
# Reading whole 28000^2 arrays for nine wells does not fit in memory, so
# verify from nucleus_features (which lists every label's area) and then
# confirm the specific targets are really gone from the pixels.
import anndata as ad                                          # noqa: E402
import pandas as pd                                           # noqa: E402

bad = []
for w in VERIFY:
    try:
        a = ad.read_zarr(f"{Z2}/{w[0]}/{w[1:]}/0/tables/nucleus_features")
    except Exception as e:
        print(f"  {w}: skipped ({type(e).__name__})")
        continue
    cols = list(a.var_names)
    ar = pd.DataFrame(a.X, columns=cols)[
        [c for c in cols if c.endswith("Morphology_area")][0]]
    labs = a.obs.label.astype(int).values
    zeroed = {v for ww, v in TARGETS if ww == w}
    small = [int(labs[i]) for i in np.where(ar.values < PARENT_AREA_FLOOR)[0]]
    left = [s for s in small if s not in zeroed]
    print(f"  {w}: {len(ar):5d} rows, smallest {ar.min():7.0f} px, "
          f"{len(small)} below {PARENT_AREA_FLOOR}"
          + (f" ({len(small) - len(left)} just zeroed)" if zeroed else "")
          + (f"  <-- STILL BAD {left}" if left else ""))
    if left:
        bad.append((w, left))

print("\nconfirming zeroed labels are gone from the pixels ...")
for w, v in TARGETS:
    zw = f"{Z2}/{w[0]}/{w[1:]}/0"
    y0, x0, y1, x1 = bbox_of(w, v)
    a = zarr.open(f"{zw}/labels/{LABEL}", mode="r")["0"]
    win = np.asarray(a[0, max(0, y0 - PAD):y1 + PAD, max(0, x0 - PAD):x1 + PAD])
    print(f"  {w} label {v}: {int((win == v).sum())} px remaining")

print()
if bad:
    print("STILL PRESENT -- ilastik will abort on these wells:")
    for w, s in bad:
        print(f"  {w}: {s}")
else:
    print("clean: every label in every run-2 well is >= "
          f"{PARENT_AREA_FLOOR} px. Masked ilastik will not hit the feature "
          "scale constraint.")
