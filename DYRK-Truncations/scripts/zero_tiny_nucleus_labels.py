"""Remove the sub-pixel junk label from G02's nucleus_filtered, so the masked
ilastik task can run on that well.

Run:  conda activate imaging-analysis
      python scripts/zero_tiny_nucleus_labels.py          # DRY_RUN first
      # then set DRY_RUN = False and run again

*** This writes to the shared Z: tree. ***
Everywhere else in this project Z: is read-only and writes go through Fractal.
This is the one operation that cannot be done through Fractal, because the
label has to be clean BEFORE the task starts. Adapted from
Nuclear-Speckles/scripts/zero_tiny_nucleus_labels.py, which did the
same to B10/E10 on the previous plate. Every zeroed pixel is written to an
undo JSON in data/, so the edit is reversible.

WHY
---
Fractal job 6157 failed. Of the 30 SON wells, G02 is the only one without a
`son_seg_ilastik_ROI_table`, and it stopped after 25 of 156 fields. It is also
the only SON well with an object below the 5000 px floor that Filter Label by
Size is supposed to enforce:

    G02  label 403   area 1 px   at y=1190 x=25299   (every other object in
                                 all 30 wells is >= 5001 px)

The exported task args confirm the run is MASKED:

    "iterator_configuration": {"masking": {"mode": "Label Name",
                                           "identifier": "nucleus_filtered"}}

Masked means one array per nucleus bounding box. A 1 x 1 array cannot fit any
filter window -- sigma 0.7 needs 7 px, sigma 5.0 needs 31 -- so ilastik raises

    FeatureSelectionConstraintError: Some of your selected feature scales are
    too large for your dataset. Reduce or remove these scales: [0.7, 1.0, ...]

listing EVERY scale for EVERY feature, which is also why the job's stderr is
2.7 MB. One bad label anywhere aborts the whole well.

What this does
--------------
Sets label 403 to 0 in every pyramid level of G02's nucleus_filtered. Nothing
else is touched. nucleus_features keeps its now-orphaned 1 px row, which the
QC area floor (area_min = 5000) already removes from every table --
regenerating that table would risk breaking every analysis built on it for no
gain.

AFTERWARDS
----------
Re-run the ilastik task on G02 only. `overwrite: true` recreates the label, so
the 25 half-written fields need no cleanup.
"""

from pathlib import Path
import sys

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config                                                    # noqa: E402

# ==========================================================================
LABEL = "nucleus_filtered"
# (well, label value) -- every object in nucleus_features below the floor that
# Filter Label by Size is supposed to enforce. Verified 2026-09-24: this is
# the only one on the whole 48-well plate's SON side.
TARGETS = [("G02", 403)]
PAD = 64                      # margin around the bbox when reading a window
PARENT_AREA_FLOOR = 5000
DRY_RUN = False               # <-- set to False to actually write
# ==========================================================================
Z2 = config.ZARR


def bbox_of(well, value):
    """Level-0 bounding box from nucleus_features, so only a small window is
    read rather than the whole 24000 x 26000 array."""
    X = config.features(well)
    i = int(np.where(X.label.values == value)[0][0])
    cols = sorted(c for c in X.columns if "Morphology_bbox-" in c)
    y0, x0, y1, x1 = (int(X[c].values[i]) for c in cols)
    return y0, x0, y1, x1


def zero_label(well, value, undo):
    zw = f"{Z2}/{well[0]}/{well[1:]}/0"
    grp = zarr.open(f"{zw}/labels/{LABEL}", mode="r" if DRY_RUN else "r+")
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
        undo.append(dict(well=well, label=int(value), level=lv,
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


print(f"{'DRY RUN -- ' if DRY_RUN else ''}zeroing {len(TARGETS)} label(s) in\n"
      f"  {Z2}\n")
undo = []
n = sum(zero_label(w, v, undo) for w, v in TARGETS)
print(f"\n{n} pixels {'would be ' if DRY_RUN else ''}zeroed in total")

if undo and not DRY_RUN:
    import json
    from datetime import datetime
    p = (config.PROJECT / "data" /
         f"zeroed_labels_undo_{datetime.now():%Y%m%d_%H%M%S}.json")
    p.write_text(json.dumps(undo, indent=1))
    print(f"undo record: data/{p.name}")

# --- verify: no small labels left anywhere on the SON side ----------------
print("\nverifying every SON well from nucleus_features ...")
pm = config.plate_map()
bad = []
for w in sorted(x for x in pm.index if pm.loc[x, "experiment"] == "SON"):
    try:
        X = config.features(w)
    except Exception as e:
        print(f"  {w}: skipped ({type(e).__name__})")
        continue
    ar = X["Morphology_area"]
    zeroed = {v for ww, v in TARGETS if ww == w}
    small = [int(X.label.values[i])
             for i in np.where(ar.values < PARENT_AREA_FLOOR)[0]]
    left = [s for s in small if s not in zeroed]
    if small or left:
        print(f"  {w}: {len(ar):5d} rows, smallest {ar.min():7.0f} px, "
              f"{len(small)} below {PARENT_AREA_FLOOR}"
              + (f" ({len(small) - len(left)} targeted)" if zeroed else "")
              + (f"  <-- STILL BAD {left}" if left else ""))
    if left:
        bad.append((w, left))

print("\nconfirming targeted labels are gone from the pixels ...")
for w, v in TARGETS:
    y0, x0, y1, x1 = bbox_of(w, v)
    a = zarr.open(f"{Z2}/{w[0]}/{w[1:]}/0/labels/{LABEL}", mode="r")["0"]
    win = np.asarray(a[0, max(0, y0 - PAD):y1 + PAD,
                       max(0, x0 - PAD):x1 + PAD])
    print(f"  {w} label {v}: {int((win == v).sum())} px remaining")

print()
if bad:
    print("STILL PRESENT -- masked ilastik will abort on these wells:")
    for w, s in bad:
        print(f"  {w}: {s}")
elif DRY_RUN:
    print("DRY RUN: nothing was written. Set DRY_RUN = False to apply.")
else:
    print(f"clean: every SON-well label is >= {PARENT_AREA_FLOOR} px. "
          "Masked ilastik will not hit the feature-scale constraint.")
