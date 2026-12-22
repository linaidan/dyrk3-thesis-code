"""Recover the pSR (phospho-SR) signal from the RAW CellVoyager TIFFs.

Run:  conda activate imaging-analysis
      python scripts/speckle_per_cell.py        (once -- the per-cell table)
      python scripts/psr_recover_raw.py

Writes  data/psr_raw_per_nucleus.csv     one row per nucleus, columns 09/10
        data/psr_raw_cache/<well>.csv    checkpoint per well
        data/psr_illumination_FR.npy     the flat-field profile it estimated

Why this exists
---------------
The pSR channel is NOT dead. It was erased in conversion.

In the raw files pSR is a clean nuclear signal: ~85 counts above a ~110-count
background in column 09, 15-20x brighter inside nuclei than outside. The
OME-Zarr went through a background subtraction of ~200 counts with negatives
clipped to zero. Applying max(raw - T, 0) to the raw nuclear pixels reproduces
the stored per-nucleus values at T = 200-210:

    T            0     110     150     200      stored in the zarr
    B09 nuc    195      85      52      24      19.5
    C09 nuc    195      85      52      22      22.0

The camera offset is only ~110, so ~90 counts of real signal went with the
background. For the SUCCS stain in columns 02-08 (800-3400 counts above
background) that is irrelevant. For pSR it is fatal: at most the
brightest speckle cores are left.

So the measurement is made here on the raw TIFFs instead, and joined back to
the existing nuclei. Nothing is written to Z:.

The stitching is not a grid, and assuming it is would corrupt every value
-------------------------------------------------------------------------
Fields step by 211.55 um but are 214.27 um wide, so neighbours OVERLAP by
~25 px and no field sits on a 2000-px lattice. Field N is near, but not at,
tile ((N-1)//12, (N-1)%12): the error grows to ~100 px by the far corner.

Positions therefore come from MeasurementData.mlf (stage X/Y per field), and
each field is then refined against the stitched DAPI by cross-correlation
before anything is measured. Every field in the validation set located at
ncc >= 0.996, so a field that does not reach MIN_NCC is dropped rather than
measured at the wrong place.

CAMERA REGISTRATION is ignored on purpose. DAPI is camera 1 and FR camera 4,
and geometry_parameter.xml gives their affine terms: the relative shift is
2.9 px in x and 2.2 px in y, with scale terms of 1.0001-1.0011 (~2 px across
a 2000 px field). That is small against a ~35 px nucleus at the working level
and against the 4 px quantisation of the alignment itself.

What is measured
----------------
Per nucleus, in RAW counts, at level 2 (0.4285 um/px, a nucleus ~35 px
across):

    psr_mean     mean FR over that nucleus' pixels, flat-field corrected
    psr_bg       the local field's own background (20th pct of non-nuclear
                 pixels), carried per contributing field and averaged
    psr_above_bg psr_mean - psr_bg, which is the quantity to compare

Nuclei are the EXISTING `nucleus_filtered` labels, so every row joins to
speckle_cells.csv by (well, label) and inherits the transfection call, the
construct intensity and son_cv with no re-segmentation.

FLAT FIELD. The raw files carry no illumination correction, so field edges
read low. The profile is estimated from the data itself -- the mean of every
PROFILE_STRIDE-th FR field across all wells, smoothed -- and divided out.
Cells are positioned randomly with respect to the field, so that mean is an
illumination estimate. It is applied to the signal ABOVE the camera offset,
because vignetting scales photons and not the camera pedestal.

What this cannot fix
--------------------
n = 1 well per construct per treatment. This recovers a readout, not power.
"""

import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import tifffile
import zarr
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config                                                    # noqa: E402

# ==========================================================================
# folder holding the raw microscope acquisitions: <repo>/raw unless RAW_ROOT is set
RAW_ROOT = os.environ.get("RAW_ROOT", str(Path(__file__).resolve().parents[2] / "raw"))
RAW = (RAW_ROOT + "/20261008-G3BP1-truncations_20261008_190140/"
       "AssayPlate_Greiner_CELLSTAR655090")
BASE = "AssayPlate_Greiner_CELLSTAR655090"
PX = 0.1071334388185653          # level-0 um/px, from the .mes
LEVEL = "2"                      # 0.4285 um/px
DS = 4                           # level 0 -> level 2
FIELD = 2000                     # level-0 px per field
FT = FIELD // DS                 # 500
DAPI_CH, FR_CH = "C03", "C04"    # A03 action, cameras 1 and 4
ZD, ZF = 2, 3                    # DAPI / FR channel index in the zarr
SEARCH = 30                      # +-30 level-2 px = +-120 level-0 px.
# The stage offset against the .mlf prediction grows across the well and
# reaches ~100 level-0 px at the far corner, so a narrow window silently
# pins the wrong origin at the edge of its own range.
MIN_NCC = 0.80                   # a field below this is not placed, so dropped
CAM_OFFSET = 110.0               # measured camera pedestal, FR
PROFILE_STRIDE = 12              # every 12th field feeds the flat-field
MIN_NUC_PX = 60                  # at level 2, ~11 um2
# ==========================================================================

CKPT = config.PROJECT / "data" / "psr_raw_cache"
CKPT.mkdir(parents=True, exist_ok=True)
PROF_PATH = config.PROJECT / "data" / "psr_illumination_FR.npy"


def retry(fn, tries=6):
    for k in range(tries):
        try:
            return fn()
        except OSError as e:
            if k == tries - 1:
                raise
            wait = 5 * 2 ** k
            print(f"      share hiccup ({e}), retry {k + 1} in {wait}s",
                  flush=True)
            time.sleep(wait)


def tif(well, n, ch):
    p = f"{RAW}/{BASE}_{well}_T0001F{n:03d}L01A03Z01{ch}.tif"
    return retry(lambda: tifffile.imread(p)).astype(np.float32)


def block_mean(a, k=DS):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))


def mlf_table():
    root = ET.parse(f"{RAW}/MeasurementData.mlf").getroot()
    rows = [{k.split("}")[-1]: v for k, v in r.attrib.items()} for r in root]
    M = pd.DataFrame([a for a in rows if a.get("Type") == "IMG"])
    for c in ("Row", "Column", "FieldIndex", "Ch"):
        M[c] = M[c].astype(int)
    M["X"] = M.X.astype(float)
    M["Y"] = M.Y.astype(float)
    return M


def origins(M, well):
    """Level-2 (x, y) origin per field, from the stage coordinates."""
    row, col = ord(well[0]) - ord("A") + 1, int(well[1:])
    w = M[(M.Row == row) & (M.Column == col) & (M.Ch == 3)]
    w = w.sort_values("FieldIndex")
    ox = np.round((w.X.values - w.X.min()) / PX / DS).astype(int)
    oy = np.round((w.Y.max() - w.Y.values) / PX / DS).astype(int)
    return w.FieldIndex.values, ox, oy


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    s = a.std() * b.std()
    return float((a * b).mean() / s) if s > 1e-9 else -9.0


def refine(small_dapi, D2, x0, y0):
    """Local search for the field's true origin against the stitched DAPI.

    Coarse to fine: a stride-4 sweep of the whole window on 4x-decimated
    images, then a stride-1 sweep of +-4 around that peak on 2x-decimated
    ones. A full stride-1 sweep of +-30 would be 3,721 correlations per
    field and this runs 1,440 times.
    """
    H, W = D2.shape

    def score(dy, dx, ds):
        y, x = y0 + dy, x0 + dx
        if y < 0 or x < 0 or y + FT > H or x + FT > W:
            return -9.0
        return ncc(small_dapi[::ds, ::ds], D2[y:y + FT:ds, x:x + FT:ds])

    best = (-9.0, 0, 0)
    for dy in range(-SEARCH, SEARCH + 1, 4):
        for dx in range(-SEARCH, SEARCH + 1, 4):
            v = score(dy, dx, 4)
            if v > best[0]:
                best = (v, dy, dx)
    cy, cx = best[1], best[2]
    best = (-9.0, cy, cx)
    for dy in range(cy - 4, cy + 5):
        for dx in range(cx - 4, cx + 5):
            v = score(dy, dx, 2)
            if v > best[0]:
                best = (v, dy, dx)
    return best


# --- flat field, estimated from the data ----------------------------------
WELLS = config.wells("SON")
M = mlf_table()
if PROF_PATH.exists():
    PROF = np.load(PROF_PATH)
    print(f"flat field: loaded {PROF_PATH.name}")
else:
    print(f"flat field: averaging every {PROFILE_STRIDE}th FR field over "
          f"{len(WELLS)} wells")
    acc, n = np.zeros((FT, FT)), 0
    for w in WELLS:
        for k in range(1, 145, PROFILE_STRIDE):
            acc += block_mean(tif(w, k, FR_CH)) - CAM_OFFSET
            n += 1
    PROF = ndi.gaussian_filter(acc / n, 12)
    PROF /= np.median(PROF)
    PROF = np.clip(PROF, 0.35, 3.0)
    np.save(PROF_PATH, PROF)
    print(f"  {n} fields; profile range {PROF.min():.2f}-{PROF.max():.2f}, "
          f"edge/centre {PROF[5, 5] / PROF[FT // 2, FT // 2]:.2f}")


def per_well(well):
    zw = f"{config.ZARR}/{well[0]}/{well[1:]}/0"
    D2 = retry(lambda: np.asarray(zarr.open(zw, mode="r")[LEVEL][ZD, 0])
               ).astype(np.float32)
    L2 = retry(lambda: np.asarray(
        zarr.open(f"{zw}/labels/nucleus_filtered", mode="r")[LEVEL][0]))
    nb = int(L2.max()) + 1
    s_fr = np.zeros(nb)
    s_bg = np.zeros(nb)
    cnt = np.zeros(nb)
    fi, ox, oy = origins(M, well)
    placed, dropped = 0, 0
    for k, n in enumerate(fi):
        d = block_mean(tif(well, int(n), DAPI_CH))
        v, dy, dx = refine(d, D2, int(ox[k]), int(oy[k]))
        if v < MIN_NCC:
            dropped += 1
            continue
        placed += 1
        y, x = int(oy[k]) + dy, int(ox[k]) + dx
        lab = L2[y:y + FT, x:x + FT]
        fr = block_mean(tif(well, int(n), FR_CH))
        # flat field on the signal above the pedestal, not on the pedestal
        fr = CAM_OFFSET + (fr - CAM_OFFSET) / PROF[:lab.shape[0], :lab.shape[1]]
        m = lab > 0
        if not m.any():
            continue
        bg = float(np.percentile(fr[~m], 20)) if (~m).sum() > 500 else CAM_OFFSET
        ids = lab[m].astype(np.int64)
        c = np.bincount(ids, minlength=nb)[:nb]
        s_fr += np.bincount(ids, weights=fr[m].astype(np.float64),
                            minlength=nb)[:nb]
        s_bg += c * bg
        cnt += c
    ok = cnt >= MIN_NUC_PX
    ids = np.flatnonzero(ok)
    out = pd.DataFrame({
        "well": well, "label": ids, "psr_px": cnt[ok].astype(int),
        "psr_mean": s_fr[ok] / cnt[ok], "psr_bg": s_bg[ok] / cnt[ok]})
    out["psr_above_bg"] = out.psr_mean - out.psr_bg
    return out, placed, dropped


frames = []
for i, w in enumerate(WELLS, 1):
    f = CKPT / f"{w}.csv"
    if f.exists():
        d, tag = pd.read_csv(f), "cached"
    else:
        t0 = time.time()
        d, placed, dropped = per_well(w)
        d.to_csv(f, index=False)
        tag = f"{time.time() - t0:.0f}s  {placed} fields placed, {dropped} dropped"
    frames.append(d)
    print(f"  [{i:2d}/{len(WELLS)}] {w}  {len(d):6,} nuclei  "
          f"psr-bg median {d.psr_above_bg.median():6.1f}  {tag}", flush=True)

R = pd.concat(frames, ignore_index=True)
C = pd.read_csv(config.PROJECT / "data" / "speckle_cells.csv")
C["treatment"] = C.treatment.fillna("none").replace({"": "none"})
D = R.merge(C, on=["well", "label"], how="inner")
D.to_csv(config.PROJECT / "data" / "psr_raw_per_nucleus.csv", index=False)
print(f"\n{len(D):,} nuclei joined to speckle_cells.csv "
      f"({100 * len(D) / len(R):.1f}% of measured)")
print("wrote data/psr_raw_per_nucleus.csv")

print("\nPER WELL, pSR above background (raw counts)")
S = (D.assign(grp=np.where(D.pos, "transfected", "untransfected"))
     .pivot_table(index=["treatment", "condition", "well"], columns="grp",
                  values="psr_above_bg", aggfunc="median"))
S["ratio"] = S["transfected"] / S["untransfected"]
S["n"] = D.groupby(["treatment", "condition", "well"]).size()
print(S.round(2).to_string())
