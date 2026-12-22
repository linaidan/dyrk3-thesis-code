"""Re-segment stress granules with a RELATIVE (2.5 x cell mean) threshold.

Run:  conda activate imaging-analysis
      python scripts/relative_threshold_granules.py

Writes  data/granule_relative_threshold.csv      one row per QC cell
        data/relthr_cache/<well>.csv             checkpoint per well

WHY
---
Every granule readout on this plate except the CV comes out of
`stress_granules_max_threshold_500`, a segmentation that calls a pixel a
granule if it exceeds an ABSOLUTE value of 500 counts. That makes the readout
a function of how bright the staining is, and the staining on this plate is
not flat: the G3BP1 antibody was pipetted by hand and ran out towards column
08, so untransfected G3BP1 drops ~30% from column 02 to column 08
(rho = -0.74 against column). A 30% intensity drop
lowers the granule count by about as much without any change in the granules.

Only the CV survived that gradient (rho = -0.11 against intensity, against
+0.85 to +0.94 for count / area / in-granule), because std/mean is
scale-invariant.

The method tested here is the one in the published protocol:
threshold each cell at 2.5 x its OWN mean intensity, then keep connected
objects above a minimum size. That is scale-invariant too -- multiply a cell's
image by 0.7 and both the pixels and the threshold scale together, so the SAME
pixels are called. If the gradient is the whole story, this segmentation
should reproduce the CV ranking and lose the column-08 artefact.

It is not a free lunch. The denominator is the cell's own mean, which RISES
when the cell is heavily granulated, so a cell with very bright granules
partly raises its own bar. That is a compression of the dynamic range, not a
reversal, and it applies equally to every well.

What is computed, per cell
--------------------------
    n_gran_rel     granules >= MIN_PX connected pixels above 2.5 x cell mean
    gr_px_frac_rel fraction of the cell's CYTOPLASM area inside those granules
    in_granule_rel fraction of the cell's cytoplasmic G3BP1 inside them
    gr_px_med_rel  median granule size, px at level 1

All three are restricted to the cytoplasm (cell_filtered minus
nucleus_filtered), the same mask granule_colocalisation.py uses, so
nucleoplasmic G3BP1 cannot create objects.

IMPLEMENTATION
--------------
The per-cell mean is NOT recomputed here: granule_per_cell.py already measured
it at this exact level over this exact mask (`cell_mch_mean`), so this is ONE
strip-wise pass, not two. Cells that failed QC get an infinite threshold and
drop out.

Strips overlap by PAD so a granule on a boundary is still whole; it is owned
by the strip holding its centroid. Cytoplasm area and intensity sums are
accumulated from the strip CORE only, or the overlap would count twice.
"""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import zarr
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config                                                    # noqa: E402

# ==========================================================================
I_LEVEL = "1"                # 0.2143 um/px, ~6 px across a granule
BLOCK, PAD = 512, 48
FACTOR = 2.5                 # the published multiplier
MIN_PX = 8                   # ~0.37 um2; the "adjoining pixel" cutoff
MCH = 1                      # G3BP1
PX_UM2 = (0.1071334388185653 * 2 ** int(I_LEVEL)) ** 2
# ==========================================================================

CKPT = config.PROJECT / "data" / "relthr_cache"
CKPT.mkdir(parents=True, exist_ok=True)
STRUCT = ndi.generate_binary_structure(2, 2)


def read(arr, sel, tries=6):
    for k in range(tries):
        try:
            return np.asarray(arr[sel])
        except OSError as e:
            if k == tries - 1:
                raise
            wait = 5 * 2 ** k
            print(f"      share hiccup ({e}), retry {k + 1} in {wait}s",
                  flush=True)
            time.sleep(wait)


def per_cell(well, means):
    """means: Series cell_label -> cell_mch_mean, from granule_per_cell.csv."""
    zw = f"{config.ZARR}/{well[0]}/{well[1:]}/0"
    iz = zarr.open(zw, mode="r")[I_LEVEL]
    cz = zarr.open(f"{zw}/labels/cell_filtered", mode="r")[I_LEVEL]
    nz = zarr.open(f"{zw}/labels/nucleus_filtered", mode="r")[I_LEVEL]
    H = cz.shape[-2]

    nb = int(means.index.max()) + 1
    lut = np.full(nb, np.inf, dtype=np.float32)       # unlisted -> no granules
    lut[means.index.values] = (means.values * FACTOR).astype(np.float32)

    n_gran = np.zeros(nb, dtype=np.int64)
    gr_px = np.zeros(nb, dtype=np.int64)
    gr_sum = np.zeros(nb)
    cy_px = np.zeros(nb, dtype=np.int64)
    cy_sum = np.zeros(nb)
    sizes = {}

    for y in range(0, H, BLOCK):
        y0, y1 = max(0, y - PAD), min(H, y + BLOCK + PAD)
        c = read(cz, (0, slice(y0, y1)))
        if not (c > 0).any():
            del c
            continue
        n = read(nz, (0, slice(y0, y1)))
        cyto = (c > 0) & (n == 0) & (c < nb)
        if not cyto.any():
            del c, n, cyto
            continue
        m = read(iz, (MCH, 0, slice(y0, y1))).astype(np.float32)

        # --- cytoplasm totals, strip CORE only (no double counting) --------
        k0, k1 = y - y0, min(y + BLOCK, H) - y0
        core = np.zeros(c.shape, dtype=bool)
        core[k0:k1] = True
        cc = cyto & core
        if cc.any():
            cid = c[cc].astype(np.int64)
            cy_px += np.bincount(cid, minlength=nb)[:nb]
            cy_sum += np.bincount(cid, weights=m[cc].astype(np.float64),
                                  minlength=nb)[:nb]
            del cid

        # --- the relative threshold ---------------------------------------
        gm = cyto & (m > lut[np.where(cyto, c, 0)])
        if gm.sum() >= MIN_PX:
            lab, nlab = ndi.label(gm, structure=STRUCT)
            if nlab:
                gid = lab[gm]
                nbl = nlab + 1
                npx = np.bincount(gid, minlength=nbl)[:nbl]
                rows_ = np.nonzero(gm)[0].astype(np.float64)
                cyc = (np.bincount(gid, weights=rows_, minlength=nbl)[:nbl]
                       / np.maximum(npx, 1))
                cell_of = np.zeros(nbl, dtype=np.int64)
                cell_of[gid] = c[gm]
                keep = (npx >= MIN_PX) & (cyc + y0 >= y) & (cyc + y0 < y + BLOCK)
                keep[0] = False
                idx = np.flatnonzero(keep)
                if len(idx):
                    own = cell_of[idx]
                    n_gran += np.bincount(own, minlength=nb)[:nb]
                    gr_px += np.bincount(own, weights=npx[idx],
                                         minlength=nb)[:nb].astype(np.int64)
                    gsum = np.bincount(gid, weights=m[gm].astype(np.float64),
                                       minlength=nbl)[:nbl]
                    gr_sum += np.bincount(own, weights=gsum[idx],
                                          minlength=nb)[:nb]
                    for cl, sz in zip(own, npx[idx]):
                        sizes.setdefault(int(cl), []).append(int(sz))
                del lab, gid, npx, rows_, cyc, cell_of
        del c, n, m, cyto, core, cc, gm

    ok = cy_px > 0
    ids = np.flatnonzero(ok)
    return pd.DataFrame({
        "well": well, "cell_label": ids,
        "cyto_px": cy_px[ok],
        "cyto_area_um2": cy_px[ok] * PX_UM2,
        "n_gran_rel": n_gran[ok],
        "gr_px_frac_rel": gr_px[ok] / cy_px[ok],
        "in_granule_rel": gr_sum[ok] / np.maximum(cy_sum[ok], 1e-9),
        "gr_px_med_rel": [np.median(sizes[i]) if i in sizes else 0.0
                          for i in ids],
    })


C = pd.read_csv(config.PROJECT / "data" / "granule_per_cell.csv")
C["treatment"] = C.treatment.fillna("As")
WELLS = config.wells("G3BP1")
print(f"{len(WELLS)} G3BP1 wells, threshold = {FACTOR} x cell mean, "
      f"min {MIN_PX} px")

frames = []
for i, w in enumerate(WELLS, 1):
    f = CKPT / f"{w}.csv"
    if f.exists():
        d, tag = pd.read_csv(f), "cached"
    else:
        t0 = time.time()
        sub = C[C.well == w].dropna(subset=["cell_label", "cell_mch_mean"])
        means = (sub.groupby(sub.cell_label.astype(int)).cell_mch_mean.first())
        d = per_cell(w, means)
        d.to_csv(f, index=False)
        tag = f"{time.time() - t0:.0f}s"
    frames.append(d)
    print(f"  [{i:2d}/{len(WELLS)}] {w}  {len(d):6,} cells  "
          f"median {d.n_gran_rel.median():5.0f} gran  {tag}", flush=True)

R = pd.concat(frames, ignore_index=True)
C["cell_label"] = C.cell_label.astype("Int64")
R["cell_label"] = R.cell_label.astype("Int64")
M = C.merge(R, on=["well", "cell_label"], how="inner")
M["gr_density_rel"] = M.n_gran_rel / M.cyto_area_um2 * 100      # per 100 um2
M.to_csv(config.PROJECT / "data" / "granule_relative_threshold.csv",
         index=False)

print(f"\n{len(M):,} cells written to data/granule_relative_threshold.csv")
print("\nMEDIAN PER CONDITION x TREATMENT (transfected cells):")
print(M[M.pos].groupby(["condition", "treatment"]).agg(
    cells=("cell_label", "size"),
    fixed_n=("n_granules", "median"),
    rel_n=("n_gran_rel", "median"),
    fixed_ingran=("in_granule", "median"),
    rel_ingran=("in_granule_rel", "median"),
    cv=("cell_mch_cv", "median")).round(3).to_string())
