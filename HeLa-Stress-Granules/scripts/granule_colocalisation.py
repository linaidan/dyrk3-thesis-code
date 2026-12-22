"""Real co-localisation: does the construct have its OWN maximum on a granule?

Run:  conda activate imaging-analysis
      python scripts/granule_colocalisation.py

Writes  data/granule_colocalisation_granules.csv   (one row per granule)
        data/coloc_cache/<well>.csv                (checkpoint per well)

Why the earlier number was not co-localisation
-----------------------------------------------
The first version computed

    sg_enrichment = mean GFP in granule pixels / mean GFP in the REST of the
                    cytoplasm

That is not co-localisation. A granule is a dense, thick object, and in a
maximum projection it carries more cytoplasm per pixel than thin spread
cytoplasm does, so ANY soluble protein reads higher inside it. Inert free GFP
scored 1.91 on that measure while doing nothing at all. A homogeneous signal
overlapping a punctate one is not association.

Co-localisation needs the construct to be punctate TOO, in the same place: a
local maximum of GFP on the granule, above the GFP immediately surrounding
that granule.

What is measured here
---------------------
Per GRANULE, not per cell:

    ring       the cytoplasm within RING_PX of that granule, excluding the
               granule itself, every other granule, and the nucleus
    gfp_local  mean GFP in the granule / mean GFP in its own ring
    mch_local  mean mCh in the granule / mean mCh in its own ring

The ring is a LOCAL background. Cell thickness varies smoothly over distances
much larger than one granule, so a ring carries almost the same thickness as
the granule it surrounds, and dividing by it removes the confound that the
whole-cytoplasm mean could not.

    gfp_local > 1   the construct genuinely peaks on the granule
    gfp_local = 1   the construct is merely present there, and flat

Two independent controls
------------------------
1  THE GFP CONTROL. An inert protein, in the same granules, the same cells,
   the same thickness. Whatever it scores IS the no-co-localisation value on
   this measure. If the ring normalisation does its job it should land near
   1.0, against the 1.91 it scored on the old measure.

2  THE CORRELATION of gfp_local with mch_local ACROSS granules. If the
   construct really partitions into granules, the granules that concentrate
   G3BP1 most should concentrate the construct most. A flat relationship
   means the two signals only coexist.

mch_local doubles as the positive control: G3BP1 defines these objects, so it
has to score far above 1.

IMPLEMENTATION
--------------
One strip-wise pass per well at level 1, because per-cell window reads pull whole 2000x2000
chunks and cost seconds per cell. Rings are built for every granule at once
with a grey dilation of the label image -- each background pixel takes the
label of the granule that reached it -- so there is no per-object Python loop.
Strips overlap by PAD and a granule is kept by the strip that contains its
centroid, so none is counted twice or cut in half.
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
I_LEVEL = "1"                # 0.2143 um/px
BLOCK, PAD = 512, 48         # strip height and overlap
RING_PX = 4                  # ~0.9 um local background annulus
MIN_GRAN_PX, MIN_RING_PX = 8, 25
# A well yields 110-160k granules. Medians and a correlation need nothing like
# that many, and the full tables would be ~450 MB on disk, so each well is
# subsampled with a fixed seed before it is stored.
N_KEEP = 25000
GFP, MCH = 0, 1
# ==========================================================================

CKPT = config.PROJECT / "data" / "coloc_cache"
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


def per_granule(well):
    zw = f"{config.ZARR}/{well[0]}/{well[1:]}/0"
    iz = zarr.open(zw, mode="r")[I_LEVEL]
    cz = zarr.open(f"{zw}/labels/cell_filtered", mode="r")[I_LEVEL]
    nz = zarr.open(f"{zw}/labels/nucleus_filtered", mode="r")[I_LEVEL]
    sz = zarr.open(f"{zw}/labels/stress_granules_size_filtered",
                   mode="r")[I_LEVEL]
    H = cz.shape[-2]
    out = []
    for y in range(0, H, BLOCK):
        y0, y1 = max(0, y - PAD), min(H, y + BLOCK + PAD)
        c = read(cz, (0, slice(y0, y1)))
        s = read(sz, (0, slice(y0, y1)))
        gm = (c > 0) & (s > 0)
        if not gm.any():
            continue
        n = read(nz, (0, slice(y0, y1)))
        cyto = (c > 0) & (n == 0)
        gm &= cyto
        if gm.sum() < MIN_GRAN_PX:
            continue
        g = read(iz, (GFP, 0, slice(y0, y1))).astype(np.float64)
        m = read(iz, (MCH, 0, slice(y0, y1))).astype(np.float64)

        lab, nlab = ndi.label(gm, structure=STRUCT)
        if nlab == 0:
            continue
        # every background pixel takes the label of a granule within RING_PX
        dil = ndi.grey_dilation(lab, size=(2 * RING_PX + 1, 2 * RING_PX + 1))
        rm = (dil > 0) & (lab == 0) & cyto

        gid, rid = lab[gm], dil[rm]
        nb = nlab + 1
        bc = lambda a, w=None: np.bincount(a, weights=w, minlength=nb)[:nb]
        n_g, n_r = bc(gid), bc(rid)
        g_in, g_rg = bc(gid, g[gm]), bc(rid, g[rm])
        m_in, m_rg = bc(gid, m[gm]), bc(rid, m[rm])
        # which cell each granule belongs to, and where its centre sits
        cell_of = np.zeros(nb, dtype=np.int64)
        cell_of[gid] = c[gm]
        rows_ = np.nonzero(gm)[0].astype(np.float64)
        cy = bc(gid, rows_) / np.maximum(n_g, 1)

        keep = (n_g >= MIN_GRAN_PX) & (n_r >= MIN_RING_PX)
        keep[0] = False
        # each granule is owned by the strip holding its centroid
        keep &= (cy + y0 >= y) & (cy + y0 < min(y + BLOCK, H))
        idx = np.flatnonzero(keep)
        if not len(idx):
            continue
        out.append(pd.DataFrame({
            "well": well, "cell_label": cell_of[idx],
            "gran_px": n_g[idx].astype(int), "ring_px": n_r[idx].astype(int),
            "gfp_in": g_in[idx] / n_g[idx], "gfp_ring": g_rg[idx] / n_r[idx],
            "mch_in": m_in[idx] / n_g[idx], "mch_ring": m_rg[idx] / n_r[idx]}))
        del c, s, n, g, m, lab, dil, gm, rm, cyto
    if not out:
        return pd.DataFrame()
    D = pd.concat(out, ignore_index=True)
    D["gfp_local"] = D.gfp_in / D.gfp_ring.clip(lower=1e-9)
    D["mch_local"] = D.mch_in / D.mch_ring.clip(lower=1e-9)
    return D


WELLS = config.wells("G3BP1")
print(f"{len(WELLS)} G3BP1 wells")
frames = []
for i, w in enumerate(WELLS, 1):
    f = CKPT / f"{w}.csv"
    if f.exists():
        d, tag = pd.read_csv(f), "cached"
        if len(d) > N_KEEP:
            d = d.sample(N_KEEP, random_state=0)
    else:
        t0 = time.time()
        d = per_granule(w)
        if len(d) > N_KEEP:
            d = d.sample(N_KEEP, random_state=0)
        d.to_csv(f, index=False)
        tag = f"{time.time() - t0:.0f}s"
    frames.append(d)
    print(f"  [{i:2d}/{len(WELLS)}] {w}  {len(d):7,} granules  {tag}",
          flush=True)

D = pd.concat(frames, ignore_index=True)
C = pd.read_csv(config.PROJECT / "data" / "granule_per_cell.csv")
C["treatment"] = C.treatment.fillna("As")
D = D.merge(C[["well", "cell_label", "condition", "treatment", "pos",
               "construct"]],
            on=["well", "cell_label"], how="inner")
D.to_csv(config.PROJECT / "data" / "granule_colocalisation_granules.csv",
         index=False)
print(f"\n{len(D):,} granules in {D.cell_label.nunique():,} cells")
print("wrote data/granule_colocalisation_granules.csv")
