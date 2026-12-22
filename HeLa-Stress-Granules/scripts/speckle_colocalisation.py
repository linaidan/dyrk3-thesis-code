"""Construct intensity on nuclear speckles against the surrounding nucleoplasm (columns 09/10)

Run:  conda activate imaging-analysis
      python scripts/speckle_per_cell.py        (once -- the per-cell table)
      python scripts/speckle_colocalisation.py

Writes  data/speckle_colocalisation_speckles.csv   (one row per speckle)
        data/speckle_coloc_cache/<well>.csv        (checkpoint per well)

The same measure as granule_colocalisation.py, moved into the nucleus
----------------------------------------------------------------------
    speckle    son_seg_ilastik, an ilastik pixel classifier on the SON
               channel. Independent of the construct channel, so the test is
               not circular. Already confined to nuclei.
    ring       the NUCLEOPLASM within RING_PX of that speckle, excluding the
               speckle itself, every other speckle, and anything outside the
               nucleus.
    gfp_local  mean GFP in the speckle / mean GFP in its own ring
    son_local  mean SON in the speckle / mean SON in its own ring

son_local is the positive control: SON defines these objects, so it must
score far above 1.

The null is different here, and this is the important part
-----------------------------------------------------------
On the G3BP1 side the null was inert free GFP: a protein that cannot enrich,
imaged identically. Columns 09 and 10 carry NO GFP-control well -- all five
wells in each column are constructs -- so that null does not exist.

Instead the null is built inside the same nuclei by SHIFTING the speckle mask
by SHIFT_PX and re-measuring. A shifted mask has the same size, the same
shape and the same number of objects, and lands on ordinary nucleoplasm. Any
enrichment it still shows is what this measure returns for a region that is
NOT a speckle -- the density, thickness and segmentation-bias floor. Shifted
objects that land on a real speckle, or outside the nucleus, are discarded.

That null is arguably better than an inert protein, because it is measured on
the very same cells and the very same construct. What it cannot do is control
for the construct being non-uniform in the nucleus for reasons unrelated to
speckles.

Caveat carried from the rest of the plate
------------------------------------------
Columns 09/10 are n = 1 well per construct per treatment, so nothing here
carries a well-level error bar.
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
BLOCK, PAD = 512, 64
RING_PX = 4                  # ~0.9 um local background annulus
SHIFT_PX = 12                # ~2.6 um, larger than a speckle
MIN_OBJ_PX, MIN_RING_PX = 8, 25
N_KEEP = 25000               # per well, subsampled before storing
GFP, MCH = 0, 1
# ==========================================================================

CKPT = config.PROJECT / "data" / "speckle_coloc_cache"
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


def enrich(lab, nlab, keepmask, g, m, nucleo, allobj):
    """Per-object in/ring means for a labelled image.

    `keepmask` is where the objects actually are, `nucleo` the nucleoplasm the
    ring may occupy, `allobj` every object that a ring must avoid.
    """
    dil = ndi.grey_dilation(lab, size=(2 * RING_PX + 1, 2 * RING_PX + 1))
    rm = (dil > 0) & ~allobj & nucleo
    oid, rid = lab[keepmask], dil[rm]
    nb = nlab + 1
    bc = lambda a, w=None: np.bincount(a, weights=w, minlength=nb)[:nb]
    n_o, n_r = bc(oid), bc(rid)
    out = dict(n_obj=n_o, n_ring=n_r,
               g_in=bc(oid, g[keepmask]), g_rg=bc(rid, g[rm]),
               m_in=bc(oid, m[keepmask]), m_rg=bc(rid, m[rm]))
    return out, oid


def per_speckle(well):
    zw = f"{config.ZARR}/{well[0]}/{well[1:]}/0"
    iz = zarr.open(zw, mode="r")[I_LEVEL]
    nz = zarr.open(f"{zw}/labels/nucleus_filtered", mode="r")[I_LEVEL]
    sz = zarr.open(f"{zw}/labels/son_seg_ilastik", mode="r")[I_LEVEL]
    H = nz.shape[-2]
    out = []
    for y in range(0, H, BLOCK):
        y0, y1 = max(0, y - PAD), min(H, y + BLOCK + PAD)
        n = read(nz, (0, slice(y0, y1)))
        if not (n > 0).any():
            continue
        s = read(sz, (0, slice(y0, y1)))
        sm = (s > 0) & (n > 0)
        if sm.sum() < MIN_OBJ_PX:
            continue
        g = read(iz, (GFP, 0, slice(y0, y1))).astype(np.float64)
        m = read(iz, (MCH, 0, slice(y0, y1))).astype(np.float64)
        innuc = n > 0
        nucleo = innuc & ~sm

        lab, nlab = ndi.label(sm, structure=STRUCT)
        if nlab == 0:
            continue
        real, oid = enrich(lab, nlab, sm, g, m, nucleo, sm)
        nuc_of = np.zeros(nlab + 1, dtype=np.int64)
        nuc_of[oid] = n[sm]
        rows_ = np.nonzero(sm)[0].astype(np.float64)
        cy = (np.bincount(oid, weights=rows_, minlength=nlab + 1)[:nlab + 1]
              / np.maximum(real["n_obj"], 1))

        # --- the null: the same objects, shifted onto ordinary nucleoplasm --
        shifted = np.roll(lab, (SHIFT_PX, SHIFT_PX), axis=(0, 1))
        valid = (shifted > 0) & innuc & ~sm
        shifted = np.where(valid, shifted, 0)
        null, _ = enrich(shifted, nlab, valid, g, m, nucleo, sm | valid)

        keep = ((real["n_obj"] >= MIN_OBJ_PX) & (real["n_ring"] >= MIN_RING_PX)
                & (cy + y0 >= y) & (cy + y0 < min(y + BLOCK, H)))
        keep[0] = False
        idx = np.flatnonzero(keep)
        if not len(idx):
            continue
        nn = np.maximum(null["n_obj"][idx], 1)
        nr = np.maximum(null["n_ring"][idx], 1)
        ok_null = ((null["n_obj"][idx] >= MIN_OBJ_PX)
                   & (null["n_ring"][idx] >= MIN_RING_PX))
        out.append(pd.DataFrame({
            "well": well, "nucleus_label": nuc_of[idx],
            "obj_px": real["n_obj"][idx].astype(int),
            "ring_px": real["n_ring"][idx].astype(int),
            "gfp_in": real["g_in"][idx] / real["n_obj"][idx],
            "gfp_ring": real["g_rg"][idx] / np.maximum(real["n_ring"][idx], 1),
            "son_in": real["m_in"][idx] / real["n_obj"][idx],
            "son_ring": real["m_rg"][idx] / np.maximum(real["n_ring"][idx], 1),
            "gfp_in_shift": np.where(ok_null, null["g_in"][idx] / nn, np.nan),
            "gfp_ring_shift": np.where(ok_null, null["g_rg"][idx] / nr,
                                       np.nan)}))
        del n, s, g, m, lab, shifted, sm, nucleo, innuc, valid
    if not out:
        return pd.DataFrame()
    D = pd.concat(out, ignore_index=True)
    D["gfp_local"] = D.gfp_in / D.gfp_ring.clip(lower=1e-9)
    D["son_local"] = D.son_in / D.son_ring.clip(lower=1e-9)
    D["gfp_local_null"] = D.gfp_in_shift / D.gfp_ring_shift.clip(lower=1e-9)
    return D


WELLS = config.wells("SON")
print(f"{len(WELLS)} SON wells: {', '.join(WELLS)}")
frames = []
for i, w in enumerate(WELLS, 1):
    f = CKPT / f"{w}.csv"
    if f.exists():
        d, tag = pd.read_csv(f), "cached"
    else:
        t0 = time.time()
        d = per_speckle(w)
        if len(d) > N_KEEP:
            d = d.sample(N_KEEP, random_state=0)
        d.to_csv(f, index=False)
        tag = f"{time.time() - t0:.0f}s"
    frames.append(d)
    print(f"  [{i:2d}/{len(WELLS)}] {w}  {len(d):7,} speckles  {tag}",
          flush=True)

D = pd.concat(frames, ignore_index=True)
C = pd.read_csv(config.PROJECT / "data" / "speckle_cells.csv")
C = C.rename(columns={"label": "nucleus_label"})
C["treatment"] = C.treatment.fillna("none").replace({"": "none"})
D = D.merge(C[["well", "nucleus_label", "condition", "treatment", "pos",
               "construct", "son_cv"]],
            on=["well", "nucleus_label"], how="inner")
D.to_csv(config.PROJECT / "data" / "speckle_colocalisation_speckles.csv",
         index=False)
print(f"\n{len(D):,} speckles in {D.nucleus_label.nunique():,} nuclei")
print("wrote data/speckle_colocalisation_speckles.csv")
