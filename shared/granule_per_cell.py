"""Per-cell stress-granule table for the G3BP1 experiment.

Run:  conda activate imaging-analysis
      python scripts/granule_per_cell.py

Writes  data/granule_per_cell.csv        one row per cell
        data/cell_nucleus_map.csv        cell_filtered label <-> nucleus label

The join is not trivial, and getting it wrong is silent
--------------------------------------------------------
stress_granule_features carries `cell_filtered_label` (the parent from
label_assignment_by_overlap). The transfection call and the construct
intensity are keyed to the `nucleus_filtered` label. Those two label spaces
use the SAME SET of integers -- 7755 ids in both, none exclusive to either --
but they do NOT refer to the same objects: measured on B08/D10/G09, cell
label equals nucleus label in only 2.6-3.7% of nuclear pixels.

So `merge(granules, cells, left_on="cell_filtered_label",
right_on="label")` produces a full, plausible-looking table in which almost
every cell is joined to the wrong nucleus. The mapping has to be built from
the pixels: for each nucleus, the cell label covering most of it.

Cell areas are accumulated in the same pass, because granule COUNT scales
with cell size and a count alone cannot tell "more granules" from "bigger
cell".

MEMORY
------
The label arrays are read in horizontal strips. Whole level-2 arrays are
6000 x 6500 uint32 = 156 MB each, and this machine has run out of commit
memory part-way through an 18-well loop before.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import anndata as ad
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config                                                    # noqa: E402

# ==========================================================================
LEVEL = "2"                  # 0.4285 um/px -- mapping and cell areas
BLOCK = 512                  # strip height, in rows of that level
PX_UM = 0.1071334388185653 * 2 ** int(LEVEL)
PX_UM2 = PX_UM ** 2
GP = "stress_granules_size_filtered_"

# Intensity statistics are computed at a FINER level than the mapping. A
# granule is ~1.2 um across, which is only ~3 px at level 2 -- too coarse to
# split a cell's signal into "inside a granule" and "outside" without the
# downsampling itself dominating the answer. At level 1 a granule is ~6 px
# across.
I_LEVEL = "1"                # 0.2143 um/px
I_BLOCK = 512
MCH = 1                      # G3BP1 on mCh in these wells
# ==========================================================================


def cell_nucleus_map(well):
    """For every nucleus label, the cell label covering most of it; plus the
    area of every cell label. One strip-wise pass over two label images."""
    zw = f"{config.ZARR}/{well[0]}/{well[1:]}/0"
    nz = zarr.open(f"{zw}/labels/nucleus_filtered", mode="r")[LEVEL]
    cz = zarr.open(f"{zw}/labels/cell_filtered", mode="r")[LEVEL]
    H = nz.shape[-2]
    pairs = {}
    cell_area = {}
    for y in range(0, H, BLOCK):
        y1 = min(y + BLOCK, H)
        n = np.asarray(nz[0, y:y1])
        c = np.asarray(cz[0, y:y1])
        cv, cc = np.unique(c[c > 0], return_counts=True)
        for v, k in zip(cv, cc):
            cell_area[int(v)] = cell_area.get(int(v), 0) + int(k)
        m = n > 0
        if m.any():
            # count (nucleus, cell) co-occurrences without a global sort
            key = n[m].astype(np.int64) * (int(c.max()) + 1) + c[m].astype(np.int64)
            kv, kc = np.unique(key, return_counts=True)
            base = int(c.max()) + 1
            for k, cnt in zip(kv, kc):
                nu, ce = int(k // base), int(k % base)
                d = pairs.setdefault(nu, {})
                d[ce] = d.get(ce, 0) + int(cnt)
        del n, c, m
    rows = []
    for nu, d in pairs.items():
        ce = max(d, key=d.get)
        if ce == 0:                      # nucleus not covered by any cell
            continue
        rows.append(dict(well=well, nucleus_label=nu, cell_label=ce,
                         frac=d[ce] / sum(d.values())))
    M = pd.DataFrame(rows)
    A = pd.DataFrame([dict(well=well, cell_label=k,
                           cell_area_um2=v * PX_UM2)
                      for k, v in cell_area.items()])
    return M.merge(A, on=["well", "cell_label"], how="left")


def cell_intensity_stats(well):
    """Per cell: CV of G3BP1 inside the cell, and how much of that signal
    lies inside granule pixels.

    Why these two
    -------------
    An object COUNT cannot see dissolution. Any threshold/watershed method
    splits a unimodal image into two classes and returns objects even when
    the protein is uniformly spread -- established on the SON side of this
    project, where Otsu and percentile thresholds invented speckles in
    dissolved nuclei. A cell whose G3BP1 has gone diffuse therefore still
    scores granules, sometimes more of them.

    cv          std/mean of G3BP1 over the cell's pixels. Dimensionless, and
                computed from the pixels alone -- no segmentation of granules
                enters it. Punctate = high, diffuse = low. This is the direct
                analogue of son_cv.
    in_granule  fraction of the cell's total G3BP1 that sits inside granule
                pixels. Does depend on the granule mask, so it is NOT
                independent evidence, but it is the quantity the biology is
                about: dissolution moves protein out of granules at roughly
                constant total.
    gr_px_frac  fraction of the cell's AREA covered by granules.

    Accumulated with bincount over strips, so nothing larger than one strip
    is ever held and no per-cell Python loop runs over pixels.
    """
    zw = f"{config.ZARR}/{well[0]}/{well[1:]}/0"
    iz = zarr.open(zw, mode="r")[I_LEVEL]
    cz = zarr.open(f"{zw}/labels/cell_filtered", mode="r")[I_LEVEL]
    gz = zarr.open(f"{zw}/labels/stress_granules_size_filtered",
                   mode="r")[I_LEVEL]
    H = cz.shape[-2]
    # Exact upper bound on the label values, read from the coarsest pyramid
    # level. The label pyramid is built by MAX aggregation, so the maximum
    # label survives downsampling and level 4 is only ~1500 x 1625 px.
    nb = int(np.asarray(zarr.open(f"{zw}/labels/cell_filtered",
                                  mode="r")["4"][0]).max()) + 1
    s1 = np.zeros(nb); s2 = np.zeros(nb); cnt = np.zeros(nb)
    sg = np.zeros(nb); cg = np.zeros(nb)
    for y in range(0, H, I_BLOCK):
        y1 = min(y + I_BLOCK, H)
        c = np.asarray(cz[0, y:y1])
        m = c > 0
        if not m.any():
            del c, m
            continue
        lab = c[m].astype(np.int64)
        val = np.asarray(iz[MCH, 0, y:y1])[m].astype(np.float64)
        g = np.asarray(gz[0, y:y1])[m] > 0
        s1 += np.bincount(lab, weights=val, minlength=nb)[:nb]
        s2 += np.bincount(lab, weights=val * val, minlength=nb)[:nb]
        cnt += np.bincount(lab, minlength=nb)[:nb]
        sg += np.bincount(lab[g], weights=val[g], minlength=nb)[:nb]
        cg += np.bincount(lab[g], minlength=nb)[:nb]
        del c, m, lab, val, g
    ok = cnt > 0
    ids = np.flatnonzero(ok)
    mean = s1[ok] / cnt[ok]
    var = np.maximum(s2[ok] / cnt[ok] - mean ** 2, 0.0)
    return pd.DataFrame({
        "well": well, "cell_label": ids,
        "cell_mch_mean": mean,
        "cell_mch_cv": np.sqrt(var) / np.maximum(mean, 1e-9),
        "in_granule": sg[ok] / np.maximum(s1[ok], 1e-9),
        "gr_px_frac": cg[ok] / cnt[ok],
    })


def granule_summary(well):
    """Per cell_filtered label: count, size and intensity of its granules."""
    p = f"{config.ZARR}/{well[0]}/{well[1:]}/0/tables/stress_granule_features"
    t = ad.read_zarr(p)
    parent = pd.to_numeric(t.obs["cell_filtered_label"], errors="coerce")
    cols = list(t.var_names)
    idx = {n: cols.index(GP + n) for n in
           ("Morphology_area", "Intensity_sum_intensity_mCh",
            "Intensity_mean_intensity_mCh", "Morphology_roundness")}
    X = t.X
    g = pd.DataFrame({
        "cell_label": parent.values,
        "area": np.asarray(X[:, idx["Morphology_area"]], dtype=np.float32),
        "sum_int": np.asarray(X[:, idx["Intensity_sum_intensity_mCh"]],
                              dtype=np.float32),
        "mean_int": np.asarray(X[:, idx["Intensity_mean_intensity_mCh"]],
                               dtype=np.float32),
        "round": np.asarray(X[:, idx["Morphology_roundness"]],
                            dtype=np.float32),
    })
    del t, X
    n_total = len(g)
    g = g[g.cell_label.notna()]
    g["cell_label"] = g.cell_label.astype(int)
    out = g.groupby("cell_label").agg(
        n_granules=("area", "size"),
        gr_area_med=("area", "median"),
        gr_area_mean=("area", "mean"),
        gr_area_total=("area", "sum"),
        gr_area_p90=("area", lambda v: np.percentile(v, 90)),
        gr_int_total=("sum_int", "sum"),
        gr_int_med=("mean_int", "median"),
        gr_round_med=("round", "median"),
    ).reset_index()
    out.insert(0, "well", well)
    return out, n_total, float(g.cell_label.notna().mean())


morph = pd.read_csv(config.PROJECT / "data" / "classifier_calls.csv")
tfall = pd.read_csv(config.PROJECT / "data" / "transfection_calls.csv")
thr_all = config.thresholds()

maps, cells = [], []
for well in config.wells("G3BP1"):
    M = cell_nucleus_map(well)
    G, n_tot, frac = granule_summary(well)
    I = cell_intensity_stats(well)

    # per-nucleus cell table: QC, classifier calls, construct intensity
    d = config.cell_table(well, thr_all, morph, tfall, with_psr=False)
    d = d.rename(columns={"label": "nucleus_label"})
    d = d.merge(M, on=["well", "nucleus_label"], how="left")
    d = d.merge(G, on=["well", "cell_label"], how="left")
    d = d.merge(I, on=["well", "cell_label"], how="left")
    for c in ("n_granules", "gr_area_total", "gr_int_total"):
        d[c] = d[c].fillna(0)
    cells.append(d)
    maps.append(M)
    print(f"  {well} {d.condition.iloc[0]:18s} {len(d):5d} QC cells  "
          f"{n_tot:8,} granules ({frac*100:.1f}% with a parent)  "
          f"mapped {d.cell_label.notna().mean()*100:5.1f}%  "
          f"median {d.n_granules.median():5.0f} gran/cell  "
          f"cv {d.cell_mch_cv.median():.2f}  "
          f"in-granule {d.in_granule.median()*100:.0f}%", flush=True)

C = pd.concat(cells, ignore_index=True)
pd.concat(maps, ignore_index=True).to_csv(
    config.PROJECT / "data" / "cell_nucleus_map.csv", index=False)

# derived per-cell readouts
C["gr_area_med_um2"] = C.gr_area_med * (0.1071334388185653 ** 2)
C["gr_area_total_um2"] = C.gr_area_total * (0.1071334388185653 ** 2)
C["gr_density"] = C.n_granules / C.cell_area_um2 * 100      # per 100 um2
C["gr_area_frac"] = C.gr_area_total_um2 / C.cell_area_um2
C.to_csv(config.PROJECT / "data" / "granule_per_cell.csv", index=False)

print(f"\n{len(C):,} cells written to data/granule_per_cell.csv")
print(f"cells with no mapped cell label: {C.cell_label.isna().sum():,} "
      f"({C.cell_label.isna().mean()*100:.2f}%)")
print("\nMEDIAN PER CONDITION (all QC cells):")
print(C.groupby("condition").agg(
    cells=("nucleus_label", "size"),
    cell_area=("cell_area_um2", "median"),
    n_gran=("n_granules", "median"),
    gr_um2=("gr_area_med_um2", "median"),
    density=("gr_density", "median"),
    cv=("cell_mch_cv", "median"),
    in_gran=("in_granule", "median")).round(3).to_string())

print("\nTRANSFECTED vs UNTRANSFECTED, pooled over wells:")
for cond, g in C.groupby("condition"):
    p, u = g[g.pos], g[~g.pos]
    print(f"  {cond:18s} cv {u.cell_mch_cv.median():.3f} -> "
          f"{p.cell_mch_cv.median():.3f}   in-granule "
          f"{u.in_granule.median():.3f} -> {p.in_granule.median():.3f}")
