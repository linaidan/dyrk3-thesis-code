"""Everything the 20260819 scripts share: paths, channel map, colours, and the
per-cell table builder.

Imported by every other script here, so a path or a threshold is edited in ONE
place. Nothing in this file reads the network until you call a loader.

What is different from 20260805, and why it matters
---------------------------------------------------
1. No channel swap. Every construct on this plate is GFP-tagged, so the
   construct is on GFP (ch0) and SON on mCh (ch1) in EVERY well. On the old
   plate column 02 was the other way round. One transfection classifier is
   enough here; there is no mCh construct to route.

2. SON MOVED CHANNEL. It was on GFP in the old column 02 and on mCh elsewhere;
   here it is on mCh throughout. son_cv is dimensionless so it mostly
   transfers, but its untransfected baseline sat at 1.34 on GFP vs 1.40 on mCh
   -- so cv_threshold = 1.0 is inherited, not verified.

3. Acquisition is identical to 20260805. Both plates ran the same settings
   file (20250120_AL_U2OS_ABtest.mes): Ch1 100 ms, Ch2 150 ms, Ch3 250 ms,
   Ch4 250 ms, InputLevel 1000 on every channel -- read out of the .mes and
   .mrf of both acquisitions, not assumed.

   HISTORY, because it is easy to re-derive the wrong thing from old notes:
   the FIRST 20260819 acquisition did run Ch1 at 150 ms with InputLevel 2000.
   That plate was discarded and re-imaged on 2026-08-20 at the standard
   settings, and 20260820-HeLa-Nuclear-Speckles-AL_20260820_151145 is the one
   Fractal processed and every script here reads. Any statement that this
   plate's GFP is off the old scale refers to the discarded acquisition.

4. The projection is 36 planes over -10..+25 um, not 19 over -9..+9. Measured
   effect on an empty pixel is +0.47 counts, i.e. nothing -- max projection
   takes the brightest plane, so extra empty depth is almost free. The risk is
   content, not haze: real objects in the extra depth get picked up.

5. The montage is 10x10 fields, not 14x14, so level 0 is 22000^2 and level 2 is
   5500^2. Level indices still mean the same micron scale.
"""

import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import anndata as ad

# NumPy/pandas noise from empty wells and all-NaN columns, and pandas deprecation notes;
# every other warning is shown
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"(Mean of empty slice|invalid value|divide by zero|All-NaN|Degrees of freedom)")
warnings.filterwarnings("ignore", category=FutureWarning)

# ==========================================================================
PROJECT = Path(__file__).resolve().parent.parent
# folder holding the Fractal project folders (OME-Zarr plates): <repo>/fractal unless FRACTAL_ROOT is set
FRACTAL_ROOT = os.environ.get("FRACTAL_ROOT", str(Path(__file__).resolve().parents[2] / "fractal"))
ZARR = (FRACTAL_ROOT + "/551_20260805_hela_nuclear_speckles/"
        "1807_20260820_hela_nuclear_speckles/"
        "AssayPlate_Greiner_CELLSTAR655090.zarr")

P = "nucleus_filtered_"                       # feature-column prefix
CH = {0: "GFP", 1: "mCh", 2: "DAPI", 3: "FR"}
LEVEL_PSR, FR_CH = "2", 3                     # 0.43 um/px, far-red channel

# Classifiers, both trained on the 20260805 plate. Applying them here is the
# transfer test; if it fails, retrain.
CLF_MORPH = "classifier_v2_3wells.clf"
CLF_TRANSFECTION = "classifier_transfection_v1.clf"     # the GFP model

# Hues are shared with 20260805 so a condition looks the same in both
# experiments. dNT gets BLUE, not the purple 20260805 gave dCT -- the two are
# different truncations and must never be confusable where both are drawn.
CONDITION_COLOR = {"DYRK3 CD": "#d4537e",
                   "DYRK3 dNT": "#2b6cb0",
                   "GFP ctrl": "#00b300",
                   "GFP-DYRK1A": "#e08b1f"}
CONDITION_ORDER = ["DYRK3 CD", "DYRK3 dNT", "GFP ctrl"]
UNTRANSFECTED_GREY = "#a9a79d"
KEEP_CLASS = "interphase"
# ==========================================================================


def plate_map():
    return pd.read_csv(PROJECT / "data" / "plate_map.csv").set_index("well")


def thresholds():
    return pd.read_csv(PROJECT / "data" / "qc_thresholds.csv").set_index("well")


def thr_for(well, thr_all=None):
    t = thresholds() if thr_all is None else thr_all
    return t.loc[well] if well in t.index else t.loc["DEFAULT"]


def wells(imaged_only=True):
    """Wells that are both flagged imaged and actually present in the zarr."""
    p = plate_map()
    cand = p.index[p.imaged == 1] if imaged_only else p.index
    return [w for w in cand
            if Path(f"{ZARR}/{w[0]}/{w[1:]}/0/tables/nucleus_features").exists()]


def features(well):
    """The raw feature table for one well, prefix stripped, plus obs.label."""
    a = ad.read_zarr(f"{ZARR}/{well[0]}/{well[1:]}/0/tables/nucleus_features")
    X = a.to_df().reset_index(drop=True)
    X.columns = [c.replace(P, "") for c in X.columns]
    X.insert(0, "label", a.obs.label.astype(int).values)
    return X


def cell_table(well, thr_all=None, morph=None, tfall=None, with_psr=False):
    """One row per nucleus, with everything the analysis scripts need.

    Deliberately the SAME construction as for 20260805 so
    the two experiments stay comparable: QC filter, morphology classifier,
    transfection classifier, then readouts normalised to that well's own
    untransfected cells.
    """
    import zarr

    prow = plate_map().loc[well]
    son_ch, con_ch = CH[int(prow.son_channel)], CH[int(prow.construct_channel)]
    thr = thr_for(well, thr_all)

    X = features(well)
    d = pd.DataFrame({
        "label": X.label.values,
        "area": X["Morphology_area"].values,
        "dapi": X["Intensity_mean_intensity_DAPI"].values,
        "construct": X[f"Intensity_mean_intensity_{con_ch}"].values,
        "son_mean": X[f"Intensity_mean_intensity_{son_ch}"].values,
        "son_std": X[f"Intensity_std_intensity_{son_ch}"].values,
    })
    d["son_cv"] = d.son_std / d.son_mean.replace(0, np.nan)
    d = d[(d.dapi >= float(thr.dapi_min)) & (d.area >= float(thr.area_min))]

    if morph is not None:
        d = d.merge(morph.loc[morph.well == well, ["label", "cell_class"]],
                    on="label", how="left")
        d = d[d.cell_class.fillna("unclassified") == KEEP_CLASS]
    if tfall is not None:
        d = d.merge(tfall.loc[tfall.well == well, ["label", "transfection"]],
                    on="label", how="left")
        d["pos"] = d.transfection == "transfected"

    if with_psr:
        zw = f"{ZARR}/{well[0]}/{well[1:]}/0"
        lab = np.asarray(zarr.open(f"{zw}/labels/nucleus_filtered",
                                   mode="r")[LEVEL_PSR][0])
        fr = np.asarray(zarr.open(zw, mode="r")[LEVEL_PSR][FR_CH, 0])
        inside = lab > 0
        flat = pd.DataFrame({"label": lab[inside].astype(np.int32),
                             "val": fr[inside].astype(np.float32)})
        del lab, fr, inside
        d = d.merge(flat.groupby("label").val.median().rename("psr").reset_index(),
                    on="label", how="left")
        del flat

    if tfall is not None:
        un = d[~d.pos]
        floor = float(thr.son_floor_frac) * un.son_mean.median()
        d["son_callable"] = d.son_mean >= floor
        base = un[un.son_mean >= floor].son_cv.median()
        d["son_norm"] = d.son_cv / base
        if with_psr:
            # pSR floor, same shape as the SON floor: a fraction of THIS well's
            # untransfected median. It exists because D09/D10/B09 carry a large
            # dark patch in both antibody channels with DAPI clean -- a
            # staining artifact whose cells would otherwise be read as "pSR
            # went down".
            #
            # CAVEAT, and it is a real one: the anchor is that well's own
            # untransfected median, which the patch itself depresses (D09 14,
            # B09 23, D10 19 vs 21-35 in clean wells). So the floor sits LOWER
            # exactly where it needs to sit higher, and under-corrects. It is
            # kept per-well for consistency with the SON floor; psr_callable is
            # a separate column so an absolute floor can be swapped in without
            # touching anything else.
            pfrac = float(getattr(thr, "psr_floor_frac", 0.0) or 0.0)
            pfloor = pfrac * un.psr.median()
            d["psr_callable"] = d.psr >= pfloor
            # Denominator from the cells that SURVIVE the floor, same as SON
            # above. Flooring only the numerator leaves the unstained cells in
            # the denominator, depressing it and inflating every ratio in the
            # well -- measurably worse than no floor at all.
            d["psr_norm"] = d.psr / un[un.psr >= pfloor].psr.median()
            # A whole well can be excluded from pSR (psr_exclude=1) when its
            # staining patch is spatially confounded with expression, which no
            # per-cell floor can undo -- D09. Implemented by clearing
            # psr_callable, so every pSR figure and statistic drops it without
            # any of them needing to know the concept exists. SON is untouched.
            if int(getattr(thr, "psr_exclude", 0) or 0):
                d["psr_callable"] = False

    return d.assign(well=well, condition=prow.condition)
