"""Everything the 20260829 scripts share: paths, channel map, colours, and the
per-cell table builder.

Imported by every other script here, so a path or a threshold is edited in ONE
place. Nothing in this file reads the network until you call a loader.

This is a third, separate experiment
------------------------------------
Fractal project 559_20260829_hela_dyrk_truncations, dataset 1822 ("entire
plate"). Its results live in THIS folder and nowhere else; nothing here reads
or writes the 20260805 / 20260819 folders except apply_classifiers.py, which
loads their trained classifiers and compares feature ranges against them.

The plate holds two experiments (plate_map.csv, column `experiment`)
--------------------------------------------------------------------
  SON    columns 02-06, 30 wells. The nuclear-speckle experiment, same
         stains as before: construct on GFP (ch0), SON on mCh (ch1), DAPI
         (ch2), pSR on FR (ch3). All five DYRK3 constructs + GFP control on
         one plate, in a RANDOMISED layout (a condition's replicates are
         spread over rows and columns; see the map). 3 wells per construct,
         except dCT which has 4, and 14 GFP-control wells.
  G3BP1  columns 08-10, 18 wells. A preliminary experiment with different
         stains: construct on GFP, G3BP1 antibody on mCh, DAPI, and SUCCS
         (whole-protein stain) on FR. One construct per row. SON is NOT
         stained here, so nothing about speckles can be read from these
         wells and the dose-response pipeline skips them. The G3BP1/SUCCS
         channel assignment is the written description of the layout and has NOT
         been verified against the images; if it is the other way round, swap
         the two columns in plate_map.csv and nothing else needs to change.

ACQUISITION -- read from the .mes / .mrf / .mlf, not assumed
------------------------------------------------------------
<RAW_ROOT>/20260829-HeLa-Nuclear-Speckles-G3BP1-AL_20260829_143803
  settings file 20250120_AL_U2OS_ABtest.mes -- the SAME file as both earlier
  plates: Ch1 100 ms, Ch2 150 ms, Ch3 250 ms, Ch4 250 ms, InputLevel 1000 on
  every channel, 60x W, binning 1, 0.10713 um/px. Intensities are therefore
  on the same scale as 20260805 and 20260819.
  Z stack -10..+20 um, 1 um slices, maximum projection (31 planes; 20260819
  used -10..+25, 20260805 -9..+9).
  156 fields per well in a 12 x 13 grid, so level 0 is 24000 x 26000 (not
  square) and level 2 is 6000 x 6500. Acquired 2026-08-29 14:38 to
  2026-09-01 02:00.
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
ZARR = (FRACTAL_ROOT + "/559_20260829_hela_dyrk_truncations/"
        "1822_20260829_entire_plate/"
        "AssayPlate_Greiner_CELLSTAR655090.zarr")
RUN_KEY = "20260829"
RUN_LABEL = "2026-08-29  (run 3)"

P = "nucleus_filtered_"                       # feature-column prefix
CH = {0: "GFP", 1: "mCh", 2: "DAPI", 3: "FR"}
LEVEL_PSR, FR_CH = "2", 3                     # 0.43 um/px, far-red channel

# Classifiers, both trained on the 20260805 plate and already transferred
# once (to 20260819). They are loaded from the folder that owns them.
CLF_ROOT = PROJECT.parent / "Nuclear-Speckles"
CLF_MORPH = "classifier_v2_3wells.clf"
CLF_TRANSFECTION = "classifier_transfection_v1.clf"     # the GFP model

# Hues shared with the earlier experiments so a condition looks the same in
# every figure of every run.
CONDITION_COLOR = {"DYRK3 CD": "#d4537e", "DYRK3 FL": "#15807a",
                   "DYRK3 dCT": "#7d3c98", "DYRK3 kinase dead": "#a86500",
                   "DYRK3 dNT": "#2b6cb0", "GFP ctrl": "#12833a"}
CONDITION_ORDER = ["DYRK3 CD", "DYRK3 FL", "DYRK3 dCT", "DYRK3 kinase dead",
                   "DYRK3 dNT", "GFP ctrl"]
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


def wells(experiment=None, imaged_only=True):
    """Wells flagged imaged and present in the zarr; `experiment` narrows to
    "SON" or "G3BP1" (None = both)."""
    p = plate_map()
    cand = p[(p.imaged == 1) if imaged_only else slice(None)]
    if experiment is not None:
        cand = cand[cand.experiment == experiment]
    return [w for w in cand.index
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

    The SAME construction as 20260819's config.cell_table so the experiments
    stay comparable: QC filter, morphology classifier, transfection
    classifier, then readouts normalised to that well's own untransfected
    cells. `son_*` columns are only meaningful for experiment == "SON"; for
    the G3BP1 wells the mCh channel is G3BP1 and is still returned under the
    same names so the QC / classifier steps can be shared.
    """

    prow = plate_map().loc[well]
    con_ch = CH[int(prow.construct_channel)]
    son_ch = CH[int(prow.son_channel)] if pd.notna(prow.son_channel) else "mCh"
    thr = thr_for(well, thr_all)

    X = features(well)
    d = pd.DataFrame({
        "label": X.label.values,
        "area": X["Morphology_area"].values,
        "dapi": X["Intensity_mean_intensity_DAPI"].values,
        "construct": X[f"Intensity_mean_intensity_{con_ch}"].values,
        "son_mean": X[f"Intensity_mean_intensity_{son_ch}"].values,
        "son_std": X[f"Intensity_std_intensity_{son_ch}"].values,
        "fr_mean": X["Intensity_mean_intensity_FR"].values,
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
        # Strip-wise, via dose_response_core.psr_per_label -- reading the
        # whole level-2 label array and FR channel at once has run this
        # machine out of commit memory mid-loop. See that function.
        from dose_response_core import psr_per_label
        d = d.merge(psr_per_label(f"{ZARR}/{well[0]}/{well[1:]}/0",
                                  level=LEVEL_PSR, ch=FR_CH),
                    on="label", how="left")

    if tfall is not None:
        un = d[~d.pos]
        floor = float(thr.son_floor_frac) * un.son_mean.median()
        d["son_callable"] = d.son_mean >= floor
        base = un[un.son_mean >= floor].son_cv.median()
        d["son_norm"] = d.son_cv / base
        if with_psr:
            # pSR floor, same shape as the SON floor: a fraction of THIS
            # well's untransfected median; the denominator is taken from the
            # cells that survive the floor (flooring only the numerator is
            # worse than no floor).
            pfrac = float(getattr(thr, "psr_floor_frac", 0.0) or 0.0)
            pfloor = pfrac * un.psr.median()
            d["psr_callable"] = d.psr >= pfloor
            d["psr_norm"] = d.psr / un[un.psr >= pfloor].psr.median()
            if int(getattr(thr, "psr_exclude", 0) or 0):
                d["psr_callable"] = False

    return d.assign(well=well, condition=prow.condition,
                    experiment=prow.experiment)
