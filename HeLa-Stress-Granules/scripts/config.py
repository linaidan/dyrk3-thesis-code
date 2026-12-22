"""Everything the 20261008 scripts share: paths, channel map, colours, and the
per-cell table builder.

Imported by every other script here, so a path or a threshold is edited in ONE
place. Nothing in this file reads the network until you call a loader.

This is a fourth, separate experiment
-------------------------------------
Fractal project 580_20261008_hela_stress_granules, dataset 1862. Its results
live in THIS folder and nowhere else; nothing here reads or writes the
20260805 / 20260819 / 20260829 folders except apply_classifiers.py, which
loads the trained classifiers and compares feature ranges against them.

The plate holds four groups (plate_map.csv, columns `experiment`, `treatment`)
------------------------------------------------------------------------------
  G3BP1 / As       columns 02-06, rows B-G, 30 wells. The stress-granule
                   experiment: construct on GFP (ch0), G3BP1 on mCh (ch1),
                   DAPI (ch2), SUCCS whole-protein stain on FR (ch3).
                   Arsenite-stressed. RANDOMISED layout. 3 wells per
                   construct except dCT which has 2 (C06 did not transfect,
                   imaged = 0), and 15 GFP-control wells.
  G3BP1 / As+GSK   column 08, rows B-F, 5 wells. Same stains, arsenite PLUS
                   the GSK inhibitor. One well per construct, no control.
  SON / none       column 09, rows B-F, 5 wells. Nuclear speckles, UNTREATED:
                   construct on GFP, SON on mCh, DAPI, pSR on FR.
  SON / GSK        column 10, rows B-F, 5 wells. Same stains, GSK only.

Arsenite is on the G3BP1 side only; the speckle columns are not stressed.
Columns 08/09/10 are n = 1 per construct, so nothing there carries a
well-level error bar.

ACQUISITION -- read from the .mes / .mrf / .mlf, not assumed
------------------------------------------------------------
<RAW_ROOT>/20261008-G3BP1-truncations_20261008_190140
  settings file 20250120_AL_U2OS_ABtest.mes -- the SAME file as all three
  earlier plates: InputLevel 1000 on every channel, 60x W, 0.10713 um/px.
  Intensities are on the same scale as 20260805 / 20260819 / 20260829.
  Emission filters confirm the channel map: Ch1 BP525-50 (GFP), Ch2 BP600-37
  (mCh), Ch3 BP445-45 (DAPI), Ch4 BP676-29 (FR). DAPI and FR share action
  A03 because they are acquired simultaneously on cameras 1 and 4.
  Z -11..+24 um, MAXIMUM PROJECTION on the instrument
  (.mlf: ZImageProcessing="Maximum"), so .mrf ZCount=1 is the count of SAVED
  planes, not a single optical section. The projection is DEEPER than
  20260829's -10..+20, so more out-of-plane cytoplasm projects onto the
  nuclear mask, not less.
  144 fields per well in a 12 x 12 grid, so level 0 is 24000 x 24000 (square,
  unlike 20260829's 24000 x 26000). Acquired 2026-10-08 19:01 to
  2026-10-11 04:22.
"""


from pathlib import Path
import os as _os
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
FRACTAL_ROOT = _os.environ.get("FRACTAL_ROOT", str(Path(__file__).resolve().parents[2] / "fractal"))
ZARR = (FRACTAL_ROOT + "/580_20261008_hela_stress_granules/"
        "1862_20261008_stress_granules/"
        "AssayPlate_Greiner_CELLSTAR655090.zarr")
RUN_KEY = "20261008"
RUN_LABEL = "2026-10-08  (run 4)"

# ---- the far-red channel on columns 09/10 comes from a SECOND conversion --
# In 580 the illumination-correction step over-subtracted the far-red channel
# and floored it at zero. Every pSR number taken from 580 for these ten wells is therefore
# wrong, and wrong in one direction -- it understates pSR, most severely
# where the signal is dimmest.
#
# ONLY the pixels are swapped. 588 re-segmented these wells independently
# (~4% more nuclei, different label ids), and classifier_calls.csv and
# transfection_calls.csv are keyed on (well, label) against 580, so taking
# 588's feature table would silently re-pair every cached classifier call
# with a different cell. Masks, QC, classifiers and all non-FR readouts stay
# on 580; only the FR channel is read from 588, under 580's masks. The two
# conversions share the level-0 grid (24000x24000), so the masks land on the
# right pixels; psr_per_label re-checks that at every call.
#
# 588 also carries a ~110-count background pedestal that 580 lacks. It is
# flat across the field. It does NOT cancel out of psr_norm (it adds to the
# numerator and to the denominator, so it pulls the ratio towards 1.0) nor out
# of raw pSR, so subtract it first.
# Anything plotting raw counts has to say which conversion it came from.
ZARR_PSR = (FRACTAL_ROOT + "/588_20261008_hela_speckles_col_9_10/"
            "1888_20261008_hela_nuclear_speckles/"
            "AssayPlate_Greiner_CELLSTAR655090.zarr")
PSR_WELLS = tuple(f"{r}{c}" for c in ("09", "10") for r in "BCDEF")


def psr_zarr(well):
    """Which conversion a well's far-red pixels should be read from."""
    return ZARR_PSR if well in PSR_WELLS else ZARR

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


# ==========================================================================
# Thesis figure copies
# ==========================================================================
# Every FINAL figure is saved twice: once where it has always gone, inside
# this project's figures/ folder, and once as a print-quality copy in the
# thesis image tree. The thesis places the thesis copy into the text by filename,
# so the name is FIXED -- a re-run overwrites the old copy and the thesis
# keeps compiling. No dates, no version numbers, lowercase with hyphens.
#
#   plots/          data figures: bars, curves, distributions, scatters
#   illustrations/  microscopy panels, crops, montages, schematics
#
# Rules this encodes
#   * 300 dpi and bbox_inches="tight" on the thesis copy, whatever the
#     project copy uses (the project copies run at 125-150 dpi to stay
#     quick to open while iterating).
#   * Only FINAL figures. QC, control and diagnostic plots keep thesis=None
#     and stay in this project.
#   * Only the DEFAULT variant. Scripts with --style or --treatment pass
#     thesis=None for the alternates, so the _box duplicates and the
#     per-treatment reruns never overwrite the thesis copy.
#   * Nothing in the Writing folder is ever deleted, renamed or moved, and
#     no directory is created there. If a target folder is missing the copy
#     is skipped with a warning rather than silently inventing a path.
# thesis image tree and the copy/strip helpers are shared with the other plates
import sys as _sys
_sys.path.append(str(PROJECT.parent / "shared"))
from thesis_output import THESIS_IMAGES, THESIS_DIRS, keep, thesis_copy  # noqa: E402,F401  (used as config.<name>)

# --------------------------------------------------------------------------
# PRINT SIZE: a panel is AUTHORED at the width it will be printed
# --------------------------------------------------------------------------
# The multi-panel thesis figures are 3400 px wide
# and are placed at 16 cm, so a full-width row is 3225 px = 5.98 in on the
# page. A figure authored 16 in wide and pasted into that row has every font
# multiplied by 5.98/16 = 0.37: a 9 pt axis label prints at 3.3 pt.
#
# Scaling the fonts up on the wide canvas does NOT fix it, because
# bbox_inches="tight" measures the visible artists -- bigger type just grows
# the saved canvas and the axes shrink inside it. The only thing that works is
# to author the figure at PANEL_IN and save it with bbox_inches=None, so the
# saved width equals the authored width and nothing is rescaled on the way in.
#
# bbox=None clips instead of growing, so every margin has to be wide enough to
# hold its labels. That is a real constraint, not a detail: check the saved
# PNG, not the screen copy.
COMPOSITE_CM = 16.0
FULL_PANEL_IN = COMPOSITE_CM / 2.54 * (3225 / 3400)   # 5.976 in, a 100% row
# THESIS_PANEL_IN authors a panel at a narrower width, for a composite that
# gives it less than a full row; THESIS_FONT_SCALE brings its type down with
# it. Both default to the full-row values, so nothing changes unless they are
# set. Same names as the 20260829 dose-response core, so one pair of
# variables drives a whole draft composite.
PANEL_IN = float(_os.environ.get("THESIS_PANEL_IN", FULL_PANEL_IN))
# Width of a panel that shares a row, in composite pixels, less the letter
# gutter. 1578 px is a 50% row; a figure whose rows must line up with a NARROWER panel
# above them sets THESIS_HALF_PX to its own number.
HALF_PX = float(_os.environ.get("THESIS_HALF_PX", "1578"))
HALF_IN = COMPOSITE_CM / 2.54 * (HALF_PX / 3400)
FONT_SCALE = float(_os.environ.get("THESIS_FONT_SCALE", "1.0"))


def row_in(default, env="THESIS_ROW_IN"):
    """Height of one sub-panel row, in inches, scaled with the panel width.

    A panel authored narrower has to get shorter in step or its axes stretch.
    Setting the env var overrides the design height outright, which is how a
    draft composite buys vertical room without making the panel narrower than
    its row: the axes go from square to wide, which costs nothing on a curve
    read left to right.
    """
    base = float(_os.environ.get(env, default))
    return base * PANEL_IN / FULL_PANEL_IN


def fs(pt, floor=5.0):
    """A print point size scaled by FONT_SCALE, never below `floor`.

    5 pt is the floor because below it the strokes start to fill in at 300
    dpi; a label that would go under it is a sign the panel is too narrow for
    what it is being asked to carry, not something to solve by shrinking.
    """
    return max(floor, round(pt * FONT_SCALE, 1))


def save_figure(fig, out, thesis=None, kind="plot", dpi=135, project=True,
                thesis_dpi=300, thesis_bbox="tight", **kw):
    """Save a figure to the project, and optionally a thesis copy too.

    `out`     where it has always gone, inside this project
    `thesis`  fixed filename for the thesis copy, or None for QC /
              intermediate / non-default-variant figures

    `project` / `thesis` let a caller render the SAME figure twice and send
    each render where it belongs: a wide "screen" version with its caption for
    this project, and a narrow one authored at PANEL_IN for the thesis. A
    single render cannot serve both -- see the PANEL_IN note above.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if project:
        fig.savefig(out, dpi=dpi, bbox_inches="tight", **kw)
    if thesis:
        thesis_copy(fig, thesis, kind, thesis_dpi=thesis_dpi,
                    thesis_bbox=thesis_bbox, **kw)
    return out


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
        # Strip-wise, via psr_per_label.py -- reading the
        # whole level-2 label array and FR channel at once has run this
        # machine out of commit memory mid-loop. See that function.
        from psr_per_label import psr_per_label
        pz = psr_zarr(well)
        d = d.merge(psr_per_label(f"{ZARR}/{well[0]}/{well[1:]}/0",
                                  level=LEVEL_PSR, ch=FR_CH,
                                  img_zw=(f"{pz}/{well[0]}/{well[1:]}/0"
                                          if pz != ZARR else None)),
                    on="label", how="left")
        if pz != ZARR:
            # fr_mean came from 580's feature table, i.e. from the same
            # floored pixels, and downstream code uses it to decide whether
            # the far-red channel is usable at all. Leaving the broken value
            # in place would keep that gate shut on data that is now fine.
            # The replacement is a median rather than a mean over the same
            # nucleus, which is the more robust statistic anyway.
            d["fr_mean"] = d["psr"]
            d["fr_source"] = "588"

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

    # `treatment` is new on this plate: the same construct appears under
    # arsenite alone and arsenite + GSK, so condition is no longer enough to
    # identify a group. Defaults to "" if an older plate_map lacks the column.
    return d.assign(well=well, condition=prow.condition,
                    experiment=prow.experiment,
                    treatment=getattr(prow, "treatment", ""))
