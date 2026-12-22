"""G3BP1 CV against construct dose, on its own -- the 20260829 counterpart.

Run:  conda activate imaging-analysis
      python scripts/cv_dose_response.py

Writes  figures/cv_dose_response.png
        data/cv_dose_response.csv
        thesis copy -> images/plots/sg-cv-dose-response-run3.png

Why this file exists
--------------------
It is a port of 20261008's cv_dose_response.py, kept deliberately line-for-
line comparable so the two plates can be put side by side in the thesis as
independent replicates. Same readout, same cell-area floor, same
fixed expression bins, same per-well normalisation, same replicate band. The
ONLY differences are the plate it reads and that this plate carries no drug
arm, so there is no --treatment switch.

The stress-granule readout exists on TWO of the four plates. 20260805 and
20260819 are speckle-only plates with no G3BP1 arm at all, so the complete set
of granule replicates is this plate and 20261008 -- there is no run 1 or run 2
to add.

What is plotted
---------------
y   each cell's G3BP1 CV divided by the median CV of the UNTRANSFECTED cells
    in the same well. 1.0 means transfection changed nothing. Below 1.0 the
    G3BP1 signal is less punctate.
x   that cell's raw construct intensity, binned, log axis.

CV is std/mean over the cell's G3BP1 pixels. No granule segmentation enters
it, which is what makes it comparable between plates that were stained and
thresholded separately.

The band is replicate spread, not a confidence interval
--------------------------------------------------------
Each WELL gets its own median in each expression bin; the line is the median
across wells and the band is their min-max. Cells inside one well are not
independent replicates, so an interval computed over cells would describe
sampling rather than reproducibility. A well joins a bin only if it has
MIN_WELL_CELLS there, and the band is drawn only where at least two wells
qualify.
"""

from pathlib import Path
import sys
import textwrap as twrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter       # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config                                                    # noqa: E402
import thesis_figures as tf                                      # noqa: E402

# ==========================================================================
COL, NORM = "cell_mch_cv", "cell_mch_cv_norm"
ORDER = ["DYRK3 FL", "DYRK3 dNT", "DYRK3 dCT", "DYRK3 CD",
         "DYRK3 kinase dead", "GFP ctrl"]
SHORT = {"DYRK3 FL": "FL", "DYRK3 dNT": "ΔNT", "DYRK3 dCT": "ΔCT",
         "DYRK3 CD": "CD", "DYRK3 kinase dead": "KD",
         "GFP ctrl": "GFP ctrl"}
MIN_CELL_AREA = 150          # um2 -- drop slivers at the montage edge
MIN_CELLS = 25               # cells a BIN needs, pooled
MIN_WELL_CELLS = 10          # cells a WELL needs in a bin to join the band
EXPR_BINS = np.array([100, 200, 350, 600, 1000, 1800, 3200])
# Fixed, and IDENTICAL to 20261008's cv_dose_response.py. These two panels sit
# side by side as replicates; axes that autoscale separately would make the same curve look like a
# different result. Widen in BOTH files or in neither.
YLIM = (0.25, 1.20)      # GFP-relative values reach ~0.30
# ==========================================================================

C = pd.read_csv(config.PROJECT / "data" / "granule_per_cell.csv")
C = C[C.experiment == "G3BP1"]
C = C[(C.cell_area_um2 >= MIN_CELL_AREA) & C.cell_label.notna()]

base = C[~C.pos].groupby("well")[COL].median()
C[NORM] = C[COL] / C.well.map(base)
conds = [c for c in ORDER if c in set(C.condition)]
print(f"{len(C):,} cells, {C.well.nunique()} wells")

# --- bin, per well, then across wells --------------------------------------
def bin_curves(col):
    rows = []
    for c in conds:
        g = C[(C.condition == c) & C.pos & C[col].notna()]
        for lo, hi in zip(EXPR_BINS[:-1], EXPR_BINS[1:]):
            s = g[(g.construct >= lo) & (g.construct < hi)]
            if len(s) < MIN_CELLS:
                continue
            per = s.groupby("well")[col].agg(["median", "size"])
            per = per.loc[per["size"] >= MIN_WELL_CELLS, "median"]
            if per.empty:
                continue
            rows.append(dict(condition=c, x=np.sqrt(lo * hi), lo_bin=lo,
                             hi_bin=hi, cells=len(s), wells=len(per),
                             y=float(per.median()), band_lo=float(per.min()),
                             band_hi=float(per.max())))
    return pd.DataFrame(rows)


# GFP-control normalisation, identical to 20261008's
# cv_dose_response.py: ratio to untransfected cells, divided again by the
# GFP-control curve at the same construct intensity (log-interpolated, HELD
# at its end bins outside its range). 1.0 = same as inert GFP.
REL = "cell_mch_cv_gfp"
G = bin_curves(NORM)
G = G[G.condition == "GFP ctrl"].sort_values("x")
C[REL] = C[NORM] / np.interp(np.log10(C.construct.clip(lower=1)),
                             np.log10(G.x.values), G.y.values)
B = bin_curves(REL)
B.to_csv(config.PROJECT / "data" / "cv_dose_response.csv", index=False)

print("\nmedian across wells of each well's median, per expression bin")
print(B.pivot_table(index="condition", columns="lo_bin", values="y")
      .reindex(conds).rename(index=SHORT).round(3).to_string())

# ==========================================================================
fig, ax = plt.subplots(figsize=(9.2, 6.9))
fig.subplots_adjust(left=.095, right=.975, top=.93, bottom=.33)

for c in conds:
    b = B[B.condition == c].sort_values("x")
    if b.empty:
        continue
    hue = config.CONDITION_COLOR[c]
    if (b.wells >= 2).any():
        ax.fill_between(b.x, b.band_lo, b.band_hi, color=hue, alpha=.15,
                        lw=0, zorder=1)
    nw = int(C[(C.condition == c) & C.pos].well.nunique())
    ax.plot(b.x, b.y, "-o", ms=6, lw=2.2, color=hue, zorder=3,
            label=f"{SHORT[c]}   n = {nw}")

ax.axhline(1.0, color="#b4b2a9", ls=":", lw=1.4)
ax.set_ylim(*YLIM)
ax.set_xscale("log")
ax.xaxis.set_minor_formatter(NullFormatter())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("construct mean intensity (counts)", fontsize=11.5)
ax.set_ylabel("G3BP1 CV ratio, relative to GFP control", fontsize=11.5)
ax.tick_params(labelsize=10)
# colour is the only thing identifying the constructs, so this legend
# survives into the thesis copy while the caption below does not
tf.keep(ax.legend(fontsize=10, framealpha=.93, loc="lower left"))
ax.grid(alpha=.22)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)

ax.set_title("G3BP1 CV vs construct dose   ·   "
             "2026-08-29", loc="left", fontsize=13.5, weight="bold", pad=12)

cap = (
    "y: each cell's G3BP1 CV divided by the median CV of the UNTRANSFECTED "
    "cells in its own well, then by the GFP-control curve at the same "
    "construct intensity (held at its end bins outside its range), so 1.0 "
    "means the same as inert GFP and below 1.0 less punctate. "
    "CV is std/mean over the cell's G3BP1 pixels, with no granule "
    "segmentation in it, which is what makes it comparable between plates "
    "stained and thresholded separately.\n"
    "x: that cell's raw construct intensity, binned on a log axis. Only bins "
    f"holding at least {MIN_CELLS} cells are drawn.\n"
    "Band: replicate spread, NOT a confidence interval. Each well gives one "
    "median per bin; the line is the median across wells and the band their "
    f"full min-max. A well joins a bin only with at least {MIN_WELL_CELLS} "
    "cells there, and the band needs two such wells.\n"
    "The identical measurement on the 2026-10-08 plate is "
    "sg-cv-dose-response.png. Those are the only two plates carrying a "
    "stress-granule arm; 20260805 and 20260819 are speckle-only.")
fig.text(.095, .265, "\n".join(twrap.fill(p, 132) for p in cap.split("\n")),
         fontsize=9.2, color="#4a4a48", ha="left", va="top", linespacing=1.5)

out = config.PROJECT / "figures" / "cv_dose_response.png"
tf.save(fig, out, thesis=False, dpi=135, bbox_inches="tight",
        facecolor="white")
plt.close(fig)

# ---- print render --------------------------------------------------------
# Drawn like 20261008's cv_dose_response.py. No key: the multi-panel figure
# draws the construct key.
W, H = 1578 / 540, 1105 / 540
fig, ax = plt.subplots(figsize=(W, H))
fig.subplots_adjust(left=.504 / W, right=.98, top=1 - .0432 / H,
                    bottom=.3744 / H)
for c in conds:
    b = B[B.condition == c].sort_values("x")
    if b.empty:
        continue
    hue = config.CONDITION_COLOR[c]
    if (b.wells >= 2).any():
        ax.fill_between(b.x, b.band_lo, b.band_hi, color=hue, alpha=.15,
                        lw=0, zorder=1)
    ax.plot(b.x, b.y, "-o", ms=2.0, mew=0, lw=.68, color=hue, zorder=3)
ax.axhline(1.0, color="#b4b2a9", ls=":", lw=1.4)
ax.set_ylim(*YLIM)
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator(
    [m * 10.0 ** e for e in range(-3, 4) for m in (1, 2, 5)]))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlim(100, 4500)
ax.set_xlabel("Construct mean intensity (counts)", fontsize=5.8)
ax.set_ylabel("G3BP1 CV", fontsize=5.8)
ax.yaxis.labelpad = 8.5
ax.annotate("(relative to GFP-control)", xy=(1, .5), xycoords=ax.yaxis.label,
            xytext=(1.2, 0), textcoords="offset points", rotation=90,
            ha="left", va="center", fontsize=5.0, annotation_clip=False)
ax.tick_params(labelsize=5.8)
ax.grid(alpha=.22)
tf.save(fig, out, project=False, facecolor="white", thesis_dpi=540,
        thesis_bbox=None)
plt.close(fig)
print(f"\nwrote figures/{out.name}")
print("wrote data/cv_dose_response.csv")
