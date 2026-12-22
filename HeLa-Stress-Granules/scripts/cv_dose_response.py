"""G3BP1 CV against construct dose, on its own.

Run:  conda activate imaging-analysis
      python scripts/cv_dose_response.py            [--treatment As|As+GSK]

Writes  figures/cv_dose_response.png
        data/cv_dose_response.csv
        thesis copy -> images/plots/sg-cv-dose-response.png

What is plotted
---------------
y   each cell's G3BP1 CV divided by the median CV of the UNTRANSFECTED cells
    in the same well. 1.0 means transfection changed nothing. Below 1.0 the
    G3BP1 signal is less punctate.
x   that cell's construct intensity, binned, log axis, in GFP-control units
    (1 = median transfected GFP-control cell of this plate).

CV is std/mean over the cell's G3BP1 pixels. No granule segmentation enters
it, so it is immune to the hand-pipetted antibody gradient that makes
threshold-based granule counts uncomparable between wells on this plate --
rho = -0.11 against staining intensity, against +0.85 to +0.94 for count,
area and in-granule fraction.

The band is replicate spread, not a confidence interval
--------------------------------------------------------
Each WELL gets its own median in each expression bin; the line is the median
across wells and the band is their min-max. Cells inside one well are not
independent replicates, so an interval computed over cells would be far too
narrow and would describe sampling rather than reproducibility. With 2-3
wells per construct the full range is the honest display. A well joins a bin
only if it has MIN_WELL_CELLS there, and the band is drawn only where at
least two wells qualify -- which is why dCT (n = 2) has a band and the
single-well treatments would not.
"""

from pathlib import Path
import argparse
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

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--treatment", default="As",
                help="plate treatment to plot; only the default gets a "
                     "thesis copy")
TREAT = ap.parse_args().treatment
TSUF = "" if TREAT == "As" else "_" + TREAT.replace("+", "_")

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
# Fixed, and IDENTICAL to 20260829's cv_dose_response.py. These two panels sit
# side by side as replicates; axes that autoscale separately would make the same curve look like a
# different result. Widen in BOTH files or in neither.
XLIM = (100, 4500)      # no data below 100
YLIM = (0.25, 1.20)      # GFP-relative values reach ~0.30
# ==========================================================================

C = pd.read_csv(config.PROJECT / "data" / "granule_per_cell.csv")
C = C[C.treatment.fillna("As") == TREAT]
if not len(C):
    raise SystemExit(f"no cells with treatment {TREAT!r}")
C = C[(C.cell_area_um2 >= MIN_CELL_AREA) & C.cell_label.notna()]

base = C[~C.pos].groupby("well")[COL].median()
C[NORM] = C[COL] / C.well.map(base)
conds = [c for c in ORDER if c in set(C.condition)]
print(f"treatment {TREAT!r}: {len(C):,} cells, {C.well.nunique()} wells")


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


# GFP-control normalisation. Each cell's ratio to its well's
# untransfected cells is divided again by the GFP-control curve at the same
# construct intensity: log-interpolated between the control's bin medians,
# HELD at its first/last bin outside its range. 1.0 = same as inert GFP
# expressed to the same level. The +GSK side has no GFP control on this
# plate, so this applies to the arsenite-only side.
# x is drawn in counts.
REL = "cell_mch_cv_gfp"
G = bin_curves(NORM)
G = G[G.condition == "GFP ctrl"].sort_values("x")
if G.empty:
    raise SystemExit(f"no GFP-control curve for treatment {TREAT!r}; "
                     "the GFP-relative ratio needs one")
C[REL] = C[NORM] / np.interp(np.log10(C.construct.clip(lower=1)),
                             np.log10(G.x.values), G.y.values)
B = bin_curves(REL)
B.to_csv(config.PROJECT / "data" / f"cv_dose_response{TSUF}.csv", index=False)

print("\nmedian across wells of each well's median, per expression bin")
print(B.pivot_table(index="condition", columns="lo_bin", values="y")
      .reindex(conds).rename(index=SHORT).round(3).to_string())

# ==========================================================================
# Two render profiles, as in the dose-response core. "screen" is this project's working figure: wide, with its title and
# the caption paragraphs that make it readable on its own.
#
# "print" is a panel of a multi-panel figure, AUTHORED at the
# width it occupies there -- half a composite row -- so the composite pastes
# it 1:1 and these point sizes are the ones that reach the page. It carries
# NO key and NO title: the six constructs are named once in the shared key
# drawn under the panels, which are
# named by the thesis caption. A panel built that way cannot be read on its
# own, which is why the screen render still exists.
HALF_IN = config.HALF_IN      # a 50% row, less the gutter
_PH = HALF_IN * 0.70
# print: SQUARE axes, 1.356 in (732 px)
SQ_W, SQ_H = 1025 / 540, 936 / 540

PROFILES = {
    "screen": dict(
        figsize=(9.2, 6.9),
        adjust=dict(left=.095, right=.975, top=.93, bottom=.33),
        label=11.5, tick=10, legend=10, ms=6, mew=1.0, lw=2.2, title=True, key=True),
    "print": dict(
        figsize=(SQ_W, SQ_H),
        # inches, not fractions: bbox=None clips, so every margin has to hold
        # its labels whatever the panel height is
        adjust=dict(left=.504 / SQ_W, right=.98,
                    top=1 - .043 / SQ_H, bottom=.335 / SQ_H),
        label=5.8, tick=5.8, legend=5.0, ms=2.0, mew=0, lw=.68,
        title=False, key=False),
}


def second_row(ax, text, pt=5.0):
    """Second, smaller row of a y label, between the label and the ticks: what
    the CV is relative to. Same helper in the other panel scripts.
    An annotation, so strip_for_thesis keeps it."""
    ax.yaxis.labelpad = 8.5
    ax.annotate(text, xy=(1, .5), xycoords=ax.yaxis.label, xytext=(1.2, 0),
                textcoords="offset points", rotation=90, ha="left",
                va="center", fontsize=pt, annotation_clip=False)


def cv_figure(P):
    fig, ax = plt.subplots(figsize=P["figsize"])
    fig.subplots_adjust(**P["adjust"])
    for c in conds:
        b = B[B.condition == c].sort_values("x")
        if b.empty:
            continue
        hue = config.CONDITION_COLOR[c]
        if (b.wells >= 2).any():
            ax.fill_between(b.x, b.band_lo, b.band_hi, color=hue, alpha=.15,
                            lw=0, zorder=1)
        nw = int(C[(C.condition == c) & C.pos].well.nunique())
        ax.plot(b.x, b.y, "-o", ms=P["ms"], mew=P["mew"], lw=P["lw"], color=hue, zorder=3,
                label=f"{SHORT[c]}   n = {nw}")
    ax.axhline(1.0, color="#b4b2a9", ls=":", lw=1.4)
    ax.set_ylim(*YLIM)
    ax.set_xscale("log")
    # labeled ticks 1-2-5
    ax.xaxis.set_major_locator(FixedLocator(
        [m * 10.0 ** e for e in range(-3, 4) for m in (1, 2, 5)]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    if not P["key"]:
        ax.set_xlim(*XLIM)
    ax.set_xlabel("Construct mean intensity (counts)",
                  fontsize=P["label"])
    # the print render says "ratio", as the speckle panels do; what it is a
    # ratio OF, and the well counts, go in the caption
    ax.set_ylabel("G3BP1 CV ratio, relative to GFP control" if P["key"]
                  else "G3BP1 CV", fontsize=P["label"])
    if not P["key"]:
        second_row(ax, "(relative to GFP-control)")
    ax.tick_params(labelsize=P["tick"])
    if P["key"]:
        # colour is the only thing identifying the six constructs, so this
        # legend survives into the thesis copy while the caption does not
        config.keep(ax.legend(fontsize=P["legend"], framealpha=.93,
                              loc="lower left"))
    ax.grid(alpha=.22)
    if P["title"]:
        ax.set_title("G3BP1 CV vs construct dose"
                     + ("" if TREAT == "As" else f"   {chr(0xB7)}   {TREAT}"),
                     loc="left", fontsize=13.5, weight="bold", pad=12)
    return fig, ax


fig, ax = cv_figure(PROFILES["screen"])

cap = (
    "y: each cell's G3BP1 CV divided by the median CV of the UNTRANSFECTED "
    "cells in its own well, then by the GFP-control curve at the same "
    "construct intensity (held at its end bins outside its range), so 1.0 "
    "means the same as inert GFP and below 1.0 less punctate. "
    "CV is std/mean over the cell's G3BP1 pixels, with no granule "
    "segmentation in it, which is why it survives the antibody gradient on "
    "this plate (rho = -0.11 against staining intensity, against +0.85 to "
    "+0.94 for granule count, area and in-granule fraction).\n"
    "x: that cell's construct intensity in counts, binned on a log axis. "
    "Only bins "
    f"holding at least {MIN_CELLS} cells are drawn.\n"
    "Band: replicate spread, NOT a confidence interval. Each well gives one "
    "median per bin; the line is the median across wells and the band their "
    f"full min-max. A well joins a bin only with at least {MIN_WELL_CELLS} "
    "cells there, and the band needs two such wells. Cells within a well are "
    "not independent replicates, so an interval computed over them would "
    "describe sampling, not reproducibility.\n"
    "n is the number of WELLS. The GFP control sits at 1.0 by construction; "
    "its own spread between wells is its band.")
fig.text(.095, .265, "\n".join(twrap.fill(p, 132) for p in cap.split("\n")),
         fontsize=9.2, color="#4a4a48", ha="left", va="top", linespacing=1.5)

out = config.PROJECT / "figures" / f"cv_dose_response{TSUF}.png"
config.save_figure(fig, out, facecolor="white", thesis=None)
plt.close(fig)

if not TSUF:
    figp, _ = cv_figure(PROFILES["print"])
    # 540 dpi so the panel pastes 1:1 into the composite's half row
    config.save_figure(figp, out, project=False, facecolor="white",
                       thesis="sg-cv-dose-response.png",
                       thesis_dpi=540, thesis_bbox=None)
    plt.close(figp)

print(f"\nwrote figures/{out.name}")
print(f"wrote data/cv_dose_response{TSUF}.csv")
