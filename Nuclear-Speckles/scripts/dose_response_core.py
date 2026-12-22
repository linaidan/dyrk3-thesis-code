"""The shared engine behind the dose-response figures.

Not run directly. Imported by:

    dose_response_gfp_units_replicates.py   lines + replicate bands

Why this file exists
--------------------
The binning used to be copied into each figure script, and the copies drifted:
one trimmed to 16 pooled bins with no minimum count, another to 10
per-replicate bins gated at 20 cells and 2 replicates. Same data, same claimed
readout, visibly different line endings, and a reader comparing two figures had
no way to know which one to believe.

So every number these figures draw is computed HERE, exactly once.

There used to be a bandless twin (the same
lines with no band). It is gone, deliberately: where there are replicates the
band is not decoration, it is the error bar, and a line drawn without it
invites a reading of gaps that did not reproduce.

What the line is
----------------
Per condition: shared quantile bin edges from that condition's pooled
transfected cells → each REPLICATE binned separately on those edges → each
replicate's own curve smoothed along the bins → line = median across
replicates, band = min..max across them. A bin is drawn only where at least
MIN_REPS replicates each hold MIN_CELLS cells, which is what makes both curves
stop at the same place.

See the module docstring of dose_response_gfp_units_replicates.py for why the
band is min..max and why the smoothing is applied per replicate rather than to
the band.
"""

from pathlib import Path
import hashlib
import json
import os as _os
import textwrap as twrap
import warnings

import numpy as np
import pandas as pd
import anndata as ad
import zarr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy.stats import spearmanr

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
import thesis_figures as tf                                  # noqa: E402

# NumPy/pandas noise from empty wells and all-NaN columns, and pandas deprecation notes;
# every other warning is shown
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"(Mean of empty slice|invalid value|divide by zero|All-NaN|Degrees of freedom)")
warnings.filterwarnings("ignore", category=FutureWarning)
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

# ==========================================================================
# SETTINGS -- shared by both figures, which is the entire point of this file
# ==========================================================================
L1_Q = .99            # per-well harmonisation percentile, within a condition
N_BINS = 10           # cells of one bin are split across replicates, so bins
                      # must be wider than a pooled-median plot would need
BIN_MAX_Q = .99       # drop the top 1% of expression (see WHY below)
MIN_CELLS = 20        # cells a replicate needs in a bin to count there
MIN_REPS = 2          # replicates a bin needs before it is drawn at all
SMOOTH = 3            # bins in the rolling window along each replicate; 1 = off
BAND = "range"        # "range" (min..max) | "sd" | "sem"
# The title suffix, keyed to BAND so it cannot describe a band the figure is
# not drawing. It used to read "replicates kept apart", which named the
# contrast with a bandless twin figure that no longer exists -- so it told a
# reader what this figure was NOT, rather than what the shading is.
BAND_TITLE = {"range": "band = min–max across replicate wells",
              "sd": "band = mean ± 1 SD across replicate wells",
              "sem": "band = mean ± 1 SEM across replicate wells"}
REPLICATE_BY = "well" # "well" | "row" | "map"
CAP_CHARS = 150       # caption wrap width
LEVEL, FR_CH = "2", 3
SHOW_OLD_CD = False   # 20260805's CD is mCherry-tagged, so its x cannot be put
                      # in GFP units. Drawn on this axis it can only be
                      # misread. True puts it back, dashed and off-axis.
SEED = 0

# Why the top 1% is not drawn: at the brightest cells son_mean can fall faster
# than son_std, so son_cv = std/mean rises for arithmetic reasons. Statistics still use every transfected
# cell; only the drawn line is trimmed.

# run 1 was analysed in its own folder; only its data/ is read from there
OLD_ROOT = PROJECT.parent / "Nuclear-Speckles-Run1"
# folder holding the Fractal project folders (OME-Zarr plates): <repo>/fractal unless FRACTAL_ROOT is set
FRACTAL_ROOT = _os.environ.get("FRACTAL_ROOT", str(Path(__file__).resolve().parents[2] / "fractal"))
RUNS = [
    dict(key="20260805", label="2026-08-05  (run 1)", root=OLD_ROOT,
         zarr=(FRACTAL_ROOT + "/551_20260805_hela_nuclear_speckles/"
               "1795_20260805_hela_nuclear_speckles/"
               "AssayPlate_Greiner_CELLSTAR655090.zarr"),
         ls="--", marker="o", fill="none", pale=0.30, lw=1.9, alpha=0.13),
    dict(key="20260819", label="2026-08-19  (run 2)", root=PROJECT,
         zarr=(FRACTAL_ROOT + "/551_20260805_hela_nuclear_speckles/"
               "1807_20260820_hela_nuclear_speckles/"
               "AssayPlate_Greiner_CELLSTAR655090.zarr"),
         ls="-", marker="s", fill="full", pale=0.0, lw=1.7, alpha=0.20),
]

# One hue per condition, shared by both runs. The light hues are darkened
# versions of the originals: #00b300 green and #e08b1f amber are
# high-luminance, and a thin line in them is hard to see against white.
COND_COLOR = {"DYRK3 CD": "#d4537e", "DYRK3 FL": "#15807a",
              "DYRK3 dCT": "#7d3c98", "DYRK3 kinase dead": "#a86500",
              "DYRK3 dNT": "#2b6cb0", "GFP ctrl": "#12833a"}
# Legend text only; the data keeps its own condition strings.
SHORT_LABEL = {"DYRK3 kinase dead": "DYRK3 KD", "DYRK3 dNT": "DYRK3 ΔNT", "DYRK3 dCT": "DYRK3 ΔCT"}

COND_ORDER = ["DYRK3 CD", "DYRK3 FL", "DYRK3 dCT", "DYRK3 kinase dead",
              "DYRK3 dNT", "GFP ctrl"]
# Blue and purple fills read lighter than pink or green at equal alpha.
BAND_ALPHA = {"DYRK3 dNT": 1.7, "DYRK3 dCT": 1.8}

REF_COND, OFF_CHANNEL = "GFP ctrl", "DYRK3 CD"
P, CH = "nucleus_filtered_", {0: "GFP", 1: "mCh", 2: "DAPI", 3: "FR"}

# legend_loc is per readout because the two have different empty corners.
READOUTS = [
    # col = drawn: base (ratio to untransfected, same well) divided by the
    # GFP control at the same expression -- add_gfp_relative().
    dict(col="son_gfp", base="son_norm", gate="son_callable", kind="son",
         ylab="SON CV ratio, relative to GFP control",
         ylab_short="SON CV",
         title="SON CV vs construct expression",
         legend_loc="lower left"),
    dict(col="psr_gfp", base="psr_norm", gate="psr_callable", kind="psr",
         ylab="median pSR ratio, relative to GFP control",
         ylab_short="Median pSR intensity",
         title="pSR vs construct expression",
         legend_loc="upper left"),
]
# ==========================================================================


def pale(hex_color, f):
    """mix toward white by f, so run 1 reads as the faded version of run 2"""
    if f <= 0:
        return hex_color
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return "#%02x%02x%02x" % tuple(int(round(v * 255))
                                   for v in c + (1 - c) * f)



def _want_cache():
    return "--cache" in _sys.argv


def _cache_paths(run):
    stem = PROJECT / "data" / f"dose_response_cells_{run['key']}"
    return stem.with_suffix(".parquet"), stem.with_suffix(".json")


_CACHE_INPUTS = ("plate_map.csv", "qc_thresholds.csv",
                 "classifier_calls.csv", "transfection_calls.csv")


def _cache_fingerprint(run):
    """Everything that changes WHAT build() puts in the frame.

    This exists because the cache silently corrupted a thesis figure.
    SHOW_OLD_CD was set to False after the first cache was written, and every
    --cache run afterwards kept returning the older frame, re-adding 9,669
    mCherry-tagged DYRK3 CD cells to run 1 and drawing them in GFP-control
    units -- an axis they have no meaning on. A docstring saying "the cache is
    not invalidated automatically" was not enough; now it is checked.

    Covered: the module settings that decide which wells and columns survive,
    the plate (by name, not by where it is stored) and the content (SHA-1) of
    the per-run input tables, so a copied or downloaded data folder still
    matches. A mismatch rebuilds from the zarr and says why.

    Add to this whenever a new setting changes which cells, wells or columns
    come out of build(). It cannot see inside the zarr, so a re-conversion of
    the images still needs a deliberate rebuild.
    """
    s = {"SHOW_OLD_CD": SHOW_OLD_CD, "REF_COND": REF_COND,
         "OFF_CHANNEL": OFF_CHANNEL, "PREFIX": P, "CH": sorted(CH.items()),
         "zarr": "/".join(str(run["zarr"]).replace("\\", "/").split("/")[-3:])}
    for n in _CACHE_INPUTS:
        p = Path(run["root"]) / "data" / n
        s[n] = hashlib.sha1(p.read_bytes()).hexdigest() if p.exists() else None
    return hashlib.sha1(repr(sorted(s.items())).encode()).hexdigest()[:16]


def build(run):
    """Per-cell table for one run, built exactly as that run's own scripts
    build it: QC filter, morphology classifier, transfection classifier, then
    readouts normalised to that well's own untransfected cells."""
    # Cache check first, so that every caller of build() uses it.
    _cf, _mf = _cache_paths(run)
    _fp = _cache_fingerprint(run)
    if _want_cache() and _cf.exists() and _mf.exists():
        meta = json.loads(_mf.read_text())
        if meta.get("fingerprint") != _fp:
            print(f"  !! {run['key']}: cache is STALE (settings or input "
                  f"tables changed since it was written) -- rebuilding from "
                  f"the zarr. Old {meta.get('fingerprint')}, now {_fp}.")
        else:
            C = pd.read_parquet(_cf)
            anchor = float(meta["anchor"])
            print(f"  --cache: {run['key']} {len(C):,} cells from "
                  f"data/{_cf.name}; no zarr access")
            return C, anchor

    root, Z = run["root"], run["zarr"]
    plate = pd.read_csv(root / "data" / "plate_map.csv").set_index("well")
    thr_all = pd.read_csv(root / "data" / "qc_thresholds.csv").set_index("well")
    morph = pd.read_csv(root / "data" / "classifier_calls.csv")
    tfall = pd.read_csv(root / "data" / "transfection_calls.csv")
    wells = sorted(set(morph.well) & set(tfall.well))

    frames = []
    for well in wells:
        prow = plate.loc[well]
        cond = prow.condition
        con_ch = CH[int(prow.construct_channel)]
        if con_ch != "GFP":                     # mCh constructs cannot be
            if not (SHOW_OLD_CD and cond == OFF_CHANNEL):   # put in GFP units
                continue
        son_ch = CH[int(prow.son_channel)]
        thr = thr_all.loc[well] if well in thr_all.index else thr_all.loc["DEFAULT"]
        zw = f"{Z}/{well[0]}/{well[1:]}/0"

        a = ad.read_zarr(f"{zw}/tables/nucleus_features")
        X = a.to_df().reset_index(drop=True)
        X.columns = [c.replace(P, "") for c in X.columns]
        d = pd.DataFrame({
            "label": a.obs.label.astype(int).values,
            "area": X["Morphology_area"].values,
            "dapi": X["Intensity_mean_intensity_DAPI"].values,
            "construct": X[f"Intensity_mean_intensity_{con_ch}"].values,
            "son_mean": X[f"Intensity_mean_intensity_{son_ch}"].values,
            "son_std": X[f"Intensity_std_intensity_{son_ch}"].values,
        })
        d["son_cv"] = d.son_std / d.son_mean.replace(0, np.nan)
        d = d[(d.dapi >= float(thr.dapi_min)) & (d.area >= float(thr.area_min))]
        d = d.merge(morph.loc[morph.well == well, ["label", "cell_class"]],
                    on="label", how="left")
        d = d[d.cell_class.fillna("unclassified") == "interphase"]
        d = d.merge(tfall.loc[tfall.well == well, ["label", "transfection"]],
                    on="label", how="left")
        d["pos"] = d.transfection == "transfected"

        lab = np.asarray(zarr.open(f"{zw}/labels/nucleus_filtered",
                                   mode="r")[LEVEL][0])
        fr = np.asarray(zarr.open(zw, mode="r")[LEVEL][FR_CH, 0])
        inside = lab > 0
        flat = pd.DataFrame({"label": lab[inside].astype(np.int32),
                             "val": fr[inside].astype(np.float32)})
        del lab, fr, inside
        d = d.merge(flat.groupby("label").val.median().rename("psr").reset_index(),
                    on="label", how="left")
        del flat

        un = d[~d.pos]
        floor = float(thr.son_floor_frac) * un.son_mean.median()
        d["son_callable"] = d.son_mean >= floor
        d["son_norm"] = d.son_cv / un[un.son_mean >= floor].son_cv.median()
        # pSR floor, now on BOTH runs and applied at BOTH ends, exactly as the
        # SON floor above: the surviving untransfected cells set the
        # denominator too.
        #
        # Flooring only the numerator is
        # worse than no floor at all. psr_norm divides by the untransfected
        # median of the same well, so the unstained cells that the floor
        # removes from the numerator stay in the denominator, depressing it
        # and INFLATING every ratio in that well. Flooring both ends avoids this.
        pfrac = float(getattr(thr, "psr_floor_frac", 0.0) or 0.0)
        pfloor = pfrac * un.psr.median()
        d["psr_callable"] = d.psr >= pfloor
        if int(getattr(thr, "psr_exclude", 0) or 0):
            d["psr_callable"] = False       # whole well out of pSR (D09)
        d["psr_norm"] = d.psr / un[un.psr >= pfloor].psr.median()
        frames.append(d.assign(well=well, condition=cond, run=run["key"],
                               channel=con_ch))
        print(f"    {well}  {cond:18s} {len(d):5d} cells")

    C = pd.concat(frames, ignore_index=True)
    # The replicate unit. Grouping is always WITHIN a condition, so an id that
    # repeats across conditions (which "map" does) never merges anything.
    if REPLICATE_BY == "row":
        C["rep"] = C.well.str[0]
    elif REPLICATE_BY == "map":
        C["rep"] = C.well.map(plate.replicate.astype(str))
    else:
        C["rep"] = C.well

    # L1 within condition, then this run's OWN GFP-control anchor. Still done
    # PER WELL -- L1 corrects well-to-well transfection efficiency, which is
    # precisely the nuisance we do not want inside the replicate band.
    pos = C[C.pos]
    well_hi = pos.groupby("well").construct.quantile(L1_Q)
    cond_of = C[["well", "condition"]].drop_duplicates().set_index("well").condition
    cond_hi = well_hi.groupby(cond_of).median()
    s1 = pd.Series(cond_hi.reindex(cond_of[well_hi.index]).values / well_hi.values,
                   index=well_hi.index)
    C["con_L1"] = C.construct * C.well.map(s1)
    ref = C[C.pos & (C.condition == REF_COND) & (C.con_L1 > 0)].con_L1
    anchor = ref.median()
    C["con_gfp"] = C.con_L1 / anchor
    print(f"  anchor ({run['key']}) = median transfected {REF_COND} cell "
          f"= {anchor:.0f}   [n = {len(ref)}]")
    try:
        C.to_parquet(_cf, index=False)
        _mf.write_text(json.dumps({"anchor": float(anchor),
                                   "fingerprint": _fp}, indent=1))
        print(f"  cache written -> data/{_cf.name} ({len(C):,} cells); "
              "pass --cache to reuse it")
    except Exception as e:                                   # noqa: BLE001
        print(f"  !! could not write the cache ({e}); continuing")
    return C, anchor




def _cells():
    """Per-cell table for every run; read from disk when --cache is passed.

    build() goes back to the zarr for each well: the nucleus feature table,
    plus psr_per_label() reading the FR channel AND the nucleus label image
    at level 2. That is ~216 MB per well, and over the VPN share (~11.5 MB/s
    measured) about 20 s of transfer before any arithmetic. With 12-30 wells
    it is most of the runtime -- and it used to be paid again by every
    script and every cosmetic re-run, because the in-process cache dies with
    the process.

    The table itself is a few MB. Writing it once and passing --cache later
    turns a ten-minute rebuild into a read. Nothing downstream changes: the
    same C goes on to the same binning, so the figures are identical.

    USE --cache only for layout and styling. Anything that changes the
    per-cell numbers -- a QC threshold, a classifier call, a new well, a
    re-converted zarr -- needs a rebuild, so run without the flag. The cache
    cannot see those inputs change and is not invalidated automatically.
    """
    parts, anchors = [], {}
    for run in RUNS:
        print(f"\n{run['label']}")
        C_, a_ = build(run)
        parts.append(C_)
        anchors[run["key"]] = a_
    return pd.concat(parts, ignore_index=True), anchors


def load():
    """Both runs, concatenated. Returns (C, S, present, anchors)."""
    C, anchors = _cells()
    S = add_gfp_relative(C[C.pos & (C.con_gfp > 0)].copy())
    present =[(r["key"], c) for r in RUNS for c in COND_ORDER
               if len(S[(S.run == r["key"]) & (S.condition == c)])]

    print("\nREPLICATES PER CONDITION (unit = %s):" % REPLICATE_BY)
    for key, c in present:
        reps = S[(S.run == key) & (S.condition == c)].groupby("rep").well.unique()
        print(f"  {key}  {c:18s} {len(reps)} reps  " +
              "  ".join(f"{r}:{'/'.join(sorted(w))}" for r, w in reps.items()))
    return C, S, present, anchors


def gfp_reference(S, run_key, base, gate):
    """The GFP-control curve of one run and readout, as (log10 x, y), built
    with the same per-replicate binning as every other line."""
    g = S[(S.run == run_key) & (S.condition == REF_COND)]
    g = g[g[gate] & g[base].notna()]
    G = by_replicate(g, base)
    if G is None or not len(G):
        raise RuntimeError(f"no GFP-control curve for {run_key} {base}")
    return np.log10(G.x.values), G.y.values


def add_gfp_relative(S):
    """GFP-control normalisation, per run.

    Each cell's ratio to its well's untransfected cells (son_norm, psr_norm)
    is divided again by THAT RUN's GFP-control curve at the same expression
    level, log-interpolated between the control's bin medians and HELD at its
    first/last bin outside its range (np.interp clamps). 1.0 = same as inert
    GFP at the same expression. Same definition as 20260829's core.
    """
    for base, gate in [(r["base"], r["gate"]) for r in READOUTS]:
        out = base.replace("_norm", "_gfp")
        S[out] = np.nan
        for key in S.run.unique():
            lx, ly = gfp_reference(S, key, base, gate)
            m = S.run == key
            S.loc[m, out] = S.loc[m, base].values / np.interp(
                np.log10(S.loc[m, "con_gfp"].values), lx, ly)
    return S


def by_replicate(g, col):
    """Per-bin median for every replicate, on SHARED bin edges, smoothed.

    Each REPLICATE's own trajectory is passed through a centred rolling median
    of SMOOTH bins BEFORE the band is taken across replicates, so the band
    follows smooth curves instead of being smoothed itself. Smoothing the
    envelope directly would smear together two different things: per-replicate
    sampling jitter (noise, worth removing) and the flipping of WHICH replicate
    is currently min or max (which can produce a band no replicate ever sat
    inside). A median, not a mean, so one bad bin does not bleed outward. Gaps
    are preserved: a replicate absent from a bin stays absent.
    """
    g = g[g.con_gfp <= g.con_gfp.quantile(BIN_MAX_Q)]
    if len(g) < N_BINS * MIN_CELLS:
        return None
    edges = np.unique(np.quantile(g.con_gfp, np.linspace(0, 1, N_BINS + 1)))
    if len(edges) < 3:
        return None
    g = g.assign(b=pd.cut(g.con_gfp, edges, labels=False, include_lowest=True))
    xs = g.groupby("b").con_gfp.median()

    per = (g.groupby(["b", "rep"])
             .agg(y=(col, "median"), n=(col, "size")).reset_index())
    per = per[per.n >= MIN_CELLS]
    if not len(per):
        return None

    # bins x replicates, so the rolling window runs ALONG one replicate
    M = per.pivot(index="b", columns="rep", values="y").sort_index()
    M = M.reindex(range(len(edges) - 1))
    if SMOOTH > 1:
        Sm = M.rolling(SMOOTH, center=True, min_periods=1).median()
        M = Sm.where(M.notna())          # never invent a bin a replicate lacks
    N = per.pivot(index="b", columns="rep", values="n").reindex(M.index)

    rows = []
    for b in M.index:
        y = M.loc[b].dropna().values
        if len(y) < MIN_REPS:
            continue
        if BAND == "sd":
            lo, hi = y.mean() - y.std(ddof=1), y.mean() + y.std(ddof=1)
        elif BAND == "sem":
            e = y.std(ddof=1) / np.sqrt(len(y))
            lo, hi = y.mean() - e, y.mean() + e
        else:
            lo, hi = y.min(), y.max()
        rows.append(dict(b=int(b), x=float(xs.loc[b]), y=float(np.median(y)),
                         lo=float(lo), hi=float(hi), k=len(y),
                         n=int(np.nansum(N.loc[b].values)),
                         spread=float(y.max() - y.min())))
    return pd.DataFrame(rows) if rows else None


def per_replicate_slopes(g, col):
    """Slope per decade fitted INSIDE each replicate, plus its Spearman rho."""
    out = []
    for rep, sub in g.groupby("rep"):
        sub = sub[sub[col].notna() & (sub.con_gfp > 0)]
        if len(sub) < 50:
            continue
        lx = np.log10(sub.con_gfp.values)
        out.append(dict(rep=rep, n=len(sub),
                        slope=np.polyfit(lx, sub[col].values, 1)[0],
                        rho=spearmanr(sub.con_gfp, sub[col]).statistic))
    return pd.DataFrame(out)


def stats_table(S, present, out_csv):
    rows = []
    for r in READOUTS:
        for key, c in present:
            g = S[(S.run == key) & (S.condition == c)]
            g = g[g[r["gate"]]]
            g = g[g[r["col"]].notna()]
            if not len(g):
                continue
            for _, x in per_replicate_slopes(g, r["col"]).iterrows():
                rows.append(dict(readout=r["col"], run=key, condition=c,
                                 replicate=x.rep, n_cells=int(x.n), rho=x.rho,
                                 slope_per_decade=x.slope))
    ST = pd.DataFrame(rows)
    ST.to_csv(out_csv, index=False)

    print("\nSLOPE PER DECADE, FITTED IN EACH REPLICATE SEPARATELY:")
    for r in READOUTS:
        print(f"  {r['col']}")
        for key, c in present:
            s = ST[(ST.readout == r["col"]) & (ST.run == key)
                   & (ST.condition == c)]
            if not len(s):
                continue
            v = s.slope_per_decade.values
            flip = "" if (v.min() < 0) == (v.max() < 0) else "   <-- sign flips"
            print(f"    {key}  {c:18s} median {np.median(v):+.3f}  "
                  f"[{v.min():+.3f}, {v.max():+.3f}]  n_rep {len(v)}{flip}")
    return ST


# PRINT RENDER, as for the 20260829 plate: same axis titles, ticks, x and
# y range, line and dot sizes, grid, no key (the composite draws the construct
# key). The numbers are those of 20260829's dose_response_core.py; change them
# together.
PRINT_XLIM = (45, 4500)
MAIN_YLIM = OLD_ROOT.parent / "DYRK-Truncations" / "data" / "print_ylim.json"


def second_row(ax, text, pt=5.0):
    """Second, smaller row of a y label, as in 20260829's core."""
    ax.yaxis.labelpad = 8.5
    ax.annotate(text, xy=(1, .5), xycoords=ax.yaxis.label, xytext=(1.2, 0),
                textcoords="offset points", rotation=90, ha="left",
                va="center", fontsize=pt, annotation_clip=False)


def make_figure(S, present, anchors, ST, readout, bands, out_name,
                only=None, ylim=None, profile="screen", caption=True,
                project=True, thesis=True, thesis_dpi=300,
                uniform_style=False):
    """One dose-response figure. Returns the y range it used.

    `only` restricts the drawing to ONE run key, for the per-run panels that
    sit side by side in the supplementary figure. `ylim` forces the y range,
    which is what makes those panels comparable: left to themselves, two
    single-run panels autoscale to their own data and the same curve ends up
    at a different height in each. run_all_per_run() draws the overlay first
    and feeds its range back in here, so no range is computed twice and the
    panels cannot drift apart from the overlay either.

    Everything else -- binning, smoothing, the band, the gate, the slopes --
    is untouched, so a per-run panel draws exactly the curve the overlay draws
    for that run."""
    col, gate = readout["col"], readout["gate"]
    # Legends sit inside the axes now, so no right-hand strip is reserved.
    P = PROFILES[profile]
    k = P["lw"]
    no_x = profile == "print" and readout["kind"] in NO_X
    if no_x:
        w_in, h_in = P["figsize"]
        a = P["adjust"]
        top_in, bot_in = (1 - a["top"]) * h_in, a["bottom"] * h_in
        h_new = h_in - bot_in + NO_X_BOTTOM_IN
        fig, ax = plt.subplots(figsize=(w_in, h_new))
        fig.subplots_adjust(**{**a, "top": 1 - top_in / h_new,
                               "bottom": NO_X_BOTTOM_IN / h_new})
    else:
        fig, ax = plt.subplots(figsize=P["figsize"])
        fig.subplots_adjust(**P["adjust"])
    handles = {r["key"]: [] for r in RUNS}
    span, widths, off_axis, thin = [], [], [], []

    for key, c in present:
        if only is not None and key != only:
            continue
        run = next(r for r in RUNS if r["key"] == key)
        # In a ONE-RUN panel the dashes, open markers and paling that
        # tell run 1 from run 2 in the overlay have nothing left to
        # distinguish, and they make the panel look like a different
        # kind of data from its neighbour. Draw every run in the
        # solid style there; the overlay keeps the distinction.
        if uniform_style:
            run = {**run, "ls": "-", "fill": "full", "pale": 0.0}
        # print: x in counts, the band as dense in both runs
        ux = anchors[key] if P["terse"] else 1.0
        if P["terse"]:
            run = {**run, "alpha": 0.20}
        g = S[(S.run == key) & (S.condition == c)]
        g = g[g[gate]]
        g = g[g[col].notna()]
        if not len(g):
            continue
        B = by_replicate(g, col)
        if B is None:
            print(f"  ! {key} {c}: too few cells for {N_BINS} replicate bins")
            continue
        col_hex = pale(COND_COLOR[c], run["pale"])
        n_rep = g.rep.nunique()

        if bands and n_rep >= MIN_REPS:
            ax.fill_between(B.x * ux, B.lo, B.hi, color=col_hex, lw=0,
                            zorder=2,
                            alpha=min(run["alpha"] * BAND_ALPHA.get(c, 1.0),
                                      0.45))
            span += [B.lo.values, B.hi.values]
        else:
            span.append(B.y.values)
        ax.plot(B.x * ux, B.y, zorder=4, color=col_hex, ls=run["ls"],
                lw=P.get("curve_lw", run["lw"] * k * P["lw_f"]))
        ax.plot(B.x * ux, B.y, P["marker"], ms=P.get("dot_ms", 4.5 * P["ms"]),
                zorder=5, color=col_hex,
                markerfacecolor=col_hex if run["fill"] == "full" else "white",
                markeredgecolor=col_hex,
                markeredgewidth=P.get("dot_mew", 1.0 * k * P["lw_f"]))
        widths.append((key, c, B.spread.median()))
        if len(B) < N_BINS:
            thin.append((run["label"].split("  ")[0], c, N_BINS - len(B)))
        if g.channel.iloc[0] != "GFP":
            off_axis.append((run["label"], c))

        s = ST[(ST.readout == col) & (ST.run == key) & (ST.condition == c)]
        v = s.slope_per_decade.values if len(s) else np.array([np.nan])
        handles[key].append(Line2D(
            [], [], marker=P["marker"], ms=5.5 * P["ms"], color=col_hex,
            ls=run["ls"], lw=run["lw"] * k * P["lw_f"], markerfacecolor=(
                col_hex if run["fill"] == "full" else "white"),
            markeredgecolor=col_hex,
            # Slope only. The replicate range and n used to sit here too, but
            # three numbers per row made the box large enough to cover the
            # curves it was labelling. Both are still in the CSV, and the
            # ranges are printed to stdout by stats_table().
            label=(SHORT_LABEL.get(c, c) if P["terse"]
                   else f"{c}   {np.median(v):+.3f}/10x")))

    ax.axhline(1.0, color="#b4b2a9", ls=":", lw=1.2 * k, zorder=1)
    if P["terse"]:
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
    else:
        ax.axvline(1.0, color="#8a8a86", ls="--", lw=1.0 * k, alpha=.8,
                   zorder=1)
    ax.set_xscale("log")
    if P["terse"]:
        ax.set_xlim(*PRINT_XLIM)
        ax.xaxis.set_major_locator(FixedLocator(
            [m * 10.0 ** e for e in range(-3, 4) for m in (1, 2, 5)]))
    else:
        ax.set_xlim(S.con_gfp.quantile(.002), S.con_gfp.quantile(.999))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ly = np.concatenate(span)
    lo_, hi_ = ly.min(), ly.max()
    pad = max((hi_ - lo_) * 0.10, 0.03)
    used_ylim = ylim if ylim is not None else (lo_ - pad, hi_ + pad)
    if P["terse"]:
        used_ylim = json.loads(MAIN_YLIM.read_text())[readout["kind"]]
        if lo_ < used_ylim[0] or hi_ > used_ylim[1]:
            print(f"  !! {out_name}: data {lo_:.2f}-{hi_:.2f} outside the "
                  f"main figure's y range {used_ylim}")
    ax.set_ylim(*used_ylim)
    if not P["terse"]:
        # Not on the print render: two lines of grey type sat in the top
        # right of the axes, which is where the curves need their headroom.
        # The dashed line at x = 1 is explained in the x label and the thesis
        # caption, so dropping the note costs nothing and lets the panel be
        # shorter.
        ax.text(1.06, .965, "median transfected\nGFP-control cell (each run)",
                fontsize=P["note"], color="#8a8a86", va="top", ha="left",
                transform=ax.get_xaxis_transform())
    # one line for print: the two-line version is clipped by bbox=None, and
    # the anchor is restated in the thesis caption anyway
    ax.set_xlabel("Construct mean intensity (counts)" if P["terse"]
                  else ("construct expression, in GFP-control units\n"
                        "(1 = median transfected GFP-control cell OF THAT "
                        "RUN)"),
                  fontsize=P["label"])
    # "median pSR (transfected / untransfected)" is one word too long to set
    # at 7 pt down a 2 in axis, and bbox=None clips what overflows
# The print render uses the SHORT label: the long one is longer than
    # a 2 in axis is tall, and bbox=None clips rather than shrinks. What
    # the ratio divides by is stated in the thesis caption.
    ax.set_ylabel(readout["ylab_short"] if P["terse"]
                  else readout["ylab"], fontsize=P["label"])
    if P["terse"]:
        second_row(ax, "(relative to GFP-control)")
        ax.yaxis.set_major_locator(FixedLocator(
            [v / 10 for v in range(0, 40, 2)
             if used_ylim[0] <= v / 10 <= used_ylim[1]]))
    ax.tick_params(labelsize=P["tick"])
    if no_x:
        ax.set_xlabel("")
        ax.tick_params(axis="x", which="both", labelbottom=False)
    _run_tag = ("   ·   " + next(r["label"] for r in RUNS if r["key"] == only)
                if only is not None else "")
    _ttl = (readout["title"] + _run_tag +
            (f" — {BAND_TITLE[BAND]}" if bands else
             " — lines only, no replicate band"))
    # The title is WRAPPED for the print render. At 2.85 in a one-line title
    # is far wider than the canvas, and bbox_inches="tight" then widens the
    # saved image to fit it -- which shrinks the panel inside its slot and
    # undoes the point of the print profile. Wrapping keeps the saved width
    # equal to the authored width.
    if P["terse"]:
        # No date, no run id, no band sentence: thesis figures carry none of
        # those in the figure itself. The panel letter identifies the panel and
        # the thesis caption says which plate it is and what the band means.
        _ttl = readout["title"]
    if P.get("wrap"):
        _ttl = twrap.fill(_ttl, P["wrap"])
    # NO_TITLE drops the title for a composite whose caption names the
    # panels; everything below still runs.
    if not (P["terse"] and NO_TITLE):
        ax.set_title(_ttl, loc="left", fontsize=P["title"], weight="bold",
                     pad=P["titlepad"])

    # --- ONE compact legend, in whichever corner this readout leaves empty --
    # Was three stacked boxes with three numbers per row, which covered the
    # curves. Now a single box: the run is a header row with no handle, and
    # each condition carries its slope and nothing else. The line/band key
    # moved to the caption, where it costs no plot area.
    band_txt = {"range": "min..max across replicates",
                "sd": "mean ± 1 SD across replicates",
                "sem": "mean ± 1 SEM across replicates"}[BAND]
    entries = []
    for i, r in enumerate(RUNS):
        if not handles[r["key"]]:
            continue
        if entries:                       # blank row between the two blocks
            entries.append(Line2D([], [], ls="none", label=" "))
        if not P["terse"]:      # the print title already names the run
            entries.append(Line2D(
                [], [], ls="none",
                label=r["label"].split("  ")[0] + "   slope/10x"))
        entries += handles[r["key"]]
    lg = ax.legend(
        handles=entries,
        # outside, top-right: these curves run across the whole panel, so an
        # inside legend covers data however it is placed
        **(dict(loc="upper left", bbox_to_anchor=(1.015, 1.0))
           if P["legend_out"] else dict(loc=readout["legend_loc"])),
        fontsize=P["legend"],
                   framealpha=.92, borderpad=.45, labelspacing=.30,
                   handlelength=1.9, handletextpad=.5, borderaxespad=.6)
    lg._legend_box.align = "left"
    # THESIS_NO_LEGEND=1: the composite draws one construct key for all panels
    if P["terse"] and NO_LEGEND:
        lg.remove()
    else:
        # colour is the ONLY thing separating the six conditions, so this
        # legend survives into the thesis copy; the caption below does not
        tf.keep(lg)

    rep_txt = "     |     ".join(
        r["label"].split("  ")[0] + ":  " + ",  ".join(
            f"{c} n={S[(S.run == k) & (S.condition == c)].rep.nunique()}"
            for k, c in present if k == r["key"])
        for r in RUNS)
    cap = (
        "EVERY REPLICATE IS BINNED SEPARATELY on shared bin edges. Line = "
        "median across replicates of their per-bin medians"
        + (f"; shaded band = {band_txt}. No single cells are drawn — the band, "
           f"not the cell cloud, is what tells you whether a gap is real.\n"
           if bands else
           ". The bands are omitted here; "
           "the replicate-band version of this exact figure is "
           "son/psr_dose_response_gfp_units_replicates.png, and the LINES ARE "
           "IDENTICAL — both come from dose_response_core.py.\n")
        + "LEGEND gives the slope per decade only, so the box stays small "
        "enough not to cover the curves. It is the MEDIAN slope across that "
        "condition's replicates; the range across replicates and the "
        "per-replicate n are in "
        "data/dose_response_gfp_units_*.csv and are printed when the script "
        "runs — a slope whose range spans zero did not reproduce.\n"
        + f"A replicate is one WELL. The constructs are n=3; the GFP control "
        f"occupies more wells and all are counted, so its n is larger.  "
        f"{rep_txt}\n"
        f"{N_BINS} equal-count bins over the bottom {BIN_MAX_Q*100:.0f}% of "
        f"the expression range; a bin is drawn only where at least {MIN_REPS} "
        f"replicates each have {MIN_CELLS}+ cells, which is why some lines "
        f"stop early"
        + (" (" + ", ".join(f"{r} {c}: {n} bin(s) dropped"
                            for r, c, n in thin) + ")" if thin else "")
        + ".\n"
        + (f"SMOOTHING — each REPLICATE's own curve is passed through a "
           f"centred rolling median of {SMOOTH} bins BEFORE the replicates are "
           f"combined, so cell-sampling jitter inside a replicate is removed "
           f"at source rather than smeared along the curve.\n"
           if SMOOTH > 1 else "")
        + "TYPICAL REPLICATE SPREAD (median over bins) — how far apart the "
          "replicates were; a difference smaller than this did not reproduce:\n"
        + "     " + "     |     ".join(
            r["label"].split("  ")[0] + ":  " + ",  ".join(
                f"{c} {w:.2f}" for k, c, w in
                sorted(widths, key=lambda t: -t[2]) if k == r["key"])
            for r in RUNS) + "\n"
        "PALE + DASHED + open circles = 2026-08-05.   FULL COLOUR + SOLID + "
        "squares = 2026-08-19.   Hue is the condition and is the same in both "
        "runs.\n"
        f"Each run is divided by ITS OWN GFP-control anchor "
        f"({anchors['20260805']:.0f} and {anchors['20260819']:.0f} raw units). "
        "Exposure and gain are identical on the two plates (Ch1 100 ms, "
        "InputLevel 1000), so this removes staining and transfection "
        "strength, not a camera offset.\n"
        + ((f"OFF AXIS — {', '.join(f'{r} {c}' for r, c in off_axis)} is "
            "mCherry-tagged; its HEIGHT is meaningful, its LEFT-RIGHT "
            "POSITION IS NOT.\n") if off_axis else
           "Run 1's DYRK3 CD is mCherry-tagged, so its expression cannot be "
           "converted into GFP-control units and it is NOT DRAWN. The CD line "
           "here is run 2's GFP-tagged CD.\n")
        + "Different days and transfections: between-RUN gaps are indicative, "
          "not controlled.")
    # bbox_inches="tight" grows the canvas to fit this text, so one long line
    # silently widens the figure and squashes the axes.
    cap = "\n".join(twrap.fill(l, CAP_CHARS) if l else ""
                    for l in cap.split("\n"))
    # Below the canvas: bbox_inches="tight" extends downward to include it.
    # Vertical overflow is safe; the caption is hard-wrapped above so it never
    # overflows horizontally, which tight-bbox handles far less gracefully.
    if caption:
        fig.text(.5, -.02, cap, ha="center", va="top", fontsize=8.5,
                 color="#4a4a48")

    tf.save(fig, PROJECT / "figures" / out_name, dpi=130,
            bbox_inches="tight", project=project, thesis=thesis,
            thesis_dpi=thesis_dpi, thesis_bbox=P["bbox"])
    plt.close(fig)
    print(f"wrote figures/{out_name}")
    return used_ylim


# ==========================================================================
# Two render profiles
# ==========================================================================
# The multi-panel thesis figures are
# COMPOSITE_CM wide on the page and give a half-width panel PANEL_FRACTION of
# that width -- 7.2 cm, or 2.85 in. A figure authored at 11.5 in and pasted
# into that slot has every font divided by 4.1: the 7.5 pt legend printed at
# 1.8 pt.
#
# Scaling the type up on the 11.5 in canvas does NOT fix it. bbox_inches=
# "tight" measures the visible artists, so a 4x title simply grows the saved
# canvas and the axes shrink inside it -- the first attempt at this produced
# panels that were mostly white space.
#
# The panel is therefore AUTHORED at the width it will be printed, with the
# type sizes it should have on the page, and pasted 1:1. "print" is the
# thesis render; "screen" is the project's working figure, caption and all.
COMPOSITE_CM = 16.0
FULL_IN = COMPOSITE_CM / 2.54 * (3225 / 3400)   # a 100% row, less the gutter
PANEL_IN = float(_os.environ.get("THESIS_PANEL_IN", FULL_IN))
# 5 pt is enough for a key that only has to be read once, and a box that
# small fits inside the corner each readout leaves empty -- which gives the
# plot the full panel width. THESIS_LEGEND_OUT=1 moves it out again for any
# panel whose data fills every corner.
LEGEND_OUT = _os.environ.get("THESIS_LEGEND_OUT", "0") == "1"
LEGEND_PT = float(_os.environ.get("THESIS_LEGEND_PT", "5"))
# THESIS_NO_TITLE=1 drops the panel title, for a composite whose caption
# names each panel; the title is then a second label for the same thing and
# it costs the axes .31 in of headroom.
NO_TITLE = _os.environ.get("THESIS_NO_TITLE", "0") == "1"
NO_LEGEND = _os.environ.get("THESIS_NO_LEGEND", "0") == "1"
# Type scale for the print render. The sizes below are chosen for a FULL
# width panel; a narrower one needs them brought down with it, and the
# margins too, since those are reserved in inches.
FONT_SCALE = float(_os.environ.get("THESIS_FONT_SCALE", "1.0"))
# THESIS_NO_X=son,psr: readouts whose print panel drops its x tick numbers and
# x title, for a composite where the panel below shares the x axis (S8).
# The canvas loses the same height, so the axes keep their size.
NO_X = {k for k in _os.environ.get("THESIS_NO_X", "").split(",") if k}
NO_X_BOTTOM_IN = .06          # what is left below the axes: the tick marks


def _fs(pt):
    return round(pt * FONT_SCALE, 1)

# "DYRK3 kinase dead" at LEGEND_PT, plus the line sample and the box padding
_LEG_IN = 17 * LEGEND_PT * 0.60 / 72 + 1.9 * LEGEND_PT / 72 + 0.22
_LEG_W = _LEG_IN / PANEL_IN if LEGEND_OUT else 0.0
# Height as a fraction of the width. 0.72 reads best on its own, but four of
# these stacked full width overran the page by 7 cm; at 0.52 the curves still
# have their y range at a usable height. Pass
# THESIS_PANEL_ASPECT to override for a figure with fewer rows. 0.46 once the
# GFP-control note came off the print render: that note was the only thing
# needing headroom at the top of the axes.
ASPECT = float(_os.environ.get("THESIS_PANEL_ASPECT", "0.46"))
_PH = PANEL_IN * ASPECT                  # print panel height, inches

PROFILES = {
    "screen": dict(
        figsize=(11.5, 7.0),
        adjust=dict(left=.085, right=.975, top=.915, bottom=.155),
        title=13, titlepad=10, label=10, tick=10, legend=7.5, note=8,
        lw=1.0, ms=1.0, marker=RUNS[0]["marker"], lw_f=1.0,
        bbox="tight", terse=False, legend_out=False),
    "print": dict(
        figsize=(PANEL_IN, _PH),
        # top and bottom in INCHES, like left: bbox=None clips, so the title
        # (.31 in) and the ticks plus x label (.52 in) must keep their room
        # whatever ASPECT is. Fractions here would shrink with the panel.
adjust=dict(left=.70 * FONT_SCALE / PANEL_IN, right=1 - _LEG_W - .02,
                    top=1 - (.06 if NO_TITLE else .31) * FONT_SCALE / _PH,
                    bottom=float(_os.environ.get("THESIS_BOTTOM", ".52"))
                    * FONT_SCALE / _PH),
        title=_fs(10), titlepad=5 * FONT_SCALE, label=_fs(8),
        tick=_fs(8), legend=LEGEND_PT,
        note=_fs(7),
        # ms well under 1: the screen render's 4.5 pt marker is sized for an
        # 11.5 in canvas, and at 5.98 in it crowds the band it sits in
        # Round markers and a finer stroke, as in the 20260829 core:
        # at this width a square marker reads as a block on the
        # curve. Only the drawing changes, not the data.
        lw=.95, ms=.45, marker="o", lw_f=.72, wrap=58,
        curve_lw=.68, dot_ms=2.0, dot_mew=0,
        bbox=None, terse=True,
        legend_out=LEGEND_OUT),
}


def run_all_per_run(bands=True):
    """The overlay, then one panel per run on the overlay's y range.

    The supplementary figure wants run 1 and run 2 side by side in the same
    style. 20260805's own dose_response_gfp_units.py cannot supply that panel:
    it bins all cells of a condition together, so it has no between-well
    spread to draw and no band is possible from it. This core already builds
    run 1 well by well -- the overlay has been drawing it with bands all along
    as the dashed, open-marker curves -- so the per-run panels need no new
    arithmetic, only a filter.

    The overlay is drawn first and its y range reused, so all three figures
    put the same curve at the same height.
    """
    C, S, present, anchors = load()
    ST = stats_table(S, present,
                     PROJECT / "data" / "dose_response_gfp_units_per_run.csv")
    for r in READOUTS:
        # the overlay sets the shared y range; it is a project figure only
        shared = make_figure(S, present, anchors, ST, r, bands,
                             f"{r['kind']}_dose_response_gfp_units_"
                             f"replicates.png", thesis=False)
        for run in RUNS:
            nm = (f"{r['kind']}_dose_response_gfp_units_"
                  f"{run['key']}.png")
            # screen render -> the project copy, with its caption
            make_figure(S, present, anchors, ST, r, bands, nm,
                        only=run["key"], ylim=shared, thesis=False,
                        uniform_style=True)
            # print render -> the thesis copy, type scaled for a 16 cm
            # composite, no caption
            make_figure(S, present, anchors, ST, r, bands, nm,
                        only=run["key"], ylim=shared, profile="print",
                        caption=False, project=False,
                        thesis_dpi=540, uniform_style=True)
    print("wrote data/dose_response_gfp_units_per_run.csv")


def run_all(bands, suffix):
    """Entry point for both wrapper scripts."""
    C, S, present, anchors = load()
    ST = stats_table(S, present,
                     PROJECT / "data" / f"dose_response_gfp_units_{suffix}.csv")
    for r in READOUTS:
        make_figure(S, present, anchors, ST, r, bands,
                    f"{r['kind']}_dose_response_gfp_units_{suffix}.png")
    print(f"wrote data/dose_response_gfp_units_{suffix}.csv")
