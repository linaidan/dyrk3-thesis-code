"""The shared engine behind the dose-response figures of the 20260829 plate.

Not run directly. Imported by:

    dose_response_gfp_units.py      lines + replicate bands, and the same
                                    lines without bands

A copy of 20260819's dose_response_core.py reduced to ONE run. That file
carried both earlier plates so they could share an axis; this one carries only
the 20260829 plate, so its results never mix with the earlier experiments.
The maths is unchanged, on purpose: same L1 harmonisation, same GFP-control
anchor, same binning and the same gates, so a number from this folder can be
put next to one from 20260819 and mean the same thing.

What the line is
----------------
Per condition: shared quantile bin edges from that condition's pooled
transfected cells -> each REPLICATE (= well) binned separately on those edges
-> each replicate's own curve smoothed along the bins -> line = median across
replicates, band = min..max across them. A bin is drawn only where at least
MIN_REPS replicates each hold MIN_CELLS cells.

The replicate unit on this plate
--------------------------------
A replicate is a WELL. The layout is randomised, so a condition's wells are
spread over rows and columns (FL is B02/C05/G06, for instance); "row" would
not be a meaningful grouping here and REPLICATE_BY is fixed to "well". Each
construct has three wells and the GFP control fifteen; every well is used.
"""

from pathlib import Path
import hashlib
import json
import os as _os
import sys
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

# NumPy/pandas noise from empty wells and all-NaN columns, and pandas deprecation notes;
# every other warning is shown
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"(Mean of empty slice|invalid value|divide by zero|All-NaN|Degrees of freedom)")
warnings.filterwarnings("ignore", category=FutureWarning)
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
import config                                                    # noqa: E402

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
import thesis_figures as tf                                  # noqa: E402

# ==========================================================================
# SETTINGS -- identical to 20260819's, which is what makes the two comparable
# ==========================================================================
L1_Q = .99            # per-well harmonisation percentile, within a condition
N_BINS = 10
BIN_MAX_Q = .99       # drop the top 1% of expression from the DRAWN line
MIN_CELLS = 20        # cells a replicate needs in a bin to count there
MIN_REPS = 2          # replicates a bin needs before it is drawn at all
SMOOTH = 3            # bins in the rolling window along each replicate
BAND = "range"        # "range" (min..max) | "sd" | "sem"
# The title suffix, keyed to BAND so it cannot describe a band the figure is
# not drawing. It used to read "replicates kept apart", which named the
# contrast with a bandless twin figure that no longer exists -- so it told a
# reader what this figure was NOT, rather than what the shading is.
BAND_TITLE = {"range": "band = min–max across replicate wells",
              "sd": "band = mean ± 1 SD across replicate wells",
              "sem": "band = mean ± 1 SEM across replicate wells"}
CAP_CHARS = 150
LEVEL, FR_CH = "2", 3
SEED = 0

RUNS = [
    dict(key=config.RUN_KEY, label=config.RUN_LABEL, root=PROJECT,
         zarr=config.ZARR, experiment="SON",
         ls="-", marker="s", fill="full", pale=0.0, lw=1.7, alpha=0.20),
]

COND_COLOR = config.CONDITION_COLOR
COND_ORDER = config.CONDITION_ORDER
# Legend text only; the data keeps its own condition strings.
# Print-render labels. "GFP ctrl" becomes plain "GFP": every other entry is
# a DYRK3 construct, so there is nothing for it to be the control OF that the
# key does not already show, and the caption names it as the control.
SHORT_LABEL = {"DYRK3 kinase dead": "DYRK3 KD", "DYRK3 dNT": "DYRK3 ΔNT",
               "DYRK3 dCT": "DYRK3 ΔCT", "GFP ctrl": "GFP"}
BAND_ALPHA = {"DYRK3 dNT": 1.7, "DYRK3 dCT": 1.8}

REF_COND = "GFP ctrl"
P, CH = "nucleus_filtered_", {0: "GFP", 1: "mCh", 2: "DAPI", 3: "FR"}

READOUTS = [
    # col = what is drawn: the ratio to untransfected cells of the same well
    # (base) divided by the GFP control at the same expression level -- see
    # add_gfp_relative(). 1.0 = same as inert GFP.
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
    if f <= 0:
        return hex_color
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return "#%02x%02x%02x" % tuple(int(round(v * 255))
                                   for v in c + (1 - c) * f)


PSR_BLOCK = 512          # rows of the level-2 array read at a time


def psr_per_label(zw, level=None, ch=None, block=PSR_BLOCK):
    """Median FR (pSR) inside every nucleus, read in horizontal strips.

    The obvious version materialises the whole level-2 label array and the
    whole FR channel at once -- on this plate that is 6000 x 6500, so about
    240 MB of arrays before anything is masked. This machine has run out of
    COMMIT (63.4 of 63.7 GB) while doing it, and a 30 MiB allocation then
    fails in the middle of a 30-well loop.

    Reading in strips keeps only one block of each array alive, and only the
    inside-nucleus pixels are retained, as uint16 rather than float32 -- FR
    is uint16 in the store, so nothing is lost. Peak drops roughly 5x. The
    result is identical: a median over exactly the same pixel set.
    """
    level = LEVEL if level is None else level
    ch = FR_CH if ch is None else ch
    lz = zarr.open(f"{zw}/labels/nucleus_filtered", mode="r")[level]
    iz = zarr.open(zw, mode="r")[level]
    H = lz.shape[-2]

    # label -> list of the value slices seen so far. Grouping is done INSIDE
    # each strip, where the sort is over ~1e5 elements; a single global sort
    # (which is what pandas' groupby.median does) needs a 64-bit indexer over
    # every pixel at once and is the allocation that failed here.
    acc = {}
    for y in range(0, H, block):
        y1 = min(y + block, H)
        lb = np.asarray(lz[0, y:y1])
        inside = lb > 0
        if not inside.any():
            del lb, inside
            continue
        sl = lb[inside]
        sv = np.asarray(iz[ch, 0, y:y1])[inside]     # uint16, as stored
        del lb, inside
        o = np.argsort(sl, kind="stable")
        sl, sv = sl[o], sv[o]
        del o
        cuts = np.flatnonzero(np.diff(sl)) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [len(sl)]))
        for s, e in zip(starts, ends):
            acc.setdefault(int(sl[s]), []).append(sv[s:e].copy())
        del sl, sv

    if not acc:
        return pd.DataFrame({"label": [], "psr": []})
    labels = np.fromiter(acc.keys(), dtype=np.int64, count=len(acc))
    psr = np.fromiter(
        (float(np.median(np.concatenate(v))) for v in acc.values()),
        dtype=np.float64, count=len(acc))
    acc.clear()
    return pd.DataFrame({"label": labels, "psr": psr})



def _want_cache():
    return "--cache" in sys.argv


def _cache_paths(run):
    stem = PROJECT / "data" / f"dose_response_cells_{run['key']}"
    return stem.with_suffix(".parquet"), stem.with_suffix(".json")


_CACHE_INPUTS = ("plate_map.csv", "qc_thresholds.csv",
                 "classifier_calls.csv", "transfection_calls.csv")


def _cache_fingerprint(run):
    """Everything that changes WHAT build() puts in the frame.

    This exists because the equivalent cache on 20260819 silently corrupted a
    thesis figure: a setting was changed after the cache was written, every
    --cache run afterwards returned the older frame, and 9,669 cells that the
    current code excludes went on being drawn. A docstring saying "the cache
    is not invalidated automatically" was not enough; now it is checked.

    Covered: the module settings that decide which wells and columns survive,
    the plate (by name, not by where it is stored) and the content (SHA-1) of
    the input tables, so a copied or downloaded data folder still matches. A
    mismatch rebuilds from the zarr and says why.

    Add to this whenever a new setting changes which cells, wells or columns
    come out of build(). It cannot see inside the zarr, so a re-conversion of
    the images still needs a deliberate rebuild.
    """
    s = {"REF_COND": REF_COND, "PREFIX": P, "CH": sorted(CH.items()),
         "experiment": run["experiment"], "zarr": "/".join(str(run["zarr"]).replace("\\", "/").split("/")[-3:])}
    for n in _CACHE_INPUTS:
        p = Path(run["root"]) / "data" / n
        s[n] = hashlib.sha1(p.read_bytes()).hexdigest() if p.exists() else None
    return hashlib.sha1(repr(sorted(s.items())).encode()).hexdigest()[:16]


def build(run):
    """Per-cell table for the run: QC filter, morphology classifier,
    transfection classifier, then readouts normalised to that well's own
    untransfected cells. Only the wells of run["experiment"]."""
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
    # imaged == 0 is the analysis switch; no SON well is currently off.
    wells = sorted(set(morph.well) & set(tfall.well)
                   & set(plate.index[(plate.experiment == run["experiment"])
                                     & (plate.imaged == 1)]))

    frames = []
    for well in wells:
        prow = plate.loc[well]
        cond = prow.condition
        con_ch = CH[int(prow.construct_channel)]
        if con_ch != "GFP":                     # nothing off-channel here,
            continue                            # but keep the guard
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

        d = d.merge(psr_per_label(zw), on="label", how="left")

        un = d[~d.pos]
        floor = float(thr.son_floor_frac) * un.son_mean.median()
        d["son_callable"] = d.son_mean >= floor
        d["son_norm"] = d.son_cv / un[un.son_mean >= floor].son_cv.median()
        pfrac = float(getattr(thr, "psr_floor_frac", 0.0) or 0.0)
        pfloor = pfrac * un.psr.median()
        d["psr_callable"] = d.psr >= pfloor
        if int(getattr(thr, "psr_exclude", 0) or 0):
            d["psr_callable"] = False
        d["psr_norm"] = d.psr / un[un.psr >= pfloor].psr.median()
        frames.append(d.assign(well=well, condition=cond, run=run["key"],
                               channel=con_ch))
        print(f"    {well}  {cond:18s} {len(d):5d} cells   "
              f"transfected {int(d.pos.sum()):4d}", flush=True)

    C = pd.concat(frames, ignore_index=True)
    C["rep"] = C.well

    # L1 within condition, then this run's GFP-control anchor.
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
    measured) about 20 s of transfer before any arithmetic. With 30 SON wells
    on this plate it is most of the runtime -- and it used to be paid again
    by every script and every cosmetic re-run, because _CACHE below dies with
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


_CACHE = {}


def load():
    """The run, built once per process. Returns (C, S, present, anchors)."""
    if "C" not in _CACHE:
        C, anchors = _cells()
        S = add_gfp_relative(C[C.pos & (C.con_gfp > 0)].copy())
        present =[(r["key"], c) for r in RUNS for c in COND_ORDER
                   if len(S[(S.run == r["key"]) & (S.condition == c)])]
        print("\nREPLICATES PER CONDITION (unit = well):")
        for key, c in present:
            reps = S[(S.run == key) & (S.condition == c)].groupby("rep").size()
            print(f"  {key}  {c:18s} {len(reps)} wells  " +
                  "  ".join(f"{w}:{n}" for w, n in reps.items()))
        _CACHE.update(C=C, S=S, present=present, anchors=anchors)
    return (_CACHE["C"], _CACHE["S"], _CACHE["present"], _CACHE["anchors"])


def gfp_reference(S, run_key, base, gate):
    """The GFP-control curve of one run and readout, as (log10 x, y): the
    same per-well binning as every other line (by_replicate), so the
    reference is exactly the GFP line the figure used to draw."""
    g = S[(S.run == run_key) & (S.condition == REF_COND)]
    g = g[g[gate] & g[base].notna()]
    G = by_replicate(g, base)
    if G is None or not len(G):
        raise RuntimeError(f"no GFP-control curve for {run_key} {base}")
    return np.log10(G.x.values), G.y.values


def add_gfp_relative(S):
    """GFP-control normalisation.

    Each transfected cell's ratio to its well's untransfected cells (son_norm,
    psr_norm) is divided again by the GFP-control curve at the SAME expression
    level, so 1.0 means "same as inert GFP expressed to the same level" and
    the effect of transfecting and over-expressing a protein divides out.
    The untransfected step stays: GFP-control cells sit in other wells, and
    it is what cancels well-to-well staining differences first.

    The reference is interpolated on log10 expression between the GFP
    control's bin medians. OUTSIDE the GFP control's range (its curve covers
    ~0.27-2.2 GFP-control units, the constructs reach ~5) it is HELD at the
    nearest bin -- np.interp's clamping. That assumes the control stays where
    its last measured bin is; for SON it is flat, for pSR it is an assumption.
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
    """Per-bin median for every replicate, on SHARED bin edges, smoothed
    along each replicate before the band is taken across them."""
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

    M = per.pivot(index="b", columns="rep", values="y").sort_index()
    M = M.reindex(range(len(edges) - 1))
    if SMOOTH > 1:
        Sm = M.rolling(SMOOTH, center=True, min_periods=1).median()
        M = Sm.where(M.notna())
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

    print("\nSLOPE PER DECADE, FITTED IN EACH WELL SEPARATELY:")
    for r in READOUTS:
        print(f"  {r['col']}")
        for key, c in present:
            s = ST[(ST.readout == r["col"]) & (ST.run == key)
                   & (ST.condition == c)]
            if not len(s):
                continue
            v = s.slope_per_decade.values
            flip = "" if (v.min() < 0) == (v.max() < 0) else "   <-- sign flips"
            print(f"    {c:18s} median {np.median(v):+.3f}  "
                  f"[{v.min():+.3f}, {v.max():+.3f}]  n_wells {len(v)}{flip}")
    return ST


# One x range for all panels.
PRINT_XLIM = (45, 4500)


def second_row(ax, text, pt=5.0):
    """Second, smaller row of a y label, between the label and the ticks: what
    the CV is relative to. Same helper in the other panel scripts.
    An annotation, so strip_for_thesis keeps it."""
    ax.yaxis.labelpad = 8.5
    ax.annotate(text, xy=(1, .5), xycoords=ax.yaxis.label, xytext=(1.2, 0),
                textcoords="offset points", rotation=90, ha="left",
                va="center", fontsize=pt, annotation_clip=False)


def make_figure(S, present, anchors, ST, readout, bands, out_name,
                profile="screen", caption=True, project=True, thesis=True,
                thesis_dpi=300):
    col, gate = readout["col"], readout["gate"]
    P = PROFILES[profile]
    k = P["lw"]
    fig, ax = plt.subplots(figsize=P["figsize"])
    fig.subplots_adjust(**P["adjust"])
    handles = []
    span, widths, thin, nrep = [], [], [], {}
    run = RUNS[0]
    # print: x in counts, the L1-scaled counts con_gfp is
    # made of (times the anchor); only the drawing is rescaled
    ux = anchors[run["key"]] if P["terse"] else 1.0

    for key, c in present:
        g = S[(S.run == key) & (S.condition == c)]
        g = g[g[gate]]
        g = g[g[col].notna()]
        if not len(g):
            continue
        B = by_replicate(g, col)
        if B is None:
            print(f"  ! {c}: too few cells for {N_BINS} replicate bins")
            continue
        col_hex = COND_COLOR[c]
        n_rep = nrep[c] = g.rep.nunique()     # wells that pass THIS gate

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
                zorder=5, color=col_hex, markerfacecolor=col_hex,
                markeredgecolor=col_hex,
                markeredgewidth=P.get("dot_mew", 1.0 * k * P["lw_f"]))
        widths.append((c, B.spread.median()))
        if len(B) < N_BINS:
            thin.append((c, N_BINS - len(B)))

        s = ST[(ST.readout == col) & (ST.run == key) & (ST.condition == c)]
        v = s.slope_per_decade.values if len(s) else np.array([np.nan])
        handles.append(Line2D(
            [], [], marker=P["marker"], ms=5.5 * P["ms"], color=col_hex,
            ls=run["ls"], lw=run["lw"] * k * P["lw_f"],
            markerfacecolor=col_hex, markeredgecolor=col_hex,
            label=(SHORT_LABEL.get(c, c) if P["terse"] else
                   f"{c}   {np.median(v):+.3f}/10x   (n={n_rep} wells)")))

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
    else:
        ax.set_xlim(S.con_gfp.quantile(.002), S.con_gfp.quantile(.999))
    # labeled ticks at 0.1, 0.2, 0.5, 1, 2 and 5: the decades alone gave only
    # two
    ax.xaxis.set_major_locator(FixedLocator(
        [m * 10.0 ** e for e in range(-3, 4) for m in (1, 2, 5)]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ly = np.concatenate(span)
    lo_, hi_ = ly.min(), ly.max()
    pad = max((hi_ - lo_) * 0.10, 0.03)
    ax.set_ylim(lo_ - pad, hi_ + pad)
    if not P["terse"]:
        # Not on the print render: two lines of grey type sat in the top
        # right of the axes, which is where the curves need their headroom.
        # The dashed line at x = 1 is explained in the x label and the thesis
        # caption, so dropping the note costs nothing and lets the panel be
        # shorter.
        ax.text(1.06, .965, "median transfected\nGFP-control cell",
                fontsize=P["note"], color="#8a8a86", va="top", ha="left",
                transform=ax.get_xaxis_transform())
    # one line for print: the two-line version is clipped by bbox=None, and
    # the anchor is restated in the thesis caption anyway
    ax.set_xlabel("Construct mean intensity (counts)" if P["terse"]
                  else ("construct expression, in GFP-control units\n"
                        "(1 = median transfected GFP-control cell of this "
                        "plate)"),
                  fontsize=P["label"])
    # The print render uses the SHORT label. "SON CV (transfected /
    # untransfected)" is longer than a 2 in axis is tall, so bbox=None clips
    # it; it also repeats what the composite's panel D already calls the same
    # quantity. What the ratio is divided by belongs in the thesis caption.
    ax.set_ylabel(readout["ylab_short"] if P["terse"] else readout["ylab"],
                  fontsize=P["label"])
    if P["terse"]:
        # y range of the thesis panel, read by the replicate panels of
        # 20260819 (dose_response_core.py there) so that they share it
        _yj = PROJECT / "data" / "print_ylim.json"
        _yd = json.loads(_yj.read_text()) if _yj.exists() else {}
        _yd[readout["kind"]] = [float(v) for v in ax.get_ylim()]
        _yj.write_text(json.dumps(_yd, indent=1))
        second_row(ax, "(relative to GFP-control)")
        # steps of .2
        _lo, _hi = ax.get_ylim()
        ax.yaxis.set_major_locator(FixedLocator(
            [v / 10 for v in range(0, 40, 2) if _lo <= v / 10 <= _hi]))
    ax.tick_params(labelsize=P["tick"])
    _ttl = (f"{readout['title']}  —  {run['label'].split('  ')[0]}" +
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
    if not (P["terse"] and NO_TITLE):
        ax.set_title(_ttl,
                     loc="left", fontsize=P["title"], weight="bold",
                     pad=P["titlepad"])

    band_txt = {"range": "min..max across wells",
                "sd": "mean ± 1 SD across wells",
                "sem": "mean ± 1 SEM across wells"}[BAND]
    entries = ([] if P["terse"] else      # the print title names the run
               [Line2D([], [], ls="none", label="condition   slope/10x")])
    entries += handles
    # NO_LEGEND omits the key, for a composite that draws one shared key for
    # this panel and its neighbour. Everything below still runs: the caption
    # and the save are not part of the legend.
    if not (P["terse"] and NO_LEGEND):
        lg = ax.legend(
            handles=entries,
            # outside, top-right: these curves run across the whole panel, so
            # an inside legend covers data however it is placed
            **(dict(loc="upper left", bbox_to_anchor=(1.015, 1.0))
               if P["legend_out"] else dict(loc=readout["legend_loc"])),
            fontsize=P["legend"],
            framealpha=.92, borderpad=.45, labelspacing=.30,
            handlelength=1.9, handletextpad=.5, borderaxespad=.6)
        lg._legend_box.align = "left"
        # colour is the ONLY thing separating the six conditions, so this
        # legend survives into the thesis copy while the caption does not
        tf.keep(lg)

    cap = (
        "PLATE 20260829 ONLY (Fractal 559 / dataset 1822). Nothing from the "
        "2026-08-05 or 2026-08-19 plates is drawn here; the same maths was "
        "used there, so slopes are comparable across the three folders.\n"
        "EVERY WELL IS BINNED SEPARATELY on shared bin edges. Line = median "
        "across wells of their per-bin medians"
        + (f"; shaded band = {band_txt}. No single cells are drawn — the band, "
           f"not the cell cloud, is what tells you whether a gap is real.\n"
           if bands else
           ". The bands are omitted here; the replicate-band version of this "
           "exact figure is the *_replicates.png, and the LINES ARE "
           "IDENTICAL.\n")
        + "LEGEND gives the MEDIAN slope per decade across that condition's "
        "wells; the per-well range and n are in "
        "data/dose_response_gfp_units_*.csv — a slope whose range spans zero "
        "did not reproduce.\n"
        + "A replicate is one WELL; the layout is randomised so wells of one "
        "condition sit in different rows and columns.  "
        + ",  ".join(f"{c} n={nrep[c]}" for k, c in present if c in nrep)
        + (" (pSR: five GFP-control wells with a staining patch are excluded, "
           "see qc_thresholds.csv)" if readout["kind"] == "psr" else "") + "\n"
        + "y = each cell's ratio to the untransfected cells of its own well, "
          "DIVIDED BY the GFP-control curve at the same expression (log-"
          "interpolated between its bins, held at its first/last bin outside "
          "its range). 1.0 = same as inert GFP.\n"
        f"{N_BINS} equal-count bins over the bottom {BIN_MAX_Q*100:.0f}% of "
        f"the expression range; a bin is drawn only where at least {MIN_REPS} "
        f"wells each have {MIN_CELLS}+ cells, which is why some lines stop "
        f"early"
        + (" (" + ", ".join(f"{c}: {n} bin(s) dropped" for c, n in thin) + ")"
           if thin else "")
        + ".\n"
        + (f"SMOOTHING — each well's own curve is passed through a centred "
           f"rolling median of {SMOOTH} bins BEFORE the wells are combined.\n"
           if SMOOTH > 1 else "")
        + "TYPICAL REPLICATE SPREAD (median over bins) — a difference smaller "
          "than this did not reproduce:  "
        + ",  ".join(f"{c} {w:.2f}" for c, w in
                     sorted(widths, key=lambda t: -t[1])) + "\n"
        f"x is divided by this plate's own GFP-control anchor "
        f"({anchors[run['key']]:.0f} raw counts = median transfected "
        f"GFP-control cell). Exposure and gain are identical to the earlier "
        f"plates (Ch1 100 ms, InputLevel 1000).")
    cap = "\n".join(twrap.fill(l, CAP_CHARS) if l else ""
                    for l in cap.split("\n"))
    if caption:
        fig.text(.5, -.02, cap, ha="center", va="top", fontsize=8.5,
                 color="#4a4a48")

    tf.save(fig, PROJECT / "figures" / out_name, dpi=130,
            bbox_inches="tight", project=project, thesis=thesis,
            thesis_dpi=thesis_dpi, thesis_bbox=P["bbox"])
    plt.close(fig)
    print(f"wrote figures/{out_name}")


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
# THESIS_NO_LEGEND=1 drops the per-panel key entirely, for a composite where
# two of these panels sit side by side and SHARE one legend drawn beside or
# below them. Colour is the only thing separating the six conditions, so a
# panel built this way is unreadable on its own: it is only ever correct
# inside a composite that supplies the shared key.
NO_LEGEND = _os.environ.get("THESIS_NO_LEGEND", "0") == "1"
# THESIS_NO_TITLE=1 drops the panel title. For a composite whose caption
# names each panel, the title is a second label for the same thing and it
# costs the axes .31 in of headroom.
NO_TITLE = _os.environ.get("THESIS_NO_TITLE", "0") == "1"
LEGEND_PT = float(_os.environ.get("THESIS_LEGEND_PT", "5"))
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
# Type scale for the print render. The sizes below are chosen for a FULL
# width panel; a panel authored narrower needs them brought down with it or
# the axes vanish under their own labels. THESIS_FONT_SCALE multiplies every
# point size EXCEPT the legend, which has its own THESIS_LEGEND_PT and a 5 pt
# floor it should not go under. The margins are reserved in inches, so they
# are scaled too -- otherwise a half-width panel spends 0.70 in of its 2.85
# on a y label set in 7 pt.
FONT_SCALE = float(_os.environ.get("THESIS_FONT_SCALE", "1.0"))


def _fs(pt):
    return round(pt * FONT_SCALE, 1)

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
        title=_fs(10), titlepad=5 * FONT_SCALE, label=_fs(8), tick=_fs(8),
        legend=LEGEND_PT,
        note=_fs(7),
        # ms well under 1: the screen render's 4.5 pt marker is sized for an
        # 11.5 in canvas, and at 5.98 in it crowds the band it sits in
        # Round markers and a finer stroke. At 2.8 in a square marker reads
        # as a block on the curve and the 1.7 pt line swallows the gaps
        # between six of them; a dot sits on the line instead of replacing a
        # piece of it. Data, bins and bands are untouched -- this changes
        # only how the same medians are drawn.
        lw=.95, ms=.45, marker="o", lw_f=.72, wrap=58, bbox=None, terse=True,
        # curve and dot as in cv_dose_response.py. Change them together.
        curve_lw=.68, dot_ms=2.0, dot_mew=0,
        legend_out=LEGEND_OUT),
}


def run_all(bands, suffix):
    C, S, present, anchors = load()
    ST = stats_table(S, present,
                     PROJECT / "data" / f"dose_response_gfp_units_{suffix}.csv")
    for r in READOUTS:
        nm = f"{r['kind']}_dose_response_gfp_units_{suffix}.png"
        # screen render -> the project copy, with its caption
        make_figure(S, present, anchors, ST, r, bands, nm, thesis=False)
        # print render -> the thesis copy, type scaled for a 16 cm composite
        make_figure(S, present, anchors, ST, r, bands, nm, profile="print",
                    caption=False, project=False,
                    thesis_dpi=540)
    print(f"wrote data/dose_response_gfp_units_{suffix}.csv")
    return C
