"""Step 5: build the crop blocks from the raw pixels and the saved contrast.

Run:  conda activate imaging-analysis
      python figure.py <experiment> [--block granule] [--stars]
                       [--panel-cm 1.9] [--fit-cm 16] [--candidates]
                       [--pick C02-2,B08-1] [--suffix -alt]

Reads   data/crops/raw/*.tif, manifest.csv, cells.csv, display.json
        data/crops/crops.toml   [[block]] layouts, [zoom]
        data/crops/selection.csv  which field goes in which row
Writes  data/crops/figures/crops-<block>.png  (600 dpi)
        data/crops/selection.csv  if it does not exist yet -- edit it to swap
                                  a row's field, then re-run this step only

A BLOCK (crops.toml [[block]]) is rows = conditions, columns = channels,
with the treatments side by side as halves, so the same row across halves
is the same construct.

Each tile is the raw 16-bit crop scaled linearly between its channel's
contrast limits and painted through one colour. The limits are shared by
every tile of that channel across all halves. A merge is the SAME scaled
channels added in their own colours. Nothing is sharpened, denoised or
gamma-corrected; a gamma != 1, a per-field override, or a zoomed field is
applied and printed as a warning, because each has to be in the legend.

ZOOM (crops.toml [zoom], field = [x0, y0, frac] as fractions of the tile)
shows a field at a tighter crop. Every channel of it gets the same window,
but it is then at a different magnification from the scale bar.

--stars marks nuclei the GFP classifier called transfected (from cells.csv,
only those fully inside the crop) -- a classifier call; say so.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.colors import LinearSegmentedColormap

from common import Experiment, MERGE, SHORT, need

MINUS, MICRON, TIMES = chr(0x2212), chr(0xB5), chr(0xD7)
PANEL_CM = 1.9            # printed size of one crop tile
GAP_CM, HALF_GAP_CM = 0.045, 0.42
LEFT_CM, TOP_CM, BOT_CM, RIGHT_CM = 0.60, 0.74, 0.06, 0.06
SCALEBAR_UM = 10
PT_ROW, PT_COL, PT_HALF, PT_BAR = 6.0, 5.5, 5.5, 5.0


# Colormap names are napari's (display.json is shared with the napari
# scripts). Matplotlib reads "green" as (0, 0.5, 0) -- half brightness, so
# SON/G3BP1 looked dim next to full magenta, and magenta+green overlap came
# out pale pink, not white. Map to napari's meaning: full green.
NAPARI_RGB = {"green": (0.0, 1.0, 0.0)}


def napari_rgb(colour):
    return NAPARI_RGB.get(colour, matplotlib.colors.to_rgb(colour))


def mono_cmap(colour):
    return LinearSegmentedColormap.from_list(
        f"k2{colour}", [(0, 0, 0), napari_rgb(colour)])


def blocks(E, man):
    bl = E.cfg.get("block", [])
    if bl:
        return bl
    # nothing configured: one block per arm, every channel but DAPI
    out = []
    for arm, g in man.groupby("arm"):
        chans = [c for c in ["construct", "G3BP1", "SON", "pSR"]
                 if c in set(g.channel)]
        out.append(dict(name=arm, arm=arm, columns=[[c, c] for c in chans],
                        merge=chans[:2], merge_on=sorted(g.treatment.unique()),
                        merge_after=chans[1] if len(chans) > 1 else chans[0]))
    return out


def halves_of(b, man):
    if b.get("halves"):
        return [tuple(h) for h in b["halves"]]
    ts = sorted(man[man.arm == b["arm"]].treatment.unique())
    return [(t, "" if t == "none" else t) for t in ts]


def selection(E, man, bl, pick=None):
    f = E.dir / "selection.csv"
    S = pd.read_csv(f) if f.is_file() else pd.DataFrame(
        columns=["block", "treatment", "condition", "field", "candidates"])
    rows = []
    for b in bl:
        u = man[man.arm == b["arm"]].drop_duplicates("field")
        for (t, c), g in u.groupby(["treatment", "condition"]):
            have = S[(S.block == b["name"]) & (S.treatment == t)
                     & (S.condition == c)]
            cands = " ".join(sorted(g.field))
            if len(have) and have.field.iloc[0] in set(g.field):
                rows.append(dict(have.iloc[0]) | {"candidates": cands})
            else:
                ok = g[g.flag == "ok"]
                rows.append(dict(block=b["name"], treatment=t, condition=c,
                                 field=sorted((ok if len(ok) else g).field)[0],
                                 candidates=cands))
    S = pd.DataFrame(rows).sort_values(["block", "treatment", "condition"])
    S.to_csv(f, index=False)
    if pick:
        u = man.drop_duplicates("field").set_index("field")
        for fld in pick.split(","):
            r = u.loc[fld.strip()]
            m = ((S.treatment == r.treatment) & (S.condition == r.condition))
            S.loc[m, "field"] = fld.strip()
            print(f"  pick: {r.condition} {r.treatment} -> {fld}")
    return S


def zoom_window(E, field, a):
    z = E.cfg.get("zoom", {}).get(field)
    if not z:
        return a
    x0f, y0f, frac = z
    h, w = a.shape[:2]
    x0, y0 = int(round(x0f * w)), int(round(y0f * h))
    return a[y0:min(y0 + int(round(frac * h)), h),
             x0:min(x0 + int(round(frac * w)), w)]


def tile_image(E, field, ch, man, lim):
    f = man[(man.field == field) & (man.channel == ch)]
    if f.empty or not lim:
        return None
    a = zoom_window(E, field, tifffile.imread(E.raw / f.file.iloc[0])
                    ).astype(np.float32)
    lo, hi = lim["contrast_limits"]
    v = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    g = lim.get("gamma", 1.0)
    return v ** (1.0 / g) if abs(g - 1) > 1e-6 else v


def merge_image(E, field, chans, man, lims):
    rgb = None
    for ch in chans:
        v = tile_image(E, field, ch, man, lims.get(ch))
        if v is None:
            continue
        col = np.array(napari_rgb(lims[ch].get("colormap", "gray")))
        rgb = (np.zeros(v.shape + (3,)) if rgb is None else rgb) + v[..., None] * col
    return None if rgb is None else np.clip(rgb, 0, 1)


def build(E, b, man, cells, S, D, stars, panel_cm, out, fit_cm=None):
    sel = S[S.block == b["name"]]
    rows = [c for c in E.order if (sel.condition == c).any()]
    rows += sorted(set(sel.condition) - set(rows))
    base_cols = [tuple(c) for c in b["columns"]]

    def columns(t):
        cols = list(base_cols)
        if t in b.get("merge_on", []) and b.get("merge"):
            after = [c for c, _ in cols].index(b.get("merge_after", cols[-1][0]))
            cols.insert(after + 1, (MERGE, "merge"))
        return cols

    halves = [(t, h, columns(t)) for t, h in halves_of(b, man)
              if (sel.treatment == t).any()]
    m0 = man[man.field == sel.field.iloc[0]].iloc[0]
    if fit_cm:
        tiles = sum(len(c) for _, _, c in halves)
        fixed = (LEFT_CM + RIGHT_CM + (len(halves) - 1) * HALF_GAP_CM
                 + sum(len(c) - 1 for _, _, c in halves) * GAP_CM)
        panel_cm = (fit_cm - fixed) / tiles
    panel_h = panel_cm * m0.px_h / m0.px_w

    def half_w(cols):
        return len(cols) * panel_cm + (len(cols) - 1) * GAP_CM

    W = (LEFT_CM + sum(half_w(c) for _, _, c in halves)
         + (len(halves) - 1) * HALF_GAP_CM + RIGHT_CM)
    H = TOP_CM + len(rows) * panel_h + (len(rows) - 1) * GAP_CM + BOT_CM
    fig = plt.figure(figsize=(W / 2.54, H / 2.54), facecolor="white")
    print(f"{b['name']}: {len(rows)} rows, "
          + " | ".join(f"{h or t}: {'+'.join(c[1] for c in cs)}"
                       for t, h, cs in halves)
          + f"  ->  {W:.1f} x {H:.1f} cm, tile {panel_cm:.2f} cm")

    shared = D["channels"].get(b["arm"], {})
    over_all = D.get("fields", {})
    notes, gammas, last = [], [], None
    X = lambda cm: cm / W                                     # noqa: E731
    Y = lambda cm: 1.0 - cm / H                               # noqa: E731

    x0 = LEFT_CM
    for hi_, (treat, head, cols) in enumerate(halves):
        hw = half_w(cols)
        if head:
            fig.text(X(x0 + hw / 2), Y(0.25), head, ha="center", va="center",
                     fontsize=PT_HALF, weight="bold")
        fields_here = [sel[(sel.treatment == treat) & (sel.condition == c)]
                       .field.iloc[0] for c in rows
                       if len(sel[(sel.treatment == treat)
                                  & (sel.condition == c)])]
        for ci, (ch, chead) in enumerate(cols):
            ov = [over_all.get(f, {}).get(ch) for f in fields_here]
            gain = ""
            if ch != MERGE and ov and all(o is not None for o in ov):
                sh = shared.get(ch, {}).get("contrast_limits")
                w = {tuple(o["contrast_limits"]) for o in ov}
                if sh and len(w) == 1:
                    a, bb = w.pop()
                    gain = f"{TIMES}{(sh[1] - sh[0]) / max(bb - a, 1e-6):.1f} contrast"
            cx = X(x0 + ci * (panel_cm + GAP_CM) + panel_cm / 2)
            fig.text(cx, Y(0.62), chead, ha="center", va="center",
                     fontsize=PT_COL)
            if gain:
                fig.text(cx, Y(0.84), gain, ha="center", va="center",
                         fontsize=PT_BAR - 0.5, color="#b03030")
        for ri, cond in enumerate(rows):
            r = sel[(sel.treatment == treat) & (sel.condition == cond)]
            y = TOP_CM + ri * (panel_h + GAP_CM)
            if hi_ == 0:
                fig.text(X(LEFT_CM - 0.12), Y(y + panel_h / 2),
                         SHORT.get(cond, cond), ha="right", va="center",
                         fontsize=PT_ROW, weight="bold")
            if r.empty:
                fig.text(X(x0 + hw / 2), Y(y + panel_h / 2), "not on this plate",
                         ha="center", va="center", fontsize=PT_COL - 0.5,
                         color="#9a9a9a", style="italic")
                continue
            field = r.field.iloc[0]
            over = over_all.get(field, {})
            lims = {c: dict(over.get(c, shared.get(c, {})))
                    for c in set(c for c, _ in base_cols) | set(b.get("merge", []))}
            for ci, (ch, _) in enumerate(cols):
                if ch == MERGE:
                    v, cmap = merge_image(E, field, b["merge"], man, lims), None
                else:
                    if not lims.get(ch):
                        print(f"  !! no contrast for {b['arm']}/{ch} -- "
                              f"run contrast.py")
                        continue
                    if ch in over:
                        notes.append(f"{field}/{ch}")
                    if abs(lims[ch].get("gamma", 1.0) - 1) > 1e-6:
                        gammas.append(ch)
                    v = tile_image(E, field, ch, man, lims[ch])
                    cmap = mono_cmap(lims[ch].get("colormap", "gray"))
                if v is None:
                    continue
                ax = fig.add_axes([X(x0 + ci * (panel_cm + GAP_CM)),
                                   Y(y + panel_h), panel_cm / W, panel_h / H])
                ax.imshow(v, cmap=cmap, vmin=None if cmap is None else 0,
                          vmax=None if cmap is None else 1,
                          interpolation="nearest")
                ax.set_axis_off()
                if stars and cells is not None:
                    c = cells[(cells.field == field)
                              & (cells.transfection == "transfected")
                              & (cells.on_edge == 0)]
                    ax.scatter(c.cx_px, c.cy_px, marker="*", s=9,
                               facecolor="white", edgecolor="none", zorder=3)
                last = (ax, man[man.field == field].iloc[0], v.shape[:2])
        x0 += hw + HALF_GAP_CM

    if last is not None:
        ax, mm, shape = last
        n = SCALEBAR_UM / mm.um_per_px
        pad = shape[1] * 0.05
        ax.plot([shape[1] - pad - n, shape[1] - pad],
                [shape[0] - pad] * 2, lw=1.6, color="white",
                solid_capstyle="butt")
        ax.text(shape[1] - pad - n / 2, shape[0] - pad * 1.45,
                f"{SCALEBAR_UM} {MICRON}m", color="white", ha="center",
                va="bottom", fontsize=PT_BAR)
    fig.savefig(out, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"  -> data/crops/figures/{out.name}")
    if notes:
        print(f"  !! per-field contrast override: {', '.join(sorted(set(notes)))}")
    zoomed = sorted(set(E.cfg.get("zoom", {})) & set(sel.field))
    if zoomed:
        print(f"  !! ZOOMED, not at the scale bar: {', '.join(zoomed)}")
    if gammas:
        print(f"  !! GAMMA != 1 on {', '.join(sorted(set(gammas)))}")


def candidates_sheet(E, b, man, S, D, panel_cm, out):
    """Every field available for each row, under the figure's contrast."""
    shared = D["channels"].get(b["arm"], {})
    con, mark = b["columns"][0][0], b["columns"][1][0] \
        if len(b["columns"]) > 1 else b["columns"][0][0]
    sel = S[S.block == b["name"]]
    groups = []
    for t, h in halves_of(b, man):
        for c in E.order + sorted(set(sel.condition) - set(E.order)):
            r = sel[(sel.treatment == t) & (sel.condition == c)]
            if len(r):
                groups.append((h or t, c, r.candidates.iloc[0].split(),
                               r.field.iloc[0]))
    if not groups:
        return
    ncol = max(len(g[2]) for g in groups)
    m0 = man[man.field == groups[0][2][0]].iloc[0]
    panel_h = panel_cm * m0.px_h / m0.px_w
    lab_cm, title_cm = 3.6, 0.34
    W = lab_cm + ncol * (panel_cm + GAP_CM)
    H = 0.2 + len(groups) * (panel_h + title_cm)
    fig = plt.figure(figsize=(W / 2.54, H / 2.54), facecolor="white")
    for gi, (head, cond, fields, chosen) in enumerate(groups):
        y = title_cm + gi * (panel_h + title_cm)
        fig.text((lab_cm - 0.2) / W, 1 - (y + panel_h / 2) / H,
                 f"{SHORT.get(cond, cond)}  {head}", ha="right", va="center",
                 fontsize=PT_ROW)
        for ui, fld in enumerate(fields):
            c = tile_image(E, fld, con, man, shared.get(con))
            g = tile_image(E, fld, mark, man, shared.get(mark))
            if c is None or g is None:
                continue
            ax = fig.add_axes([(lab_cm + ui * (panel_cm + GAP_CM)) / W,
                               1 - (y + panel_h) / H, panel_cm / W, panel_h / H])
            ax.imshow(np.clip(np.dstack([c, g, c]), 0, 1),
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            pick = fld == chosen
            for s in ax.spines.values():
                s.set_visible(pick)
                s.set_color("#d4537e")
                s.set_linewidth(1.6)
            ax.set_title(fld + ("  (in use)" if pick else ""), fontsize=PT_BAR,
                         color="#d4537e" if pick else "#555555", pad=1.5)
    fig.savefig(out, dpi=400, facecolor="white")
    plt.close(fig)
    print(f"  -> data/crops/figures/{out.name}  (construct magenta, "
          f"{mark} green)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment")
    ap.add_argument("--block")
    ap.add_argument("--stars", action="store_true")
    ap.add_argument("--panel-cm", type=float, default=PANEL_CM)
    ap.add_argument("--fit-cm", type=float)
    ap.add_argument("--pick")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--candidates", action="store_true")
    args = ap.parse_args()
    E = Experiment(args.experiment)

    man = pd.read_csv(need(E.raw / "manifest.csv", "export.py"))
    D = json.loads(need(E.settings, "contrast.py").read_text())
    D.setdefault("fields", {})
    cf = E.raw / "cells.csv"
    cells = pd.read_csv(cf) if cf.is_file() else None
    bl = blocks(E, man)
    if args.block:
        bl = [b for b in bl if b["name"] == args.block]
    S = selection(E, man, bl, args.pick)
    out = E.dir / "figures"
    out.mkdir(exist_ok=True)
    for b in bl:
        if not (S.block == b["name"]).any():
            print(f"{b['name']}: no exported fields yet")
            continue
        build(E, b, man, cells, S, D, args.stars, args.panel_cm,
              out / f"crops-{b['name']}{args.suffix}.png", fit_cm=args.fit_cm)
        if args.candidates:
            candidates_sheet(E, b, man, S, D, args.panel_cm,
                             out / f"crops-{b['name']}-candidates.png")


if __name__ == "__main__":
    main()
