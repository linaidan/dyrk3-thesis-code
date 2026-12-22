"""Step 2b: every screenshot beside the raw data it was matched to.

Run:  conda activate imaging-analysis
      python review.py <experiment> [--wells B02,C03] [--check-only]

Reads   data/crops/matches.csv, the screenshots, the zarr (or its cache)
Writes  data/crops/review/<well>.png

A score says a match is the best one available, not that it is right. Each
row is one screenshot: as taken, the raw match channel at the rectangle it
was placed on, and the two overlaid in opposite colours (magenta = the
screenshot, green = raw), so a correct match is grey and a shift shows as a
colour fringe. Contrast is autoscaled per panel, for review only.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import Experiment, L0_UM, need, screenshot_plane
from match import well_plane, UM_FINE


def stretch(a, lo_p=2, hi_p=99.7):
    lo, hi = np.percentile(a, (lo_p, hi_p))
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment")
    ap.add_argument("--wells")
    ap.add_argument("--check-only", action="store_true",
                    help="only wells with a field that has a CHECK screenshot")
    args = ap.parse_args()
    E = Experiment(args.experiment)
    M = pd.read_csv(need(E.dir / "matches.csv", "match.py"))
    if args.wells:
        M = M[M.well.isin(args.wells.split(","))]
    if args.check_only:
        M = M[M.well.isin(M[M.flag != "ok"].well)]
    out = E.dir / "review"
    out.mkdir(exist_ok=True)
    s = L0_UM / UM_FINE

    for well, g in M.groupby("well"):
        ch = E.match_channel(well)
        plane = well_plane(E, well, ch).astype(np.float32)
        g = g.sort_values(["field", "shot"])
        fig, axes = plt.subplots(len(g), 3, figsize=(11.5, 2.9 * len(g)),
                                 squeeze=False)
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        for i, (_, m) in enumerate(g.iterrows()):
            shot = screenshot_plane(E.shots / m.shot)
            y, x = int(m.y0 * s), int(m.x0 * s)
            h, w = max(int(m.h0 * s), 1), max(int(m.w0 * s), 1)
            raw = plane[y:y + h, x:x + w]
            rs = np.asarray(Image.fromarray(stretch(raw)).resize(
                (shot.shape[1], shot.shape[0]), Image.BILINEAR))
            ss = stretch(shot)
            axes[i][0].imshow(np.asarray(Image.open(E.shots / m.shot)
                                         .convert("RGB")))
            axes[i][0].set_ylabel(f"{m.field}\n{m.condition}\n{m.treatment}",
                                  fontsize=7)
            axes[i][1].imshow(rs, cmap="gray", vmin=0, vmax=1)
            axes[i][2].imshow(np.clip(np.dstack([ss, rs, ss]), 0, 1))
            col = "#b03030" if m.flag != "ok" else "#2a6a2a"
            axes[i][0].set_title(m.shot.split("/", 1)[1][:40], fontsize=7,
                                 loc="left")
            axes[i][1].set_title(
                f"raw {E.channels(well)[ch]}  y={m.y0} x={m.x0}  "
                f"{m.um_w:.0f} x {m.um_h:.0f} um", fontsize=8, loc="left")
            axes[i][2].set_title(
                f"score {m.score:.2f}  peak/bg {m.ratio:.2f}  {m.flag}",
                fontsize=8, loc="left", color=col)
        r = E.plate.loc[well]
        fig.suptitle(f"{E.name}  {well}  {r.condition}  {r.treatment}  -  "
                     f"screenshot vs raw (contrast autoscaled for review only)",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        f = out / f"{well}.png"
        fig.savefig(f, dpi=90, facecolor="white")
        plt.close(fig)
        print(f"  -> data/crops/review/{f.name}  ({len(g)} screenshots)")


if __name__ == "__main__":
    main()
