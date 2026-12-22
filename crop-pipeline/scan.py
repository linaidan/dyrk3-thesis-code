"""Step 1: list the screenshots in the well folders.

Run:  conda activate imaging-analysis
      python scan.py <experiment>          e.g.  python scan.py 20261113

Reads   data/crops/screenshots/<well>/*    any file name
        data/plate_map.csv
Writes  data/crops/inventory.csv           one row per screenshot

The folder a screenshot sits in IS its well; condition and treatment come
from the plate map, so nothing has to be named. Which channel a screenshot
shows is not needed by anything downstream -- the figure is cut from the raw
zarr, and the screenshot only says WHERE -- but its colour make-up is
recorded (f_green, f_warm) so a list of the screenshots can be read.

Screenshots of one field do not have to be grouped by hand either: step 2
finds where each one sits in the well, and screenshots that land on the same
rectangle are one field.
"""
import argparse
import hashlib

import numpy as np
import pandas as pd
from PIL import Image

from common import Experiment, IMG_EXT


def colour_mix(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lit = a.max(axis=2) > 40
    if lit.sum() < 500:
        return 0.0, 0.0
    green = ((g - np.maximum(r, b)) > 25) & lit
    warm = ((np.maximum(r, b) - g) > 25) & lit
    return green.sum() / lit.sum(), warm.sum() / lit.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment")
    E = Experiment(ap.parse_args().experiment)

    rows, loose, unknown = [], [], []
    for p in sorted(E.shots.iterdir()):
        if p.is_file():
            loose.append(p.name)
            continue
        well = p.name
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
        if files and well not in E.plate.index:
            unknown.append(well)
            continue
        for f in files:
            with Image.open(f) as im:
                w, h = im.size
            fg, fw = colour_mix(f)
            r = E.plate.loc[well]
            rows.append(dict(
                shot=f"{well}/{f.name}", well=well, condition=r.condition,
                treatment=r.treatment, arm=r.experiment, px_w=w, px_h=h,
                f_green=round(fg, 3), f_warm=round(fw, 3),
                sha=hashlib.sha1(f.read_bytes()).hexdigest()[:10],
                mtime=pd.Timestamp(f.stat().st_mtime, unit="s").isoformat(
                    timespec="seconds")))

    inv = pd.DataFrame(rows)
    out = E.dir / "inventory.csv"
    inv.to_csv(out, index=False)
    if loose:
        print(f"!! not in a well folder, ignored: {', '.join(loose)}")
    if unknown:
        print(f"!! folders that are not wells of this plate: {', '.join(unknown)}")
    if inv.empty:
        print("no screenshots yet")
        return
    dup = inv[inv.duplicated("sha", keep=False)]
    if len(dup):
        print(f"!! byte-identical screenshots: {', '.join(dup.shot)}")
    print(inv.groupby(["condition", "treatment"]).agg(
        wells=("well", "nunique"), screenshots=("shot", "size")).to_string())
    print(f"\n{len(inv)} screenshot(s) in {inv.well.nunique()} well(s) "
          f"-> data/crops/{out.name}")


if __name__ == "__main__":
    main()
