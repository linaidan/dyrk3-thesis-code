"""Step 4: one linear contrast window per channel, from the pixels.

Run:  conda activate imaging-analysis
      python contrast.py <experiment>                    pooled percentiles
      python contrast.py <experiment> --show
      python contrast.py <experiment> --set G3BP1 G3BP1 0 2600      arm channel lo hi
      python contrast.py <experiment> --set-group G3BP1 As+GSK construct 0 3000

Reads   data/crops/raw/*.tif, manifest.csv
Writes  data/crops/display.json   (napari_view.py reads and writes it too)

ONE window per channel, pooled over EVERY field of an arm (the plate map's
`experiment` column: SON or G3BP1 wells; "all" on plates without one), all
treatments together, because those rows are compared directly in the
figure. Linear, gamma 1.0. The numbers are a starting point to be moved --
by --set or by napari_view.py.

Percentiles per channel (low, high, colour), as in 20261008:
  G3BP1, SON   p2-p99.8   sparse bright puncta; a high top only clips cores
  construct    p2-p99.5   mostly untransfected cells; the bright tail clips
  pSR, DAPI    p2/p5-p99.5  filled nuclei, little dynamic range
crops.toml [contrast] can override any of them.

--set-group gives one treatment its own window as a per-field override; the
figure then labels that column with the factor, because a column shown at a
different gain from its neighbour has to say so on its face.
"""
import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd
import tifffile

from common import Experiment, need

PRESET = {"G3BP1": (2.0, 99.8, "green"), "SON": (2.0, 99.8, "green"),
          "construct": (2.0, 99.5, "magenta"), "pSR": (2.0, 99.5, "cyan"),
          "DAPI": (5.0, 99.5, "gray"), "SUCCS": (2.0, 99.5, "gray")}
SUBSAMPLE = 3


def load(E):
    S = (json.loads(E.settings.read_text()) if E.settings.is_file()
         else {})
    S.setdefault("channels", {})
    S.setdefault("fields", {})
    return S


def preset(E):
    p = dict(PRESET)
    for ch, v in E.cfg.get("contrast", {}).items():
        p[ch] = (v[0], v[1], v[2] if len(v) > 2 else p.get(ch, (0, 0, "gray"))[2])
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--set", nargs=4, metavar=("ARM", "CHANNEL", "LO", "HI"))
    ap.add_argument("--set-group", nargs=5,
                    metavar=("ARM", "TREATMENT", "CHANNEL", "LO", "HI"))
    args = ap.parse_args()
    E = Experiment(args.experiment)
    S, P = load(E), preset(E)
    now = dt.datetime.now().isoformat(timespec="seconds")

    if args.show:
        print(json.dumps(S, indent=2))
        return
    if args.set:
        arm, ch, lo, hi = args.set
        d = S["channels"].setdefault(arm, {}).setdefault(ch, {})
        d.update(contrast_limits=[float(lo), float(hi)],
                 colormap=d.get("colormap", P.get(ch, (0, 0, "gray"))[2]),
                 gamma=d.get("gamma", 1.0), set_on="by hand", set_at=now)
        E.settings.write_text(json.dumps(S, indent=2))
        print(f"{arm}/{ch} -> {float(lo):.0f} - {float(hi):.0f} counts")
        return

    man = pd.read_csv(need(E.raw / "manifest.csv", "export.py"))
    if args.set_group:
        arm, treat, ch, lo, hi = args.set_group
        fields = sorted(man[(man.arm == arm) & (man.treatment == treat)]
                        .field.unique())
        base = S["channels"].get(arm, {}).get(ch, {})
        for f in fields:
            S["fields"].setdefault(f, {})[ch] = dict(
                contrast_limits=[float(lo), float(hi)],
                colormap=base.get("colormap", P.get(ch, (0, 0, "gray"))[2]),
                gamma=1.0, set_on=f"group {arm}/{treat}", set_at=now)
        E.settings.write_text(json.dumps(S, indent=2))
        print(f"{arm}/{treat}/{ch} -> {float(lo):.0f} - {float(hi):.0f} "
              f"on {len(fields)} field(s)")
        return

    for arm, g in man.groupby("arm"):
        print(f"\n{arm}  ({g.field.nunique()} fields, all treatments pooled)")
        for ch, gc in g.groupby("channel"):
            if ch not in P:
                print(f"  {ch:12s} no preset, skipped (add it to [contrast])")
                continue
            lo_p, hi_p, cmap = P[ch]
            a = np.concatenate([tifffile.imread(E.raw / f)[::SUBSAMPLE,
                                                           ::SUBSAMPLE].ravel()
                                for f in sorted(gc.file)])
            lo, hi = (float(v) for v in np.percentile(a, (lo_p, hi_p)))
            old = S["channels"].get(arm, {}).get(ch, {})
            S["channels"].setdefault(arm, {})[ch] = dict(
                contrast_limits=[lo, hi], colormap=old.get("colormap", cmap),
                gamma=1.0, set_on=f"pooled p{lo_p}-p{hi_p} over {len(gc)} "
                                  f"field(s)", set_at=now)
            print(f"  {ch:12s} {lo:7.0f} - {hi:7.0f} counts  (p{lo_p}-p{hi_p};"
                  f" {(a > hi).mean() * 100:.2f}% clipped, max {a.max():.0f})")
    E.settings.write_text(json.dumps(S, indent=2))
    print(f"\n-> data/crops/{E.settings.name}")


if __name__ == "__main__":
    main()
