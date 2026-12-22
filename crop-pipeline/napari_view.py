"""Step 4, by eye: set contrast in napari on ALL fields at once, save on close.

Run:  conda activate imaging-analysis
      python napari_view.py <experiment> --arm G3BP1 [--treatment As]
      python napari_view.py <experiment> --field C02-1 [--override]

Reads   data/crops/raw/*.tif and display.json
Writes  data/crops/display.json   when the napari window is closed

--arm tiles every field of that arm (optionally one treatment) into one
image per channel, in condition order, so one pair of contrast handles sets
the window for the whole figure: what looks right here is by construction
what the figure uses. The tiling is for looking only.

--field opens one field; with --override the setting is saved for that
field only, and the figure lists it as a departure from the shared window.
Leave gamma at 1.0 unless you mean it -- it is saved and disclosed.
"""
import argparse
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd
import tifffile

from common import Experiment, need
from contrast import load, preset

GAP = 8


def tile(E, man, ch, per_row=6):
    rows = man[man.channel == ch].copy()
    rows["ord"] = rows.condition.map({c: i for i, c in enumerate(E.order)})
    rows = rows.sort_values(["ord", "treatment", "field"])
    imgs = [tifffile.imread(E.raw / f) for f in rows.file]
    h, w = max(i.shape[0] for i in imgs), max(i.shape[1] for i in imgs)
    nc = min(per_row, len(imgs))
    nr = -(-len(imgs) // nc)
    out = np.zeros((nr * (h + GAP) - GAP, nc * (w + GAP) - GAP), np.uint16)
    marks = []
    for i, (im, (_, r)) in enumerate(zip(imgs, rows.iterrows())):
        y, x = (i // nc) * (h + GAP), (i % nc) * (w + GAP)
        out[y:y + im.shape[0], x:x + im.shape[1]] = im
        marks.append((f"{r.condition.replace('DYRK3 ', '')} {r.treatment}  "
                      f"{r.field}", y, x))
    return out, marks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--arm")
    g.add_argument("--field")
    ap.add_argument("--treatment")
    ap.add_argument("--override", action="store_true")
    args = ap.parse_args()
    E = Experiment(args.experiment)
    man = pd.read_csv(need(E.raw / "manifest.csv", "export.py"))
    S, P = load(E), preset(E)

    if args.field:
        man = man[man.field == args.field]
        title = args.field
    else:
        man = man[man.arm == args.arm]
        if args.treatment:
            man = man[man.treatment == args.treatment]
        title = f"{args.arm} {args.treatment or 'all'}"
    if man.empty:
        sys.exit("nothing to show")
    arm = man.arm.iloc[0]

    import napari
    v = napari.Viewer(title=f"crops - {E.name} - {title}")
    marks, names = [], sorted(man.channel.unique())
    for ch in names:
        sub = man[man.channel == ch]
        img = tifffile.imread(E.raw / sub.file.iloc[0]) if args.field \
            else None
        if img is None:
            img, marks = tile(E, man, ch)
        saved = S["channels"].get(arm, {}).get(ch, {})
        if args.field and args.override:
            saved = S["fields"].get(args.field, {}).get(ch, saved)
        lo, hi = saved.get("contrast_limits", [float(np.percentile(img, 1)),
                                               float(np.percentile(img, 99.8))])
        v.add_image(img, name=ch, blending="additive",
                    colormap=saved.get("colormap", P.get(ch, (0, 0, "gray"))[2]),
                    gamma=saved.get("gamma", 1.0), contrast_limits=[lo, hi],
                    scale=(man.um_per_px.iloc[0],) * 2,
                    visible=ch != "DAPI")
    v.scale_bar.visible = True
    v.scale_bar.unit = "um"
    if marks:
        px = man.um_per_px.iloc[0]
        v.add_points(np.array([[y * px, x * px] for _, y, x in marks], float),
                     text={"string": [t for t, _, _ in marks], "color": "white",
                           "size": 9, "anchor": "upper_left"},
                     size=1, face_color="transparent",
                     border_color="transparent", name="fields")
    print(f"\n{title}: set contrast on each layer, then CLOSE the window.")
    napari.run()

    picked = {}
    for layer in v.layers:
        if layer.name in names:
            picked[layer.name] = dict(
                contrast_limits=[float(x) for x in layer.contrast_limits],
                colormap=str(layer.colormap.name), gamma=float(layer.gamma),
                set_on=f"napari {title}",
                set_at=dt.datetime.now().isoformat(timespec="seconds"))
    if not picked:
        sys.exit("nothing saved")
    if args.field and args.override:
        S["fields"].setdefault(args.field, {}).update(picked)
        print(f"saved as an OVERRIDE for {args.field}")
    else:
        S["channels"].setdefault(arm, {}).update(picked)
        print(f"saved as the shared setting for every {arm} field")
    E.settings.write_text(json.dumps(S, indent=2))
    for n, d in picked.items():
        gm = "" if abs(d["gamma"] - 1) < 1e-6 else \
            f"   !! gamma {d['gamma']:.2f}, NON-LINEAR"
        print(f"  {n:12s} {d['contrast_limits'][0]:.0f} - "
              f"{d['contrast_limits'][1]:.0f}  {d['colormap']}{gm}")


if __name__ == "__main__":
    main()
