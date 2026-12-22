"""Step 3: cut every field out of the raw data, 16 bit, nothing done to it.

Run:  conda activate imaging-analysis
      python export.py <experiment> [--field 80x64] [--only-ok] [--no-labels]
                                    [--fields B02-1,C03-2]

Reads   data/crops/fields.csv (step 2), the OME-Zarr on Z: (READ ONLY)
        data/transfection_calls.csv   (for cells.csv, if the plate has one)
Writes  data/crops/raw/<field>_<well>_<cond>_<treat>_<channel>.tif
        data/crops/raw/<...>_labels-<layer>.tif
        data/crops/raw/manifest.csv    one row per TIFF
        data/crops/raw/cells.csv       one row per visible nucleus

Unmodified counts at the rectangle step 2 found, with the pixel size in the
TIFF. This is the LAST step that touches Z:; contrast and the figure work
from these files, so they can be redone without the VPN.

One field size: the napari views were zoomed differently, so --field re-cuts
every crop to one size about the matched centre (default from crops.toml,
else 80 x 64 um), so the figure's tiles are at one scale. A crop near the
edge of the well is shifted inwards rather than padded, and the manifest
records by how much. --field none keeps each screenshot's own extent.

All channels of a field are cut from ONE rectangle, so they are in register
by construction. Channels are named by role (construct, SON, G3BP1, pSR,
DAPI, ...) from the plate map, which is what lets the figure ask for
"construct" on a plate where it sits in channel 1 on some wells.
"""
import argparse

import numpy as np
import pandas as pd
import tifffile
import zarr

from common import Experiment, L0_UM, need

LABELS = ("nucleus_filtered", "cell_filtered", "stress_granules_size_filtered",
          "son_seg_ilastik")


def cells_in(nuc, f, tf):
    if nuc is None:
        return []
    out = []
    ids, counts = np.unique(nuc, return_counts=True)
    for lab, n in zip(ids, counts):
        if lab == 0:
            continue
        ys, xs = np.nonzero(nuc == lab)
        edge = (ys.min() == 0 or xs.min() == 0 or ys.max() == nuc.shape[0] - 1
                or xs.max() == nuc.shape[1] - 1)
        out.append(dict(field=f.field, well=f.well, condition=f.condition,
                        treatment=f.treatment, label=int(lab),
                        cy_px=float(ys.mean()), cx_px=float(xs.mean()),
                        visible_px=int(n), on_edge=int(edge),
                        transfection=tf.get((f.well, int(lab)), "unclassified")))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment")
    ap.add_argument("--field", help="WxH in um, or 'none'")
    ap.add_argument("--fields", help="comma separated field ids")
    ap.add_argument("--only-ok", action="store_true")
    ap.add_argument("--no-labels", action="store_true")
    args = ap.parse_args()
    E = Experiment(args.experiment)
    ex = E.cfg.get("export", {})

    F = pd.read_csv(need(E.dir / "fields.csv", "match.py"))
    if args.only_ok:
        F = F[F.flag == "ok"]
    if args.fields:
        F = F[F.field.isin(args.fields.split(","))]
    if F.empty:
        raise SystemExit("no fields select that")
    E.raw.mkdir(parents=True, exist_ok=True)

    fspec = args.field or ex.get("field_um", "80x64")
    field = None
    if str(fspec).lower() != "none":
        fw, fh = (float(v) for v in str(fspec).lower().split("x"))
        field = (int(round(fh / L0_UM)), int(round(fw / L0_UM)))
        print(f"common field {fw:g} x {fh:g} um = {field[1]} x {field[0]} px")
    skip = set(ex.get("skip_channels", []))
    labels = ex.get("labels", LABELS)

    tf = {}
    tfp = E.root / "data" / "transfection_calls.csv"
    if tfp.is_file():
        t = pd.read_csv(tfp, usecols=["well", "label", "transfection"])
        tf = t.set_index(["well", "label"]).transfection.to_dict()

    rows, cells, missing = [], [], set()
    for well, grp in F.groupby("well"):
        root = E.zarr_for(well)
        if root != E.zarr:
            print(f"  {well}: image channels from {root.split('/')[3]}")
        z = zarr.open(E.well_path(root, well, 0), mode="r")
        full = z.shape[-2], z.shape[-1]
        chans = {i: n for i, n in E.channels(well).items() if n not in skip}
        for _, f in grp.iterrows():
            y0, x0, h0, w0 = int(f.y0), int(f.x0), int(f.h0), int(f.w0)
            shift = 0.0
            if field is not None:
                h0, w0 = field
                cy, cx = f.y0 + f.h0 / 2, f.x0 + f.w0 / 2
                wy, wx = cy - h0 / 2, cx - w0 / 2
                y0 = int(round(min(max(wy, 0), full[0] - h0)))
                x0 = int(round(min(max(wx, 0), full[1] - w0)))
                shift = float(np.hypot(y0 - wy, x0 - wx) * L0_UM)
                if shift > 0.5:
                    print(f"   .. {f.field}: centre moved {shift:.1f} um "
                          f"inwards to stay inside the well")
            stem = E.stem(f.field, well)
            for ch, name in chans.items():
                a = np.asarray(z[ch, 0, y0:y0 + h0, x0:x0 + w0]).astype(np.uint16)
                out = E.raw / f"{stem}_{name}.tif"
                tifffile.imwrite(out, a, photometric="minisblack",
                                 resolution=(1 / L0_UM, 1 / L0_UM),
                                 metadata={"field": f.field, "well": well,
                                           "channel": name, "zarr_ch": ch,
                                           "PhysicalSizeX": L0_UM,
                                           "PhysicalSizeY": L0_UM,
                                           "level0_y": y0, "level0_x": x0})
                rows.append(dict(
                    field=f.field, arm=f.arm, well=well, condition=f.condition,
                    treatment=f.treatment, channel=name, ch=ch, file=out.name,
                    px_h=a.shape[0], px_w=a.shape[1],
                    um_h=round(a.shape[0] * L0_UM, 2),
                    um_w=round(a.shape[1] * L0_UM, 2), um_per_px=L0_UM,
                    level0_y=y0, level0_x=x0, recentre_um=round(shift, 2),
                    p01=int(np.percentile(a, 1)),
                    p999=int(np.percentile(a, 99.9)), vmax=int(a.max()),
                    flag=f.flag, zarr=root))
            if not args.no_labels:
                nuc = None
                for lname in labels:
                    src = E.label_path(well, lname)
                    if src is None:
                        if lname not in missing:
                            print(f"   .. no {lname} on {well}, skipped")
                            missing.add(lname)
                        continue
                    lab = np.asarray(zarr.open(src, mode="r")[
                        0, y0:y0 + h0, x0:x0 + w0]).astype(np.uint32)
                    tifffile.imwrite(E.raw / f"{stem}_labels-{lname}.tif", lab,
                                     photometric="minisblack",
                                     resolution=(1 / L0_UM, 1 / L0_UM))
                    if lname == "nucleus_filtered":
                        nuc = lab
                cells += cells_in(nuc, f, tf)
            print(f"  {stem}  {w0}x{h0} px  {', '.join(chans.values())}"
                  f"  [{f.flag}]")

    man = pd.DataFrame(rows)
    mf = E.raw / "manifest.csv"
    if mf.is_file():
        old = pd.read_csv(mf)
        man = pd.concat([old[~old.field.isin(man.field)], man],
                        ignore_index=True)
    man.sort_values(["field", "ch"]).to_csv(mf, index=False)
    if cells:
        C = pd.DataFrame(cells)
        cf = E.raw / "cells.csv"
        if cf.is_file():
            old = pd.read_csv(cf)
            C = pd.concat([old[~old.field.isin(C.field)], C], ignore_index=True)
        C.sort_values(["field", "label"]).to_csv(cf, index=False)
        t = C[C.transfection == "transfected"]
        print(f"{len(C)} nuclei, {len(t)} called transfected -> raw/cells.csv")
    print(f"\n{len(rows)} TIFF(s) for {len({r['field'] for r in rows})} "
          f"field(s); {len(man)} in the manifest -> data/crops/raw/")


if __name__ == "__main__":
    main()
