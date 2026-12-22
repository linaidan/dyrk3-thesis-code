"""What every step of the crop pipeline needs to know about one experiment.

An experiment is a plate folder next to this one, e.g. HeLa-Stress-Granules.
Everything the pipeline reads or writes for it lives in

    <experiment>/data/crops/
        crops.toml            settings (zarr, field size, blocks, zoom)
        screenshots/<well>/   napari screenshots, any file name
        inventory.csv         step 1   one row per screenshot
        matches.csv           step 2   where each screenshot sits in the well
        fields.csv            step 2   one row per field of view
        review/               step 2b  screenshot vs raw, per well
        raw/                  step 3   16-bit crops cut from the zarr
        display.json          step 4   contrast, in raw counts
        selection.csv         step 5   which field goes in which row
        figures/              step 5   the crop blocks

The plate map gives each well its condition and treatment AND what each zarr
channel holds in that well (ch0_488_GFP ... ch3_640_FR). Channels are named
by ROLE, so the same name means the same thing on every well of every plate:

    construct   the channel `construct_channel` points at (GFP- or mCh-tagged)
    SON, G3BP1, pSR, SUCCS, DAPI   the stains, as the plate map writes them

That matters on 20260805, where the mCherry-tagged CD wells carry SON in
channel 0 and the construct in channel 1.
"""
from __future__ import annotations

import os
import importlib.util
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
L0_UM = 0.10713                       # level-0 pixel, every plate (60x, bin 1)
IMG_EXT = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
CH_COLS = ["ch0_488_GFP", "ch1_568_mCh", "ch2_405_DAPI", "ch3_640_FR"]
MERGE = "__merge__"
DELTA = chr(0x394)
SHORT = {"DYRK3 FL": "FL", "DYRK3 dNT": DELTA + "NT", "DYRK3 dCT": DELTA + "CT",
         "DYRK3 CD": "CD", "DYRK3 kinase dead": "KD", "GFP ctrl": "GFP"}
FILE_SHORT = {"DYRK3 FL": "FL", "DYRK3 dNT": "dNT", "DYRK3 dCT": "dCT",
              "DYRK3 CD": "CD", "DYRK3 kinase dead": "KD", "GFP ctrl": "GFPctrl"}
DEFAULT_ORDER = ["DYRK3 FL", "DYRK3 dNT", "DYRK3 dCT", "DYRK3 CD",
                 "DYRK3 kinase dead", "GFP ctrl"]


def experiments():
    return sorted(d.name for d in REPO.iterdir()
                  if (d / "data" / "crops" / "crops.toml").is_file())


class Experiment:
    def __init__(self, arg: str):
        names = experiments()
        hits = [arg] if arg in names else [n for n in names if n.startswith(arg)]
        if len(hits) != 1:
            sys.exit(f"'{arg}' matches {len(hits)} experiments; have:\n  "
                     + "\n  ".join(experiments()))
        self.name = hits[0]
        self.root = REPO / self.name
        self.dir = self.root / "data" / "crops"
        with open(self.dir / "crops.toml", "rb") as f:
            self.cfg = tomllib.load(f)
        self.shots = self.dir / "screenshots"
        self.raw = self.dir / "raw"
        self.cache = (self.root / self.cfg["cache_dir"]) if "cache_dir" in self.cfg \
            else self.dir / "cache"
        self.settings = self.dir / "display.json"
        self.config = self._project_config()
        self.zarr = self.cfg.get("zarr") or getattr(self.config, "ZARR", None)
        if not self.zarr:
            sys.exit(f"no zarr for {self.name}: set `zarr` in crops.toml")
        self.plate = self._plate_map()

    # -- the experiment's own scripts/config.py, if it has one -------------
    def _project_config(self):
        f = self.root / "scripts" / "config.py"
        if not f.is_file():
            return None
        spec = importlib.util.spec_from_file_location(f"cfg_{self.name}", f)
        mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(f.parent))
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.path.pop(0)
        return mod

    def _plate_map(self):
        pm = pd.read_csv(self.root / "data" / "plate_map.csv", dtype=str)
        pm.columns = [c.strip().lstrip("﻿") for c in pm.columns]
        alias = dict(getattr(self.config, "CONDITION_ALIAS", {}) or {})
        alias.update(self.cfg.get("condition_alias", {}))
        pm["condition"] = pm.condition.replace(alias)
        if "treatment" not in pm:
            pm["treatment"] = "none"
        pm["treatment"] = pm.treatment.fillna("none")
        if "experiment" not in pm:
            pm["experiment"] = "all"
        return pm.set_index("well")

    @property
    def order(self):
        """Row order of the crop blocks: crops.toml `rows`, else the thesis
        crop order (FL, dNT, dCT, CD, KD, GFP), then anything else on the plate."""
        o = list(self.cfg.get("rows") or DEFAULT_ORDER)
        return o + sorted(set(self.plate.condition) - set(o))

    # -- per-well facts -------------------------------------------------------
    def channels(self, well) -> dict[int, str]:
        """zarr channel index -> role name, for this well."""
        r = self.plate.loc[well]
        cc = r.get("construct_channel")
        cc = int(float(cc)) if isinstance(cc, str) and cc.strip() else None
        out = {}
        for i, col in enumerate(CH_COLS):
            v = r.get(col)
            if not isinstance(v, str) or not v.strip():
                continue
            out[i] = "construct" if i == cc else v.strip()
        return out

    def match_channel(self, well) -> int:
        """The stain with structure in every cell: matching on the construct
        would key on whichever cells happened to be transfected."""
        ch = self.channels(well)
        for want in self.cfg.get("match_on", ["G3BP1", "SON"]):
            for i, n in ch.items():
                if n == want:
                    return i
        sys.exit(f"{well}: none of {self.cfg.get('match_on')} in {ch}")

    def zarr_for(self, well) -> str:
        """Where a well's IMAGE channels are read from (labels: see labels_for)."""
        for o in self.cfg.get("zarr_override", []):
            if well in o["wells"]:
                # ${FRACTAL_ROOT} in crops.toml: the folder holding the Fractal projects
                return o["zarr"].replace("${FRACTAL_ROOT}", os.environ.get("FRACTAL_ROOT", str(Path(__file__).resolve().parents[1] / "fractal")))
        return self.zarr

    def well_path(self, root, well, level=0):
        return f"{root}/{well[0]}/{well[1:]}/0/{level}"

    def label_path(self, well, layer):
        for root in (self.zarr_for(well), self.zarr):
            p = f"{root}/{well[0]}/{well[1:]}/0/labels/{layer}/0"
            if Path(p).exists():
                return p
        return None

    def stem(self, field, well):
        r = self.plate.loc[well]
        return (f"{field}_{well}_{FILE_SHORT.get(r.condition, r.condition)}"
                f"_{r.treatment}")


def screenshot_plane(path):
    """Screenshot -> one intensity plane (max over RGB)."""
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    return a.max(axis=2)


def need(path: Path, what: str):
    if not path.is_file():
        sys.exit(f"no {path.name} -- run {what} first")
    return path
