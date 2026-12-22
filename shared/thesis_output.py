"""Where thesis images are written, and how a figure becomes a thesis copy.

Shared by the three imaging plates (20260819, 20260829, 20261008). Every
FINAL figure is saved twice: once inside its project, with legends and the
explanatory caption block, and once as a 300 dpi copy in the thesis image
tree with those stripped, because the thesis writes the caption itself.

The thesis places images by filename, so the thesis names are fixed: a re-run
overwrites the previous copy. Which project figure becomes which thesis image
is decided per plate (the FINAL table in that plate's thesis_figures.py, or the
`thesis=` argument of config.save_figure in 20261008).

    plots/          data figures: bars, curves, distributions, scatters
    illustrations/  microscopy panels, crops, montages, schematics

The tree is <repo>/output/thesis-images unless THESIS_IMAGES is set.
"""

import os
from pathlib import Path

THESIS_IMAGES = Path(os.environ.get(
    "THESIS_IMAGES",
    str(Path(__file__).resolve().parents[1] / "output" / "thesis-images")))
THESIS_DIRS = {"plot": THESIS_IMAGES / "plots",
               "illustration": THESIS_IMAGES / "illustrations"}
for _d in THESIS_DIRS.values():
    _d.mkdir(parents=True, exist_ok=True)


def keep(artist):
    """Exempt one legend or text from the thesis strip. Returns it.

    For a figure where COLOUR is the only thing separating the series, the
    legend is not decoration the caption can replace: strip it and the reader
    cannot tell the groups apart. Mark that one legend with keep() and
    everything else still goes. Use it only where the artist carries
    information that exists nowhere else in the figure.
    """
    artist._thesis_keep = True
    return artist


def strip_for_thesis(fig):
    """Hide legends and the caption block, for the THESIS copy only.

    Everything is hidden rather than deleted, and the caller restores it, so a
    script that saves the same figure more than once is unaffected.
    bbox_inches="tight" measures only VISIBLE artists, so the strip left by the
    caption is cropped away instead of becoming white space. Titles, panel
    letters and axis labels stay: the text refers to panels as (A), (B).
    """
    legends = list(fig.legends)
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is not None:
            legends.append(lg)
    sup = getattr(fig, "_suptitle", None)
    captions = [t for t in fig.texts if t is not sup]

    hidden = []
    for a in legends + captions:
        if getattr(a, "_thesis_keep", False):
            continue
        if a.get_visible():
            a.set_visible(False)
            hidden.append(a)
    return hidden


def thesis_copy(fig, name, kind="plot", thesis_dpi=300, thesis_bbox="tight",
                **kw):
    """Write a print-quality copy of `fig` into the thesis image tree.

    `name` is the fixed filename, e.g. "sg-dissolution.png"; `kind` is "plot"
    or "illustration". Returns the path written, or None.

    `thesis_bbox=None` is for a figure authored at its printed width: it keeps
    the saved width exactly the authored width, so the composite pastes it 1:1
    and the type lands on the page at the size it was written for.
    """
    d = THESIS_DIRS.get(kind)
    if d is None:
        raise ValueError(f"kind must be one of {sorted(THESIS_DIRS)}, got {kind!r}")
    if not d.is_dir():
        print(f"  !! thesis folder missing, copy skipped: {d}")
        return None
    dest = d / name
    hidden = strip_for_thesis(fig)
    try:
        fig.savefig(dest, dpi=thesis_dpi, bbox_inches=thesis_bbox, **kw)
    finally:
        for a in hidden:
            a.set_visible(True)
    print(f"  thesis copy -> images/{d.name}/{name}"
          f"  ({thesis_dpi} dpi, {len(hidden)} legend/caption artist(s) "
          "stripped)")
    return dest


def save_by_table(fig, out, final, project=True, thesis=True, thesis_dpi=300,
                  thesis_bbox="tight", **kw):
    """Project copy with `kw`; thesis copy too if `out`'s name is in `final`.

    `final` maps a project filename to (fixed thesis filename, kind). The
    thesis copy keeps facecolor and friends from `kw` but always uses
    `thesis_dpi` and `thesis_bbox`. `project` / `thesis` let a caller render
    the same figure twice at different type sizes and send each render where
    it belongs.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if project:
        fig.savefig(out, **kw)
    if not thesis:
        return out
    entry = final.get(out.name)
    if entry is None:
        return out
    name, kind = entry
    tkw = {k: v for k, v in kw.items() if k not in ("dpi", "bbox_inches")}
    thesis_copy(fig, name, kind, thesis_dpi=thesis_dpi,
                thesis_bbox=thesis_bbox, **tkw)
    return out
