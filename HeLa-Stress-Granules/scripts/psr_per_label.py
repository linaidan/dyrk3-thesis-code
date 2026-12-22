"""pSR (far-red) intensity per nucleus, read strip by strip. Used by config.cell_table()."""
import numpy as np
import pandas as pd
import zarr

LEVEL, FR_CH = "2", 3
PSR_BLOCK = 512          # rows of the level-2 array read at a time


def psr_per_label(zw, level=None, ch=None, block=PSR_BLOCK, img_zw=None):
    """Median FR (pSR) inside every nucleus, read in horizontal strips.

    `img_zw` lets the PIXELS come from a different conversion than the
    MASKS. Columns 09/10 need that: the 580 conversion's illumination
    correction over-subtracted the far-red channel and floored it at zero, so
    pSR has to be read from the 588 re-conversion -- but 588 segmented those
    wells independently (about 4% more nuclei, different label ids), and
    classifier_calls.csv / transfection_calls.csv are keyed on 580's labels.
    Taking masks from 580 and pixels from 588 keeps every cached call valid
    and changes only the channel that was broken. The two conversions share
    the same 24000x24000 level-0 grid, so the masks index 588 correctly.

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
    iz = zarr.open(zw if img_zw is None else img_zw, mode="r")[level]
    if iz.shape[-2:] != lz.shape[-2:]:
        raise ValueError(
            f"mask grid {lz.shape[-2:]} != pixel grid {iz.shape[-2:]}; "
            "the two conversions are not on the same grid, so the masks "
            "would be read against the wrong pixels")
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
