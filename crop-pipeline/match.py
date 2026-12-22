"""Step 2: find every screenshot in its well, and group them into fields.

Run:  conda activate imaging-analysis
      python match.py <experiment> [--wells B02,C03] [--force]

Reads   data/crops/inventory.csv (step 1), the OME-Zarr on Z: (READ ONLY)
Writes  data/crops/matches.csv    one row per screenshot: where it sits
        data/crops/fields.csv     one row per field of view
        data/crops/cache/<well>_ch<c>_l2.npy   the search cache (72 MB/well)

A screenshot is a rectangle of one well at an unknown zoom with unknown
contrast. The well is known from its folder, so this finds the (zoom, y, x)
that places it there by normalised cross-correlation, which does not care
about the unknown linear contrast. The method:

  * match on the structure stain (G3BP1 or SON, `match_on` in crops.toml),
    because it has structure in every cell; the construct channel is black
    wherever a cell is untransfected and correlates with any black patch;
  * strip napari's label contours first -- thin coloured lines that exist
    only in the screenshot are exactly what correlation keys on;
  * coarse at level 3 over a ladder of zooms, refined at level 2.

Fields without naming
---------------------
Screenshots of one napari view, one per channel, have the same size, zoom
and position. So before the full search, each screenshot is tried at the
geometry of the screenshots already placed in its well; if it fits there,
it is the same field and costs a second instead of a minute. Afterwards,
screenshots whose rectangles overlap (IoU >= 0.5) are one field, and the
field takes the rectangle of its best-scoring screenshot. A construct-only
screenshot may not match well by itself -- it is flagged CHECK and the
review page (review.py) shows whether it landed with its field.

Field ids are <well>-<n> and stay stable when screenshots are added.
Nothing here decides that a crop is usable: `flag` and the review page are
for that, and that call is made by eye.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import zarr
from PIL import Image
from scipy.ndimage import median_filter, binary_dilation
from skimage.feature import match_template
from skimage.transform import resize

from common import Experiment, L0_UM, need

L_FINE, UM_FINE = 2, 0.4285
LADDER = np.linspace(0.012, 0.070, 30)        # um per screenshot pixel
REFINE_SPAN, REFINE_STEPS, WINDOW = 0.08, 9, 150
MIN_SCORE, MIN_RATIO = 0.33, 1.40
SAME_IOU = 0.5


def strip_outlines(path):
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    mid = np.median(rgb, axis=2)
    midness = np.minimum(mid - mn, mx - mid) / np.maximum(mx - mn, 1e-3)
    outline = binary_dilation((midness > 0.22) & (mx > 25), np.ones((3, 3)))
    plane = mx.copy()
    if outline.any():
        fill = median_filter(mx, size=9)
        plane[outline] = fill[outline]
    return plane, float(outline.mean())


def norm(a):
    lo, hi = np.percentile(a, (1, 99))
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def well_plane(E, well, ch):
    E.cache.mkdir(parents=True, exist_ok=True)
    f = E.cache / f"{well}_ch{ch}_l{L_FINE}.npy"
    if f.is_file():
        return np.load(f)
    z = zarr.open(E.well_path(E.zarr, well, L_FINE), mode="r")
    a = np.asarray(z[ch, 0]).astype(np.uint16)
    np.save(f, a)
    return a


def best_at(ref_n, shot, um_px, um_ref, window=None):
    f = um_px / um_ref
    h, w = int(shot.shape[0] * f), int(shot.shape[1] * f)
    if min(h, w) < 30 or h >= ref_n.shape[0] or w >= ref_n.shape[1]:
        return None
    tpl = norm(resize(shot, (h, w), anti_aliasing=True, preserve_range=True))
    if window is None:
        sub, oy, ox = ref_n, 0, 0
    else:
        y0, x0 = window
        oy, ox = max(y0 - WINDOW, 0), max(x0 - WINDOW, 0)
        sub = ref_n[oy:y0 + h + WINDOW, ox:x0 + w + WINDOW]
        if sub.shape[0] <= h or sub.shape[1] <= w:
            return None
    r = match_template(sub, tpl, pad_input=False)
    yx = np.unravel_index(np.argmax(r), r.shape)
    score = float(r[yx])
    ratio = score / max(float(np.percentile(r, 99.9)), 1e-6)
    return score, ratio, yx[0] + oy, yx[1] + ox, (h, w)


def result(um_px, rf, drift, outl, how):
    score, ratio, y2, x2, (h2, w2) = rf
    s = UM_FINE / L0_UM
    return dict(
        um_px=float(um_px), score=score, ratio=ratio, drift=float(drift),
        outline_frac=outl, how=how,
        y0=int(round(y2 * s)), x0=int(round(x2 * s)),
        h0=int(round(h2 * s)), w0=int(round(w2 * s)),
        um_h=h2 * UM_FINE, um_w=w2 * UM_FINE,
        edge=int(um_px <= LADDER[1] or um_px >= LADDER[-2]))


def full_search(shot, outl, ref3_n, ref2_n):
    coarse = [(r[0], um, r) for um in LADDER
              if (r := best_at(ref3_n, shot, um, UM_FINE * 2))]
    if not coarse:
        return None
    _, um_c, rc = max(coarse, key=lambda t: t[0])
    fine = [(r[0], um, r) for um in np.linspace(um_c * (1 - REFINE_SPAN),
                                                 um_c * (1 + REFINE_SPAN),
                                                 REFINE_STEPS)
            if (r := best_at(ref2_n, shot, um, UM_FINE,
                             window=(rc[2] * 2, rc[3] * 2)))]
    if not fine:
        return None
    _, um_f, rf = max(fine, key=lambda t: t[0])
    drift = np.hypot(rf[2] - rc[2] * 2, rf[3] - rc[3] * 2) / max(rf[4][1], 1)
    return result(um_f, rf, drift, outl, "search")


def same_view(shot, outl, ref2_n, placed):
    """Try the geometry of a screenshot already placed in this well."""
    for p in placed:
        if (p["px_h"], p["px_w"]) != shot.shape:
            continue
        s = L0_UM / UM_FINE
        r = best_at(ref2_n, shot, p["um_px"], UM_FINE,
                    window=(int(p["y0"] * s), int(p["x0"] * s)))
        if r and r[0] >= MIN_SCORE and r[1] >= MIN_RATIO:
            return result(p["um_px"], r, 0.0, outl, f"same view as {p['shot']}")
    return None


STRONG = 0.80     # a partner's own score must reach this before another
                  # screenshot may simply copy its rectangle: on 20261008 D10
                  # a construct screenshot was placed wrongly at 0.67 and its
                  # SON partner copied the error, while the SON screenshot
                  # alone matched at 0.98


def same_pixels(shot, placed, planes, min_r=0.45, margin=0.10, min_score=0.0):
    """A screenshot of the same napari view has the same pixel grid, so it
    correlates pixel for pixel with the others of that view -- a construct
    screenshot with the merge above all. Tested on the 20261008 deck: the
    right partner scored 0.50-0.98, the best wrong one at most 0.50 and
    always clearly below the right one. Inherits the partner's rectangle."""
    cands = []
    for p in placed:
        q = planes.get(p["shot"])
        if q is None or q.shape != shot.shape or p["score"] < min_score:
            continue
        cands.append((float(np.corrcoef(shot.ravel(), q.ravel())[0, 1]), p))
    if not cands:
        return None
    cands.sort(key=lambda t: -t[0])
    r, p = cands[0]
    other = [c for c, q in cands[1:] if (q["y0"], q["x0"]) != (p["y0"], p["x0"])]
    if r < min_r or (other and r - other[0] < margin):
        return None
    m = {k: p[k] for k in ("um_px", "score", "ratio", "y0", "x0", "h0", "w0",
                           "um_h", "um_w", "edge")}
    return m | dict(drift=0.0, outline_frac=0.0,
                    how=f"same pixels as {p['shot']} (r={r:.2f})")


CONSTRUCT_MIN = 0.60   # construct-channel score needed to join a field
CONSTRUCT_LEAD = 0.10  # ...and its lead over the next-best known field
                       # (20260829: right partner led by 0.10-0.31)


def construct_pass(E, M):
    """Place CHECK screenshots by the CONSTRUCT channel, at known fields.

    A construct-only screenshot whose partner shows only the structure stain
    (20260829: every view saved as construct + SON-only) shares no pixels
    with that partner -- magenta against green -- so same_pixels cannot join
    them, and on its own the construct cannot be found by SON. But at the
    rectangle of a screenshot already placed in the well, the construct
    channel is no longer ambiguous: the black untransfected areas only mislead
    a search over the whole well. Each CHECK screenshot is tried at every
    well-placed (score >= STRONG) screenshot of the same size and takes the
    best one at >= CONSTRUCT_MIN."""
    M = M.copy()
    for well, g in M.groupby("well"):
        left = g[g.flag != "ok"]
        good = g[(g.flag == "ok") & (g.score >= STRONG)]
        cc = next((i for i, n in E.channels(well).items()
                   if n == "construct"), None)
        if left.empty or good.empty or cc is None:
            continue
        con_n = norm(well_plane(E, well, cc).astype(np.float32))
        for i, row in left.iterrows():
            shot, outl = strip_outlines(E.shots / row.shot)
            tries = []
            seen = set()
            for _, p in good.iterrows():
                if (p.px_h, p.px_w) != shot.shape:
                    continue
                key = (int(p.y0), int(p.x0), round(p.um_px, 5))
                if key in seen:
                    continue
                seen.add(key)
                # same_view's ratio test cannot pass inside a small window
                # (the 99.9th percentile is the peak's own shoulder), so rank
                # the known fields by score alone and demand a clear winner
                s2 = L0_UM / UM_FINE
                r = best_at(con_n, shot, p.um_px, UM_FINE,
                            window=(int(p.y0 * s2), int(p.x0 * s2)))
                if r:
                    m = result(p.um_px, r, 0.0, outl, "")
                    m["ratio"] = MIN_RATIO        # position checked by margin
                    tries.append((r[0], m, p.shot))
            if not tries:
                continue
            tries.sort(key=lambda t: -t[0])
            s, m, ps = tries[0]
            nxt = f", next {tries[1][0]:.2f}" if len(tries) > 1 else ""
            if s < CONSTRUCT_MIN or (len(tries) > 1 and s - tries[1][0] < CONSTRUCT_LEAD):
                print(f"   {row.shot:42s} construct ch: best {s:.2f} at {ps}"
                      f"{nxt} -- left as CHECK")
                continue
            m["how"] = f"construct ch at {ps}"
            m["flag"] = flag(m)
            for k, v in m.items():
                M.at[i, k] = v
            print(f"   {row.shot:42s} construct ch: {s:.2f} at {ps}{nxt}"
                  f"  -> {m['flag']}")
    return M


def flag(m):
    return ("ok" if (m["score"] >= MIN_SCORE and m["ratio"] >= MIN_RATIO
                     and m["drift"] < 0.25 and not m["edge"]) else "CHECK")


def iou(a, b):
    y = max(0, min(a.y0 + a.h0, b.y0 + b.h0) - max(a.y0, b.y0))
    x = max(0, min(a.x0 + a.w0, b.x0 + b.w0) - max(a.x0, b.x0))
    inter = x * y
    return inter / (a.h0 * a.w0 + b.h0 * b.w0 - inter)


def group_fields(E, M):
    """Cluster each well's screenshots into fields; keep known field ids."""
    old = (pd.read_csv(E.dir / "fields.csv")
           if (E.dir / "fields.csv").is_file() else pd.DataFrame())
    M = M.copy()
    out = []
    for well, g in M.groupby("well", sort=True):
        g = g.sort_values(["score"], ascending=False)
        clusters = []                                  # [(rep row, [idx])]
        for i, r in g.iterrows():
            for rep, members in clusters:
                if iou(rep, r) >= SAME_IOU:
                    members.append(i)
                    break
            else:
                clusters.append((r, [i]))
        used = set()
        prev = old[old.well == well] if len(old) else old
        n = max([int(f.rsplit("-", 1)[1]) for f in prev.field
                 if f.rsplit("-", 1)[-1].isdigit()] + [0]) if len(prev) else 0
        # oldest screenshot first, so numbering follows the order taken
        clusters.sort(key=lambda c: M.loc[c[1], "mtime"].min())
        for rep, members in clusters:
            fid = None
            if "field" in M.columns:          # a seeded id, kept as given
                ids = M.loc[members, "field"].dropna()
                ids = [x for x in ids if x]
                fid = ids[0] if ids else None
            if fid is None:
                for _, f in prev.iterrows():
                    if f.field not in used and iou(f, rep) >= SAME_IOU:
                        fid = f.field
                        break
            if fid is None:
                n += 1
                fid = f"{well}-{n}"
            used.add(fid)
            M.loc[members, "field"] = fid
            sub = M.loc[members]
            out.append(dict(
                field=fid, well=well, condition=rep.condition,
                treatment=rep.treatment, arm=rep.arm,
                y0=rep.y0, x0=rep.x0, h0=rep.h0, w0=rep.w0,
                um_w=round(rep.um_w, 1), um_h=round(rep.um_h, 1),
                score=round(rep.score, 3), flag=rep.flag,
                n_shots=len(members),
                n_check=int((sub.flag != "ok").sum()),
                shots=" ".join(sorted(sub.shot))))
    return M, pd.DataFrame(out).sort_values(["well", "field"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment")
    ap.add_argument("--wells", help="comma separated, e.g. B02,C03")
    ap.add_argument("--force", action="store_true",
                    help="re-match screenshots that are already placed")
    args = ap.parse_args()
    E = Experiment(args.experiment)

    inv = pd.read_csv(need(E.dir / "inventory.csv", "scan.py"))
    if args.wells:
        inv = inv[inv.well.isin(args.wells.split(","))]
    dest = E.dir / "matches.csv"
    done = pd.read_csv(dest) if dest.is_file() else pd.DataFrame(
        columns=["shot", "sha"])
    # a screenshot counts as placed if the same bytes were placed before
    todo = inv if args.force else inv[~inv.sha.isin(done.sha)]
    print(f"{len(inv)} screenshot(s), {len(todo)} to place")

    new, t0 = [], time.time()
    for well, g in todo.groupby("well"):
        ch = E.match_channel(well)
        tw = time.time()
        plane2 = well_plane(E, well, ch)
        ref3 = plane2[:plane2.shape[0] // 2 * 2, :plane2.shape[1] // 2 * 2]
        ref3 = ref3.reshape(ref3.shape[0] // 2, 2, ref3.shape[1] // 2,
                            2).mean(axis=(1, 3))
        ref3_n, ref2_n = norm(ref3), norm(plane2.astype(np.float32))
        print(f"{well}  {E.plate.loc[well].condition} "
              f"{E.plate.loc[well].treatment}  matching on "
              f"{E.channels(well)[ch]} (ch{ch})  [{time.time() - tw:.0f} s]")
        placed = [r for _, r in done[(done.well == well)
                                     & (done.flag == "ok")].iterrows()] \
            if len(done) and not args.force else []
        placed = [dict(r) for r in placed]
        planes = {p["shot"]: strip_outlines(E.shots / p["shot"])[0]
                  for p in placed if (E.shots / p["shot"]).is_file()}
        mine = []

        def report(s, m, t):
            print(f"   {s.shot:42s} score {m['score']:.2f} ratio "
                  f"{m['ratio']:.2f}  {m['um_w']:.0f}x{m['um_h']:.0f} um  "
                  f"{m['flag']:5s} {m['how'][:34]}  [{time.time() - t:.0f} s]")

        for _, s in g.sort_values(["mtime", "shot"]).iterrows():
            t = time.time()
            shot, outl = strip_outlines(E.shots / s.shot)
            planes[s.shot] = shot
            m = same_view(shot, outl, ref2_n, placed) or \
                same_pixels(shot, placed, planes, min_score=STRONG) or \
                full_search(shot, outl, ref3_n, ref2_n)
            if m is None:
                print(f"   {s.shot}: NO MATCH")
                continue
            m["flag"] = flag(m)
            row = dict(s) | m
            row["px_h"], row["px_w"] = shot.shape
            mine.append(row)
            if m["flag"] == "ok":
                placed.append(row)
            report(s, m, t)
        # second pass: screenshots of one view share ONE rectangle, the one
        # from whichever of them matched best. Covers a construct screenshot
        # taken before its merge, and one that found a wrong place on its own.
        everyone = placed + [r for r in mine if r["flag"] != "ok"]
        for row in mine:
            others = [p for p in everyone if p["shot"] != row["shot"]
                      and p["score"] > row["score"] + 0.05]
            m = same_pixels(planes[row["shot"]], others, planes)
            if m:
                m["flag"] = flag(m)
                row.update(m)
                print(f"   {row['shot']:42s} -> {m['how']}")
        new += mine

    M = pd.concat([done[~done.shot.isin([r["shot"] for r in new])],
                   pd.DataFrame(new)], ignore_index=True)
    M = M[M.shot.isin(pd.read_csv(E.dir / "inventory.csv").shot)]
    if M.empty:
        sys.exit("nothing placed")
    if (M.flag != "ok").any():
        print("construct pass (CHECK screenshots at known fields):")
        M = construct_pass(E, M)
    M, F = group_fields(E, M)
    M.sort_values(["well", "field", "shot"]).to_csv(dest, index=False)
    F.to_csv(E.dir / "fields.csv", index=False)
    print(f"\n{len(new)} placed in {time.time() - t0:.0f} s; "
          f"{len(M)} screenshots in {len(F)} field(s)")
    print(F.flag.value_counts().to_string())
    chk = F[F.n_check > 0]
    if len(chk):
        print("fields with a CHECK screenshot: " + ", ".join(chk.field)
              + "  -> python review.py")


if __name__ == "__main__":
    main()
