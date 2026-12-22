"""Apply the 20260805 classifiers to the 20260829 plate — the transfer test.

Run:  conda activate imaging-analysis
      python scripts/apply_classifiers.py

Writes  data/classifier_calls.csv     well, label, cell_class, annotated
        data/transfection_calls.csv   well, label, transfection, level, annotated
        data/feature_drift.csv        per feature, training range vs this plate

Both classifiers are foreign to this plate
------------------------------------------
They were trained on 20260805 (389 hand-annotated cells for transfection; the
morphology forest on three wells of that plate) and have been transferred once
before, to 20260819, where the calls held up on inspection. Nothing on THIS
plate has been annotated, so every call below is a hypothesis until the crops
have been looked at.

Two things are checked:

  1. FEATURE DRIFT. A RandomForest cannot extrapolate: outside the range it
     saw it returns the nearest leaf it knows, confidently and wrongly. The
     drift table gives, per feature, the fraction of this plate's cells that
     fall outside the training p1-p99. Acquisition is identical to 20260805
     (same .mes: Ch1 100 ms, InputLevel 1000), so any drift is real
     difference between the plates, not exposure.

  2. CALL PLAUSIBILITY. The fraction called transfected should be neither
     ~0% nor ~100% anywhere. In weakly expressing wells a low fraction can
     be real and not a classifier failure.

Both experiments on the plate (SON, columns 02-06; G3BP1, columns 08-10) go
through here. The morphology forest uses DAPI and shape, the transfection
forest the GFP channel; both channels mean the same thing in every well, so
the calls are equally valid on either side of the plate.
"""

import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (PROJECT, CH, CLF_ROOT, CLF_MORPH,           # noqa: E402
                    CLF_TRANSFECTION, plate_map, thresholds, thr_for, wells,
                    features)

INTENSITY = {"mean", "sum", "std", "max", "min"}
DRIFT_WARN = 0.25          # flag a feature if >25% of cells fall outside p1-p99


def load(fname):
    path = CLF_ROOT / fname
    if not path.exists():
        raise SystemExit(f"missing classifier {path}")
    st = pickle.load(open(path, "rb")).__dict__
    train = st["_data"].reset_index()
    train = train[train.annotations.notna()]
    return dict(forest=st["_classifier"], feats=st["_feature_names"],
                classes=st["_class_names"], train=train, name=fname)


def source_column(feat, cname):
    """Invert the feature naming used in training, for whichever channel carries
    the construct in this well (always GFP on this plate)."""
    if feat == "morphology_area":
        return "Morphology_area"
    rest = feat.split("construct_", 1)[1]
    if rest in INTENSITY:
        return f"Intensity_{rest}_intensity_{cname}"
    return f"Texture_{rest}_{cname}"


plate, thr_all = plate_map(), thresholds()
WELLS = wells()
M = load(CLF_MORPH)
T = load(CLF_TRANSFECTION)

print(f"plate 20260829: {len(WELLS)} wells -> {', '.join(WELLS)}")
for tag, m in [("morphology  ", M), ("transfection", T)]:
    print(f"  {tag} {m['name']}: {len(m['train'])} annotations from "
          f"{sorted(m['train'].roi_id.unique())}, classes {m['classes']}")
print("  NONE of those wells is on this plate — every call below is a transfer\n")

# ==========================================================================
# predict
# ==========================================================================
morph_rows, tf_rows, drift_pool = [], [], []
summary = []

for well in WELLS:
    prow = plate.loc[well]
    cname = CH[int(prow.construct_channel)]
    thr = thr_for(well, thr_all)
    X = features(well)

    # ---- morphology -----------------------------------------------------
    miss = [f for f in M["feats"] if f not in X.columns]
    if miss:
        print(f"{well}: SKIPPED morphology, missing {miss[:3]}")
        continue
    Fm = X[M["feats"]].replace([np.inf, -np.inf], np.nan).fillna(0)
    pm = M["forest"].predict(Fm)
    cell_class = [M["classes"][int(p) - 1] for p in pm]
    morph_rows.append(pd.DataFrame({"well": well, "label": X.label.values,
                                    "cell_class": cell_class,
                                    "annotated": False}))

    # ---- transfection ---------------------------------------------------
    cols = {f: source_column(f, cname) for f in T["feats"]}
    miss = [s for s in cols.values() if s not in X.columns]
    if miss:
        print(f"{well}: SKIPPED transfection, missing {miss[:3]}")
        continue
    Ft = pd.DataFrame({f: X[s].values for f, s in cols.items()})
    Ft = Ft.replace([np.inf, -np.inf], np.nan).fillna(0)
    pt = T["forest"].predict(Ft[T["feats"]])
    tf = [T["classes"][int(p) - 1] for p in pt]

    d = pd.DataFrame({
        "well": well, "label": X.label.values, "transfection": tf,
        "annotated": False,
        "con_mean": X[f"Intensity_mean_intensity_{cname}"].values,
        "dapi": X["Intensity_mean_intensity_DAPI"].values,
        "area": X["Morphology_area"].values,
        "cell_class": cell_class,
        "condition": prow.condition,
        "experiment": prow.experiment,
    })
    d["qc_ok"] = ((d.dapi >= float(thr.dapi_min))
                  & (d.area >= float(thr.area_min))
                  & (d.cell_class == "interphase"))
    tf_rows.append(d)
    drift_pool.append(Ft.assign(well=well))

    live = d[d.qc_ok]
    n_pos = int((live.transfection == "transfected").sum())
    kept = d.cell_class.value_counts()
    summary.append(dict(
        well=well, experiment=prow.experiment, condition=prow.condition,
        n_obj=len(d),
        interphase=int(kept.get("interphase", 0)),
        excluded=int(kept.get("excluded", 0)),
        n_qc=len(live), n_pos=n_pos,
        pct=n_pos / max(len(live), 1) * 100))
    s = summary[-1]
    print(f"  {well} {prow.experiment:5s} {prow.condition:18s} {len(d):5d} objects  "
          f"interphase {s['interphase']:5d}  QC-passed {s['n_qc']:5d}  "
          f"transfected {n_pos:5d} = {s['pct']:5.1f}%", flush=True)

morph_all = pd.concat(morph_rows, ignore_index=True)
morph_all.to_csv(PROJECT / "data" / "classifier_calls.csv", index=False)
calls = pd.concat(tf_rows, ignore_index=True)

# ==========================================================================
# expression level: L1 within (experiment, condition), then terciles
# ==========================================================================
calls["grp"] = calls.experiment + " / " + calls.condition
qc_pos = calls[calls.qc_ok & (calls.transfection == "transfected")]
well_hi = qc_pos.groupby("well").con_mean.quantile(.99)
grp_of = calls[["well", "grp"]].drop_duplicates().set_index("well").grp
grp_hi = well_hi.groupby(grp_of).median()
s1 = pd.Series(grp_hi.reindex(grp_of[well_hi.index]).values / well_hi.values,
               index=well_hi.index)
calls["con_L1"] = calls.con_mean * calls.well.map(s1)
calls["level"] = "untransfected"

print("\nexpression terciles, cut on the L1-harmonised construct:")
for grp, g in qc_pos.assign(
        con_L1=qc_pos.con_mean * qc_pos.well.map(s1)).groupby("grp"):
    q1, q2 = g.con_L1.quantile([1 / 3, 2 / 3])
    sel = (calls.grp == grp) & (calls.transfection == "transfected")
    calls.loc[sel & (calls.con_L1 < q1), "level"] = "low"
    calls.loc[sel & (calls.con_L1 >= q1) & (calls.con_L1 < q2), "level"] = "medium"
    calls.loc[sel & (calls.con_L1 >= q2), "level"] = "high"
    print(f"  {grp:28s} low < {q1:8.1f} <= medium < {q2:8.1f} <= high")

calls[["well", "label", "transfection", "level", "annotated"]].to_csv(
    PROJECT / "data" / "transfection_calls.csv", index=False)
print(f"\nwrote data/classifier_calls.csv   ({len(morph_all)} objects)")
print(f"wrote data/transfection_calls.csv ({len(calls)} objects)")

# ==========================================================================
# FEATURE DRIFT — the part that decides whether any of the above is usable
# ==========================================================================
new = pd.concat(drift_pool, ignore_index=True)

# Compare against the FULL cell population of the training wells, not the
# annotated subset (which was deliberately balanced ~50% transfected).
# folder holding the Fractal project folders (OME-Zarr plates): <repo>/fractal unless FRACTAL_ROOT is set
FRACTAL_ROOT = os.environ.get("FRACTAL_ROOT", str(Path(__file__).resolve().parents[1] / "fractal"))
OLD_ZARR = (FRACTAL_ROOT + "/551_20260805_hela_nuclear_speckles/"
            "1795_20260805_hela_nuclear_speckles/"
            "AssayPlate_Greiner_CELLSTAR655090.zarr")
OLD_WELLS = sorted(T["train"].roi_id.unique())      # the GFP wells it saw
print(f"\nreading full populations of the training wells {OLD_WELLS} "
      f"for a population-matched comparison...")
old_pool = []
for w in OLD_WELLS:
    import anndata as ad
    a = ad.read_zarr(f"{OLD_ZARR}/{w[0]}/{w[1:]}/0/tables/nucleus_features")
    Xo = a.to_df().reset_index(drop=True)
    Xo.columns = [c.replace("nucleus_filtered_", "") for c in Xo.columns]
    cols = {f: source_column(f, "GFP") for f in T["feats"]}
    old_pool.append(pd.DataFrame({f: Xo[s].values for f, s in cols.items()}))
tr = pd.concat(old_pool, ignore_index=True).replace([np.inf, -np.inf], np.nan)

rows = []
for f in T["feats"]:
    if f not in tr.columns:
        continue
    a, b = tr[f].astype(float), new[f].astype(float)
    lo, hi = a.quantile(.01), a.quantile(.99)
    outside = float(((b < lo) | (b > hi)).mean())
    rows.append(dict(
        feature=f,
        kind=("intensity" if any(f.endswith("_" + s) for s in INTENSITY)
              else "morphology" if "area" in f else "texture"),
        train_p1=lo, train_med=a.median(), train_p99=hi,
        new_p1=b.quantile(.01), new_med=b.median(), new_p99=b.quantile(.99),
        median_shift=(b.median() / a.median() if a.median() else np.nan),
        frac_outside_train=outside))
D = pd.DataFrame(rows).sort_values("frac_outside_train", ascending=False)
D.to_csv(PROJECT / "data" / "feature_drift.csv", index=False)

print(f"\n{'='*78}\nFEATURE DRIFT — whole-cell populations, "
      f"20260805 training wells vs this plate\n{'='*78}")
print(f"  {'feature':44s}{'kind':11s}{'med ratio':>10s}{'% outside':>11s}")
for _, r in D.iterrows():
    flag = "  <<" if r.frac_outside_train > DRIFT_WARN else ""
    print(f"  {r.feature:44s}{r.kind:11s}{r.median_shift:10.2f}"
          f"{r.frac_outside_train*100:10.1f}%{flag}")

bad = D[D.frac_outside_train > DRIFT_WARN]
print(f"\n  {len(bad)} of {len(D)} features have >{DRIFT_WARN*100:.0f}% of this "
      f"plate's cells outside the range the forest was trained on")
by_kind = D.groupby("kind").frac_outside_train.median() * 100
print("  median % outside, by feature kind: "
      + "  ".join(f"{k} {v:.0f}%" for k, v in by_kind.items()))

print(f"\n{'='*78}\nPLAUSIBILITY\n{'='*78}")
S = pd.DataFrame(summary)
print(S.groupby(["experiment", "condition"]).agg(
    wells=("well", "count"), objects=("n_obj", "sum"),
    qc_passed=("n_qc", "sum"),
    pct_transfected=("pct", "median")).round(1).to_string())
print(f"\n  interphase kept: {S.interphase.sum() / S.n_obj.sum() * 100:.1f}% "
      f"of all objects ({S.interphase.sum()} / {S.n_obj.sum()})")
print(f"  % transfected ranges {S.pct.min():.1f}% ({S.loc[S.pct.idxmin(),'well']})"
      f" to {S.pct.max():.1f}% ({S.loc[S.pct.idxmax(),'well']})")
S.to_csv(PROJECT / "data" / "classifier_summary.csv", index=False)
print("\n  Next: check the calls on example cells.")
