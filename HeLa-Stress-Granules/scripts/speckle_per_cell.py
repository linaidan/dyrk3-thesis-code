"""Per-cell table of the nuclear-speckle wells (columns 09/10): speckle and pSR readouts.

Run:  conda activate imaging-analysis
      python scripts/speckle_per_cell.py

Writes  data/speckle_cells.csv   one row per nucleus that passed QC

`psr` still contains the camera background (about 110 counts).
"""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config                                                    # noqa: E402

DATA = config.PROJECT / "data"
morph = pd.read_csv(DATA / "classifier_calls.csv")
transfection = pd.read_csv(DATA / "transfection_calls.csv")
thresholds = config.thresholds()

frames = []
for w in config.wells("SON"):
    d = config.cell_table(w, thresholds, morph, transfection, with_psr=True)
    frames.append(d)
    print(f"  {w}  {d.condition.iloc[0]:18s} {len(d):5d} cells   "
          f"transfected {int(d.pos.sum()):4d}", flush=True)
pd.concat(frames, ignore_index=True).to_csv(DATA / "speckle_cells.csv", index=False)
print("wrote data/speckle_cells.csv")
