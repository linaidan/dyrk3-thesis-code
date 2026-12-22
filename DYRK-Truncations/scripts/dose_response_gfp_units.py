"""Dose-response of SON CV and pSR against construct expression,
20260829 plate only.

Run:  conda activate imaging-analysis
      python scripts/dose_response_gfp_units.py

Writes  figures/son_dose_response_gfp_units_replicates.png   lines + bands
        figures/psr_dose_response_gfp_units_replicates.png
        data/dose_response_gfp_units_replicates.csv          per-well slopes
        thesis copies -> images/plots/speckle-dose-response-run3.png
                         images/plots/psr-dose-response-run3.png

There used to be a bandless twin (*_median.png, run_all(bands=False)). It is
gone, deliberately: where there are replicates the band is not decoration, it
is the error bar, and a line drawn without it invites a reading of gaps that
did not reproduce. The lines were identical in both variants anyway -- the
core computes them once -- so nothing is lost but the temptation.

x = construct expression in GFP-control units (1 = median transfected
GFP-control cell of this plate), y = readout divided by the untransfected
cells of the same well. See the core module for the binning rules.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dose_response_core import run_all                        # noqa: E402

run_all(bands=True, suffix="replicates")
