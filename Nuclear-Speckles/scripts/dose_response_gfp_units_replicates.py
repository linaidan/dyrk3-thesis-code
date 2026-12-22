"""Dose response with the REPLICATES kept apart: line + replicate spread.

Run:  conda activate imaging-analysis
      python scripts/dose_response_gfp_units_replicates.py

Writes  figures/son_dose_response_gfp_units_replicates.png
        figures/psr_dose_response_gfp_units_replicates.png
        data/dose_response_gfp_units_replicates.csv

        thesis copies -> images/plots/speckle-dose-response-run2.png
                         images/plots/psr-dose-response-run2.png

The maths lives in dose_response_core.py, which several other scripts on this
plate share, so none of them can drift apart from this figure again. A
bandless twin of this figure used to exist;
it has been removed, because where there are replicates the band is the error
bar and a line without it invites a reading of gaps that did not reproduce.

What this answers that a pooled median cannot
----------------------------------------------
A pooled line answers "where does the average cell sit", and its wiggles are
cell-sampling noise. It cannot tell you whether a difference would come back if
you repeated the transfection, because it never lets the replicates disagree.

Here each replicate is binned SEPARATELY on shared bin edges, and then:

    line  = median ACROSS replicates of their per-bin medians
    band  = full range (min..max) across replicates in that bin

so the band is the observed disagreement between replicate transfections at
that expression level. A conclusion is only as good as the gap between two
bands.

Why min..max and not SD or SEM
-------------------------------
n = 3 for the constructs. An SD from 3 numbers is itself so noisy it is close
to meaningless, and an SEM additionally assumes normality and shrinks the band
by sqrt(3) -- which would make everything look reproducible whether it is or
not. min..max makes no assumption and cannot flatter the data: it is simply
every replicate you have. Switch with BAND in the core module.

What counts as a replicate
--------------------------
The WELL. Replicates are stacked vertically on both plates -- CD is
B09/C09/D09, one well per row -- so for every construct condition a well IS a
replicate and this is n = 3, exactly as the plate_map replicate column says.

It differs from the plate map only for the GFP CONTROL, which occupies more
wells than the constructs: 9 in run 1 (E/F/G x 03/04/05) and 6 in run 2
(E/F/G x 09/10). All are counted, so the control is n = 9 and n = 6.

The uneven n is worth being explicit about, because BAND = min..max GROWS with
n: drawing more replicates can only widen a min..max band, never narrow it. So
the control's band is, if anything, CONSERVATIVELY WIDE relative to the
constructs'. That is the safe direction -- a wider control band makes a
construct effect harder to claim, not easier -- but the control's band width
should not be read as "the control is the least reproducible condition". Use
BAND = "sd" for a width that does not depend on n.

A row is NOT one transfection, and nothing here should be read as saying so:
run 1's row B holds B02 CD, B03 FL, B04 dCT and B05 KD, four separate
transfections that merely share a row. REPLICATE_BY = "row" groups by row
letter; "map" uses the plate_map replicate column verbatim.

Bins are shared, not per replicate
-----------------------------------
Bin edges come from the pooled cells of that condition, and every replicate is
cut with those SAME edges. Otherwise replicate 1's bin 5 and replicate 2's bin
5 would sit at different expression levels and the band would be measuring
their difference in expression instead of their difference in readout.

A bin is drawn only if at least MIN_REPS replicates each contribute MIN_CELLS
cells -- so the curve ends when it stops being a comparison.

Slopes are also per replicate
-----------------------------
The legend gives the median slope per decade across replicates with the range
in brackets. A slope whose bracket spans zero did not reproduce, whatever the
pooled p value says.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dose_response_core import run_all_per_run                # noqa: E402

# Draws the two-run overlay AND one panel per run on the overlay's y range.
# The per-run panels are what the supplementary figure needs: run 1 in the
# same style, with the same bands, as run 2.
run_all_per_run(bands=True)
