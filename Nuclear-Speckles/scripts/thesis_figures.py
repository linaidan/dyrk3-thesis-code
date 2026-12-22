"""Save a figure to this project AND, if it is final, into the thesis tree.

Use:  import thesis_figures as tf
      tf.save(fig, out, dpi=125, bbox_inches="tight")

instead of fig.savefig(...). The kwargs are the ones the project copy has
always used; the thesis copy always goes out at 300 dpi with
bbox_inches="tight" regardless.

Which figures get copied
------------------------
Only the ones named in FINAL below. Everything else -- classifier checks,
plate overviews, per-well crops, segmentation sweeps -- is a QC or
intermediate plot and stays in this project. To promote or demote a figure,
add or remove one line here; no script needs editing.

The thesis name is fixed and must stay fixed
--------------------------------------------
The thesis places images into the text by filename, so a re-run has to overwrite
the previous copy rather than pile up versions. No dates, no version numbers,
lowercase with hyphens. The names carry "-run2" because this is the second
plate of four and the same readouts exist on the others; all four projects
write into ONE pair of folders, so a name without the run would collide.

The saving itself (legend strip, 300 dpi copy) lives in
shared/thesis_output.py, shared with the other plates.
"""

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "shared"))
from thesis_output import keep, save_by_table  # noqa: E402,F401  (keep: used as tf.keep)

# this project's figure filename -> (fixed thesis filename, which folder)
FINAL = {
    "psr_log2fc_violins.png":
        ("psr-log2fc-violins-run2.png", "plot"),
    # One panel per run, both built by this plate's dose_response_core, which
    # bins run 1 well by well and so can give it a replicate band. 20260805's
    # own script cannot: it pools all cells of a condition, so it has no
    # between-well spread to draw. These two therefore own the run-1 and
    # run-2 thesis names, and 20260805's FINAL no longer maps them.
    "son_dose_response_gfp_units_20260805.png":
        ("speckle-dose-response-run1.png", "plot"),
    "psr_dose_response_gfp_units_20260805.png":
        ("psr-dose-response-run1.png", "plot"),
    "son_dose_response_gfp_units_20260819.png":
        ("speckle-dose-response-run2.png", "plot"),
    "psr_dose_response_gfp_units_20260819.png":
        ("psr-dose-response-run2.png", "plot"),
    # The two-run overlay (*_replicates.png) stays a PROJECT figure. It is the
    # better view of the two runs together, but it is not what the thesis
    # figures ask for, and it must not own a run-numbered name -- it holds
    # both runs.
    "son_fraction_diffuse_bars.png":
        ("speckle-fraction-diffuse-run2.png", "plot"),
    "psr_fraction_elevated_bars.png":
        ("psr-fraction-elevated-run2.png", "plot"),
    "son_per_well_scatter_both.png":
        ("speckle-per-well-run2.png", "plot"),
    "psr_per_well_scatter_both.png":
        ("psr-per-well-run2.png", "plot"),
    "cd_psr_downturn.png":
        ("cd-psr-downturn-run2.png", "plot"),
    "son_diffuse_threshold_explained.png":
        ("speckle-diffuse-threshold-explained.png", "plot"),
    "speckle_counts_explore.png":
        ("speckle-counts-run2.png", "plot"),
    "normalization_overview.png":
        ("normalisation-overview.png", "illustration"),
    "son_construct_crops.png":
        ("speckle-construct-crops-run2.png", "illustration"),
    "psr_construct_crops.png":
        ("psr-construct-crops-run2.png", "illustration"),
}


def save(fig, out, project=True, thesis=True, thesis_dpi=300,
         thesis_bbox="tight", **kw):
    """Project copy with `kw` as before; thesis copy at `thesis_dpi` if in FINAL."""
    return save_by_table(fig, out, FINAL, project=project, thesis=thesis,
                         thesis_dpi=thesis_dpi, thesis_bbox=thesis_bbox, **kw)
