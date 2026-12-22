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
lowercase with hyphens. The names carry "-run3" because this is the third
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
    "granule_number_size.png":
        ("sg-granule-number-size-run3.png", "plot"),
    "granule_transfection_bins.png":
        ("sg-transfection-bins-run3.png", "plot"),
    "g3bp1_explore.png":
        ("g3bp1-dose-response-run3.png", "plot"),
    "speckle_number_size.png":
        ("speckle-number-size-run3.png", "plot"),
    # the *_replicates twin, NOT the *_median one. Both draw identical lines
    # (dose_response_core computes them once); the only difference is the
    # min-max replicate band, which is the whole point of the figure -- a
    # difference smaller than the band did not reproduce. The bandless
    # version exists to be read at a glance, not to be published.
    "son_dose_response_gfp_units_replicates.png":
        ("speckle-dose-response-run3.png", "plot"),
    "psr_dose_response_gfp_units_replicates.png":
        ("psr-dose-response-run3.png", "plot"),
    "son_fraction_diffuse_bars.png":
        ("speckle-fraction-diffuse-run3.png", "plot"),
    "psr_fraction_elevated_bars.png":
        ("psr-fraction-elevated-run3.png", "plot"),
    # son_vs_transfection_scatter.png is deliberately NOT here. That script
    # takes --runs old|new and writes BOTH to the same filename, so an
    # automatic copy would label whichever ran last as run 3. Give it a
    # per-run output name first, then add it.
    "cross_experiment_agreement.png":
        ("cross-experiment-agreement.png", "plot"),
    # the run-3 partner of 20261008's sg-cv-dose-response.png; those two
    # plates are the only ones with a stress-granule arm
    "cv_dose_response.png":
        ("sg-cv-dose-response-run3.png", "plot"),
}


def save(fig, out, project=True, thesis=True, thesis_dpi=300,
         thesis_bbox="tight", **kw):
    """Project copy with `kw` as before; thesis copy at `thesis_dpi` if in FINAL."""
    return save_by_table(fig, out, FINAL, project=project, thesis=thesis,
                         thesis_dpi=thesis_dpi, thesis_bbox=thesis_bbox, **kw)
