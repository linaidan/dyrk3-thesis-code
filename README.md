# DYRK3 imaging analysis

Image-analysis pipeline for high-content fluorescence microscopy of HeLa cells expressing DYRK3 constructs. It
measures nuclear speckles and stress granules in single cells.

This repository holds the imaging part of the analysis of my master's project (Department of Molecular Life
Sciences, University of Zurich, 2026). It is not the complete analysis: the other experiments, the final figures
and the data are not included.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | Fractal server (not in this repository) | Converts the images to OME-Zarr and segments nuclei, cells, speckles and granules |
| 2 | `zero_tiny_nucleus_labels.py` | Removes tiny label fragments from the nucleus masks |
| 3 | `apply_classifiers.py` | Morphology QC and transfection calls, with random forests trained on hand-annotated cells |
| 4 | `granule_per_cell.py`, `speckle_per_cell.py` | One table row per cell: intensities, granule and speckle readouts |
| 5 | `relative_threshold_granules.py` | Segments granules again with a threshold relative to each cell's own mean, so uneven staining has less effect |
| 6 | `granule_colocalisation.py`, `speckle_colocalisation.py` | Construct intensity in each granule or speckle against its local surroundings |
| 7 | `psr_recover_raw.py` | Measures the phospho-SR signal on the raw images: field alignment, flat-field and background correction |
| 8 | `dose_response_gfp_units*.py`, `cv_dose_response.py` | Readouts against construct expression, normalized within each well and to the GFP control, with the spread between wells |

`crop-pipeline/` finds hand-picked napari views in the full-resolution images, cuts them out and shows them with one
shared contrast per channel (see its README).

## Layout

| Folder | Contents |
|---|---|
| `Nuclear-Speckles/` | Two nuclear-speckle plates (SON and phospho-SR staining) |
| `DYRK-Truncations/` | Plate with nuclear-speckle and stress-granule (G3BP1) wells |
| `HeLa-Stress-Granules/` | Stress-granule plate with additional nuclear-speckle wells |
| `shared/` | Code used by more than one plate |
| `crop-pipeline/` | Example image crops |
| `env/` | Package versions |

Each plate folder has a `scripts/config.py` with its paths, channel map and the function that builds the per-cell
table. Not every plate needs every step. In the code, plates are identified by acquisition date (`20260819` is the
plate of 2026-08-19).

## Running

```
git clone https://github.com/linaidan/dyrk3-thesis-code.git
cd dyrk3-thesis-code
conda env create -f env/imaging.yml
conda activate imaging-analysis
python HeLa-Stress-Granules/scripts/granule_per_cell.py
```

The scripts need the image plates and each plate's `data/` folder (plate map, QC thresholds, classifier calls), which
are not included. `FRACTAL_ROOT` sets the folder with the OME-Zarr plates (default `<repo>/fractal`) and `RAW_ROOT`
the raw acquisitions (default `<repo>/raw`). Plots go to each plate's `figures/` folder and to `output/`. Run
`DYRK-Truncations/scripts/dose_response_gfp_units.py` before the `Nuclear-Speckles` one, which uses its axis range.

## Development note

The code was written with AI coding assistance (Claude, Anthropic). The analysis choices are the
author's.

## Citation

See `CITATION.cff`.

## License

MIT (see `LICENSE`).
