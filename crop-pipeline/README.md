# crop-pipeline

Napari screenshots → located in the raw zarr → 16-bit crops → shared contrast → crop blocks.
One set of scripts for every imaging plate; each plate keeps its own data in
`<plate>/data/crops/`.

## Per plate

```
<plate>/data/crops/
  crops.toml           zarr, match stain, field size, blocks, zoom
  screenshots/<well>/  DROP NAPARI SCREENSHOTS HERE — any file name
  inventory.csv        1  scan.py
  matches.csv          2  match.py   where each screenshot sits in the well
  fields.csv           2  match.py   one row per field of view (<well>-<n>)
  review/<well>.png    2b review.py  screenshot vs raw, to check the match
  raw/                 3  export.py  16-bit TIFFs + labels + manifest + cells
  display.json         4  contrast.py / napari_view.py
  selection.csv        5  figure.py  which field per row — edit to swap
  figures/             5  figure.py  crops-<block>.png (+ -candidates.png)
```

Each plate has one screenshot folder per imaged well in the plate map.

## Taking screenshots

- Put each screenshot in its well's folder. Condition and treatment come from the plate map.
- Take every channel of a view without panning or zooming in between.
- **Also take a merge, or at least the G3BP1/SON channel, of every view.** That
  channel is what gets located in the zarr. A construct-only screenshot is
  tied to its field by comparing it pixel for pixel with the other screenshots of the same view.
- Contrast, zoom and colormap in napari don't matter: the figure is cut from raw data.

## Running

```
conda activate imaging-analysis
cd crop-pipeline
python scan.py HeLa-Stress-Granules
python match.py HeLa-Stress-Granules       # ~1 min per new view, ~3 s per extra channel of it
python review.py HeLa-Stress-Granules      # look at data/crops/review/
python export.py HeLa-Stress-Granules      # 80 x 64 um per field by default
python contrast.py HeLa-Stress-Granules    # or: python napari_view.py HeLa-Stress-Granules --arm G3BP1
python figure.py HeLa-Stress-Granules --candidates
```

Rules: one linear contrast window per channel per
arm, pooled over all treatments; gamma 1; any per-field override, gamma or zoom is
printed as a warning for the legend; channels named by role (`construct`, `SON`,
`G3BP1`, `pSR`, `DAPI`), so a mCherry-tagged construct in channel 1 is still `construct`.
