# Beneath the Canopy

Searching public Amazon lidar for pre-Columbian earthworks with an off-the-shelf vision model on one Mac. This page is the technical record: the data, the methods, the measured results and the limits. The narrative version is in [STORY.md](STORY.md).

![Canopy, bare ground, local relief over a known earthwork](images/site1_reveal.png)

## Summary

1. A bare-earth terrain pipeline built from public NASA lidar clearly shows a published geometric earthwork (a square enclosure with a causeway) under closed forest.
2. A frozen DINOv2 image model plus a logistic regression, trained on 5 published earthworks, ranks a held-out site above 91.7 to 100% of empty forest patches for 4 of 5 sites when the whole place it belongs to is hidden. The fifth site ranks at 39%.
3. A scan of 49.3 km² of new ground (73 usable tiles in Acre, Rondônia, Pará and Mato Grosso) produced no convincing new earthwork. The two most interesting candidates are real, repeatable ground features (seen in 4 independent flights), but they sit in cleared farmland and are most likely modern.
4. Ground return density decides whether these features are visible at all. Over the same RIB survey area in Acre, the 2014 flight recorded a median of 0.72 ground returns per m², against 0.16 for the 2018 flight.

Every number on this page is produced by [code/metrics.py](code/metrics.py) and stored in [metrics.json](metrics.json).

## Data

| What | Source |
|---|---|
| Airborne lidar point clouds (LAZ, 1 km tiles) | dos-Santos et al., *LiDAR Surveys over Selected Forest Research Sites, Brazilian Amazon, 2008–2018*, ORNL DAAC dataset 1644, doi:10.3334/ORNLDAAC/1644. Free NASA Earthdata login required. |
| Known earthwork locations (961 records, 24 of them precise lidar detections) | Peripato et al. 2023, *More than 10,000 pre-Columbian earthworks are still hidden throughout Amazonia*, Science 382, 103–109, doi:10.1126/science.ade2541. Data: Zenodo record 10214943 / GitHub Vperipato/ade2541, file `Database/Earthworks.rds`. |
| Image model | DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m` via timm), Meta AI, frozen, run on CPU. |

Only the 24 records labelled `TREES/INPE` are precise enough to train on. The rest carry coordinates rounded to arc-minutes (about 1.8 km) and were used only to keep known sites out of the negatives and out of the candidate list.

## Methods

**Terrain.** Points classified as ground (ASPRS class 2) are averaged into a 2 m grid. Gaps are filled from the nearest cell, and cells farther than 3 closing steps from real data are masked as no coverage. From that surface: local relief at two scales (surface minus its 17 px and 31 px moving mean, i.e. about 34 m and 62 m), sky-view factor (16 directions, 10 m radius) and positive/negative openness. Code: [code/terrain_stack.py](code/terrain_stack.py).

**Patches.** Each tile is cut into 160 × 160 px windows (320 m) on a 64 px (128 m) step. Windows with less than 85% real coverage are dropped. Each window becomes a 3-channel image (34 m relief, 62 m relief, sky-view factor), each channel stretched between its 5th and 95th percentile per tile.

**Model.** Windows are resized to 224 px and embedded with frozen DINOv2 (384-dim, L2-normalised). A logistic regression (C = 1, balanced class weights) separates:
- positives: windows centred on the 5 precise known sites that fall inside covered training tiles, with ±24 m shifts and all 8 rotations/reflections (192 windows);
- negatives: every training window more than 600 m from any of the 961 known records (432 windows), plus 240 hard negatives (the 30 top false positives of a first round, mostly streams and a road, × 8 orientations).

Code: [code/detect2.py](code/detect2.py).

**Evaluation.** Two hold-out tests, scored as the share of negative windows that rank below the held-out site (median over its augmented windows):
- leave one site out;
- leave one place out, where sites within 5 km of each other count as one place. This is the fair test, because sites in the same place look alike and share terrain.

**Candidate check.** For a candidate, every lidar tile in the collection that covers the same point (any year) is downloaded and processed the same way, together with canopy height (highest return minus ground). A feature present in independent flights is a real ground feature. Canopy height over it shows whether it lies under forest or in cleared land. Code: [code/verify.py](code/verify.py).

## Results

### Training area

44 tiles from the RIB 2014, BON 2013 and HUM 2013 surveys in Acre (survey codes from the NASA dataset), 20.6 km² of usable coverage. The 5 usable known sites fall in 2 places: 3 in the BON survey (167 to 902 m apart) and 2 in the RIB survey (1,626 m apart). The places are about 31 km apart.

Canopy over the RIB square: 95th percentile height 31.4 m above ground.

### Ground return density decides visibility

Same 440 m square around the known enclosure, processed identically (2 m mean ground, 62 m local relief). The 2018 side is a mosaic of the 4 tiles from that year that cover the spot. Median ground returns: 0.72 per m² in 2014 tiles against 0.16 in 2018 tiles.

![2014 vs 2018, same processing](images/12_2014_vs_2018_fair.png)

### Hold-out tests

![Leave one site out](images/06_holdout_test.png)

![Leave one place out](images/07_place_holdout_test.png)

| Site | Place | Leave one site out | Leave one place out |
|---|---|---|---|
| A | BON | 100.0% | 91.7% |
| B | BON | 100.0% | 97.9% |
| C | BON | 99.4% | 93.2% |
| D (the square) | RIB | 100.0% | 100.0% |
| E | RIB | 37.2% | 39.3% |

The site-level numbers are inflated by neighbouring sites in training. The place-level numbers are the honest estimate. At 91.7 to 97.9%, roughly 2 to 8 of every 100 empty forest patches still outrank a real earthwork, so the model is a ranking aid for a human, not a detector.

### New ground

101 tiles were requested from 7 flights (ANT, Floresta Estadual do Antimary, and TAL in Acre; JAM A02 and A03 in Rondônia; TAP A02 and A03 in Pará; FNA in Mato Grosso), all at least 5 km from any known record. 73 had usable coverage: 49.3 km² and 1,559 patches. Top 30 by score:

![Top 30 new-ground candidates](images/09_new_ground_top30.jpg)

Visual review of all 30: straight roads and field boundaries (most of the Mato Grosso picks), crop rows, streams and gullies, and round depressions. None shows the closed ditch geometry of the known sites under forest.

Candidates 1 and 8 (both in the TAP A02 survey, Pará) were checked against every flight over the same spot:

![Candidate 1 in four flights](images/10_verify_candidate1.png)

![Candidate 8 in four flights](images/11_verify_candidate8.png)

| Candidate | Flights showing it | Median canopy over it |
|---|---|---|
| 1 | 2012, 2013, 2016, 2018 | 0.5 to 1.3 m |
| 8 | 2012, 2013, 2016, 2018 | 2.2 to 9.5 m |

Both are persistent ground features, so they are not processing noise. Both lie in cleared or regrowing land next to straight field edges and round hollows that look like dug ponds, so a modern origin is the most likely explanation. They stay unresolved, not discoveries.

## Limitations

1. Five training sites in two places is a very small sample. The hold-out numbers have wide uncertainty and should not be read as a general accuracy.
2. The negatives assume no unknown earthworks in the training tiles. Any that exist would be taught as "not an earthwork".
3. Ground return density varies between flights by a factor of 4 or more and strongly limits what can be seen. Tiles with sparse ground returns can hide real features.
4. The model was never trained on archaeology. It measures visual similarity to 5 examples.
5. Lidar shape alone cannot date a feature or prove it is human-made. That needs fieldwork, excavation and dating by specialists.
6. Exact coordinates are kept out of this repository on purpose, to avoid exposing unprotected sites.

## Reproduce

```
python3.12 -m venv .venv && .venv/bin/pip install rasterio "laspy[lazrs]" pyreadr pyproj numpy scipy pandas matplotlib pillow torch timm scikit-learn
# Earthdata login in ~/.netrc (machine urs.earthdata.nasa.gov)
RES=2 AGG=mean TAG=_2m python code/run_test.py <tile.laz ...>    # download + terrain
python code/detect.py     # round 1, produces the hard negatives
python code/detect2.py    # round 2 with hold-out tests and new-ground ranking
python code/verify.py 1 8 # multi-flight check of candidates
python code/compare.py    # 2014 vs 2018 side by side
python code/metrics.py    # every number on this page
```

Software used: Python 3.12.12, torch 2.15.0, timm 1.0.32, scikit-learn 1.10.0, laspy 2.7.0, rasterio 1.5.2.

## Related work

Pärssinen et al. 2026, *Over 20,000 precolonial earthworks in the Southwest Amazonia*, Nature, doi:10.1038/s41586-026-10835-7. That survey covered 4,497 km² with lidar and recorded 432 earthworks, 396 of them previously undocumented. The authors estimate 24,000 to 30,000 earthworks for the roughly 183,000 km² Aquiry region (an extrapolation, not a count).

## License

Code: MIT. Text and images: CC BY 4.0, credit Matt Macosko. See [LICENSE](LICENSE).
