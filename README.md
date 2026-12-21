# Vehicle Counting With SVD Background Modeling

Counts vehicles in fixed-camera traffic video. Every frame becomes one column of a matrix `A`. The road background is a rank-k projection of `A`, computed from the eigenvalues and eigenvectors of `AᵀA`. Pixels that differ from the background form vehicle blobs, a centroid tracker follows them, and a vehicle is counted once when its track crosses a horizontal line.

Code for the IF2123 Linear Algebra and Geometry paper (ITB, 2026).

## Setup

```bash
pip install -r requirements.txt
```

Download the CDnet 2014 dataset from http://changedetection.net (category `baseline`, video `highway`) and put it so that this path exists:

```
data/highway/input/in000001.jpg
data/highway/groundtruth/gt000001.png
data/highway/temporalROI.txt
```

Two more videos are optional: `nightVideos/fluidHighway` and `cameraJitter/traffic`, in `data/fluidHighway/` and `data/traffic/` with the same layout. Without them E8 is skipped.

## Run

```bash
python run_experiments.py --config config.json
```

This writes every table, figure and number to `results/` in about 20 seconds. `config.json` holds all parameters. They were chosen on frames 1 to 469 only and then frozen; frames 470 to 1700 are used for evaluation.

```bash
python -m pytest -q
```

## Layout

| Path | What it does |
|---|---|
| `src/svd_background.py` | Video matrix, SVD via `eigh(AᵀA)`, rank-k / mean / median backgrounds |
| `src/detection.py` | Difference mask, opening and closing, connected components |
| `src/tracking.py` | Greedy centroid tracker and line counter |
| `src/lanes.py` | Lane loops: one virtual loop per lane on the counting line |
| `src/evaluation.py` | Pixel precision/recall/F1 and count matching |
| `src/figures.py` | Plots and images for the paper |
| `data/manual_count*.csv` | Manual counts of the evaluation frames (frame, x), one per video |
| `label_slit_scan.py` | Click tool used to make the manual count |
| `results/` | All outputs of `run_experiments.py` |

## Results (evaluation frames 470 to 1700, 23 vehicles)

See `results/metrics_table.csv`. The rank-1 background reaches a pixel F1 of 0.860 and counts 17 of 23 vehicles with no false counts. All missed vehicles come from blobs that merge in dense traffic.

Same frozen settings, count TP/FP/FN (see `results/table_videos.tex`):

| Video | Vehicles | Tracker, SVD k=1 | Tracker, median | Lane loops |
|---|---|---|---|---|
| highway | 23 | 17/0/6 | 22/0/1 | 21/1/2 |
| fluidHighway (night, frames 400-881) | 21 | 17/1/4 | 18/1/3 | 18/7/3 |
| traffic (camera jitter) | 18 | 11/23/7 | 15/13/3 | 0/0/18 |

Camera jitter breaks the low-rank background: most false counts sit on the shaking guardrail.
