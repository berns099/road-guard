# RoadGuard: Depth-to-RGB Knowledge Distillation for Road Anomaly Segmentation

CSCI 566 · USC · Rana Shoaaib Mehmood, Behzad Rezvani, Bernard Yu, Yi Heng Joshua Wu,
Nokessa Soumahoro, Khushi Kumari, Serena Huang

We distill a depth-aware teacher (RGB + depth) into an RGB-only student for pixel-level road
anomaly segmentation, and test it on anomaly families held out of training (AnoVox / CARLA,
Towns 03, 04 and 06). See the [poster](docs/poster.png) and the reports in [`docs/`](docs).

## Repository layout

| Folder | What it holds |
|---|---|
| `docs/` | Poster and reports |
| `results/runs/` | The 12 final runs: 2 architectures × 3 held-out families × 2 seeds. Each file holds the teacher, baseline and student results and the full training config |
| `results/summary/` | Tables generated from the runs |
| `configs/` | The training settings of the final runs, copied from the config stored in each run file and commented |
| `analysis/aggregate_results.py` | Rebuilds every reported number from `results/runs/` |
| `data/` | Where the AnoVox data comes from (the data itself is not stored here) |
| `preliminary_studies/` | Earlier Town04 studies by individual members, with their findings |
| `src/` | Town04 data-preparation code (see `preliminary_studies/02_town04_data_prep`) |

## Reproduce the reported numbers (no GPU needed)

```bash
python analysis/aggregate_results.py
```

This reads the 12 files in `results/runs/` and writes the tables in `results/summary/`.

## Main results (macro scenario AP on the held-out family; mean of 3 families and 2 seeds)

| | Baseline (RGB) | Student (RGB + KD) | Teacher (RGB + depth) |
|---|---|---|---|
| U-Net | 0.532 | 0.547 | 0.566 |
| SegFormer-B0 | 0.591 | 0.613 | 0.614 |

## Not yet in this repository

The training and evaluation code of the final 3-town pipeline (the code that wrote
`results/runs/*.json`) and its split lists will be added separately.
