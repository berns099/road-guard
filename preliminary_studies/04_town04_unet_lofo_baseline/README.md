# Town04 U-Net LOFO baseline

- **Author:** Nokessa Soumahoro · **Date:** Nov 2026
- **Question:** Can a small U-Net trained from scratch learn the task when a whole anomaly family is held out?
- **Method:** Small U-Net (GroupNorm), full resolution, Adam, batch size 2, animal family held out.
  Trains only on `lofo_split=train`, selects the checkpoint on validation AP, never looks at test.
- **Finding:** Established the leave-one-family-out protocol and checkpoint selection on validation AP,
  both used in the final study. Fill in: the validation AP reached.
- **Status:** Superseded by the 3-town U-Net runs in the final study.

| File | What it is |
|---|---|
| `RoadGuard_RGB_Baseline_Full_LOFO.ipynb` | Training notebook (Colab) |
