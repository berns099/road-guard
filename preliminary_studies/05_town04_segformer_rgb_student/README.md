# Town04 SegFormer-B0 RGB student (class-imbalance remedy)

- **Author:** Khushi Kumari · **Date:** Oct 2026
- **Question:** Can training changes fix the "predicts no anomaly everywhere" collapse of the early baseline
  (see `03_town04_segformer_baseline_eval`)?
- **Method:** RGB-only SegFormer-B0 student (distillation switched off, `MODE = no_kd`), initialized from
  ADE20K weights, 10 epochs, focal loss (α = 0.75) + Dice computed only on frames that contain anomaly
  pixels, oversampling of anomaly frames, checkpoint selected by validation AP. Two runs:
  - `student_b0_no_kd`: Town04 scenario-level split
  - `student_b0_no_kd_lofo_special`: Town04, special family held out
- **Findings:**
  - Avoided the background-only collapse: validation AP 0.197 vs. 0.170 for the early baseline.
  - Clear gain on medium-sized objects (100–999 px): test AP 0.148 vs. 0.030; overall test AP similar
    to the baseline (0.057 vs. 0.061).
  - Overall AP stayed flat because 99.8% of test anomaly pixels came from a single scenario (its mask was
    checked visually and is correct), and neither model detected large objects; the student responded
    mainly to object boundaries.
- **What it led to:** focal + Dice on anomaly frames only, anomaly oversampling and checkpoint
  selection on validation AP are all part of the final recipe (report §3.3, §4.2).
- **Status:** Superseded by the final 3-town teacher → baseline → student runs.

| File | What it is |
|---|---|
| `*/config.json` | Exact training settings |
| `*/history.csv` | Per-epoch training loss, validation loss and validation AP |
| `*/summary.json`, `*/by_*.csv`, `*/per_frame.csv` | Test evaluation outputs (overall, by family, by object size, per frame) |
| `*/overlays/` | Example predictions |

**Missing:** the training notebook itself. Khushi, please add it here.
Checkpoints (`best_model.pt`, 15 MB each) are kept on Google Drive, not in git.
