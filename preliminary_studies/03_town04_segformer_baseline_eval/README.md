# Town04 SegFormer-B0 baseline evaluation

- **Author:** Bernard Yu · **Date:** Oct 2026
- **Question:** How well does an RGB-only SegFormer-B0 find anomalies on Town04 (scenario-level split)?
- **Method:** Evaluate the trained baseline on the test split; pick the threshold on validation; report
  pixel AP, AUROC, FPR95, IoU/F1, plus breakdowns by object size and anomaly family and false alarms on normal scenes.
- **Finding:**

  | Metric | Validation | Test | Random guess (test) |
  |---|---|---|---|
  | Pixel AP | 0.170 | 0.061 | 0.049 |
  | Pixel AUROC | 0.680 | 0.556 | 0.500 |

  The model predicted "no anomaly" almost everywhere. Because 86% of validation frames have no anomaly,
  an empty prediction already gets a low validation loss, so checkpoint selection by loss picked a useless model.
- **Suggested next steps, and what happened to them:**
  | Suggestion | In the final recipe? |
  |---|---|
  | Switch to focal loss | Yes: focal + Dice |
  | Oversample anomaly frames | Yes: 70% of draws are anomaly frames |
  | Select the checkpoint on a better metric than loss | Yes: smoothed validation macro AP |
  | Compute Dice only on frames with an anomaly | Not recorded |
- **Status:** Superseded (Town04 only, normal scenes included, checkpoint chosen on validation loss).

| File | What it is |
|---|---|
| `Road_Guard_Baseline_Eval.ipynb` | Evaluation notebook (Colab) |
| `Eval_Findings.docx` | Write-up of the results above |
| `outputs/` | `summary.json`, per-frame / per-family / per-size CSVs, example overlays (good, missed, tiny, false alarm) |
