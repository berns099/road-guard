# Preliminary studies

These preliminary studies, run on AnoVox **Town04**, shaped the final pipeline. The depth decoder,
the switch to focal loss and anomaly oversampling, checkpoint selection on validation AP, and the
decision to expand to three towns all came from this work. Their numbers are **not** part of the
reported results, which are in [`../results/`](../results) (see also the poster and report in
[`../docs/`](../docs)).

Notebooks are kept as they were run (Google Colab, with Google Drive paths). They document the
work; they are not needed to reproduce the reported results.

| Folder | Author | Date | Question | Finding / what it led to |
|---|---|---|---|---|
| [01_depth_decoding](01_depth_decoding) | Nokessa Soumahoro | Oct 2026 | How do we turn AnoVox depth PNGs into meters, correctly? | Verified CARLA/AnoVox depth decoder and a validation pipeline for the Town04 archive. Provided the depth functions for the RGB + depth teacher. |
| [02_town04_data_prep](02_town04_data_prep) | Behzad Rezvani | Oct 2026 | Build a clean, validated Town04 dataset and splits | Masks, manifests and scenario-level splits for 11,200 frames (56 scenarios); 26 anomaly scenarios sorted into animal / home / special; the first LOFO manifests. |
| [03_town04_segformer_baseline_eval](03_town04_segformer_baseline_eval) | Bernard Yu | Oct 2026 | How good is an RGB SegFormer-B0 baseline on Town04? | Test pixel AP 0.061 (random = 0.049): the baseline had collapsed to predicting background. Pointed to focal loss, oversampling and better checkpoint selection. |
| [04_town04_unet_lofo_baseline](04_town04_unet_lofo_baseline) | Nokessa Soumahoro | Nov 2026 | Can a small U-Net trained from scratch work under leave-one-family-out? | First U-Net LOFO run (animal held out) with checkpoint selection on validation AP. |
| [05_town04_segformer_rgb_student](05_town04_segformer_rgb_student) | Khushi Kumari | Oct 2026 | Can training changes fix the baseline collapse? | Focal + Dice on anomaly frames, oversampling and AP-based selection avoided the collapse (val AP 0.197 vs. 0.170) and improved medium-sized objects (AP 0.148 vs. 0.030). |
| [06_final_results_followup](06_final_results_followup) | Yi Heng Joshua Wu | Dec 2026 | Does validation predict the unseen family? Does the student's gain follow the teacher's depth advantage? | Validation ranks models the same as test only 64% of the time; student gain is only weakly related to teacher lead (ρ = 0.17). Adds two limitations and a future-work control. |
| [07_town04_family_composition](07_town04_family_composition) | Yi Heng Joshua Wu | Dec 2026 | What makes the special family hard, besides the split? | Special is a catch-all (13 object types in 14 scenarios) with much larger objects (median 282 px vs. 12 px for home). The preliminary special-held-out model missed 7 of 13 special objects, 77% of special frames. Lays out three confounded explanations for H3 (split, object variety, object scale) and flags 2 possible data artifacts. |


Authors, dates and findings follow the final report's contribution statement and each study's
output files. Each author: please check your own row and folder README.

Not included (too large for git, kept on Google Drive): model checkpoints (`best_model.pt`) and
the raw/preprocessed AnoVox archives.
