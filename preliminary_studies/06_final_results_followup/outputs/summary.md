# Follow-up checks on the final results

## Q1. Does validation predict performance on the unseen family?

Within each architecture and held-out family (6 models sharing the same validation and test sets):

| Architecture | Held out | Spearman ρ (val vs. test) | Pairs ranked the same |
|---|---|---|---|
| unet | special | +0.77 | 12/15 |
| unet | home | +0.37 | 10/15 |
| unet | animal | +0.20 | 9/15 |
| segformer | special | -0.37 | 7/15 |
| segformer | home | +0.66 | 11/15 |
| segformer | animal | +0.43 | 9/15 |

- Mean ρ: **+0.34**; pairs ranked the same on validation and test: **58/90 (64%)**, where 50% would be chance.
- Validation-selected vs. last checkpoint on test: selected better in **17**, worse in **12**, identical (selection chose the last epoch) in 7 of 36 models; mean difference **-0.0009**.

## Q2. Does the student's gain follow the teacher's depth advantage?

- Across 12 runs, teacher lead (T−B) vs. student gain (S−B): Spearman ρ = **+0.17** (p = 0.60), Pearson r = +0.29.
- Within architecture: U-Net ρ = +0.31, SegFormer-B0 ρ = +0.31.
- The student beat its own teacher in **5 of 12** runs.
- Run where the teacher did not beat the baseline: unet home seed 43 (T−B -0.049, S−B +0.008)

With 12 runs and 2 seeds, these correlations are imprecise; read them as weak evidence.
