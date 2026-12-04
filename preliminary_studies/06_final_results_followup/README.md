# Follow-up checks on the final results

> **Unlike folders 01–05**, this is not earlier Town04 work: it analyzes the **final** 3-town
> results in [`../../results/runs/`](../../results/runs). It needs no GPU and no data.

- **Author:** Yi Heng Joshua Wu · **Date:** Dec 2026
- **Run:** `python preliminary_studies/06_final_results_followup/analysis.py`
- **Questions:**
  1. Does validation performance predict performance on the unseen (test) family? Every checkpoint
     in the study was selected on validation, so this matters for all reported results.
  2. Does the student's gain follow the teacher's depth advantage? If distillation transfers what depth
     teaches, the student should gain most where depth helped the teacher most.
- **Method:** Q1 compares the ranking of models by validation score with their ranking by test score
  (explained step by step below), and compares each model's validation-selected checkpoint with its last
  checkpoint on test. Q2 compares the ranking of the 12 runs by teacher lead (T−B) with their ranking by
  student gain (S−B), both taken from the final report's Table 2. All on macro scenario AP.
- **Findings:**
  1. Validation is only a weak guide to the unseen family. Validation and test put 58 of 90 model pairs in
     the same order (64%; chance is 50%; mean Spearman ρ = +0.34), and the ranking was partly reversed for
     SegFormer-B0 with special held out (ρ = −0.37). The validation-selected checkpoint was better than
     the last epoch on test in 17 models and worse in 12 (mean −0.001 AP).
  2. Student gains are only weakly related to the teacher's depth advantage (ρ = +0.17, p = 0.60). In
     U-Net, home held out, seed 43, the teacher was 0.049 below the baseline yet the student gained 0.008;
     the student beat its own teacher in 5 of 12 runs. Part of the gain may come from soft teacher targets
     in general rather than from depth.
- **What it adds to the report:**
  - Q1 adds **new numbers** that are not in the final report draft (the ranking comparison and the
    selected-vs-last check), and a new limitation for §7.
  - Q2 adds **interpretation, not new data**. Its inputs are the T−B and S−B columns of the report's
    Table 2, and the report already notes the related facts (5 of 12 runs where the student beats its
    teacher in §5.2; the U-Net home seed 43 exception in §5.1). What the report does not do is ask whether
    the two columns go together, or whether the gain comes from depth at all. Its Table 3 "recovery" ratio,
    (S−B)/(T−B), assumes the student's gain is a share of the teacher's depth advantage; ratios such as
    200% (SegFormer-B0, seed 43) and a student gain where T−B is negative do not fit that assumption.
    Q2 explains why and points to the missing control (an RGB-only teacher) for §7 and §8.
- **Caveat:** 12 runs and 2 seeds; the correlations are imprecise and should be read as weak evidence.

## How Q1 works: does validation rank the models correctly?

**Groups.** Models can only be compared fairly if they were scored on the same data. For each
architecture and held-out family, the two seed files together hold 6 models (3 roles × 2 seeds), all
scored on the same validation and test scenarios. That gives 6 groups (2 architectures × 3 families),
36 models in total. Models from different groups are never compared, because their test sets differ.

**Two rankings.** Within a group, we rank the 6 models twice: once by validation score and once by test
score (1st = highest). Example: U-Net, special family held out.

| Model | Validation (rank) | Test (rank) |
|---|---|---|
| Teacher 42 | 0.749 (1st) | 0.452 (2nd) |
| Teacher 43 | 0.729 (2nd) | 0.453 (1st) |
| Student 42 | 0.721 (3rd) | 0.420 (3rd) |
| Baseline 42 | 0.718 (4th) | 0.402 (5th) |
| Student 43 | 0.713 (5th) | 0.385 (6th) |
| Baseline 43 | 0.698 (6th) | 0.403 (4th) |

Test scores are lower than validation scores (the drop studied in H3). What matters here is the **order**:
if validation predicted test perfectly, the two rankings would be identical.

**Pairwise agreement.** Take every possible pair of models and check whether they are in the same order in
both rankings. Six models give 15 pairs: the first model pairs with the other 5, the second with the
remaining 4, and so on (5 + 4 + 3 + 2 + 1 = 15, or 6 × 5 / 2). In the example, 3 pairs swap order between
validation and test:

- Teacher 42 and Teacher 43
- Baseline 43 and Baseline 42
- Baseline 43 and Student 43

so **12 of 15 pairs (80%) agree**. Across all 6 groups, 58 of 90 pairs agree (64%). If validation said
nothing about test, about 50% would agree by chance.

**Spearman ρ** sums up how similar the two rankings are in one number: +1 if identical, 0 if unrelated,
−1 if reversed. It is computed from the difference *d* between each model's two ranks:

ρ = 1 − 6 Σ*d*² / (*n*(*n*² − 1))

| Model | Validation rank | Test rank | *d* | *d*² |
|---|---|---|---|---|
| Teacher 42 | 1 | 2 | 1 | 1 |
| Teacher 43 | 2 | 1 | 1 | 1 |
| Student 42 | 3 | 3 | 0 | 0 |
| Baseline 42 | 4 | 5 | 1 | 1 |
| Student 43 | 5 | 6 | 1 | 1 |
| Baseline 43 | 6 | 4 | 2 | 4 |
| | | | **Σ*d*²** | **8** |

With *n* = 6: ρ = 1 − (6 × 8) / (6 × 35) = 1 − 0.229 = **+0.77**. Across the 6 groups, ρ ranges from
−0.37 to +0.77, with an average of **+0.34** (per-group values in `outputs/q1_rank_agreement.csv`).

**Selected vs. last checkpoint.** Each result file stores two checkpoints per model: the one selected on
validation and the last one (epoch 20). If validation tracked the unseen family well, the selected
checkpoint should usually score higher on test. In 7 of 36 models, selection chose epoch 20, so the two
are the same checkpoint. In the other 29, the selected checkpoint was better on test in 17 and worse in
12, with a mean difference of −0.001 AP (per-model values in `outputs/q1_selected_vs_last.csv`).

## How Q2 works: does the student's gain follow the teacher's depth advantage?

**The idea.** The project assumes the teacher learns something from depth and distillation passes it on to
the RGB-only student. If so, the student can only inherit what the teacher has: where depth helped the
teacher a lot, the student should gain a lot, and where depth barely helped, the student should gain little.

**The inputs: the final report's Table 2.** For each of the 12 runs (one result file each), two numbers on
test macro AP:

- **Teacher lead (T − B):** how much depth helped the teacher beat the baseline (Table 2, "T − B")
- **Student gain (S − B):** how much distillation helped the student beat the baseline (Table 2, "S − B")

**Two rankings.** As in Q1, we rank the 12 runs twice, once by teacher lead and once by student gain
(1st = largest), and compare the rankings with Spearman ρ.

| Run | T − B (rank) | S − B (rank) | *d* | *d*² |
|---|---|---|---|---|
| U-Net, animal, 42 | +0.094 (1) | +0.057 (2) | 1 | 1 |
| U-Net, special, 42 | +0.050 (2) | +0.019 (6) | 4 | 16 |
| U-Net, special, 43 | +0.050 (3) | −0.018 (12) | 9 | 81 |
| SegFormer-B0, home, 42 | +0.049 (4) | +0.015 (7) | 3 | 9 |
| U-Net, home, 42 | +0.030 (5) | −0.011 (10) | 5 | 25 |
| U-Net, animal, 43 | +0.029 (6) | +0.039 (3) | 3 | 9 |
| SegFormer-B0, home, 43 | +0.026 (7) | +0.057 (1) | 6 | 36 |
| SegFormer-B0, animal, 42 | +0.024 (8) | +0.013 (8) | 0 | 0 |
| SegFormer-B0, special, 43 | +0.018 (9) | +0.023 (5) | 4 | 16 |
| SegFormer-B0, animal, 43 | +0.014 (10) | +0.038 (4) | 6 | 36 |
| SegFormer-B0, special, 42 | +0.007 (11) | −0.015 (11) | 0 | 0 |
| U-Net, home, 43 | −0.049 (12) | +0.008 (9) | 3 | 9 |
| | | | **Σ*d*²** | **238** |

Ranks use unrounded values (U-Net special is +0.0501 in seed 42 and +0.0499 in seed 43).
With *n* = 12: ρ = 1 − (6 × 238) / (12 × 143) = 1 − 0.832 = **+0.17**.

**What the table shows.** The rankings barely line up:

- **U-Net, special:** the teacher's lead is the same in both seeds (+0.050), but the student gains +0.019 in
  one and loses 0.018 in the other (ranks 6 and 12).
- **U-Net, home, seed 43:** depth made the teacher worse than the baseline (−0.049, rank 12), yet the
  student still improved (+0.008). It cannot have inherited a depth advantage the teacher did not have.
- **SegFormer-B0, home, seed 43:** the teacher led by only +0.026 (rank 7), but the student gained +0.057
  (rank 1), more than the teacher's whole advantage. The student beat its own teacher in 5 of 12 runs
  (report §5.2).

There is some pattern: U-Net on animal, seed 42, ranks near the top on both. That is why ρ is positive,
but weak.

**What it means.**

- It does not change H2: the student still beat the baseline in 9 of 12 runs.
- It qualifies *why*: the data cannot confirm that the gain comes from depth. Part of it may come from
  training on a teacher's soft predictions in general (a known effect of distillation), and some is likely
  seed-to-seed noise.
- It points to a missing control: distilling the student from a teacher trained on RGB only. If that
  student gains as much, depth is not what helps.
- With 12 runs, ρ = +0.17 is not statistically meaningful (p = 0.60). The finding is "no clear link in
  our data", not "no link".

## Files

| File | What it is |
|---|---|
| `analysis.py` | The analysis (commented) |
| `outputs/summary.md` | All headline numbers |
| `outputs/q1_rank_agreement.csv` | Q1 per architecture and held-out family |
| `outputs/q1_selected_vs_last.csv` | Q1 per model: selected vs. last checkpoint on test |
| `outputs/q2_teacher_vs_student.csv` | Q2 per run: teacher lead and student gain |

## Draft text for the final report

**For §5.3 or §7 (validation as a guide to unseen families):**

> Checkpoints were selected on validation macro AP, which measures unseen objects from the training
> families. To test whether this carries over to an unseen family, we compared, for each architecture and
> held-out family, the six models that share the same validation and test sets. Validation ranked a pair
> of models in the same order as test in 58 of 90 comparisons (64%, against 50% by chance; mean Spearman
> ρ = 0.34), and reversed the ranking for SegFormer-B0 with the special family held out (ρ = −0.37). The
> validation-selected checkpoint was also no better than the last epoch on test (better in 17 and worse in
> 12 of the 29 models where they differed; mean difference −0.001 AP). Validation on familiar families is
> therefore only a weak guide to performance on a new family, which limits checkpoint selection and any
> model comparison made on validation alone.

**For the end of §5.2 (is the student's gain due to depth?).** No new table is needed; it builds on
Tables 2 and 3:

> If distillation transfers what depth teaches, the student should gain most where depth helped the
> teacher most. Comparing the T − B and S − B columns of Table 2, the two were only weakly related across
> the 12 runs (Spearman ρ = 0.17, p = 0.60). With U-Net and the home family held out under seed 43, the
> teacher scored 0.049 below the baseline, yet the student still gained 0.008; and, as noted above, the
> student beat its own teacher in 5 of 12 runs. This is also why the recovery ratios in Table 3 can exceed
> 100%: the student's gain is not simply a share of the teacher's depth advantage. Part of the gain may
> therefore come from training on soft teacher targets in general rather than from depth specifically.

**For §7 (add to "Limited statistical robustness" or as its own point):**

> We cannot separate the effect of depth from the general effect of distillation: the student's gains were
> only weakly related to the teacher's depth advantage (§5.2), and we did not train a control student
> distilled from an RGB-only teacher.

**For §8 (future work, after "systematic tuning of the distillation weight and temperature"):**

> A control in which the student is distilled from an RGB-only teacher would show how much of the
> student's gain comes from depth itself.
