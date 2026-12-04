# What makes an anomaly family hard? (Town04 object composition)

> **Like folders 01–05**, this uses the earlier **Town04** data and runs, not the final 3-town results.
> It needs no GPU and no images: only CSVs already in this repo.

- **Author:** Yi Heng Joshua Wu · **Date:** Dec 2026
- **Run:** `python preliminary_studies/07_town04_family_composition/analysis.py` (needs pandas, scipy, tabulate)
- **Question:** Why is the special family the hardest to generalize to (H3)? The final report explains
  it by the **split**. This study shows that holding special out changes two more things at the same
  time, and lays out the three explanations side by side.
- **Inputs:** the Town04 manifest and family labels from [02](../02_town04_data_prep) (Behzad), and the
  per-frame predictions of the SegFormer baseline in [03](../03_town04_segformer_baseline_eval) (Bernard)
  and of the two RGB student runs in [05](../05_town04_segformer_rgb_student) (Khushi), including the one
  run that held special out.

## How the three families differ (Town04)

| | Animal | Home | Special |
|---|---|---|---|
| Scenarios | 1 | 11 | 14 |
| Kinds of object | 1 (wolf) | 5 (6 of 11 scenarios are cardboard boxes) | 13, all different |
| Typical object size (median, visible frames) | 22 px | 12 px | 282 px |
| Frames with an object ≥ 10,000 px | 2% | 1% | 28% |

A frame is about 390,000 px. A typical home object (12 px) is a distant speck about 3×4 px across. In two
special scenarios (crateswhiteblue, vate01) the "anomaly" covers **55% and 69% of the image** in every frame.

The family labels are AnoVox's blueprint suffixes (`_home`, `_special`, `_animal`), so "special" is
AnoVox's catch-all group rather than a family of similar objects.

## Three explanations for why special is hard

Holding special out changes all three of these at once, so the final results cannot separate them.
They are not competing: any combination may be true.

| | 1. Less training data (split) | 2. Unfamiliar variety | 3. Unfamiliar scale |
|---|---|---|---|
| **The idea** | Holding special out leaves 40 training scenarios, fewer than its 57 test scenarios. | 13 unrelated kinds of object: learning one tells the model little about the next. | Training families are almost all tiny objects; special has many large ones. |
| **Evidence** | Scenario counts in the final split (report). | Town04 object list. Small special objects were missed or found depending on the object, not its size: bear statue (26 px) and tire (105 px) recall ≈ 0, heart (40 px) recall 0.26. | Town04 sizes. In the special-held-out run, every large object was missed, and recall tends to fall with size (Spearman ρ = −0.49, p = 0.09, 13 objects). |
| **What it would predict** | Special would improve with more training scenarios, whatever the objects. | Special objects that look like training objects would do well regardless of size. | Small special objects would do about as well as home objects of the same size. |
| **Why we can't confirm it** | No run varies the number of training scenarios. | Only one run holds special out, and the result files have one score per run, not per scenario. | Same: no per-scenario scores from the final models, and the Town04 evidence comes from a weak preliminary model. |

The preliminary special-held-out model found under 1% of the pixels of 7 of the 13 special objects. These
7 objects account for 77% of the special frames with a visible object (1,344 of 1,740) and 8 of the 14
special scenarios (naga appears in two). Both explanations 2 and 3 fit this: the missed objects include
both the three largest and some small ones.

## Why bigger objects are not easier

One might expect a larger object to be easier to find, because there are more pixels to find. But the
model does not judge whole objects: it scores each pixel from a small neighborhood around it.

- **It learned what a small anomaly looks like.** In training, an anomaly was nearly always a small odd
  blob surrounded by normal road. A large object does not look like that.
- **The middle of a large object looks normal.** A pixel in the center of a large object is surrounded
  by more of the same object, so locally it resembles a wall, a building or a vehicle. Only the edges
  contrast with the road. The data shows this: on transparenthorse the model flagged some pixels in 18%
  of frames but found ~0% of the object, so it marked only edges, which fits Khushi's note in 05 that the
  student responds mainly to object boundaries.
- **If the object fills the frame, nothing looks out of place.** At 55–69% of the image, the "anomaly"
  has become the scene. These two scenarios may also be spawn artifacts rather than road obstacles.

So for this model, a large object means more pixels to miss, not more pixels to find.

## Limitations of this study

- **Town04 only.** 26 of the final study's 111 scenarios, with only 1 animal scenario. The object mix in
  Towns 03 and 06 is not known here, so these numbers describe Town04, not the final dataset.
- **Preliminary models.** The detection numbers come from an RGB SegFormer-B0 trained for 10 epochs, with
  one seed, on Town04 only, not from the final models. They show what a weak model found hard.
- **Small sample.** 13 special objects; the size trend is not statistically significant.
- **Explanations not separated.** The three explanations are confounded in the final design (above).

## How it works

**1. Naming the objects.** Each scenario has one anomaly blueprint, e.g.
`static.prop.o_cardboardbox03_home`. The suffix is the family; the rest is the object (`cardboardbox03`),
and without the trailing number, its base type (`cardboardbox`).

**2. Family profile** ([`outputs/family_profile.csv`](outputs/family_profile.csv)). Only frames where the
object is visible (`anomaly_pixels > 0`) are used for sizes.

| Family | Scenarios | Object types | Most common type | Median size | Frames ≥ 10,000 px |
|---|---|---|---|---|---|
| animal | 1 | 1 | wolf (1 of 1) | 22 px | 2% |
| home | 11 | 5 | cardboard box (6 of 11) | 12 px | 1% |
| special | 14 | 13 | naga (2 of 14) | 282 px | 28% |

**3. Detection by size** ([`outputs/detection_by_size.csv`](outputs/detection_by_size.csv)). For each
preliminary run and each size bin, on frames with the object visible: **hit rate** (share of frames where
the model marked at least one object pixel) and **recall** (share of the object's pixels it marked), both at
the run's own threshold. We do not compare AP across size bins, because pixel AP rises with the share of
positive pixels, so large-object bins score higher AP by construction even when the object is missed. This
is why, in 03 and in the special-held-out run of 05, the `by_size.csv` files give the highest AP to objects
≥ 10,000 px, while recall on those objects is close to 0 in all three runs (0, 0 and 0.004).

**4. Per object, special held out**
([`outputs/detection_by_object_lofo_special.csv`](outputs/detection_by_object_lofo_special.csv)). Khushi's
`student_b0_no_kd_lofo_special` run never saw a special object in training and was tested on all 14 special
scenarios. It is the closest Town04 analogue of the final "special held out" runs.

| Object | Visible frames | Median size | Hit rate | Recall |
|---|---|---|---|---|
| piratepropskey | 79 | 3 px | 0.27 | 0.18 |
| constructionclindro | 112 | 12 px | 0.03 | 0.00 |
| constructioncubo | 41 | 16 px | 0.34 | 0.20 |
| bmwbear | 32 | 26 px | 0.00 | 0.00 |
| heart | 56 | 40 px | 0.61 | 0.26 |
| gasbottlesome | 104 | 56 px | 0.28 | 0.09 |
| tire | 200 | 105 px | 0.03 | 0.00 |
| packsack07 | 77 | 127 px | 0.26 | 0.13 |
| naga (2 scenarios) | 400 | 408 px | 0.03 | 0.00 |
| thresurechest | 39 | 834 px | 0.31 | 0.21 |
| transparenthorse | 200 | 2,037 px | 0.18 | 0.00 |
| crateswhiteblue | 200 | 214,883 px (55% of image) | 0.00 | 0.00 |
| vate01 | 200 | 272,996 px (69% of image) | 0.02 | 0.00 |

Reading the table: the five objects visible in all 200 frames of their scenario (tire, naga,
transparenthorse, crateswhiteblue, vate01) are all missed, and four of them are among the five largest. The model's
hits on transparenthorse (18% of frames, recall 0) mark a few pixels, likely at the object's edge, which
fits Khushi's note in 05 that the student responds mainly to object boundaries.

**Note on weighting.** Frame counts overstate these objects in pixel or frame metrics, but the report's
primary metric, macro scenario AP, weights every scenario equally. Even so, 8 of the 14 special scenarios
(naga appears in two) contain an object the model essentially never found.
