# Town04 data preparation and splits

- **Author:** Behzad Rezvani · **Date:** Oct 2026
- **Question:** Build a clean, validated dataset from AnoVox Town04 with binary anomaly masks and reproducible splits.
- **Method:** Extract RGB / depth / semantic images, turn semantic labels into binary anomaly masks,
  build a frame-level manifest, then split by scenario (random 70/15/15) and by anomaly family (LOFO).
- **Finding:** Town04 alone has only 26 anomaly scenarios (5,200 frames). Models trained on it generalized
  poorly to held-out families, which led to adding Towns 03 and 06 (midterm report §2.4).
- **Status:** Superseded. The final study used 3 towns (111 scenarios) and a different validation split
  (whole objects held out). The code is in `code/` (`preparation.py`, `manifest.py`, `splits.py`)
  and comes from this stage.

| File | What it is |
|---|---|
| `metadata/manifest.csv` | Town04 frame manifest with the scenario-level split |
| `metadata/roadguard_town04_*.csv/json` | Full manifest, families, split, dataset summary |
| `metadata/lofo/lofo_{animal,home,special}.csv` | Town04 leave-one-family-out splits (not the final ones) |
| `code/` | Extraction, mask generation, manifest and split code (Python) |
