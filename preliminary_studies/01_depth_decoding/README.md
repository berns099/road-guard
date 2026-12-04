# Depth decoding

- **Author:** Nokessa Soumahoro · **Date:** Oct 2026
- **Question:** AnoVox stores depth as CARLA-encoded RGB PNGs. How do we decode them to meters correctly?
- **Method:** `depth = 1000 * (R + 256·G + 65536·B) / (256³ − 1)` meters, applied to the raw PNG
  *before* any resizing or normalization (sources: CARLA 0.9.14 depth camera docs, AnoVox `calculate_depth()`).
  Checked on example frames and on depth around anomaly objects.
- **Finding:** Decoding is correct, and anomaly objects are visible in depth.
- **Status:** **Probably used by the final pipeline.** The teacher's depth noise is specified in meters
  (`depth_noise_std_m: 1.0`). If confirmed, move `roadguard_depth.py` to `src/roadguard/data/depth.py`.

| File | What it is |
|---|---|
| `roadguard_depth.py` | Reusable decoder: `decode_carla_depth()`, `load_depth_png()` |
| `RoadGuard_Depth_Ready_To_Use.ipynb` | How to use the decoder |
| `Depth_Decoding_Validation.ipynb` | Validation checks |
| `RoadGuard_Depth_Validation/` | Check outputs (CSV, JSON, example images) |
