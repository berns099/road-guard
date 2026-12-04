"""What makes an anomaly family hard? A look at the objects inside each family (Town04).

The final report explains the weak "special" results mainly by the split: holding out
special leaves fewer training scenarios than test scenarios. This script looks at a
second, independent explanation: what the objects in each family are like.

Inputs (all already in this repo, no GPU, no image data needed):
  ../02_town04_data_prep/metadata/roadguard_town04_manifest.csv          one row per frame
  ../02_town04_data_prep/metadata/roadguard_town04_anomaly_families.csv  object and family per scenario
  ../03_town04_segformer_baseline_eval/outputs/per_frame.csv             Bernard's baseline, per frame
  ../05_town04_segformer_rgb_student/*/per_frame.csv                     Khushi's RGB student runs, per frame

Outputs (written next to this file, in outputs/):
  family_profile.csv     objects, sizes and positive-frame share per family
  object_profile.csv     one row per anomaly object
  detection_by_size.csv  hit rate and recall per size bin, for the 3 preliminary runs
  detection_by_object_lofo_special.csv  per special object, in the run that held special out
  summary.md             the headline numbers

Run:  python preliminary_studies/07_town04_family_composition/analysis.py
"""
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PS = HERE.parent  # preliminary_studies/
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

META = PS / "02_town04_data_prep" / "metadata"
RUNS = {
    # name: (per-frame file, short description)
    "baseline_segformer (03)": PS / "03_town04_segformer_baseline_eval/outputs/per_frame.csv",
    "rgb_student (05)": PS / "05_town04_segformer_rgb_student/student_b0_no_kd/per_frame.csv",
    "rgb_student_lofo_special (05)": PS / "05_town04_segformer_rgb_student/student_b0_no_kd_lofo_special/per_frame.csv",
}
SIZE_BINS = [(0, 100, "1-99 px"), (100, 1000, "100-999 px"), (1000, 10000, "1,000-9,999 px"), (10000, float("inf"), ">=10,000 px")]


def object_names(fam: pd.DataFrame) -> pd.DataFrame:
    """Turn the AnoVox blueprint name into an object name and a base type.

    'static.prop.o_cardboardbox03_home' -> object 'cardboardbox03', base 'cardboardbox'.
    The family label itself is the blueprint suffix (_home, _special, _animal), so the
    families are AnoVox's own categories; "special" is its catch-all group.
    """
    fam = fam.copy()
    name = fam["anomaly_types"].str.replace("static.prop.o_", "", regex=False)
    fam["object"] = name.str.replace(r"_(special|home|animal|nature)$", "", regex=True)
    fam["base_type"] = fam["object"].str.replace(r"\d+$", "", regex=True)
    return fam


def size_bin(px: float) -> str:
    for lo, hi, label in SIZE_BINS:
        if lo <= px < hi:
            return label
    return "none"


# ---------------------------------------------------------------- 1. family profile
manifest = pd.read_csv(META / "roadguard_town04_manifest.csv")
fam = object_names(pd.read_csv(META / "roadguard_town04_anomaly_families.csv"))
frames = manifest[manifest["dataset_type"] == "Static"].merge(
    fam[["scenario_id", "anomaly_family", "object", "base_type"]], on="scenario_id")
pos = frames[frames["anomaly_pixels"] > 0].copy()  # frames where the object is visible
pos["size_bin"] = pos["anomaly_pixels"].map(size_bin)

rows = []
for f, g in frames.groupby("anomaly_family"):
    p = pos[pos["anomaly_family"] == f]
    scen_per_base = g.groupby("base_type")["scenario_id"].nunique()
    row = {
        "family": f,
        "scenarios": g["scenario_id"].nunique(),
        "distinct_objects": g["object"].nunique(),
        "distinct_base_types": g["base_type"].nunique(),
        "most_common_base_type": scen_per_base.idxmax(),
        "most_common_share_of_scenarios": round(scen_per_base.max() / g["scenario_id"].nunique(), 2),
        "frames": len(g),
        "positive_frames": len(p),
        "positive_share": round(len(p) / len(g), 2),
        "median_px": p["anomaly_pixels"].median(),
        "p75_px": p["anomaly_pixels"].quantile(0.75),
        "max_px": p["anomaly_pixels"].max(),
    }
    for _, _, label in SIZE_BINS:
        row[f"share {label}"] = round((p["size_bin"] == label).mean(), 2)
    rows.append(row)
family_profile = pd.DataFrame(rows)
family_profile.to_csv(OUT / "family_profile.csv", index=False)

object_profile = (pos.groupby(["anomaly_family", "object"])
                  .agg(scenarios=("scenario_id", "nunique"), positive_frames=("frame_id", "size"),
                       median_px=("anomaly_pixels", "median"), max_px=("anomaly_pixels", "max"),
                       median_pct_of_image=("anomaly_percentage", "median"))
                  .reset_index().sort_values(["anomaly_family", "median_px"]))
object_profile.to_csv(OUT / "object_profile.csv", index=False)

# ---------------------------------------------------------------- 2. detection by size
# "hit" = the model marked at least one pixel of the object (tp_pixels > 0) at its own
# threshold; "recall" = share of the object's pixels it marked. Both only on frames with
# the object visible. We avoid comparing AP across size bins: pixel AP rises with the
# share of positive pixels, so large-object bins get a higher AP by construction.
det_rows, per_run = [], {}
for run, path in RUNS.items():
    pf = pd.read_csv(path)
    v = pf[pf["gt_pixels"] > 0].copy()
    v["hit"] = v["tp_pixels"] > 0
    v["size_bin"] = v["gt_pixels"].map(size_bin)
    v = v.merge(fam[["scenario_id", "object"]], on="scenario_id")
    per_run[run] = v
    for _, _, label in SIZE_BINS:
        b = v[v["size_bin"] == label]
        det_rows.append({"run": run, "size_bin": label, "positive_frames": len(b),
                         "hit_rate": round(b["hit"].mean(), 3) if len(b) else None,
                         "mean_recall": round(b["recall"].mean(), 3) if len(b) else None})
pd.DataFrame(det_rows).to_csv(OUT / "detection_by_size.csv", index=False)

# ---------------------------------------------------------------- 3. per special object
# The LOFO-special run never saw a special object in training and was tested on all 14
# special scenarios, so it is the closest Town04 analogue of the final "special held out" runs.
v = per_run["rgb_student_lofo_special (05)"]
obj = (v.groupby("object")
       .agg(positive_frames=("hit", "size"), median_px=("gt_pixels", "median"),
            hit_rate=("hit", "mean"), mean_recall=("recall", "mean"))
       .reset_index().sort_values("median_px"))
obj[["hit_rate", "mean_recall"]] = obj[["hit_rate", "mean_recall"]].round(3)
obj.to_csv(OUT / "detection_by_object_lofo_special.csv", index=False)

rho_hit, p_hit = spearmanr(obj["median_px"], obj["hit_rate"])
rho_rec, p_rec = spearmanr(obj["median_px"], obj["mean_recall"])
large = obj[obj["median_px"] >= 400]  # naga, thresurechest, transparenthorse, crates, vate
missed = obj[obj["mean_recall"] < 0.01]
missed_frames = int(missed["positive_frames"].sum())
total_frames = int(obj["positive_frames"].sum())

# ---------------------------------------------------------------- 4. summary
fp = family_profile.set_index("family")
lines = [
    "# Summary (generated by analysis.py)",
    "",
    "## Family profile (Town04, static anomaly scenarios)",
    "",
    family_profile.to_markdown(index=False),
    "",
    "## Detection by object size (frames with the object visible)",
    "",
    pd.DataFrame(det_rows).to_markdown(index=False),
    "",
    "## Special objects in the run that held special out",
    "",
    obj.to_markdown(index=False),
    "",
    f"- Spearman, object median size vs hit rate: rho = {rho_hit:+.2f} (p = {p_hit:.2f}, n = {len(obj)})",
    f"- Spearman, object median size vs recall:   rho = {rho_rec:+.2f} (p = {p_rec:.2f}, n = {len(obj)})",
    f"- Objects with recall < 0.01: {', '.join(missed['object'])} "
    f"= {missed_frames} of {total_frames} positive special frames ({missed_frames / total_frames:.0%})",
    f"- Median-size >= 400 px objects: mean recall {large['mean_recall'].mean():.3f}; "
    f"smaller objects: {obj[obj['median_px'] < 400]['mean_recall'].mean():.3f}",
]
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
