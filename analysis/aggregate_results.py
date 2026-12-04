"""
aggregate_results.py — turn the 12 per-run result files into the tables in the poster and report.

Purpose:    Recompute every number reported for H1/H2/H3 from the raw result files.
            No GPU, no data and no checkpoints are needed: this only reads JSON.
Inputs:     results/runs/{arch}_{family}_seed{seed}.json
            (one file per architecture x held-out family x seed; each holds all three roles:
             teacher, baseline and student, with metrics for the "selected" and "last" checkpoints)
Outputs:    results/summary/per_run.csv              one row per (arch, family, seed, role)
            results/summary/family_means.csv         poster "Macro AP, averaged over the 3 families"
            results/summary/generalization_drop.csv  poster "Drop on the unseen family" (H3)
            results/summary/hypotheses.md            H1 / H2 counts and the student-baseline gaps
Feeds into: Poster section 03 (all tables + the delta-macro-AP plot), report section 4.
Run:        python analysis/aggregate_results.py

Conventions (these matter for matching the poster):
  * Reported numbers use the "selected" checkpoint (best smoothed val macro AP), NOT "last".
  * The primary metric is macro scenario AP on the held-out (test) family.
  * "Mean of 2 seeds" values are averaged first per seed, then across seeds; for a
    plain mean this gives the same result either way.
  * The generalization drop is baseline val macro AP minus baseline test macro AP.
"""

import csv
import json
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "results" / "runs"
SUMMARY_DIR = REPO_ROOT / "results" / "summary"

ARCHS = ["unet", "segformer"]
FAMILIES = ["special", "home", "animal"]  # nature is never held out (1 scenario only)
SEEDS = [42, 43]
ROLES = ["baseline", "student", "teacher"]
CHECKPOINT = "selected"  # the checkpoint every reported number uses


def load_runs() -> dict:
    """Load all run files into {(arch, family, seed, role): {"val": {...}, "test": {...}, "epoch": int}}."""
    runs = {}
    for path in sorted(RUNS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        exp = data["config"]["experiment"]
        arch = data["config"]["model"]["architecture"]
        family, seed = exp["lofo_family"], exp["seed"]
        for role in ROLES:
            runs[(arch, family, seed, role)] = data[role][CHECKPOINT]

    # Fail loudly if a run is missing, instead of silently averaging over fewer runs.
    expected = {(a, f, s, r) for a in ARCHS for f in FAMILIES for s in SEEDS for r in ROLES}
    missing = expected - runs.keys()
    if missing:
        raise FileNotFoundError(f"Missing runs: {sorted(missing)}")
    return runs


def test_ap(runs, arch, family, seed, role) -> float:
    """Primary metric: macro scenario AP on the held-out family."""
    return runs[(arch, family, seed, role)]["test"]["macro_scenario_ap"]


def val_ap(runs, arch, family, seed, role) -> float:
    """Macro scenario AP on validation (unseen objects from the training families)."""
    return runs[(arch, family, seed, role)]["val"]["macro_scenario_ap"]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    runs = load_runs()
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Long table: every metric for every run, handy for any extra analysis.
    per_run = []
    for (arch, family, seed, role), r in sorted(runs.items()):
        row = {"arch": arch, "family": family, "seed": seed, "role": role, "epoch": r["epoch"]}
        row.update({f"test_{k}": v for k, v in r["test"].items()})
        row.update({f"val_{k}": v for k, v in r["val"].items()})
        per_run.append(row)
    write_csv(SUMMARY_DIR / "per_run.csv", per_run)

    # 2. Poster: "Macro AP, averaged over the 3 families" (large = mean of seeds; small = each seed).
    family_means = []
    for arch in ARCHS:
        for role in ROLES:
            per_seed = [statistics.mean(test_ap(runs, arch, f, s, role) for f in FAMILIES) for s in SEEDS]
            family_means.append({
                "arch": arch, "role": role,
                "mean": round(statistics.mean(per_seed), 3),
                **{f"seed{s}": round(v, 3) for s, v in zip(SEEDS, per_seed)},
            })
    write_csv(SUMMARY_DIR / "family_means.csv", family_means)

    # 3. Poster: "Drop on the unseen family" (H3), baseline only.
    drops = []
    for arch in ARCHS:
        for family in FAMILIES:
            v = statistics.mean(val_ap(runs, arch, family, s, "baseline") for s in SEEDS)
            t = statistics.mean(test_ap(runs, arch, family, s, "baseline") for s in SEEDS)
            drops.append({"arch": arch, "family": family,
                          "val": round(v, 3), "test": round(t, 3), "drop": round(v - t, 3)})
    write_csv(SUMMARY_DIR / "generalization_drop.csv", drops)

    # 4. H1 (teacher vs baseline) and H2 (student vs baseline), plus the per-seed gaps
    #    plotted in the poster's delta-macro-AP chart.
    lines = ["# Hypothesis summary (macro scenario AP, test, selected checkpoint)\n"]
    all_sb = []
    for arch in ARCHS:
        tb = [test_ap(runs, arch, f, s, "teacher") - test_ap(runs, arch, f, s, "baseline")
              for f in FAMILIES for s in SEEDS]
        sb = [test_ap(runs, arch, f, s, "student") - test_ap(runs, arch, f, s, "baseline")
              for f in FAMILIES for s in SEEDS]
        all_sb += sb
        lines.append(f"## {arch}")
        lines.append(f"- H1 teacher > baseline: {sum(x > 0 for x in tb)}/6 runs, mean gap {statistics.mean(tb):+.3f}")
        lines.append(f"- H2 student > baseline: {sum(x > 0 for x in sb)}/6 runs, mean gap {statistics.mean(sb):+.3f}")
        lines.append("\n| family | " + " | ".join(f"S-B seed {s}" for s in SEEDS) + " | ahead in both seeds |")
        lines.append("|---|" + "---|" * (len(SEEDS) + 1))
        for f in FAMILIES:
            gaps = [test_ap(runs, arch, f, s, "student") - test_ap(runs, arch, f, s, "baseline") for s in SEEDS]
            lines.append(f"| {f} | " + " | ".join(f"{g:+.4f}" for g in gaps)
                         + f" | {'yes' if all(g > 0 for g in gaps) else 'no'} |")
        lines.append("")
    lines.append(f"Overall student - baseline: {sum(x > 0 for x in all_sb)}/12 runs, "
                 f"mean gap {statistics.mean(all_sb):+.3f}")
    (SUMMARY_DIR / "hypotheses.md").write_text("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nWrote summaries to {SUMMARY_DIR}")


if __name__ == "__main__":
    main()
