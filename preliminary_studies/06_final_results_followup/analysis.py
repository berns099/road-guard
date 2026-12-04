"""
analysis.py: two follow-up checks on the final results (no GPU, no data needed).

Purpose:    Test two assumptions behind the final study, using only results/runs/*.json:
              Q1. Does validation performance predict performance on the unseen (test) family?
                  The study selects checkpoints on validation, so this matters for every result.
              Q2. Does the student's gain follow the teacher's depth advantage?
                  If distillation transfers what depth teaches, runs where depth helped the
                  teacher more should show larger student gains.
Inputs:     ../../results/runs/{arch}_{family}_seed{seed}.json  (12 files, 36 models)
Outputs:    outputs/q1_rank_agreement.csv      per (arch, family): Spearman rho and pair agreement
            outputs/q1_selected_vs_last.csv    per model: test AP of the selected vs the last checkpoint
            outputs/q2_teacher_vs_student.csv  per run: teacher lead (T-B) and student gain (S-B)
            outputs/summary.md                 all headline numbers
Run:        python preliminary_studies/06_final_results_followup/analysis.py

Metric throughout: macro scenario AP (the study's primary metric).
"""

import csv
import itertools
import json
import statistics as st
from pathlib import Path

from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent.parent / "results" / "runs"
OUT = HERE / "outputs"

ARCHS, FAMS, SEEDS = ("unet", "segformer"), ("special", "home", "animal"), (42, 43)
ROLES = ("teacher", "baseline", "student")


def load() -> dict:
    """{(arch, family, seed, role): role block with 'selected' and 'last' checkpoints}."""
    runs = {}
    for path in sorted(RUNS.glob("*.json")):
        d = json.loads(path.read_text())
        e, arch = d["config"]["experiment"], d["config"]["model"]["architecture"]
        for role in ROLES:
            runs[(arch, e["lofo_family"], e["seed"], role)] = d[role]
    assert len(runs) == 36, f"expected 36 models, found {len(runs)}"
    return runs


def ap(runs, key, split, checkpoint="selected") -> float:
    return runs[key][checkpoint][split]["macro_scenario_ap"]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    runs = load()
    OUT.mkdir(exist_ok=True)
    lines = ["# Follow-up checks on the final results\n"]

    # ------------------------------------------------------------------ Q1a: ranking agreement
    # Only models that share the SAME validation and test sets can be compared fairly:
    # within one (architecture, held-out family) there are 6 models (3 roles x 2 seeds).
    # Comparing across families would mix different test sets.
    q1_rows, agree_total, pair_total, rhos = [], 0, 0, []
    for a in ARCHS:
        for f in FAMS:
            keys = [(a, f, s, r) for s in SEEDS for r in ROLES]
            val = [ap(runs, k, "val") for k in keys]
            test = [ap(runs, k, "test") for k in keys]
            rho = spearmanr(val, test)[0]
            # For every pair of models: does the one that is better on validation also win on test?
            agree = pairs = 0
            for i, j in itertools.combinations(range(len(keys)), 2):
                if val[i] == val[j]:
                    continue
                pairs += 1
                agree += (val[i] > val[j]) == (test[i] > test[j])
            rhos.append(rho)
            agree_total += agree
            pair_total += pairs
            q1_rows.append({"arch": a, "held_out": f, "models": len(keys), "spearman_rho": round(rho, 3),
                            "pairs_agree": agree, "pairs": pairs})
    write_csv(OUT / "q1_rank_agreement.csv", q1_rows)

    # ------------------------------------------------------------------ Q1b: did selection help on test?
    # Each model stores its validation-selected checkpoint and its last (epoch 20) checkpoint.
    # If validation tracked the unseen family well, the selected checkpoint should usually win on test.
    sel_rows, better, worse, same, diffs = [], 0, 0, 0, []
    for k in sorted(runs):
        s_test, l_test = ap(runs, k, "test"), ap(runs, k, "test", "last")
        d = s_test - l_test
        diffs.append(d)
        if runs[k]["selected"]["epoch"] == runs[k]["last"]["epoch"]:
            same += 1  # selection picked the last epoch: nothing to compare
        elif d > 0:
            better += 1
        else:
            worse += 1
        sel_rows.append({"arch": k[0], "held_out": k[1], "seed": k[2], "role": k[3],
                         "selected_epoch": runs[k]["selected"]["epoch"],
                         "test_selected": round(s_test, 4), "test_last": round(l_test, 4),
                         "selected_minus_last": round(d, 4)})
    write_csv(OUT / "q1_selected_vs_last.csv", sel_rows)

    lines += [
        "## Q1. Does validation predict performance on the unseen family?\n",
        "Within each architecture and held-out family (6 models sharing the same validation and test sets):\n",
        "| Architecture | Held out | Spearman ρ (val vs. test) | Pairs ranked the same |",
        "|---|---|---|---|",
    ]
    for r in q1_rows:
        lines.append(f"| {r['arch']} | {r['held_out']} | {r['spearman_rho']:+.2f} | {r['pairs_agree']}/{r['pairs']} |")
    lines += [
        "",
        f"- Mean ρ: **{st.mean(rhos):+.2f}**; pairs ranked the same on validation and test: "
        f"**{agree_total}/{pair_total} ({agree_total / pair_total:.0%})**, where 50% would be chance.",
        f"- Validation-selected vs. last checkpoint on test: selected better in **{better}**, worse in "
        f"**{worse}**, identical (selection chose the last epoch) in {same} of 36 models; "
        f"mean difference **{st.mean(diffs):+.4f}**.",
        "",
    ]

    # ------------------------------------------------------------------ Q2: teacher lead vs student gain
    q2_rows, tb, sb = [], [], []
    for a in ARCHS:
        for f in FAMS:
            for s in SEEDS:
                t, b, stu = (ap(runs, (a, f, s, r), "test") for r in ROLES)
                tb.append(t - b)
                sb.append(stu - b)
                q2_rows.append({"arch": a, "held_out": f, "seed": s, "teacher_lead": round(t - b, 4),
                                "student_gain": round(stu - b, 4), "student_beats_teacher": stu > t})
    write_csv(OUT / "q2_teacher_vs_student.csv", q2_rows)

    rho_all, p_all = spearmanr(tb, sb)
    r_all = pearsonr(tb, sb)[0]
    per_arch = {a: spearmanr([r["teacher_lead"] for r in q2_rows if r["arch"] == a],
                             [r["student_gain"] for r in q2_rows if r["arch"] == a])[0] for a in ARCHS}
    beats = [r for r in q2_rows if r["student_beats_teacher"]]
    neg_teacher = [r for r in q2_rows if r["teacher_lead"] <= 0]
    lines += [
        "## Q2. Does the student's gain follow the teacher's depth advantage?\n",
        f"- Across 12 runs, teacher lead (T−B) vs. student gain (S−B): Spearman ρ = **{rho_all:+.2f}** "
        f"(p = {p_all:.2f}), Pearson r = {r_all:+.2f}.",
        f"- Within architecture: U-Net ρ = {per_arch['unet']:+.2f}, SegFormer-B0 ρ = {per_arch['segformer']:+.2f}.",
        f"- The student beat its own teacher in **{len(beats)} of 12** runs.",
        "- Run where the teacher did not beat the baseline: " + ", ".join(
            f"{r['arch']} {r['held_out']} seed {r['seed']} (T−B {r['teacher_lead']:+.3f}, S−B {r['student_gain']:+.3f})"
            for r in neg_teacher),
        "",
        "With 12 runs and 2 seeds, these correlations are imprecise; read them as weak evidence.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
