"""
Test analyze_limitation.py on FAKE data with a known ground truth (standard library only).

  1. Small run (12 tasks, R=4, the dry-run size): the pipeline runs end to end, writes all outputs,
     handles a missing slot and a skipped task.
  2. Large run (12 tasks, R=2000): with this many repeats the estimates must match the truth, the
     interaction classes must match the scenarios, and Spearman(Q, single effect) must be clearly > 0.

  python analysis/test_analyze_limitation.py [workdir]
"""

import json
import math
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_limitation import LABELS, PAIRS  # noqa: E402

EXPECTED_AB = {"complementary": "complementary", "redundant": "redundant", "conflict": "conflict"}


def run(cmd):
    out = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"FAILED: {' '.join(cmd)}\n{out.stdout}\n{out.stderr}")
    return out.stdout


def make_and_analyze(work, name, tasks, repeats, boot, perm):
    d = os.path.join(work, name)
    run([os.path.join(HERE, "make_fake_results.py"), "--out", d, "--tasks", str(tasks), "--repeats", str(repeats)])
    report = run([os.path.join(HERE, "analyze_limitation.py"), os.path.join(d, "results.jsonl"),
                  "--boot", str(boot), "--perm", str(perm), "--null_sim", "300"])
    with open(os.path.join(d, "truth.json")) as f:
        truth = json.load(f)
    with open(os.path.join(d, "analysis", "per_task.json")) as f:
        per_task = json.load(f)
    with open(os.path.join(d, "analysis", "summary.json")) as f:
        summary = json.load(f)
    return d, report, truth, per_task, summary


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="fake_limitation_")

    # ---- 1. small (dry-run size)
    d, report, truth, per_task, summary = make_and_analyze(work, "small_R4", 12, 4, 500, 500)
    print("=== small FAKE run: 12 tasks, R=4 ===")
    print(report)
    for fn in ("per_task.csv", "memory_effects.csv", "per_task.json", "summary.json"):
        assert os.path.exists(os.path.join(d, "analysis", fn)), fn
    assert summary["n_tasks_ok"] == 12 and summary["skipped"] == {"skipped_fewer_than_3_memories": 1}
    t1 = next(r for r in per_task if r["task_index"] == 1)
    assert t1["n_per_condition"]["none"] == 3 and t1["n_per_condition"]["A"] == 4, t1["n_per_condition"]
    print("small run: outputs written, missing slot and skipped task handled\n")

    # ---- 2. large: estimates must recover the truth
    d, report, truth, per_task, summary = make_and_analyze(work, "large_R2000", 12, 2000, 300, 2000)
    print("=== large FAKE run: 12 tasks, R=2000 ===")
    print(report)
    max_err = 0.0
    for r in per_task:
        t = truth[str(r["task_index"])]
        keys = [f"single_{x}" for x in LABELS] + [f"loo_{x}" for x in LABELS] + \
               [f"inter_{x}{y}" for x, y in PAIRS] + ["three_way", "order", "other_type", "relevance"]
        for k in keys:
            err = abs(r["effects"][k]["value"] - t["effects"][k])
            max_err = max(max_err, err)
            assert err < 0.08, (r["task_index"], k, r["effects"][k]["value"], t["effects"][k])
        scen = t["scenario"]
        if scen in EXPECTED_AB:
            assert r["interaction_class"]["AB"] == EXPECTED_AB[scen], (r["task_index"], scen, r["interaction_class"])
        # noise floor shrinks with R
        assert r["noise_floor"] < 0.06, r["noise_floor"]
    rho = summary["spearman"]["q_estimate_vs_single"]
    assert rho["rho"] > 0.7 and rho["p_perm"] < 0.01, rho
    print(f"large run: max |estimate - truth| = {max_err:.3f} over all effects; "
          f"AB interaction classes match scenarios; Spearman(Q, single) = {rho['rho']:+.3f}")
    # pair-type split: A,B share a source and are success notes; C is a failure note from another source
    groups = summary["by_pair_type"]
    assert groups["same_source=True"]["n_pairs"] == 12 and groups["same_source=False"]["n_pairs"] == 24, groups
    assert groups["success_mix=both_success"]["n_pairs"] == 12 and groups["success_mix=mixed"]["n_pairs"] == 24
    # the AB pair carries all the true interactions, so with R=2000 the overall test must reject strongly
    assert summary["beyond_noise"]["prob"]["p_value"] < 0.01, summary["beyond_noise"]["prob"]
    print("pair-type split and overall test on the large run: OK")

    check_chi2_sf()
    check_calibration_and_power()
    print(f"\nALL TESTS PASSED (fake data in {work})")


def check_chi2_sf():
    from analyze_limitation import chi2_sf
    for x, df, want in [(3.841459, 1, 0.05), (7.814728, 3, 0.05), (43.77297, 30, 0.05),
                        (0.5, 2, math.exp(-0.25)), (11.34487, 3, 0.01), (50.89218, 30, 0.01)]:
        got = chi2_sf(x, df)
        assert abs(got - want) < 1e-4, (x, df, got, want)
    print("chi2_sf matches reference values")


def simulate_counts(p, R, rng):
    return {c: (sum(rng.random() < pc for _ in range(R)), R) for c, pc in p.items()}


def subsets_p(p0, e, inter, link):
    """Success probability per condition; additive on the probability or the log-odds scale."""
    out = {}
    for s in ["none", "A", "B", "C", "AB", "AC", "BC", "ABC"]:
        m = [] if s == "none" else list(s)
        val = p0 + sum(e[x] for x in m) + sum(v for xy, v in inter.items() if all(c in m for c in xy))
        out[s] = min(0.99, max(0.01, val)) if link == "prob" else 1 / (1 + math.exp(-val))
    return out


def overall_p(tasks_counts, scale, rng, n_sim=200):
    from analyze_limitation import bootstrap_null_pvalue
    return bootstrap_null_pvalue(tasks_counts, scale, n_sim, rng)[1]


def check_calibration_and_power(n_sims=300, tasks=10, R=16):
    """Pilot size (10 tasks, R=16). Null: no interactions -> the overall test should reject ~5% of the time.
    Power: a moderate effect on one pair per task should be caught most of the time."""
    rng = random.Random(1)
    no_inter = {"AB": 0.0, "AC": 0.0, "BC": 0.0}
    res = {}
    for name, link, scale, inter in [
        ("null, success-rate scale", "prob", "prob", no_inter),
        ("null, log-odds scale", "lo", "lo", no_inter),
        ("redundant AB -0.3, success-rate", "prob", "prob", {"AB": -0.3, "AC": 0.0, "BC": 0.0}),
        ("redundant AB -1.5, log-odds", "lo", "lo", {"AB": -1.5, "AC": 0.0, "BC": 0.0}),
    ]:
        rej = 0
        for _ in range(n_sims):
            data = []
            for _ in range(tasks):
                if link == "prob":
                    p = subsets_p(rng.uniform(0.25, 0.4), {"A": 0.25, "B": 0.25, "C": rng.uniform(-0.1, 0.1)}, inter, "prob")
                else:
                    p = subsets_p(rng.uniform(-1, 0), {"A": 1.2, "B": 1.2, "C": rng.uniform(-0.5, 0.5)}, inter, "lo")
                data.append(simulate_counts(p, R, rng))
            rej += overall_p(data, scale, rng) < 0.05
        res[name] = rej / n_sims
        print(f"  {name:34s} rejects {res[name]:.1%} of {n_sims} simulated pilots")
    # 300 simulated pilots: a correct 5% test lands in about [2.5%, 7.5%]
    assert 0.025 <= res["null, success-rate scale"] <= 0.08, res
    assert 0.025 <= res["null, log-odds scale"] <= 0.08, res
    assert res["redundant AB -0.3, success-rate"] > 0.6 and res["redundant AB -1.5, log-odds"] > 0.6, res
    print("overall test: calibrated under the null and has power at pilot size")


if __name__ == "__main__":
    main()
