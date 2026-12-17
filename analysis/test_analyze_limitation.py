"""
Test analyze_limitation.py on FAKE data with a known ground truth (standard library only).

  1. Small run (12 tasks, R=4, the dry-run size): the pipeline runs end to end, writes all outputs,
     handles a missing slot and a skipped task.
  2. Large run (12 tasks, R=2000): with this many repeats the estimates must match the truth, the
     interaction classes must match the scenarios, and Spearman(Q, single effect) must be clearly > 0.

  python analysis/test_analyze_limitation.py [workdir]
"""

import json
import os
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
                  "--boot", str(boot), "--perm", str(perm)])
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
    print(f"\nALL TESTS PASSED (fake data in {work})")


if __name__ == "__main__":
    main()
