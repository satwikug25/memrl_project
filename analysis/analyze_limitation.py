"""
Analyze results.jsonl from memrl/run/limitation_experiment.py.

Per task, f(S) = success rate of condition S over its R repeats. Computed per task:
  noise floor     95th percentile of |f*(S) - f**(S)| over bootstrap resamples (two independent resamples of
                  the same condition's repeats, pooled over all conditions): the gap two runs of the *same*
                  condition show with this R. Effects smaller than this are not distinguishable from noise.
  single effect   f(X) - f(none)                          for X in A, B, C
  leave-one-out   f(ABC) - f(ABC without X)               e.g. A: f(ABC) - f(BC)
  interaction     f(XY) - f(X) - f(Y) + f(none)           for AB, AC, BC (0 = additive)
  three-way       f(ABC) - f(AB) - f(AC) - f(BC) + f(A) + f(B) + f(C) - f(none)
  controls        order = f(ABC_shuffled) - f(ABC); other_type = f(other_type) - f(none);
                  relevance = f(ABC) - f(other_type)
Each effect gets a 95% bootstrap CI (repeats resampled within each condition). The noise floor is the
noise of a single difference (single, leave-one-out, controls); interactions and the three-way term combine
4-8 conditions and are noisier, so they are judged by their own CI (interaction classes use the CI).
Interaction classes: complementary (CI > 0), redundant (CI < 0, pair no worse than the better memory alone),
conflict (CI < 0 and the pair is worse than the better memory alone by more than the noise floor).
Across tasks: Spearman correlation between MemRL's Q estimate (and similarity) and the measured single
and leave-one-out effects, with a permutation p-value and a 95% CI from resampling tasks.

Standard library only (runs on the Mac and the cluster).
  python analysis/analyze_limitation.py <results.jsonl> [--out_dir DIR] [--boot 2000] [--seed 0]
"""

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter

LABELS = ["A", "B", "C"]
PAIRS = [("A", "B"), ("A", "C"), ("B", "C")]
SUBSET_NAMES = ["none", "A", "B", "C", "AB", "AC", "BC", "ABC"]
CONTROL_NAMES = ["ABC_shuffled", "other_type"]


# ----------------------------------------------------------------------------- effects

def effects_from_rates(f):
    """All effects from a dict condition -> success rate. Missing conditions give None."""
    def g(*names):
        return all(f.get(n) is not None for n in names)
    e = {}
    for x in LABELS:
        e[f"single_{x}"] = f[x] - f["none"] if g(x, "none") else None
        rest = "".join(l for l in LABELS if l != x)
        e[f"loo_{x}"] = f["ABC"] - f[rest] if g("ABC", rest) else None
    for x, y in PAIRS:
        xy = x + y
        e[f"inter_{xy}"] = f[xy] - f[x] - f[y] + f["none"] if g(xy, x, y, "none") else None
    e["three_way"] = (f["ABC"] - f["AB"] - f["AC"] - f["BC"] + f["A"] + f["B"] + f["C"] - f["none"]
                      if g(*SUBSET_NAMES) else None)
    e["additivity_gap"] = (f["ABC"] - f["none"] - sum(f[x] - f["none"] for x in LABELS)
                           if g("ABC", "none", *LABELS) else None)
    e["order"] = f["ABC_shuffled"] - f["ABC"] if g("ABC_shuffled", "ABC") else None
    e["other_type"] = f["other_type"] - f["none"] if g("other_type", "none") else None
    e["relevance"] = f["ABC"] - f["other_type"] if g("ABC", "other_type") else None
    return e


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def percentile(xs, q):
    """Linear-interpolated percentile, q in [0, 100]."""
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def resample(xs, rng):
    return [xs[rng.randrange(len(xs))] for _ in xs]


def analyze_task(task, n_boot, rng):
    outcomes = {}
    for s in task["slots"]:
        if s.get("success") is None:
            continue
        outcomes.setdefault(s["condition"], []).append(1.0 if s["success"] else 0.0)
    f = {c: mean(v) for c, v in outcomes.items()}
    point = effects_from_rates(f)

    # bootstrap: effect CIs and the noise floor
    boot = {k: [] for k in point}
    same_cond_gaps = []
    for _ in range(n_boot):
        fb = {c: mean(resample(v, rng)) for c, v in outcomes.items()}
        for k, v in effects_from_rates(fb).items():
            if v is not None:
                boot[k].append(v)
        for v in outcomes.values():
            same_cond_gaps.append(abs(mean(resample(v, rng)) - mean(resample(v, rng))))
    noise_floor = percentile(same_cond_gaps, 95)

    effects = {}
    for k, v in point.items():
        lo, hi = (percentile(boot[k], 2.5), percentile(boot[k], 97.5)) if boot[k] else (None, None)
        effects[k] = {
            "value": v, "ci_lo": lo, "ci_hi": hi,
            "above_noise_floor": (abs(v) > noise_floor) if v is not None else None,
            "ci_excludes_0": (lo > 0 or hi < 0) if lo is not None else None,
        }

    # Interactions combine 4 conditions, so their noise is larger than the single-difference noise
    # floor; classify them by their own bootstrap CI instead.
    inter_class = {}
    for x, y in PAIRS:
        xy = x + y
        e = effects[f"inter_{xy}"]
        if e["value"] is None:
            inter_class[xy] = None
        elif e["ci_excludes_0"] and e["value"] > 0:
            inter_class[xy] = "complementary"      # together better than the sum of their parts
        elif e["ci_excludes_0"] and e["value"] < 0:
            # conflict: the pair does worse than the better memory alone; redundant: overlap, no harm
            inter_class[xy] = "conflict" if f[xy] < max(f[x], f[y]) - noise_floor else "redundant"
        else:
            inter_class[xy] = "additive_or_unresolved"

    return {
        "task_index": task["task_index"], "task_type": task.get("task_type"),
        "n_per_condition": {c: len(v) for c, v in outcomes.items()},
        "rates": f, "noise_floor": noise_floor, "effects": effects, "interaction_class": inter_class,
        "memories": {m["label"]: m for m in task["retrieval"]["selected"] if m["label"] in LABELS},
    }


# ----------------------------------------------------------------------------- Spearman

def ranks(xs):
    """Average ranks (ties share the mean rank)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def spearman(x, y):
    return pearson(ranks(x), ranks(y)) if len(x) >= 3 else None


def spearman_test(pairs, n_perm, n_boot, rng):
    """pairs: list of (task_index, x, y). Permutation p-value (two-sided) and task-level bootstrap CI."""
    pairs = [p for p in pairs if p[1] is not None and p[2] is not None
             and not (isinstance(p[1], float) and math.isnan(p[1]))]
    if len(pairs) < 3:
        return {"n_pairs": len(pairs), "rho": None}
    x = [p[1] for p in pairs]
    y = [p[2] for p in pairs]
    rho = spearman(x, y)
    if rho is None:
        return {"n_pairs": len(pairs), "n_tasks": len({p[0] for p in pairs}), "rho": None,
                "note": "constant input (no variation in x or y)"}
    rx = ranks(x)
    extreme = 0
    for _ in range(n_perm):
        ys = y[:]
        rng.shuffle(ys)
        r = pearson(rx, ranks(ys))
        if r is not None and abs(r) >= abs(rho) - 1e-12:
            extreme += 1
    by_task = {}
    for p in pairs:
        by_task.setdefault(p[0], []).append(p)
    tasks = list(by_task)
    boot = []
    for _ in range(n_boot):
        sample = [q for t in resample(tasks, rng) for q in by_task[t]]
        r = spearman([q[1] for q in sample], [q[2] for q in sample])
        if r is not None:
            boot.append(r)
    return {
        "n_pairs": len(pairs), "n_tasks": len(tasks), "rho": rho,
        "p_perm": (extreme + 1) / (n_perm + 1),
        "ci_lo": percentile(boot, 2.5), "ci_hi": percentile(boot, 97.5),
    }


# ----------------------------------------------------------------------------- main

def fmt(v, nd=3):
    return "NA" if v is None else f"{v:+.{nd}f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--out_dir", default=None, help="default: <results dir>/analysis")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with open(args.results) as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    ok = [t for t in tasks if t.get("status") == "ok"]
    skipped = Counter(t.get("status") for t in tasks if t.get("status") != "ok")
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.results)), "analysis")
    os.makedirs(out_dir, exist_ok=True)

    per_task = [analyze_task(t, args.boot, rng) for t in ok]

    # ---- CSVs
    eff_keys = list(per_task[0]["effects"]) if per_task else []
    conds = SUBSET_NAMES + CONTROL_NAMES
    with open(os.path.join(out_dir, "per_task.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_index", "task_type", "noise_floor"] + [f"f_{c}" for c in conds]
                   + [f"n_{c}" for c in conds] + eff_keys + [f"class_{x + y}" for x, y in PAIRS])
        for r in per_task:
            w.writerow([r["task_index"], r["task_type"], r["noise_floor"]]
                       + [r["rates"].get(c) for c in conds] + [r["n_per_condition"].get(c) for c in conds]
                       + [r["effects"][k]["value"] for k in eff_keys]
                       + [r["interaction_class"][x + y] for x, y in PAIRS])
    with open(os.path.join(out_dir, "memory_effects.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_index", "task_type", "label", "memory_id", "q_estimate", "similarity", "score",
                    "mem_success", "single", "single_ci_lo", "single_ci_hi", "loo", "loo_ci_lo", "loo_ci_hi",
                    "noise_floor"])
        for r in per_task:
            for x in LABELS:
                m, s, l = r["memories"].get(x, {}), r["effects"][f"single_{x}"], r["effects"][f"loo_{x}"]
                w.writerow([r["task_index"], r["task_type"], x, m.get("memory_id"), m.get("q_estimate"),
                            m.get("similarity"), m.get("score"), m.get("mem_success"),
                            s["value"], s["ci_lo"], s["ci_hi"], l["value"], l["ci_lo"], l["ci_hi"],
                            r["noise_floor"]])

    # ---- aggregates
    def collect(key):
        return [r["effects"][key]["value"] for r in per_task if r["effects"][key]["value"] is not None]

    agg = {}
    for k in eff_keys:
        vals = collect(k)
        agg[k] = {
            "mean": mean(vals), "n_tasks": len(vals),
            "frac_above_noise_floor": mean([1.0 if r["effects"][k]["above_noise_floor"] else 0.0
                                            for r in per_task if r["effects"][k]["value"] is not None]),
        }
    classes = Counter(c for r in per_task for c in r["interaction_class"].values() if c)

    corr = {}
    for xname in ("q_estimate", "similarity"):
        for eff in ("single", "loo"):
            pairs = [(r["task_index"], r["memories"].get(x, {}).get(xname), r["effects"][f"{eff}_{x}"]["value"])
                     for r in per_task for x in LABELS]
            corr[f"{xname}_vs_{eff}"] = spearman_test(pairs, args.perm, args.boot, rng)

    summary = {
        "results_file": os.path.abspath(args.results), "n_tasks_total": len(tasks), "n_tasks_ok": len(ok),
        "skipped": dict(skipped), "boot": args.boot, "perm": args.perm, "seed": args.seed,
        "median_noise_floor": percentile([r["noise_floor"] for r in per_task], 50) if per_task else None,
        "effects": agg, "interaction_classes": dict(classes), "spearman": corr,
        "shuffle_changes_prompt_frac": mean([1.0 if t.get("controls", {}).get("shuffle_changes_prompt") else 0.0
                                             for t in ok]),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "per_task.json"), "w") as f:
        json.dump(per_task, f, indent=1, default=str)

    # ---- report
    print(f"tasks: {len(tasks)} total, {len(ok)} analyzed, skipped: {dict(skipped) or 0}")
    if not per_task:
        return
    print(f"median noise floor (95th pct same-condition gap): {summary['median_noise_floor']:.3f}")
    print("\nmean effect over tasks (fraction of tasks with |effect| > noise floor):")
    for k in eff_keys:
        a = agg[k]
        print(f"  {k:16s} {fmt(a['mean'])}  ({a['frac_above_noise_floor']:.0%} of {a['n_tasks']})")
    print("\ninteraction classes (pairs over all tasks):", dict(classes))
    print("\nSpearman (pooled task x memory pairs; CI from resampling tasks):")
    for k, c in corr.items():
        if c.get("rho") is None:
            print(f"  {k:24s} rho=NA  (n={c['n_pairs']}) {c.get('note', '')}")
        else:
            print(f"  {k:24s} rho={c['rho']:+.3f}  95% CI [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}]  "
                  f"p_perm={c['p_perm']:.4f}  n={c['n_pairs']} pairs / {c['n_tasks']} tasks")
    print(f"\nwrote {out_dir}/per_task.csv, memory_effects.csv, per_task.json, summary.json")


if __name__ == "__main__":
    main()
