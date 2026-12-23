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
Log-odds versions of the interactions (lo_inter_*, lo_three_way) use smoothed log-odds log((k+.5)/(n-k+.5)),
where the 0%/100% ceiling does not manufacture "redundancy"; they get their own CIs and classes.
Overall test ("are interactions larger than noise?"): per task, I' S^-1 I over the 3 pairwise interactions with
their exact covariance, summed over tasks; p-value from a parametric bootstrap under each task's fitted
no-interaction model (the chi-square approximation is miscalibrated at R=16 and is reported only for reference).
Interactions are also split by pair type: same vs different source, and success/failure notes.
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


def logodds(k, n):
    """Smoothed log-odds of k successes in n tries (+0.5 each side, so 0/n and n/n stay finite)."""
    return math.log((k + 0.5) / (n - k + 0.5))


def lo_interactions(counts):
    """Pairwise interactions and the three-way term on the log-odds scale. counts: cond -> (k, n)."""
    L = {c: logodds(k, n) for c, (k, n) in counts.items() if n > 0}
    e = {}
    for x, y in PAIRS:
        need = (x + y, x, y, "none")
        e[f"lo_inter_{x}{y}"] = (L[x + y] - L[x] - L[y] + L["none"]) if all(c in L for c in need) else None
    e["lo_three_way"] = (L["ABC"] - L["AB"] - L["AC"] - L["BC"] + L["A"] + L["B"] + L["C"] - L["none"]
                         if all(c in L for c in SUBSET_NAMES) else None)
    return e


def var_prob(k, n):
    """Variance of a success rate, from the smoothed rate (never 0 at 0/n or n/n)."""
    p = (k + 0.5) / (n + 1.0)
    return p * (1 - p) / n


def var_lo(k, n):
    """Delta-method variance of the smoothed log-odds."""
    return 1.0 / (k + 0.5) + 1.0 / (n - k + 0.5)


def interaction_quad_form(counts, scale):
    """Per task: I' S^-1 I for the 3 pairwise interactions, S = their exact covariance under independent
    conditions. I_AB and I_AC share -A and +none, so Cov = Var(A) + Var(none); likewise for the other
    pairs. Under 'no interaction' this is ~ chi-square with 3 df. Returns (stat, df, z per pair)."""
    if not all(c in counts and counts[c][1] > 0 for c in SUBSET_NAMES[:7]):
        return None
    if scale == "prob":
        v = {c: var_prob(*counts[c]) for c in counts}
        f = {c: counts[c][0] / counts[c][1] for c in counts}
    else:
        v = {c: var_lo(*counts[c]) for c in counts}
        f = {c: logodds(*counts[c]) for c in counts}
    inter = [f[x + y] - f[x] - f[y] + f["none"] for x, y in PAIRS]
    var = [v[x + y] + v[x] + v[y] + v["none"] for x, y in PAIRS]
    shared = {(0, 1): "A", (0, 2): "B", (1, 2): "C"}  # AB&AC share A, AB&BC share B, AC&BC share C
    S = [[var[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
    for (i, j), c in shared.items():
        S[i][j] = S[j][i] = v[c] + v["none"]
    stat = sum(a * b for a, b in zip(inter, solve3(S, inter)))
    return stat, 3, [i / math.sqrt(s) for i, s in zip(inter, var)]


def solve3(S, b):
    """Solve S x = b for a 3x3 system (Gaussian elimination with partial pivoting)."""
    m = [row[:] + [bi] for row, bi in zip(S, b)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(3):
            if r != col:
                fac = m[r][col] / m[col][col]
                m[r] = [a - fac * c for a, c in zip(m[r], m[col])]
    return [m[i][3] / m[i][i] for i in range(3)]


def solve_n(S, b):
    """Solve S x = b for a small square system (Gaussian elimination with partial pivoting)."""
    n = len(b)
    m = [row[:] + [bi] for row, bi in zip(S, b)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                fac = m[r][col] / m[col][col]
                m[r] = [a - fac * c for a, c in zip(m[r], m[col])]
    return [m[i][n] / m[i][i] for i in range(n)]


NULL_CONDS = ["none", "A", "B", "C", "AB", "AC", "BC"]


def fit_no_interaction(counts, scale):
    """Least-squares fit of 'no pairwise interaction': y(S) = b0 + sum_{x in S} b_x over the 7 conditions
    none..BC, y = success rate (prob) or smoothed log-odds (lo). Returns the fitted success probability per
    condition, clipped away from 0 and 1."""
    X = [[1.0] + [1.0 if x in c and c != "none" else 0.0 for x in LABELS] for c in NULL_CONDS]
    y = [(counts[c][0] / counts[c][1]) if scale == "prob" else logodds(*counts[c]) for c in NULL_CONDS]
    XtX = [[sum(X[r][i] * X[r][j] for r in range(7)) for j in range(4)] for i in range(4)]
    Xty = [sum(X[r][i] * y[r] for r in range(7)) for i in range(4)]
    beta = solve_n(XtX, Xty)
    fit = {}
    for c, row in zip(NULL_CONDS, X):
        v = sum(b * xv for b, xv in zip(beta, row))
        p = v if scale == "prob" else 1.0 / (1.0 + math.exp(-v))
        fit[c] = min(0.995, max(0.005, p))
    return fit


def bootstrap_null_pvalue(task_counts, scale, n_sim, rng):
    """Parametric bootstrap for 'no pairwise interactions anywhere'. The statistic is the sum over tasks of
    the per-task quadratic form. Its null distribution is simulated from each task's fitted no-interaction
    model with the observed number of repeats, so it stays calibrated at small R, where the chi-square
    approximation is not (tested: 13% / 1% false-alarm rate instead of 5% at R=16)."""
    usable = [c for c in task_counts if interaction_quad_form(c, scale)]
    if not usable:
        return None, None
    observed = sum(interaction_quad_form(c, scale)[0] for c in usable)
    fits = [fit_no_interaction(c, scale) for c in usable]
    exceed = 0
    for _ in range(n_sim):
        total = 0.0
        for c, fit in zip(usable, fits):
            sim = {k: (sum(rng.random() < fit[k] for _ in range(c[k][1])), c[k][1]) for k in NULL_CONDS}
            total += interaction_quad_form(sim, scale)[0]
        exceed += total >= observed - 1e-12
    return observed, (exceed + 1) / (n_sim + 1)


def chi2_sf(x, df):
    """Upper tail of the chi-square distribution (regularized upper incomplete gamma, stdlib only)."""
    if x <= 0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    if z < a + 1:  # series for the lower tail
        term = total = 1.0 / a
        for k in range(1, 1000):
            term *= z / (a + k)
            total += term
            if term < total * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a)))
    # continued fraction for the upper tail (Lentz)
    tiny = 1e-300
    b, c, d = z + 1 - a, 1.0 / tiny, 1.0 / (z + 1 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return min(1.0, h * math.exp(-z + a * math.log(z) - math.lgamma(a)))


def binom_sf(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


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
    counts = {c: (int(sum(v)), len(v)) for c, v in outcomes.items()}
    point = effects_from_rates(f)
    point.update(lo_interactions(counts))

    # bootstrap: effect CIs and the noise floor
    boot = {k: [] for k in point}
    same_cond_gaps = []
    for _ in range(n_boot):
        rs = {c: resample(v, rng) for c, v in outcomes.items()}
        eb = effects_from_rates({c: mean(v) for c, v in rs.items()})
        eb.update(lo_interactions({c: (int(sum(v)), len(v)) for c, v in rs.items()}))
        for k, v in eb.items():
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
    # Same idea on the log-odds scale, where the 0%/100% ceiling does not squeeze effects.
    lo_class = {}
    for x, y in PAIRS:
        e = effects[f"lo_inter_{x}{y}"]
        lo_class[x + y] = (None if e["value"] is None else
                           "positive" if e["ci_excludes_0"] and e["value"] > 0 else
                           "negative" if e["ci_excludes_0"] and e["value"] < 0 else "unresolved")

    mems = {m["label"]: m for m in task["retrieval"]["selected"] if m["label"] in LABELS}
    pair_info = {}
    for x, y in PAIRS:
        mx, my = mems.get(x, {}), mems.get(y, {})
        sx, sy = mx.get("source"), my.get("source")
        ok_x, ok_y = mx.get("mem_success"), my.get("mem_success")
        pair_info[x + y] = {
            "same_source": (sx == sy) if sx is not None and sy is not None else None,
            "success_mix": (None if ok_x is None or ok_y is None else
                            "both_success" if ok_x and ok_y else "both_failure" if not (ok_x or ok_y) else "mixed"),
        }

    return {
        "task_index": task["task_index"], "task_type": task.get("task_type"),
        "n_per_condition": {c: len(v) for c, v in outcomes.items()}, "counts": counts,
        "rates": f, "noise_floor": noise_floor, "effects": effects, "interaction_class": inter_class,
        "lo_interaction_class": lo_class, "pair_info": pair_info,
        "n_sources": task["retrieval"].get("n_sources"),
        "quad_prob": interaction_quad_form(counts, "prob"),
        "quad_lo": interaction_quad_form(counts, "lo"),
        "memories": mems,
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
    ap.add_argument("--null_sim", type=int, default=2000, help="simulations for the overall interaction test")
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
    lo_classes = Counter(c for r in per_task for c in r["lo_interaction_class"].values() if c)

    # ---- the pilot's main question: are pairwise interactions larger than noise, over all tasks?
    beyond = {}
    for scale in ("prob", "lo"):
        qs = [r[f"quad_{scale}"] for r in per_task if r[f"quad_{scale}"]]
        stat, df = sum(q[0] for q in qs), sum(q[1] for q in qs)
        zs = [z for q in qs for z in q[2]]
        n_sig = sum(abs(z) > 1.96 for z in zs)
        key = "inter" if scale == "prob" else "lo_inter"
        task_means = [mean([r["effects"][f"{key}_{x}{y}"]["value"] for x, y in PAIRS]) for r in per_task
                      if all(r["effects"][f"{key}_{x}{y}"]["value"] is not None for x, y in PAIRS)]
        boot_means = [mean(resample(task_means, rng)) for _ in range(args.boot)] if task_means else []
        _, p_boot = bootstrap_null_pvalue([r["counts"] for r in per_task], scale, args.null_sim, rng)
        beyond[scale] = {
            "chi2": stat, "df": df, "p_value": p_boot, "p_value_method": f"parametric bootstrap, {args.null_sim} sims",
            "p_chi2_approx": chi2_sf(stat, df) if df else None,
            "n_interactions": len(zs), "n_abs_z_gt_1.96": n_sig, "expected_by_chance": 0.05 * len(zs),
            "p_more_than_chance_approx": binom_sf(n_sig, len(zs), 0.05) if zs else None,
            "mean_interaction": mean(task_means),
            "mean_ci_lo": percentile(boot_means, 2.5), "mean_ci_hi": percentile(boot_means, 97.5),
        }

    # ---- interactions by pair type (same vs different source; success/failure notes)
    by_pair_type = {}
    for r in per_task:
        for x, y in PAIRS:
            info = r["pair_info"][x + y]
            for group in (f"same_source={info['same_source']}", f"success_mix={info['success_mix']}"):
                d = by_pair_type.setdefault(group, {"prob": [], "lo": []})
                for scale, key in (("prob", "inter"), ("lo", "lo_inter")):
                    v = r["effects"][f"{key}_{x}{y}"]["value"]
                    if v is not None:
                        d[scale].append(v)
    by_pair_type = {g: {"n_pairs": len(d["prob"]), "mean_inter_prob": mean(d["prob"]),
                        "mean_inter_lo": mean(d["lo"])} for g, d in sorted(by_pair_type.items())}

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
        "effects": agg, "interaction_classes": dict(classes), "lo_interaction_classes": dict(lo_classes),
        "beyond_noise": beyond, "by_pair_type": by_pair_type, "spearman": corr,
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
    print("log-odds interaction classes:", dict(lo_classes))
    print("\nARE INTERACTIONS LARGER THAN NOISE? (all tasks x 3 pairs; exact within-task covariance)")
    for scale, name in (("prob", "success-rate scale"), ("lo", "log-odds scale")):
        b = beyond[scale]
        if not b["df"]:
            print(f"  {name}: not enough data")
            continue
        print(f"  {name:18s} stat={b['chi2']:.1f} ({b['df']} df), p={b['p_value']:.4g} (bootstrap) | "
              f"|z|>1.96 in {b['n_abs_z_gt_1.96']}/{b['n_interactions']} (chance: {b['expected_by_chance']:.1f}, "
              f"rough, normal approx.) | mean interaction {fmt(b['mean_interaction'])} "
              f"[{fmt(b['mean_ci_lo'])}, {fmt(b['mean_ci_hi'])}]")
    print("\ninteractions by pair type (mean over pairs):")
    for g, d in by_pair_type.items():
        print(f"  {g:28s} n={d['n_pairs']:3d}  success-rate {fmt(d['mean_inter_prob'])}  log-odds {fmt(d['mean_inter_lo'])}")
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
