"""
Generate a FAKE results.jsonl in the exact format of memrl/run/limitation_experiment.py, from a known
ground truth, to test analysis/analyze_limitation.py before real data exists. Not experimental data.

Ground truth per task: success probability of a memory subset S is
    p(S) = clip(p0 + sum_{x in S} e_x + sum_{pairs xy in S} I_xy)
with scenarios cycling through: complementary (I_AB > 0), redundant (A and B each help, together no
better than one), conflict (together worse than A alone), additive (no interactions).
Q estimates are a noisy increasing function of the true single effects, so Spearman(Q, effect) > 0.

  python analysis/make_fake_results.py --out DIR [--tasks 12] [--repeats 4] [--seed 0]
writes DIR/results.jsonl and DIR/truth.json.
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_limitation import LABELS, PAIRS, SUBSET_NAMES, effects_from_rates  # noqa: E402

SCENARIOS = {
    #                 e_A   e_B   I_AB
    "complementary": (0.10, 0.10, +0.30),
    "redundant":     (0.30, 0.30, -0.30),
    "conflict":      (0.30, 0.10, -0.50),
    "additive":      (0.20, 0.10, 0.00),
}
TASK_TYPES = ["pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
              "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place"]


def clip(p):
    return min(0.99, max(0.01, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", type=int, default=12)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    lines, truth = [], {}
    names = list(SCENARIOS)
    for ti in range(args.tasks):
        scen = names[ti % len(names)]
        e_a, e_b, i_ab = SCENARIOS[scen]
        e = {"A": e_a, "B": e_b, "C": rng.uniform(-0.10, 0.10)}
        inter = {"AB": i_ab, "AC": 0.0, "BC": 0.0}
        p0 = rng.uniform(0.25, 0.35)
        p = {}
        for s in SUBSET_NAMES:
            members = [] if s == "none" else list(s)
            p[s] = clip(p0 + sum(e[x] for x in members)
                        + sum(inter[x + y] for x, y in PAIRS if x in members and y in members))
        p["ABC_shuffled"] = p["ABC"]            # true order effect 0
        p["other_type"] = clip(p0 - 0.05)       # irrelevant memories slightly hurt

        mems = [{
            "label": x, "memory_id": f"fake-{ti}-{x}",
            "similarity": rng.uniform(0.62, 0.9),
            "q_estimate": 2.0 * e[x] + rng.gauss(0, 0.05),
            "score": 0.0, "similarity_z": 0.0, "q_z": 0.0, "mem_success": x != "C",
            "source": "srcAB" if x in "AB" else "srcC",  # A and B share a source, C does not
            "content_sha1": "", "content_preview": "FAKE",
        } for x in LABELS]

        slots, s_idx = [], 0
        conds = SUBSET_NAMES + ["ABC_shuffled", "other_type"]
        for r in range(args.repeats):
            for c in conds:
                succ = rng.random() < p[c]
                slots.append({"slot": s_idx, "condition": c, "repeat": r, "memory_ids": [],
                              "success": succ, "steps": rng.randint(5, 15) if succ else 30, "same_game": True})
                s_idx += 1
        if ti == 1:  # exercise missing-slot handling
            slots[0].update(success=None, steps=None, missing=True)
            slots[0].pop("same_game")

        lines.append({
            "task_index": ti, "gamefile": f"FAKE/{ti}", "task_type": TASK_TYPES[ti % 6],
            "task_description": "FAKE", "repeats": args.repeats, "temperature": 0.7, "max_steps": 30,
            "retrieval": {"n_selected": 3, "n_sources": 2, "selected": mems},
            "controls": {"shuffled_order": ["B", "C", "A"], "shuffle_changes_prompt": True,
                         "other_type": {"donor_gamefile": "FAKE", "donor_task_type": "x", "memories": []}},
            "slots": slots, "missing_slots": [0] if ti == 1 else [], "q_unchanged": True, "status": "ok",
        })
        truth[ti] = {"scenario": scen, "p": p, "effects": effects_from_rates(p),
                     "q": {m["label"]: m["q_estimate"] for m in mems}}

    # one skipped task, as the experiment writes when fewer than 3 memories are retrieved
    lines.append({"task_index": args.tasks, "gamefile": "FAKE/skip", "task_type": TASK_TYPES[0],
                  "retrieval": {"n_selected": 1, "selected": []}, "status": "skipped_fewer_than_3_memories"})

    with open(os.path.join(args.out, "results.jsonl"), "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    with open(os.path.join(args.out, "truth.json"), "w") as f:
        json.dump(truth, f, indent=1)
    print(f"FAKE data: {args.tasks} tasks x 10 conditions x R={args.repeats} -> {args.out}/results.jsonl")


if __name__ == "__main__":
    main()
