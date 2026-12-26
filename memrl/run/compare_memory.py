"""
Comparison: does MemRL's memory help at all on held-out games, at the settings of the limitation experiment?

Two conditions, frozen bank snapshot (no learning), every game played R times per condition:
  none    no memories in the prompt (forced empty memory list)
  memrl   MemRL's normal path: AlfworldRunner._sample_from_batch retrieves top-k with retrieve_query
          (similarity filter, similarity+Q rerank) from each slot's own observation

Splits: valid_seen (eval_in_distribution, 140 games) and/or valid_unseen (eval_out_of_distribution, 134).
Both are disjoint from the training games the bank was built on.

Batches hold different games (one copy of each). TextWorld's batch env plays exactly the listed games,
once each, in a shuffled order. That is harmless here: 'none' gives every slot the same (empty) memory list,
and 'memrl' retrieves from each slot's actual observation. Every episode is matched back to its game by the
gamefile the environment reports; missing or unexpected games are recorded and flagged.
Each batch is a single condition. Repeat r covers all games once per condition; the condition order
alternates between repeats so slow drift (e.g. API latency) does not line up with one condition.

Nothing is learned: MemoryService write methods raise, and the bank is a private copy of the snapshot.

Run from memrl/ (vLLM must be serving the config's model):
  python run/compare_memory.py --config configs/rl_alf_config.bank.yaml --snapshot <.../local_cache/snapshot> \
      --splits valid_seen --repeats 4 --temperature 0.7
Resumable: rerun with the same --out_dir; finished batches are skipped.
"""

import argparse
import gzip
import json
import logging
import math
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from limitation_experiment import (  # noqa: E402  (same setup code as the limitation experiment)
    block_writes, build_services, git_commit, mem_success, norm, prepare_snapshot, setup_logging,
    source_key_map, task_type_of,
)
from memrl.configs.config import MempConfig  # noqa: E402
from memrl.agent.memp_agent import MempAgent  # noqa: E402
from memrl.run.alfworld_rl_runner import AlfworldRunner  # noqa: E402

logger = logging.getLogger("compare")

CONDITIONS = ["none", "memrl"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(project_root / "configs" / "rl_alf_config.bank.yaml"))
    p.add_argument("--snapshot", required=True, help="bank snapshot: .../local_cache/snapshot or .../snapshot/N")
    p.add_argument("--out_dir", default=None, help="default: results/compare/<name>_<timestamp>; reuse to resume")
    p.add_argument("--name", default="compare")
    p.add_argument("--splits", default="valid_seen", help="comma-separated: valid_seen, valid_unseen")
    p.add_argument("--repeats", type=int, default=4, help="R: plays per game per condition")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--batch_size", type=int, default=35, help="max games per batch (split evenly)")
    p.add_argument("--max_steps", type=int, default=None, help="default: config experiment.max_steps")
    p.add_argument("--num_games", type=int, default=None, help="only the first N games of each split (testing)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (over games) for the summary CI")
    p.add_argument("--no_trajectories", action="store_true")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- planning

def even_chunks(items, max_size):
    """Split items into ceil(n/max_size) chunks whose sizes differ by at most one."""
    n = len(items)
    if n == 0:
        return []
    k = math.ceil(n / max_size)
    base, extra = divmod(n, k)
    out, start = [], 0
    for i in range(k):
        size = base + (1 if i < extra else 0)
        out.append(items[start:start + size])
        start += size
    return out


def plan_batches(games_by_split, repeats, batch_size):
    """List of batch dicts in run order. Within a repeat, each chunk is run under both conditions back to
    back; the order of the two conditions alternates with the repeat index."""
    plan = []
    for split, games in games_by_split.items():
        chunks = even_chunks(games, batch_size)
        for r in range(repeats):
            order = CONDITIONS if r % 2 == 0 else CONDITIONS[::-1]
            for ci, chunk in enumerate(chunks):
                for cond in order:
                    plan.append({"id": f"{split}|r{r}|c{ci}|{cond}", "split": split, "repeat": r,
                                 "chunk": ci, "condition": cond, "games": chunk})
    return plan


# ----------------------------------------------------------------------------- running

def flatten_mems(processed):
    """_sample_from_batch stores retrieved memories as {'successed': [...], 'failed': [...]} (prompt order:
    successes first). Return them as one list in that order."""
    if isinstance(processed, dict):
        return list(processed.get("successed", [])) + list(processed.get("failed", []))
    return list(processed or [])


def describe_retrieved(mem, source_of):
    return {
        "memory_id": mem.get("memory_id"),
        "source": source_of.get(mem.get("memory_id")),
        "similarity": float(mem.get("similarity", float("nan"))),
        "q_estimate": float(mem.get("q_estimate", float("nan"))),
        "score": float(mem.get("score", float("nan"))),
        "mem_success": mem_success(mem),
    }


def match_episodes(games, trajs, game_index, source_of):
    """Match returned trajectories to the batch's games by reported gamefile.
    Returns (episodes, missing_games, unexpected_gamefiles)."""
    expected = Counter(norm(g) for g in games)
    seen = Counter()
    episodes, unexpected = [], []
    for t in trajs:
        gf = t.get("gamefile")
        key = norm(gf) if gf else None
        if key is None or seen[key] >= expected.get(key, 0):
            unexpected.append(gf)
            continue
        seen[key] += 1
        mems = flatten_mems(t.get("retrieved_mems"))
        episodes.append({
            "gamefile": gf, "game_index": game_index.get(key), "task_type": task_type_of(gf),
            "success": bool(t["success"]), "steps": int(t["steps"]),
            "n_mems": len(mems), "mems": [describe_retrieved(m, source_of) for m in mems],
        })
    missing = [g for g in games if seen[norm(g)] < 1]
    return episodes, missing, unexpected


def run_batch(runner, batch):
    """Run one batch. 'none' forces an empty memory list in every slot; 'memrl' uses MemRL's retrieval."""
    games = batch["games"]
    runner.forced_mems_per_slot = [[] for _ in games] if batch["condition"] == "none" else None
    env = None
    try:
        env = runner.envs_built(list(games), task_type="eval")
        return runner._sample_from_batch(env)
    finally:
        runner.forced_mems_per_slot = None
        if env is not None:
            env.close()


# ----------------------------------------------------------------------------- summary

def binom_two_sided(k, n):
    """Exact two-sided sign-test p-value for k successes out of n at p=0.5."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    obs = pmf[k]
    return min(1.0, sum(p for p in pmf if p <= obs + 1e-12))


def summarize(records, boot, seed):
    """Per split: episode success rate per condition, paired per-game difference (memrl - none) with a
    95% bootstrap CI over games, and a sign test over games whose mean differs."""
    rng = random.Random(seed)
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # split -> game -> cond -> [success]
    steps = defaultdict(lambda: defaultdict(list))
    n_mems = defaultdict(list)
    ttype = {}
    for rec in records:
        for ep in rec["episodes"]:
            g = ep["gamefile"]
            per[rec["split"]][g][rec["condition"]].append(ep["success"])
            steps[rec["split"]][rec["condition"]].append(ep["steps"])
            ttype[g] = ep["task_type"]
            if rec["condition"] == "memrl":
                n_mems[rec["split"]].append(ep["n_mems"])
    out = {}
    for split, games in per.items():
        paired = [g for g, c in games.items() if c.get("none") and c.get("memrl")]
        mean = lambda xs: sum(xs) / len(xs)
        diffs = [mean(games[g]["memrl"]) - mean(games[g]["none"]) for g in paired]
        res = {}
        for cond in CONDITIONS:
            eps = [s for g in games.values() for s in g.get(cond, [])]
            res[cond] = {"episodes": len(eps), "successes": sum(eps),
                         "rate": (sum(eps) / len(eps)) if eps else None,
                         "mean_steps": mean(steps[split][cond]) if steps[split][cond] else None}
        if diffs:
            boots = sorted(mean([diffs[rng.randrange(len(diffs))] for _ in diffs]) for _ in range(boot))
            ci = [boots[int(0.025 * boot)], boots[min(boot - 1, int(0.975 * boot))]]
            better = sum(d > 0 for d in diffs)
            worse = sum(d < 0 for d in diffs)
            by_type = defaultdict(list)
            for g, d in zip(paired, diffs):
                by_type[ttype[g]].append(d)
            res["paired"] = {
                "games": len(paired), "mean_diff_memrl_minus_none": mean(diffs), "ci95_over_games": ci,
                "games_memrl_better": better, "games_memrl_worse": worse,
                "games_tied": len(diffs) - better - worse,
                "sign_test_p": binom_two_sided(better, better + worse),
                "by_task_type": {t: {"games": len(v), "mean_diff": mean(v)} for t, v in sorted(by_type.items())},
            }
        nm = n_mems[split]
        res["memrl_retrieved"] = {"episodes": len(nm), "with_0_mems": sum(1 for x in nm if x == 0),
                                  "mean_mems": mean(nm) if nm else None}
        out[split] = res
    return out


# ----------------------------------------------------------------------------- main

def main(argv=None):
    args = parse_args(argv)
    cfg = MempConfig.from_yaml(args.config)
    max_steps = args.max_steps or cfg.experiment.max_steps
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    for s in splits:
        if s not in ("valid_seen", "valid_unseen"):
            raise SystemExit(f"unknown split {s!r}")

    out_dir = Path(args.out_dir) if args.out_dir else (
        project_root / "results" / "compare" / f"{args.name}_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir)
    results_path = out_dir / "results.jsonl"
    traj_path = out_dir / "trajectories.jsonl.gz"
    random.seed(args.seed)

    snap_src, snap_copy = prepare_snapshot(args.snapshot, out_dir)
    logger.info("Bank snapshot %s copied to %s", snap_src, snap_copy)
    llm, memory_service, temp_dir = build_services(cfg, args.temperature, out_dir / "local_cache")
    try:
        ckpt_id = memory_service.load_checkpoint_snapshot(str(snap_copy))
        n_queries = len(getattr(memory_service, "dict_memory", {}) or {})
        n_mems = sum(len(v) for v in (memory_service.dict_memory or {}).values())
        logger.info("Loaded bank from section %s: %d task queries, %d memories", ckpt_id, n_queries, n_mems)
        block_writes(memory_service)
        source_of = source_key_map(memory_service)
        q_before = dict(memory_service._q_cache)

        with open(project_root / cfg.experiment.few_shot_path, "r", encoding="utf-8") as f:
            agent = MempAgent(llm_provider=llm, few_shot_examples=json.load(f))
        runner = AlfworldRunner(
            agent=agent, root=project_root, env_config=project_root / "configs" / "envs" / "alfworld.yaml",
            memory_service=memory_service, exp_name=args.name, ck_dir=out_dir / "runner_cache",
            random_seed=args.seed, num_section=1, batch_size=args.batch_size, max_steps=max_steps,
            rl_config=cfg.rl_config, retrieve_k=cfg.memory.k_retrieve, mode="test",
            dataset_ratio=cfg.experiment.dataset_ratio, ckpt_resume_enabled=False,
        )

        all_games = {"valid_seen": sorted(runner.valid_game_files), "valid_unseen": sorted(runner.test_game_files)}
        games_by_split = {s: all_games[s][:args.num_games] if args.num_games else all_games[s] for s in splits}
        game_index = {norm(g): i for s in splits for i, g in enumerate(all_games[s])}
        plan = plan_batches(games_by_split, args.repeats, args.batch_size)

        done = set()
        if results_path.exists():
            with open(results_path) as f:
                done = {json.loads(line)["batch"] for line in f if line.strip()}
            logger.info("Resuming: %d batches already in %s", len(done), results_path)

        run_info = {
            "args": vars(args), "config": args.config, "llm_model": cfg.llm.model,
            "embedding_model": cfg.embedding.model, "git_commit": git_commit(),
            "snapshot_source": str(snap_src), "snapshot_checkpoint_id": ckpt_id,
            "bank_queries": n_queries, "bank_memories": n_mems, "retrieve_k": cfg.memory.k_retrieve,
            "topk": cfg.rl_config.topk, "sim_threshold": getattr(cfg.rl_config, "sim_threshold", None),
            "weight_sim": cfg.rl_config.weight_sim, "weight_q": cfg.rl_config.weight_q,
            "epsilon": cfg.rl_config.epsilon, "max_steps": max_steps,
            "games": {s: len(g) for s, g in games_by_split.items()}, "batches": len(plan),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (out_dir / f"run_info_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(run_info, indent=2))
        logger.info("Plan: %s games, %d repeats, %d batches (%d done)",
                    run_info["games"], args.repeats, len(plan), len(done & {b["id"] for b in plan}))

        for n, batch in enumerate(plan, 1):
            if batch["id"] in done:
                continue
            t0 = time.time()
            trajs = run_batch(runner, batch)
            episodes, missing, unexpected = match_episodes(batch["games"], trajs, game_index, source_of)
            rec = {"batch": batch["id"], "split": batch["split"], "repeat": batch["repeat"],
                   "chunk": batch["chunk"], "condition": batch["condition"],
                   "temperature": args.temperature, "max_steps": max_steps,
                   "games": batch["games"], "episodes": episodes, "missing_games": missing,
                   "unexpected_gamefiles": unexpected, "elapsed_s": round(time.time() - t0, 1)}
            with open(results_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if not args.no_trajectories:
                with gzip.open(traj_path, "at") as f:
                    for t in trajs:
                        f.write(json.dumps({"batch": batch["id"], "condition": batch["condition"],
                                            "gamefile": t.get("gamefile"), "success": bool(t["success"]),
                                            "trajectory": t["trajectory"]}) + "\n")
            succ = sum(e["success"] for e in episodes)
            logger.info("[batch %d/%d] %s: %d/%d success, missing=%d unexpected=%d, %.0fs",
                        n, len(plan), batch["id"], succ, len(episodes), len(missing), len(unexpected),
                        rec["elapsed_s"])

        records = [json.loads(l) for l in open(results_path) if l.strip()]
        summary = summarize(records, args.boot, args.seed)
        summary["_checks"] = {
            "batches_planned": len(plan), "batches_written": len({r["batch"] for r in records}),
            "missing_games": sum(len(r["missing_games"]) for r in records),
            "unexpected_gamefiles": sum(len(r["unexpected_gamefiles"]) for r in records),
            "q_unchanged": all(memory_service._q_cache.get(k) == v for k, v in q_before.items()),
            "memrl_ids_same_across_repeats": memrl_retrieval_stable(records),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        logger.info("Summary: %s", json.dumps(summary, indent=2))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def memrl_retrieval_stable(records):
    """MemRL retrieval is deterministic (epsilon 0, frozen bank), so each game should get the same memory
    ids in every repeat. Returns the fraction of games for which that holds (None if no memrl episodes)."""
    ids = defaultdict(set)
    for r in records:
        if r["condition"] != "memrl":
            continue
        for e in r["episodes"]:
            ids[e["gamefile"]].add(tuple(m["memory_id"] for m in e["mems"]))
    if not ids:
        return None
    return sum(1 for v in ids.values() if len(v) == 1) / len(ids)


if __name__ == "__main__":
    main()
