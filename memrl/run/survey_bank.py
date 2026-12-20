"""
Bank survey (no LLM, no GPU): what would MemRL retrieve for each valid_seen task?

For every valid_seen task, run MemRL's own retrieve_query on a frozen copy of a bank snapshot and record:
  - the top-3 memories MemRL would inject (memory_id, similarity, Q, success label, source key)
  - the wider ranked candidate list (same candidate pool, just more of the ranking returned)
  - whether a top-3 with 3 *different* sources exists in that ranking, and which one

"Source" = the stored task description (dict_memory key) a memory is filed under. MemRL files a new memory
under an existing key when the task descriptions are >= add_similarity_threshold (0.90) similar, so memories
from repeat plays of one training game share a key, and they also share one similarity score.

Writes survey.jsonl (one line per task) and survey_summary.json. Nothing in the bank changes: the snapshot is
copied first and all write methods are blocked, exactly as in limitation_experiment.py.

Run from memrl/:
  python run/survey_bank.py --snapshot <.../local_cache/snapshot[/N]> --out_dir results/survey/<name>
"""

import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "run"))

from memrl.configs.config import MempConfig
from memrl.agent.memp_agent import MempAgent
from memrl.run.alfworld_rl_runner import AlfworldRunner
from limitation_experiment import (
    prepare_snapshot, build_services, block_writes, describe_games, task_type_of, norm,
    mem_success, setup_logging, git_commit, logger,
)


def key_hash(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]


def ranked(memory_service, desc, k, threshold, topk):
    """retrieve_query with rl_config.topk temporarily raised: same candidate pool, longer ranking."""
    old = memory_service.rl_config.topk
    memory_service.rl_config.topk = topk
    try:
        res = memory_service.retrieve_query(desc, k=k, threshold=threshold)
    finally:
        memory_service.rl_config.topk = old
    return list(res[0]["selected"]) if isinstance(res, tuple) else []


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(project_root / "configs" / "rl_alf_config.bank.yaml"))
    p.add_argument("--snapshot", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--wide_topk", type=int, default=15, help="how much of the ranking to return per task")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = MempConfig.from_yaml(args.config)
    threshold = getattr(cfg.rl_config, "sim_threshold", getattr(cfg.rl_config, "tau", 0.0))
    k = cfg.memory.k_retrieve
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir)

    snap_src, snap_copy = prepare_snapshot(args.snapshot, out_dir)
    llm, memory_service, _ = build_services(cfg, 0.0, out_dir / "local_cache")  # LLM is never called
    ckpt_id = memory_service.load_checkpoint_snapshot(str(snap_copy))
    block_writes(memory_service)
    key_of = {mid: key for key, mids in memory_service.dict_memory.items() for mid in mids}
    n_keys, n_mems = len(memory_service.dict_memory), len(key_of)
    logger.info("Bank %s (section %s): %d keys, %d memories", snap_src, ckpt_id, n_keys, n_mems)

    with open(project_root / cfg.experiment.few_shot_path, "r", encoding="utf-8") as f:
        agent = MempAgent(llm_provider=llm, few_shot_examples=json.load(f))
    runner = AlfworldRunner(
        agent=agent, root=project_root, env_config=project_root / "configs" / "envs" / "alfworld.yaml",
        memory_service=memory_service, exp_name="survey", ck_dir=out_dir / "runner_cache",
        random_seed=args.seed, num_section=1, batch_size=cfg.experiment.batch_size,
        max_steps=cfg.experiment.max_steps, rl_config=cfg.rl_config, retrieve_k=k, mode="test",
        dataset_ratio=cfg.experiment.dataset_ratio, ckpt_resume_enabled=False,
    )
    valid = sorted(runner.valid_game_files)
    descs = describe_games(runner, valid)

    def mem_row(m):
        mid = m.get("memory_id")
        return {"memory_id": mid, "source": key_hash(key_of.get(mid, f"?{mid}")),
                "similarity": float(m.get("similarity", float("nan"))),
                "q_estimate": float(m.get("q_estimate", float("nan"))),
                "score": float(m.get("score", float("nan"))), "mem_success": mem_success(m)}

    rows, prefix_mismatch = [], 0
    with open(out_dir / "survey.jsonl", "w") as out:
        for ti, gf in enumerate(valid):
            desc = descs[norm(gf)]
            top3 = [mem_row(m) for m in ranked(memory_service, desc, k, threshold, cfg.rl_config.topk)]
            wide = [mem_row(m) for m in ranked(memory_service, desc, k, threshold, args.wide_topk)]
            # Check: the wide ranking must start with exactly MemRL's top-3.
            same_prefix = [m["memory_id"] for m in wide[:len(top3)]] == [m["memory_id"] for m in top3]
            prefix_mismatch += not same_prefix
            distinct, seen = [], set()
            for m in wide:  # greedy in MemRL's rank order, one memory per source
                if m["source"] not in seen:
                    distinct.append(m)
                    seen.add(m["source"])
                if len(distinct) == 3:
                    break
            row = {
                "task_index": ti, "gamefile": gf, "task_type": task_type_of(gf),
                "n_top": len(top3), "n_candidates_returned": len(wide),
                "top3": top3, "top3_distinct_sources": len({m["source"] for m in top3}),
                "top3_n_success_mems": sum(m["mem_success"] for m in top3),
                "distinct_source_top3": distinct if len(distinct) == 3 else None,
                "wide_prefix_matches_memrl": same_prefix,
            }
            rows.append(row)
            out.write(json.dumps(row) + "\n")

    by_type = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        c = by_type[r["task_type"]]
        c["tasks"] += 1
        c["has_3"] += r["n_top"] >= 3
        c["top3_all_distinct"] += r["n_top"] >= 3 and r["top3_distinct_sources"] == 3
        c["distinct_top3_exists"] += r["distinct_source_top3"] is not None
    summary = {
        "snapshot": str(snap_src), "checkpoint_id": ckpt_id, "git_commit": git_commit(),
        "bank_keys": n_keys, "bank_memories": n_mems, "k_retrieve": k, "topk": cfg.rl_config.topk,
        "sim_threshold": threshold, "num_valid_seen": len(valid),
        "tasks_with_3_memories": sum(r["n_top"] >= 3 for r in rows),
        "top3_sources_hist": dict(collections.Counter(r["top3_distinct_sources"] for r in rows if r["n_top"] >= 3)),
        "top3_success_mems_hist": dict(collections.Counter(r["top3_n_success_mems"] for r in rows if r["n_top"] >= 3)),
        "tasks_with_distinct_source_top3": sum(r["distinct_source_top3"] is not None for r in rows),
        "wide_prefix_mismatches": prefix_mismatch,
        "by_task_type": {t: dict(c) for t, c in sorted(by_type.items())},
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "survey_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("SUMMARY %s", json.dumps(summary))
    if prefix_mismatch:
        logger.error("wide ranking did not start with MemRL's top-3 for %d tasks", prefix_mismatch)
        sys.exit(1)


if __name__ == "__main__":
    main()
