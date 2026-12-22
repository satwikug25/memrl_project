"""
Limitation experiment: do the memories MemRL injects contribute independently?

For each valid_seen task:
  1. Retrieve MemRL's top-3 memories once from a frozen bank snapshot (same retrieve_query MemRL uses:
     similarity filter, then similarity+Q rerank). Label them A, B, C in MemRL's rank order and record
     memory_id, similarity, q_estimate and score.
  2. Run the same game file in many parallel slots, one slot per (condition, repeat):
        none, A, B, C, AB, AC, BC, ABC            all 8 subsets of {A, B, C}
        ABC_shuffled                              control: same 3 memories, different prompt order
        other_type                                control: top-3 memories retrieved for a task of a different type
     All slots run in one batch at the given temperature (default 0.7), so repeats differ only by sampling.
  3. Write one JSON line per task with success and steps per slot.

Nothing is learned during the experiment: Q-values are never updated and no memories are added.
MemoryService write methods are replaced by functions that raise, and the bank is loaded from a private
copy of the snapshot, so the original snapshot is never touched.

Run from memrl/ (vLLM must be serving the config's model):
  python run/limitation_experiment.py --snapshot <.../local_cache/snapshot[/N]> --num_tasks 2 --repeats 4
"""

import argparse
import gzip
import hashlib
import itertools
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from memrl.configs.config import MempConfig
from memrl.providers.llm import OpenAILLM
from memrl.providers.embedding import OpenAIEmbedder
from memrl.service.memory_service import MemoryService
from memrl.service.strategies import BuildStrategy, RetrieveStrategy, UpdateStrategy, StrategyConfiguration
from memrl.agent.memp_agent import MempAgent
from memrl.run.alfworld_rl_runner import AlfworldRunner

logger = logging.getLogger("limitation")

LABELS = ["A", "B", "C"]
SUBSETS = {
    "none": [], "A": ["A"], "B": ["B"], "C": ["C"],
    "AB": ["A", "B"], "AC": ["A", "C"], "BC": ["B", "C"], "ABC": ["A", "B", "C"],
}
CONDITIONS = list(SUBSETS) + ["ABC_shuffled", "other_type"]

# Every MemoryService method that can change Q-values or the bank.
WRITE_METHODS = (
    "update_values", "update_value", "add_memories", "add_memory", "build_memory", "build_memories",
    "update_memory", "update_memories", "save_checkpoint_snapshot",
)


# ----------------------------------------------------------------------------- helpers

def task_description_from_obs(obs: str) -> str:
    # Same as AlfworldRunner._sample_from_batch: drop the intro paragraph, keep room + task.
    return "\n".join(obs.split("\n\n")[1:])


def task_type_of(gamefile: str) -> str:
    # e.g. .../valid_seen/pick_heat_then_place_in_recep-Egg-None-Microwave-12/trial_xxx/game.tw-pddl
    return gamefile.split("/")[-3].split("-")[0]


def norm(path: str) -> str:
    return os.path.normpath(os.path.abspath(path))


def mem_success(mem) -> bool:
    md = mem.get("metadata")
    if hasattr(md, "model_extra"):
        return bool((md.model_extra or {}).get("success", False))
    if isinstance(md, dict):
        return bool(md.get("success", False))
    return False


def source_key_map(memory_service) -> dict:
    """memory_id -> short hash of the stored task description (dict_memory key) it is filed under.
    MemRL files a memory under an existing key when descriptions are >= add_similarity_threshold similar,
    so memories sharing a key come from similar tasks and share one similarity score."""
    return {mid: hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
            for key, mids in (getattr(memory_service, "dict_memory", {}) or {}).items() for mid in mids}


def describe_mem(label, mem, source_of=None) -> dict:
    content = mem.get("content") or ""
    return {
        "label": label,
        "memory_id": mem.get("memory_id"),
        "source": (source_of or {}).get(mem.get("memory_id")),
        "similarity": float(mem.get("similarity", float("nan"))),
        "q_estimate": float(mem.get("q_estimate", float("nan"))),
        "score": float(mem.get("score", float("nan"))),
        "similarity_z": float(mem.get("similarity_z", float("nan"))),
        "q_z": float(mem.get("q_z", float("nan"))),
        "mem_success": mem_success(mem),
        "content_sha1": hashlib.sha1(content.encode("utf-8")).hexdigest(),
        "content_preview": content[:300],
    }


def retrieve_top(memory_service, desc, k, threshold):
    """MemRL's own retrieval. Returns retrieve_query()['selected'] (at most rl_config.topk memories)."""
    res = memory_service.retrieve_query(desc, k=k, threshold=threshold)
    if isinstance(res, tuple):
        return list(res[0]["selected"])
    return []  # early-return paths (empty bank, nothing above threshold) return a bare dict


def rendered_order(order, by_label):
    # MempAgent._construct_messages shows successful memories first, then failed ones,
    # each group in list order. This is the order the LLM actually sees.
    return [l for l in order if mem_success(by_label[l])] + [l for l in order if not mem_success(by_label[l])]


def choose_shuffle(by_label, rng):
    """Pick a permutation of A,B,C whose rendered prompt order differs from ABC's, if one exists."""
    base = rendered_order(LABELS, by_label)
    perms = [list(p) for p in itertools.permutations(LABELS) if list(p) != LABELS]
    rng.shuffle(perms)
    for p in perms:
        if rendered_order(p, by_label) != base:
            return p, True
    return ["C", "B", "A"], False


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=project_root, text=True).strip()
    except Exception:
        return "unknown"


# ----------------------------------------------------------------------------- setup

def setup_logging(out_dir: Path):
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    for h in (logging.FileHandler(out_dir / "experiment.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        root.addHandler(h)


def prepare_snapshot(src: str, out_dir: Path):
    """Resolve the snapshot dir (accepts .../snapshot or .../snapshot/N), copy it into out_dir and
    point the copy's snapshot_meta.json at the copy. The loader prefers absolute paths from the meta
    file when they exist, so without this it would open the original bank in place."""
    src_p = Path(src).resolve()
    if not (src_p / "snapshot_meta.json").exists():
        if (src_p / "snapshot").is_dir():
            src_p = src_p / "snapshot"
        epochs = sorted(int(p.name) for p in src_p.iterdir() if p.is_dir() and p.name.isdigit())
        if not epochs:
            raise FileNotFoundError(f"No snapshot found under {src}")
        src_p = src_p / str(epochs[-1])
    dst = out_dir / "bank_copy"
    if not dst.exists():
        shutil.copytree(src_p, dst)
    meta_path = dst / "snapshot_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["cube_dir"] = str(dst / "cube")
        meta["qdrant_dir"] = str(dst / "qdrant")
        meta["copied_from"] = str(src_p)
        meta_path.write_text(json.dumps(meta, indent=2))
    return src_p, dst


def build_services(cfg, temperature, cache_dir: Path):
    """Mirrors run/run_alfworld.py main(): same providers, MOS config and MemoryService arguments."""
    llm = OpenAILLM(
        api_key=cfg.llm.api_key, base_url=cfg.llm.base_url, model=cfg.llm.model,
        default_temperature=temperature, default_max_tokens=cfg.llm.max_tokens,
        token_log_dir=str(cache_dir),
    )
    embedder = OpenAIEmbedder(
        api_key=cfg.embedding.api_key, base_url=cfg.embedding.base_url, model=cfg.embedding.model,
        max_text_len=getattr(cfg.embedding, "max_text_len", 4096), token_log_dir=str(cache_dir),
    )
    temp_dir = tempfile.mkdtemp(prefix="memp_limitation_")
    llm_cfg = {"model_name_or_path": cfg.llm.model, "api_key": cfg.llm.api_key, "api_base": cfg.llm.base_url}
    mos_config = {
        "chat_model": {"backend": "openai", "config": llm_cfg},
        "mem_reader": {
            "backend": "simple_struct",
            "config": {
                "llm": {"backend": "openai", "config": llm_cfg},
                "embedder": {
                    "backend": "universal_api",
                    "config": {
                        "provider": "openai", "model_name_or_path": cfg.embedding.model,
                        "api_key": cfg.embedding.api_key, "base_url": cfg.embedding.base_url,
                    },
                },
                "chunker": {"backend": "sentence", "config": {"chunk_size": 500}},
            },
        },
        "user_manager": {"backend": "sqlite", "config": {"db_path": os.path.join(temp_dir, "users.db")}},
        "top_k": 5,
    }
    mos_config_path = os.path.join(temp_dir, "mos_config.json")
    with open(mos_config_path, "w", encoding="utf-8") as f:
        json.dump(mos_config, f)
    memory_service = MemoryService(
        mos_config_path=mos_config_path,
        llm_provider=llm,
        embedding_provider=embedder,
        strategy_config=StrategyConfiguration(
            BuildStrategy(cfg.memory.build_strategy),
            RetrieveStrategy(cfg.memory.retrieve_strategy),
            UpdateStrategy(cfg.memory.update_strategy),
        ),
        user_id=f"alf_{os.getpid()}",
        num_workers=cfg.experiment.batch_size,
        max_keywords=cfg.memory.max_keywords,
        add_similarity_threshold=getattr(cfg.memory, "add_similarity_threshold", 0.9),
        enable_value_driven=cfg.experiment.enable_value_driven,
        rl_config=cfg.rl_config,
        db_max_concurrency=4,
        sim_norm_mean=getattr(cfg.memory, "sim_norm_mean", None),
        sim_norm_std=getattr(cfg.memory, "sim_norm_std", None),
    )
    return llm, memory_service, temp_dir


def block_writes(memory_service):
    def blocked(name):
        def f(*args, **kwargs):
            raise RuntimeError(f"MemoryService.{name} called during the limitation experiment (writes are blocked)")
        return f
    for name in WRITE_METHODS:
        if hasattr(memory_service, name):
            setattr(memory_service, name, blocked(name))


def describe_games(runner, gamefiles, chunk=8):
    """Reset each game once (no actions) to get the task description MemRL would retrieve with."""
    descs = {}
    todo = list(dict.fromkeys(gamefiles))
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        env = runner.envs_built(batch, task_type="eval")
        try:
            for res in env.reset():
                gf = res["info"].get("extra.gamefile") or res["info"].get("gamefile")
                descs[norm(gf)] = task_description_from_obs(res["obs"])
        finally:
            env.close()
    missing = [g for g in todo if norm(g) not in descs]
    for g in missing:  # fallback if the batch env did not map one game per slot
        env = runner.envs_built([g], task_type="eval")
        try:
            res = env.reset()[0]
            descs[norm(g)] = task_description_from_obs(res["obs"])
        finally:
            env.close()
    return descs


# ----------------------------------------------------------------------------- main

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(project_root / "configs" / "rl_alf_config.tiny.yaml"))
    p.add_argument("--snapshot", required=True, help="bank snapshot: .../local_cache/snapshot or .../snapshot/N")
    p.add_argument("--out_dir", default=None, help="default: results/limitation/<name>_<timestamp>; reuse to resume")
    p.add_argument("--name", default="limitation")
    p.add_argument("--repeats", type=int, default=4, help="R: repeats per condition")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max_steps", type=int, default=None, help="default: config experiment.max_steps")
    p.add_argument("--num_tasks", type=int, default=None, help="default: all valid_seen tasks")
    p.add_argument("--task_offset", type=int, default=0)
    p.add_argument("--task_indices", default=None, help="comma-separated indices into the sorted valid_seen list")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_trajectories", action="store_true", help="do not save per-slot action logs")
    p.add_argument("--max_parallel", type=int, default=None,
                   help="max slots per env batch (each batch is one game); default: all of a task's slots at once")
    # Screening (off by default): pick pilot tasks whose success is neither ~0 nor ~1.
    p.add_argument("--screen", type=int, default=0,
                   help="number of candidate tasks to screen first (0 = no screening)")
    p.add_argument("--screen_repeats", type=int, default=8, help="repeats of 'none' and 'ABC' per candidate")
    p.add_argument("--screen_band", default="0.2,0.8",
                   help="keep candidates whose pooled none+ABC success rate is inside this band")
    p.add_argument("--pilot_tasks", type=int, default=10, help="tasks kept after screening")
    return p.parse_args()


def choose_candidates(task_info, n, rng):
    """Stratified sample: round-robin over task types, and within a type over the number of distinct
    sources in MemRL's top-3 (1, 2, 3), so every type and every source mix is represented."""
    buckets = {}
    for ti, info in task_info.items():
        buckets.setdefault(info["task_type"], {}).setdefault(info["n_sources"], []).append(ti)
    for by_src in buckets.values():
        for lst in by_src.values():
            rng.shuffle(lst)
    order, turn = [], {t: 0 for t in buckets}
    while len(order) < n and any(l for by_src in buckets.values() for l in by_src.values()):
        for t in sorted(buckets):  # one task per type per round
            srcs = [s for s in sorted(buckets[t]) if buckets[t][s]]
            if srcs and len(order) < n:
                s = srcs[turn[t] % len(srcs)]  # rotate through this type's source mixes
                turn[t] += 1
                order.append(buckets[t][s].pop())
    return order


def select_pilot(screen_rows, k, band):
    """Keep tasks whose pooled rate is inside the band, round-robin over task types (each type's tasks
    ordered by closeness to 0.5, preferring an unseen source count). If fewer than k pass, fill with the
    closest-to-0.5 of the rest and mark them."""
    lo, hi = band
    inside = [r for r in screen_rows if lo <= r["pooled_rate"] <= hi]
    by_type = {}
    for r in sorted(inside, key=lambda r: abs(r["pooled_rate"] - 0.5)):
        by_type.setdefault(r["task_type"], []).append(r)
    chosen, seen_src = [], set()
    while len(chosen) < k and any(by_type.values()):
        for t in sorted(by_type):
            if not by_type[t] or len(chosen) >= k:
                continue
            lst = by_type[t]
            pick = next((r for r in lst if r["n_sources"] not in seen_src), lst[0])
            lst.remove(pick)
            seen_src.add(pick["n_sources"])
            if len(seen_src) == 3:
                seen_src = set()
            chosen.append(dict(pick, in_band=True))
    if len(chosen) < k:
        rest = sorted((r for r in screen_rows if r not in inside), key=lambda r: abs(r["pooled_rate"] - 0.5))
        chosen += [dict(r, in_band=False) for r in rest[:k - len(chosen)]]
    return chosen


def screen_tasks(args, cfg, runner, memory_service, valid, source_of, threshold, out_dir, rng):
    """Screening phase. For every valid_seen task, retrieve MemRL's top-3 (to know its source mix); pick
    args.screen stratified candidates; play each in 'none' and 'ABC' args.screen_repeats times; keep
    args.pilot_tasks tasks with pooled success inside the band. Writes screen.jsonl and selection.json."""
    band = tuple(float(x) for x in args.screen_band.split(","))
    descs = describe_games(runner, valid)
    task_info = {}
    for ti, gf in enumerate(valid):
        mems = retrieve_top(memory_service, descs[norm(gf)], cfg.memory.k_retrieve, threshold)[:3]
        if len(mems) == 3:
            task_info[ti] = {"task_type": task_type_of(gf), "mems": mems,
                             "n_sources": len({source_of.get(m.get("memory_id")) for m in mems}),
                             "n_success_mems": sum(mem_success(m) for m in mems)}
    candidates = choose_candidates(task_info, args.screen, rng)
    logger.info("Screening %d candidates (none + ABC, %d repeats each): %s",
                len(candidates), args.screen_repeats, candidates)

    screen_path = out_dir / "screen.jsonl"
    rows = []
    if screen_path.exists():
        with open(screen_path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    done = {r["task_index"] for r in rows}
    for ti in candidates:
        if ti in done:
            continue
        info = task_info[ti]
        slots = [(r, c) for r in range(args.screen_repeats) for c in ("none", "ABC")]
        by_slot = run_slots(runner, valid[ti], [[] if c == "none" else info["mems"] for _, c in slots],
                            args.max_parallel)
        wins = {"none": 0, "ABC": 0}
        n = {"none": 0, "ABC": 0}
        for s, (_, c) in enumerate(slots):
            t = by_slot.get(s)
            if t is not None:
                n[c] += 1
                wins[c] += bool(t["success"])
        row = {"task_index": ti, "gamefile": valid[ti], "task_type": info["task_type"],
               "n_sources": info["n_sources"], "n_success_mems": info["n_success_mems"],
               "memory_ids": [m.get("memory_id") for m in info["mems"]],
               "none": f"{wins['none']}/{n['none']}", "ABC": f"{wins['ABC']}/{n['ABC']}",
               "pooled_rate": (wins["none"] + wins["ABC"]) / max(1, n["none"] + n["ABC"])}
        rows.append(row)
        with open(screen_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        logger.info("[screen %d] %s sources=%d none=%s ABC=%s pooled=%.2f", ti, row["task_type"],
                    row["n_sources"], row["none"], row["ABC"], row["pooled_rate"])

    chosen = select_pilot(rows, args.pilot_tasks, band)
    selection = {"band": band, "pilot_tasks": args.pilot_tasks, "screen_repeats": args.screen_repeats,
                 "n_screened": len(rows), "n_in_band": sum(band[0] <= r["pooled_rate"] <= band[1] for r in rows),
                 "task_indices": [r["task_index"] for r in chosen], "chosen": chosen}
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2))
    logger.info("Selected %d pilot tasks (%d of %d screened were in band %s): %s",
                len(chosen), selection["n_in_band"], len(rows), band, selection["task_indices"])
    return selection["task_indices"]


def run_slots(runner, gamefile, mems_per_slot, max_parallel):
    """Run one game in len(mems_per_slot) slots, in batches of at most max_parallel (all slots of a batch
    play the same game). Returns {slot index: trajectory dict}."""
    n = len(mems_per_slot)
    step = max_parallel or n
    by_slot = {}
    for start in range(0, n, step):
        chunk = mems_per_slot[start:start + step]
        runner.forced_mems_per_slot = chunk
        env = None
        try:
            env = runner.envs_built([gamefile] * len(chunk), task_type="eval")
            for t in runner._sample_from_batch(env):
                by_slot[start + t["slot"]] = t
        finally:
            runner.forced_mems_per_slot = None
            if env is not None:
                env.close()
    return by_slot


def main():
    args = parse_args()
    cfg = MempConfig.from_yaml(args.config)
    max_steps = args.max_steps or cfg.experiment.max_steps
    threshold = getattr(cfg.rl_config, "sim_threshold", getattr(cfg.rl_config, "tau", 0.0))

    out_dir = Path(args.out_dir) if args.out_dir else (
        project_root / "results" / "limitation" / f"{args.name}_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir)
    results_path = out_dir / "results.jsonl"
    traj_path = out_dir / "trajectories.jsonl.gz"

    rng = random.Random(args.seed)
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

        with open(project_root / cfg.experiment.few_shot_path, "r", encoding="utf-8") as f:
            agent = MempAgent(llm_provider=llm, few_shot_examples=json.load(f))
        runner = AlfworldRunner(
            agent=agent, root=project_root, env_config=project_root / "configs" / "envs" / "alfworld.yaml",
            memory_service=memory_service, exp_name=args.name, ck_dir=out_dir / "runner_cache",
            random_seed=args.seed, num_section=1, batch_size=cfg.experiment.batch_size, max_steps=max_steps,
            rl_config=cfg.rl_config, retrieve_k=cfg.memory.k_retrieve, mode="test",
            dataset_ratio=cfg.experiment.dataset_ratio, ckpt_resume_enabled=False,
        )

        valid = sorted(runner.valid_game_files)
        if args.task_indices:
            idxs = [int(x) for x in args.task_indices.split(",")]
        else:
            end = len(valid) if args.num_tasks is None else min(len(valid), args.task_offset + args.num_tasks)
            idxs = list(range(args.task_offset, end))

        # ---------------- optional screening: choose pilot tasks with mid-range success ----------------
        selection_path = out_dir / "selection.json"
        if args.screen and not args.task_indices:
            if selection_path.exists():
                idxs = json.loads(selection_path.read_text())["task_indices"]
                logger.info("Screening already done; using %s: %s", selection_path, idxs)
            else:
                idxs = screen_tasks(args, cfg, runner, memory_service, valid, source_of, threshold,
                                    out_dir, rng)

        done = set()
        if results_path.exists():
            with open(results_path) as f:
                done = {json.loads(line)["task_index"] for line in f if line.strip()}
            logger.info("Resuming: %d tasks already in %s", len(done), results_path)
        idxs = [i for i in idxs if i not in done]

        # One donor game per task type (first in sorted order) for the other_type control.
        types = sorted({task_type_of(g) for g in valid})
        donor_of_type = {t: next(g for g in valid if task_type_of(g) == t) for t in types}
        def donor_for(t):
            return donor_of_type[types[(types.index(t) + 1) % len(types)]]

        needed = [valid[i] for i in idxs] + [donor_for(task_type_of(valid[i])) for i in idxs]
        descs = describe_games(runner, needed)

        run_info = {
            "args": vars(args), "config": args.config, "llm_model": cfg.llm.model,
            "embedding_model": cfg.embedding.model, "git_commit": git_commit(),
            "snapshot_source": str(snap_src), "snapshot_checkpoint_id": ckpt_id,
            "bank_queries": n_queries, "bank_memories": n_mems,
            "retrieve_k": cfg.memory.k_retrieve, "topk": cfg.rl_config.topk, "sim_threshold": threshold,
            "weight_sim": cfg.rl_config.weight_sim, "weight_q": cfg.rl_config.weight_q,
            "max_steps": max_steps, "conditions": CONDITIONS, "num_valid_seen": len(valid),
            "task_indices": idxs, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (out_dir / f"run_info_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(run_info, indent=2))
        logger.info("Running %d tasks x %d conditions x %d repeats", len(idxs), len(CONDITIONS), args.repeats)

        for n_done, ti in enumerate(idxs, 1):
            t0 = time.time()
            gamefile = valid[ti]
            ttype = task_type_of(gamefile)
            desc = descs[norm(gamefile)]
            record = {
                "task_index": ti, "gamefile": gamefile, "task_type": ttype, "task_description": desc,
                "repeats": args.repeats, "temperature": args.temperature, "max_steps": max_steps,
            }

            mems = retrieve_top(memory_service, desc, cfg.memory.k_retrieve, threshold)
            record["retrieval"] = {
                "n_selected": len(mems),
                "n_sources": len({source_of.get(m.get("memory_id")) for m in mems[:3]}),
                "selected": [describe_mem(LABELS[j] if j < 3 else f"extra{j}", m, source_of)
                             for j, m in enumerate(mems)],
            }
            if len(mems) < 3:
                record["status"] = "skipped_fewer_than_3_memories"
                logger.info("[task %d] only %d memories retrieved; skipped", ti, len(mems))
                with open(results_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
                continue

            by_label = dict(zip(LABELS, mems[:3]))
            shuffled, shuffle_changes = choose_shuffle(by_label, rng)
            donor = donor_for(ttype)
            other = retrieve_top(memory_service, descs[norm(donor)], cfg.memory.k_retrieve, threshold)[:3]
            record["controls"] = {
                "shuffled_order": shuffled,
                "shuffled_rendered_order": rendered_order(shuffled, by_label),
                "abc_rendered_order": rendered_order(LABELS, by_label),
                "shuffle_changes_prompt": shuffle_changes,
                "other_type": {
                    "donor_gamefile": donor, "donor_task_type": task_type_of(donor),
                    "memories": [describe_mem(f"X{j}", m, source_of) for j, m in enumerate(other)],
                },
            }

            cond_mems = {c: [by_label[l] for l in SUBSETS[c]] for c in SUBSETS}
            cond_mems["ABC_shuffled"] = [by_label[l] for l in shuffled]
            cond_mems["other_type"] = other
            slots = [(r, c) for r in range(args.repeats) for c in CONDITIONS]

            all_ids = {m.get("memory_id") for ms in cond_mems.values() for m in ms}
            q_before = {mid: memory_service._q_cache.get(mid) for mid in all_ids}

            by_slot = run_slots(runner, gamefile, [cond_mems[c] for _, c in slots], args.max_parallel)
            slot_rows, traj_rows = [], []
            for s, (r, c) in enumerate(slots):
                t = by_slot.get(s)
                row = {"slot": s, "condition": c, "repeat": r,
                       "memory_ids": [m.get("memory_id") for m in cond_mems[c]]}
                if t is None:
                    row.update(success=None, steps=None, missing=True)
                else:
                    row.update(
                        success=bool(t["success"]), steps=int(t["steps"]),
                        same_game=(norm(t.get("gamefile") or gamefile) == norm(gamefile)
                                   and t["task_description"] == desc),
                    )
                    msgs = t["trajectory"]
                    start = next((k for k, m in enumerate(msgs) if m.get("role") == "user"
                                  and str(m.get("content", "")).startswith("Now, it's your turn")), 0)
                    traj_rows.append({"task_index": ti, "slot": s, "condition": c, "repeat": r,
                                      "success": row["success"], "messages": msgs[start:]})
                slot_rows.append(row)
            record["slots"] = slot_rows

            summary = {}
            for c in CONDITIONS:
                rows = [x for x in slot_rows if x["condition"] == c and x["success"] is not None]
                succ = sum(x["success"] for x in rows)
                summary[c] = {"n": len(rows), "successes": succ,
                              "rate": (succ / len(rows)) if rows else None,
                              "mean_steps": (sum(x["steps"] for x in rows) / len(rows)) if rows else None}
            record["summary"] = summary
            record["missing_slots"] = [x["slot"] for x in slot_rows if x.get("missing")]
            record["q_unchanged"] = all(memory_service._q_cache.get(m) == q for m, q in q_before.items())
            record["status"] = "ok"
            record["elapsed_s"] = round(time.time() - t0, 1)

            with open(results_path, "a") as f:
                f.write(json.dumps(record) + "\n")
            if not args.no_trajectories:
                with gzip.open(traj_path, "at") as f:
                    for row in traj_rows:
                        f.write(json.dumps(row) + "\n")

            logger.info("[task %d] (%d/%d) %s in %.0fs | %s | missing=%d q_unchanged=%s",
                        ti, n_done, len(idxs), ttype, record["elapsed_s"],
                        " ".join(f"{c}={summary[c]['successes']}/{summary[c]['n']}" for c in CONDITIONS),
                        len(record["missing_slots"]), record["q_unchanged"])
        logger.info("Done. Results: %s", results_path)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
