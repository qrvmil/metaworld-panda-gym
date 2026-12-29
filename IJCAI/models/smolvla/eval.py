"""Evaluate the five-task and expanded SmolVLA banks in the same scene stream."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from benchmarks.sim import reset_msg
from models.smolvla.bank import BANK, HEADS, Bank
from models.smolvla.data import SOURCES, STATE_FIELDS, TARGETS, SmolTask, array_sha, need, read, sha
from models.smolvla.graph import Inference
from models.smolvla.policy import PROTOCOL, texts, vision
from models.smolvla.train import DATA, publish
from models.smolvla.worker import Pool

SEED = 7
REPLAN = 5
HORIZON = 400
WORKERS = 4
OFFSET = 20
N = 20
FULL = (*SOURCES, *TARGETS)
KEYS = {"auto_old": SOURCES, "auto_new": FULL}


def support(tid):
    return SmolTask(DATA / f"libero_90-{tid}")


def noise(tid, idx, step):
    return np.random.default_rng(SEED + tid * 1_000_000 + idx * 1000 + step).standard_normal(
        (50, 32), dtype=np.float32
    )


def states(pool, res, ids):
    vectors = []
    for i in ids:
        info = pool.tracks[i]
        need(
            info["state_fields"] == STATE_FIELDS and info["state_step"] == res[i][1],
            "Misaligned simulator observation",
        )
        vec = info["state"]
        need(
            vec.shape == (8,) and vec.dtype == np.float32 and np.isfinite(vec).all(), "Wrong simulator state"
        )
        vectors.append(vec)
    return np.stack(vectors)


def reset(pool, task, starts, mode):
    res = pool.call({i: reset_msg(task.meta, idx, SEED) + (mode,) for i, idx in enumerate(starts)})
    need(
        set(res) == set(range(WORKERS)) and all(step == 0 and not done for _, step, done in res.values()),
        "Invalid initial observations",
    )
    state = states(pool, res, range(WORKERS))
    signatures = [(array_sha(res[i][0]), array_sha(state[i])) for i in range(WORKERS)]
    return res, signatures


def encode(flow, res, indices):
    rgb = np.stack([res[i][0] for i in indices]).transpose(0, 1, 4, 2, 3).copy()
    if len(indices) < WORKERS:
        rgb = np.concatenate([rgb, np.repeat(rgb[:1], WORKERS - len(indices), axis=0)])
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        return vision(flow, torch.from_numpy(rgb).cuda())


def normalized(stats, state):
    mu, sd = [np.asarray(stats["state"][s], dtype=np.float32) for s in ("mean", "std")]
    return torch.from_numpy((state - mu) / sd).cuda()


def actions(stats, output):
    mu, sd = [np.asarray(stats["action"][s], dtype=np.float32) for s in ("mean", "std")]
    return output.float().cpu().numpy() * sd + mu


@torch.no_grad()
def rollout(bank, infer, pool, task, mode, starts):
    start = time.monotonic()
    res, initial = reset(pool, task, starts, mode)
    tokens = texts(bank.flow, [task.prompt] * WORKERS)
    need(mode in KEYS or mode == "single", "Unknown policy mode")
    keys = KEYS.get(mode)
    first = list(range(WORKERS))
    vis = encode(bank.flow, res, first)
    st = normalized(bank.stats, states(pool, res, first))
    if mode == "single":
        score = None
        selected = ["single"] * WORKERS
    else:
        score = bank.scores(vis, tokens, st, keys).float().cpu().numpy()
        need(score.shape == (WORKERS, len(keys)) and np.isfinite(score).all(), "Invalid router activation")
        selected = [keys[i] for i in score.argmax(1)]
    digests = [hashlib.sha256() for _ in starts]
    rows = []
    calls = 0
    while res:
        groups = defaultdict(list)
        for i in sorted(res):
            groups[selected[i]].append(i)
        commands = {}
        for head, idxs in groups.items():
            bank.activate(head)
            if calls == 0 and idxs == first:
                feat, s = vis, st
            else:
                feat = encode(bank.flow, res, idxs)
                s = normalized(bank.stats, states(pool, res, idxs))
            eps = np.stack([noise(task.id, starts[i], res[i][1]) for i in idxs])
            prediction = infer(feat, tokens, s, torch.from_numpy(eps).cuda(), head)
            plans = actions(bank.stats, prediction)
            need(plans.shape == (len(idxs), 50, 7) and np.isfinite(plans).all(), "Nonfinite policy")
            for i, plan in zip(idxs, plans):
                chunk = plan[: min(REPLAN, HORIZON - res[i][1])]
                digests[i].update(chunk.tobytes())
                commands[i] = ("step", chunk.tolist())
            calls += 1
        res = pool.call(commands)
        for i, (_, steps, success) in list(res.items()):
            need(pool.tracks[i]["state_step"] == steps, "Misaligned terminal state")
            if success or steps >= HORIZON:
                rows.append(
                    dict(
                        suite="libero_90",
                        task=task.id,
                        index=int(starts[i]),
                        mode=mode,
                        seed=SEED,
                        initial_sha=initial[i][0],
                        state_sha=initial[i][1],
                        action_sha=digests[i].hexdigest(),
                        success=bool(success),
                        steps=int(steps),
                        head=selected[i],
                        owner=bank.owner[selected[i]],
                        scores=None if score is None else dict(zip(map(str, keys), score[i].tolist())),
                    )
                )
                del res[i]
    elapsed = time.monotonic() - start
    need(sorted(r["index"] for r in rows) == sorted(starts), "Incomplete batch")
    for row in rows:
        row.update(batch_s=elapsed, batch_len=len(starts), batch_calls=calls)
    return sorted(rows, key=lambda r: r["index"])


def run_config(group, graph, require_heads=True):
    need(group in ("old", "new"), "Unknown task set")
    identity = {}
    if require_heads:
        complete = read(HEADS / "complete.json")
        need(
            complete["bank"] == sha(BANK / "meta.json")
            and complete["tasks"] == list(TARGETS)
            and complete["sources"] == list(SOURCES)
            and complete["heads"] == {str(t): sha(HEADS / f"t{t}/meta.json") for t in TARGETS},
            "Incomplete or modified bank",
        )
        identity = dict(bank=complete["bank"], added=sha(HEADS / "complete.json"))
    return dict(
        suite="libero_90",
        protocol=PROTOCOL,
        group=group,
        tasks=list(SOURCES if group == "old" else TARGETS),
        **identity,
        modes=list(KEYS),
        offset=OFFSET,
        trials=N,
        workers=WORKERS,
        seed=SEED,
        resolution=128,
        replan=REPLAN,
        horizon=HORIZON,
        flow_steps=10,
        graph=graph,
        device=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        raw="rgb128x2+eef6+gripper2",
        pair_modes=True,
    )


def validate_prefix(rows, plan):
    order = [(tid, mode, idx) for tid, mode, starts in plan for idx in starts]
    found = [(r["task"], r["mode"], r["index"]) for r in rows]
    need(len(rows) % WORKERS == 0 and found == order[: len(rows)], "Incomplete or unordered resume prefix")
    starts = {}
    for r in rows:
        key = (r["task"], r["index"])
        value = (r["initial_sha"], r["state_sha"])
        need(value == starts.setdefault(key, value), "RGB or state differs between before and after")
    return len(rows) // WORKERS


def make_bank():
    bank = Bank()
    bank.fit_sources()
    for t in TARGETS:
        bank.add(t)
        bank.fit(support(t))
    need(set(bank.owner) == set(bank.prototypes) == set(FULL), "Incomplete routing bank")
    return bank


def run(group, graph):
    torch.cuda.set_per_process_memory_fraction(0.34)
    torch.manual_seed(SEED)
    folder = Path("results") / f"smol-{group}"
    config = run_config(group, graph)
    run_panel(folder, config, make_bank)


def run_panel(folder, config, builder):
    modes = config["modes"]
    need(modes in (list(KEYS), ["single"], ["auto_new"]), "Unknown panel")
    file = folder / "config.json"
    if file.exists():
        need(read(file) == config, "Changed rollout protocol")
    else:
        publish(file, config)
    path = folder / "trials.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    plan = []
    for t in config["tasks"]:
        ids = read(DATA / f"libero_90-{t}/meta.json")["starts"][OFFSET : OFFSET + N]
        need(len(ids) == len(set(ids)) == N and N % WORKERS == 0, "Invalid split")
        for mode in modes:
            plan.extend((t, mode, ids[i : i + WORKERS]) for i in range(0, N, WORKERS))
    done = validate_prefix(rows, plan)
    if done < len(plan):
        pool = Pool(WORKERS)
        try:
            bank = builder()
            infer = Inference(bank.flow, WORKERS, config["graph"])
            pool.ready()
            first = next(j for j in range(done + 1) if plan[j][:2] == plan[done][:2])
            task = None
            with path.open("a", buffering=1) as stream:
                for j in range(first, len(plan)):
                    tid, mode, ids = plan[j]
                    if task is None or task.id != tid:
                        task = support(tid)
                    if j < done:
                        _, sig = reset(pool, task, ids, mode)
                        prior = rows[j * WORKERS : (j + 1) * WORKERS]
                        need(sig == [(r["initial_sha"], r["state_sha"]) for r in prior], "Resume mismatch")
                        continue
                    batch = rollout(bank, infer, pool, task, mode, ids)
                    validate_prefix(rows + batch, plan)
                    stream.write("".join(json.dumps(r, allow_nan=False) + "\n" for r in batch))
                    rows.extend(batch)
                    cur = [r for r in rows if (r["task"], r["mode"]) == (tid, mode)]
                    print(
                        "result",
                        tid,
                        mode,
                        sum(r["success"] for r in cur),
                        "/",
                        len(cur),
                        "batch_s",
                        round(batch[0]["batch_s"], 2),
                        "progress",
                        len(rows),
                        "/",
                        len(plan) * WORKERS,
                        "graph_checked",
                        len(infer.verified),
                        "peak_mib",
                        round(torch.cuda.max_memory_allocated() / 2**20, 1),
                        flush=True,
                    )
        finally:
            pool.close()
    need(validate_prefix(rows, plan) == len(plan), "Missing trials")
    result = {}
    for tid in config["tasks"]:
        for mode in modes:
            kept = [r for r in rows if (r["task"], r["mode"]) == (tid, mode)]
            result[f"{tid}-{mode}"] = dict(
                success=sum(r["success"] for r in kept),
                n=len(kept),
                routed_task=sum(r["head"] == tid for r in kept),
            )
    publish(folder / "summary.json", dict(summary=result, raw_sha256=sha(path), n=len(rows)))
    print("verified", config["group"], len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["old", "new"])
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    run(args.group, not args.eager)
