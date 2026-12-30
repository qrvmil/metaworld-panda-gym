import csv
import json
import math
from pathlib import Path
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def candidates(cfg, mode, model="pi05"):
    if mode == "single":
        return None
    require(mode in ("auto_old", "auto_new"), f"Unexpected routing mode {mode}")
    ids = {int(t): str(t) for t in cfg["pretrain"]}
    if mode == "auto_new":
        for t in cfg["unseen"]:
            ids[t] = str(t) if model == "smolvla" else f"auto_new_{t}"
    return ids


def check_choice(r, expected):
    key = (r["task"], r["index"])
    scores = r.get("scores")
    chosen = str(r.get("head"))
    if expected is None:
        require(scores is None and chosen == "single", f"Unexpected route in single-policy run {key}")
        return
    require(isinstance(scores, dict) and scores.keys() == expected, f"Wrong set of heads at {key}")
    require(
        all(type(x) in (float, int) and math.isfinite(x) for x in scores.values()),
        f"Invalid scores at {key}",
    )
    require(chosen in scores and scores[chosen] == max(scores.values()), f"Head did not win at {key}")


def libero_starts(data_root, task, offset, trials):
    path = Path(data_root) / f"libero_90-{task}/meta.json"
    require(path.is_file(), f"Missing LIBERO start metadata for {task} at {path}")
    meta = json.loads(path.read_text())
    require(meta.get("suite") == "libero_90" and meta.get("task") == task, f"Wrong metadata for task {task}")
    require(
        type(offset) is int and type(trials) is int and offset >= 0 and trials > 0, "Invalid start window"
    )
    starts = meta.get("starts")
    excluded = meta.get("excluded", [])
    require(
        isinstance(starts, list)
        and isinstance(excluded, list)
        and all(type(i) is int and i >= 0 for i in starts + excluded)
        and len(set(starts)) == len(starts)
        and not set(starts).intersection(excluded),
        f"Invalid LIBERO start split for {task}",
    )
    selected = starts[offset : offset + trials]
    require(len(selected) == trials, f"Incomplete LIBERO start window for {task}")
    return selected


def validate_resume(rows, tasks, modes, starts, suite, seed):
    require(len(tasks) == len(set(tasks)) and len(modes) == len(set(modes)), "Duplicate tasks or modes")
    expected = {(t, m, i) for t in tasks for m in modes for i in starts[t]}
    done = set()
    for r in rows:
        key = (r["task"], r["mode"], r["index"])
        require(
            type(r["task"]) is int and type(r["index"]) is int and key in expected,
            f"Unexpected cached trial {key}",
        )
        require(r["suite"] == suite and r["seed"] == seed, f"Wrong cached experiment at {key}")
        require(key not in done, f"Duplicate cached trial {key}")
        done.add(key)
    return done


def read_trials(folder, cfg, tasks, mode, model="pi05", *, run_root=None):
    config = json.loads((folder / "config.json").read_text())
    expect = {
        "suite": cfg["suite"],
        "resolution": cfg["resolution"],
        "trials": cfg["trials"],
        "replan": 5,
        "flow_steps": 10,
        "seed": 7,
        "pair_modes": True,
    }
    if cfg["suite"] == "panda_gym":
        require(bool(config.get("pose_all")) == bool(cfg.get("pose_all")), "Wrong Panda pose settings")
        if cfg.get("wrist_pretrain"):
            require(config.get("wrist") is True, "PandaFlip requires joint control")
    require(config.get("offset", 0) == cfg.get("offset", 0), f"Wrong evaluation offset in {folder}")
    for key, value in expect.items():
        require(config.get(key) == value, f"{folder} has unexpected {key}")
    require(
        len(config["tasks"]) == len(tasks) == len(set(tasks)) and set(config["tasks"]) == set(tasks),
        f"Different tasks in {folder}",
    )
    require(mode in config.get("modes", [mode]), f"Wrong evaluation mode in {folder}")
    if cfg["suite"] == "libero_90":
        require(run_root is not None, "Missing run root for LIBERO split verification")
        data_root = Path(run_root) / ("data/smol" if model == "smolvla" else config.get("task_root", "data"))
    ids = candidates(cfg, mode, model)
    expected = None if ids is None else set(ids.values())
    rows = {}
    with (folder / "trials.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] != mode:
                continue
            key = (r["task"], r["index"])
            require(type(r["task"]) is int and type(r["index"]) is int, f"Invalid trial identity {key}")
            require(key not in rows, f"Duplicate rollout {key}")
            require(
                r["suite"] == cfg["suite"] and r["task"] in tasks and r["seed"] == 7,
                f"Unexpected trial {key}",
            )
            require(type(r["success"]) is bool and r["steps"] > 0 and r["initial_sha"], f"Bad trial {key}")
            check_choice(r, expected)
            if cfg["suite"] != "libero_90":
                motion = r["motion"]
                if cfg["suite"] == "panda_gym":
                    pose = cfg.get("pose_all") or (config.get("wrist") and r["task"] == 5)
                    dim = (7 if r["task"] < 3 else 8) if pose else (3 if r["task"] < 3 else 4)
                    require(motion["native_action_dim"] == dim, f"Unexpected controls at {key}")
                    if pose:
                        require(
                            motion["controller"].endswith("Joints-v3"), f"Inactive joint control at {key}"
                        )
                require(
                    not motion["setup_only"]
                    and motion["stopped"]
                    and motion["success"] == r["success"]
                    and motion["steps"] == r["steps"],
                    f"Missing terminal observation {key}",
                )
            rows[key] = r
    for tid in tasks:
        subset = [r for (task, _), r in rows.items() if task == tid]
        require(len(subset) == cfg["trials"], f"Incomplete {mode} trials for task {tid}")
        if cfg["suite"] == "libero_90":
            starts = libero_starts(data_root, tid, cfg.get("offset", 0), cfg["trials"])
            require({r["index"] for r in subset} == set(starts), f"Wrong LIBERO starts for {tid}")
        else:
            require({r["index"] for r in subset} == set(range(cfg["trials"])), f"Wrong test starts for {tid}")
            for field in ("episode_seed", "condition"):
                require(
                    len({r["motion"][field] for r in subset}) == len(subset), f"Repeated {field} for {tid}"
                )
    return rows


def matched(before, after):
    require(before.keys() == after.keys(), "Different test episodes")
    for key, a in before.items():
        b = after[key]
        require(a["initial_sha"] == b["initial_sha"], f"Initial image changed for {key}")
        for field in ("episode_seed", "condition", "initial_success", "native_action_dim"):
            require(
                a.get("motion", {}).get(field) == b.get("motion", {}).get(field),
                f"Initial state or controller changed for {key}",
            )


def aggregate(rows, src, dst):
    per_task = []
    for group, ids in (("Pretrain", src), ("Unseen", dst)):
        for t in ids:
            episodes = [r for (task, _), r in rows.items() if task == t]
            require(episodes, f"No trials for task {t}")
            hard = [r for r in episodes if r.get("motion", {}).get("initial_success") is False]
            per_task.append(
                dict(
                    split=group,
                    task=t,
                    n=len(episodes),
                    sr=100 * mean(r["success"] for r in episodes),
                    nontrivial_n=len(hard) if "motion" in episodes[0] else None,
                    nontrivial_sr=100 * mean(r["success"] for r in hard) if hard else None,
                )
            )
    macro = {
        group: mean(row["sr"] for row in per_task if row["split"] == group)
        for group in ("Pretrain", "Unseen")
    }
    return per_task, macro


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(root, cfg, targets, steps, method):
    root = Path(root)
    src = cfg["pretrain"]
    tasks = src + targets
    old, new = ("single", "single") if method == "full-sft" else ("auto_old", "auto_new")
    first = read_trials(root / "before", cfg, tasks, old, run_root=root.parent.parent)
    series = [(0, first)]
    for step in steps:
        rows = read_trials(root / f"s{step}", cfg, tasks, new, run_root=root.parent.parent)
        matched(first, rows)
        series.append((step, rows))
    summarize(root, src, targets, series)


def summarize(root, src, targets, series):
    table, detail = [], []
    for step, rows in series:
        stats, macro = aggregate(rows, src, targets)
        table.append({"steps": step, **macro})
        detail.extend(dict(steps=step, **v) for v in stats)
    write_csv(root / "summary.csv", table)
    write_csv(root / "tasks.csv", detail)
    print(f"{'Steps':>7} {'Pretrain':>11} {'Unseen':>11}")
    for r in table:
        print(f"{r['steps']:7} {r['Pretrain']:10.1f}% {r['Unseen']:10.1f}%")
    print(root / "tasks.csv")
