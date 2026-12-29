"""Matched controls on fixed tasks. The task slot is supplied to the evaluator."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from run import EXPERIMENTS, ROOT, attach, environment, options, parse

DEPTH = {"b1": (1, 1), "b3": (1, 3), "b6": (1, 6), "n10": (10, 1), "n20": (20, 1), "n40": (40, 1)}
LAYERS = {"layer18": (1, 1), "layer17": (1, 2), "layer9": (1, 10)}
ALIASES = {"head": "layer18", "previous": "layer17", "middle": "layer9"}
NAMES = ("libero_controls", "libero_location20", "libero_location65")
STAGES = ("prepare", "adapt", "eval", "report")


def plan(name):
    if name not in NAMES:
        raise ValueError(name)
    tasks = json.loads((EXPERIMENTS / "libero85.json").read_text())["unseen"]
    assert len(tasks) == len(set(tasks)) == 85
    if name == "libero_controls":
        return tasks[:20], DEPTH, 20
    if name == "libero_location20":
        return tasks[:20], LAYERS, 0
    return tasks[20:], dict(list(LAYERS.items())[:2]), 0


def commands(name):
    tasks, modes, offset = plan(name)
    isolated = name != "libero_controls"
    out = Path("checkpoints") / ("locations" if isolated else "depth")
    base = dict(tasks=tasks, suite="libero_90", first=1, bank="checkpoints/bank", method="shared")
    fits = dict(
        **base, out=out, data_root="data", steps=200, save_at=200, lr=1e-4, batch=8, warmup=10, seed=828
    )
    if isolated:
        yield (
            "adapt",
            "models.pi05.finetune",
            options(**fits, depths=[d for _, d in modes.values()], sizes=1, isolated=True),
        )
    else:
        yield "adapt", "models.pi05.finetune", options(**fits, depths=[1, 3, 6], sizes=1)
        yield "adapt", "models.pi05.finetune", options(**fits, depths=1, sizes=[10, 20, 40], cache="stream")
    yield (
        "eval",
        "models.pi05.evaluate",
        options(
            **base,
            task_root="data",
            adapt=out / "s200",
            modes=list(modes),
            out="results",
            offset=offset,
            trials=10,
            workers=5,
            resolution=128,
            seed=7,
            horizon=400,
            replan=5,
            flow_steps=10,
            pair_modes=True,
        ),
    )


def collect(name, raw):
    tasks, modes, offset = plan(name)
    cfg = json.loads((raw / "config.json").read_text())
    cfg = cfg.get("settings", cfg)
    assert cfg["tasks"] == tasks and cfg["pair_modes"] and cfg["graph"]
    assert [ALIASES.get(k, k) for k in cfg["modes"]] == list(modes)
    for k, v in dict(
        suite="libero_90",
        workers=5,
        offset=offset,
        trials=10,
        first=1,
        seed=7,
        resolution=128,
        replan=5,
        flow_steps=10,
        horizon=400,
    ).items():
        if cfg[k] != v:
            raise ValueError(f"{name} changed {k}")
    rows = [json.loads(line) for line in (raw / "trials.jsonl").read_text().splitlines()]
    return paired(name, rows)


def paired(name, rows):
    tasks, modes, offset = plan(name)
    seen = {}
    starts = {}
    donors = {}
    for row in rows:
        mode = ALIASES.get(row["mode"], row["mode"])
        t, i = row["task"], row["index"]
        key = t, i, mode
        assert t in tasks and mode in modes and offset <= i < offset + 10
        assert key not in seen and row["suite"] == "libero_90" and row["seed"] == 7
        assert row.get("scores") is None and type(row["success"]) is bool and 0 < row["steps"] <= 400
        assert row["success"] or row["steps"] == 400
        assert starts.setdefault((t, i), row["initial_sha"]) == row["initial_sha"]
        if "location_layer" in row:
            assert mode == f"layer{row['location_layer']}"
            assert donors.setdefault(t, row["donor"]) == row["donor"]
            proof = row["weight_proof"]
            assert set(proof["changed_keys"]) == set(proof["permitted_keys"])
        else:
            assert row["head"] == f"{t}_{mode}"
        seen[key] = int(row["success"])
    assert len(seen) == 10 * len(tasks) * len(modes)
    summary = []
    baseline = next(iter(modes))
    for mode, (demos, depth) in modes.items():
        stats = []
        for t in tasks:
            ref = [seen[t, i, baseline] for i in range(offset, offset + 10)]
            cur = [seen[t, i, mode] for i in range(offset, offset + 10)]
            gain = sum(v > w for v, w in zip(cur, ref))
            loss = sum(v < w for v, w in zip(cur, ref))
            stats.append((sum(cur), gain, loss))
        for t, (success, wins, losses) in [*zip(tasks, stats), ("Mean", tuple(map(sum, zip(*stats))))]:
            count = len(tasks) * 10 if t == "Mean" else 10
            isolated = name != "libero_controls"
            summary.append(
                dict(
                    experiment=name,
                    task=t,
                    mode=mode,
                    demos=demos,
                    updated_blocks=1 if isolated else depth,
                    block=19 - depth if isolated else "",
                    offset=offset,
                    starts=count,
                    successes=success,
                    sr_pct=round(100 * success / count, 4),
                    wins_vs_head=wins,
                    losses_vs_head=losses,
                )
            )
    return summary


def save(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["task"] == "Mean":
            print(row["experiment"], row["mode"], row["sr_pct"])


def prepare(name, inputs):
    from benchmarks.libero import prepare as convert

    tasks, _, offset = plan(name)
    one = name != "libero_controls"
    for t in tasks:
        meta = Path(f"data/libero_90-{t}/meta.json")
        if not meta.exists():
            convert(
                t,
                "libero_90",
                0,
                inputs / "libero/data",
                inputs / "libero/init_files",
                Path("data"),
                support_only=1 if one else None,
                held_out=True,
            )
        record = json.loads(meta.read_text())
        assert record["split"] == "unseen" and record["task"] == t and record["frames_per_demo"] == 0
        assert record["train"][0] == 1 and len(record["train"]) == (1 if one else 40)
        assert not set(record["train"]).intersection(record["validation"])
        assert record["starts"][offset : offset + 10] == list(range(offset, offset + 10))


def main(name, argv=None):
    if not __debug__:
        raise RuntimeError("Enable validation assertions")
    p = argparse.ArgumentParser(
        prog=f"python run.py {name}",
        description=__doc__,
        epilog="Requires a five-task bank under runs/libero8. The 20-task data control materializes 40 demos per task.",
    )
    p.add_argument("stage", nargs="?", choices=("plan", *STAGES, "all"), default="plan")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    p.add_argument("--sim-python", type=Path, default=os.environ.get("SIM", sys.executable))
    a = p.parse_args(argv)
    if a.stage == "plan":
        tasks, modes, offset = plan(name)
        print(name, len(tasks), "tasks, starts", offset, "through", offset + 9, "fixed task slots", *modes)
        for stage, module, args in commands(name):
            print(stage, module, *args)
        return
    root = a.runs.resolve() / name
    base = parse(
        ["libero8", "--runs", str(a.runs), "--inputs", str(a.inputs), "--sim-python", str(a.sim_python)]
    )
    root.mkdir(parents=True, exist_ok=True)
    env = environment(base)
    os.chdir(root)
    stages = STAGES if a.stage == "all" else (a.stage,)
    if "prepare" in stages:
        prepare(name, base.inputs)
    if set(stages) & {"adapt", "eval"}:
        attach(Path("checkpoints/base"), base.inputs / "base")
        attach(Path("checkpoints/bank"), base.root / "checkpoints/bank")
        attach(Path("data/paligemma_tokenizer.model"), base.inputs / "paligemma_tokenizer.model")
        for t in base.spec["pretrain"]:
            path = Path(f"data/libero_90-{t}")
            attach(path, base.root / path)
        for stage, module, args in commands(name):
            if stage in stages:
                subprocess.run([sys.executable, "-m", module, *map(str, args)], env=env, check=True)
    if "report" in stages:
        save(collect(name, Path("results")), Path("results/paired.csv"))
