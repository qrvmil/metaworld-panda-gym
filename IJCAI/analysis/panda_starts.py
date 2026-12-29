"""Run from IJCAI with python -m analysis.panda_starts --sim-python ... --steps 200 2000.

Reuses the trained Panda2 bank. Each source task has 50 distinct training scenes.
Each unseen task has one training scene with 50 independent policy noise draws.
These rollouts are diagnostics and must remain outside the held-out results.
"""

import argparse
import csv
import json
import os
import subprocess
from functools import partial
from pathlib import Path

from run import ROOT, environment, jobs, parse

OLD = (1, 3)
NEW = (0, 2, 4, 5)
TAG = "diagnostic_training_starts_only"
WORKER = ROOT / "benchmarks/training_starts.py"


def read(path):
    return Path(path).read_text()


def load(path):
    return json.loads(read(path))


def control(rows, reference, tasks, mode, n):
    def keyed(path):
        subset = [json.loads(line) for line in (path / "trials.jsonl").read_text().splitlines()]
        keep = [r for r in subset if r["mode"] == mode and r["task"] in tasks and r["index"] < n]
        keyed = {(r["task"], r["index"]): r for r in keep}
        assert len(keyed) == len(keep) == n * len(tasks)
        return keyed

    actual, original = keyed(rows), keyed(reference)
    assert actual.keys() == original.keys()
    for key, r in actual.items():
        ref = original[key]
        for field in ("suite", "seed", "initial_sha", "action_sha", "steps", "success", "head"):
            assert r[field] == ref[field], (key, field)
        for field in ("episode_seed", "condition", "native_action_sha", "stopped", "initial_success"):
            assert r["motion"][field] == ref["motion"][field], (key, field)
        assert not r["motion"].get("diagnostic") and not ref["motion"].get("diagnostic")
    print("VERIFIED-HELD-OUT-CONTROL", reference.name, len(actual), flush=True)


def table(name, folder, test_path):
    step = 0 if name == "source" else int(name[1:])
    mode = "auto_old" if not step else "auto_new"
    tasks = OLD + NEW if not step else NEW
    spec = load(folder / "config.json")
    assert (
        spec["modes"] == [mode]
        and spec["seed"] == 7
        and spec["diagnostic"] == TAG
        and spec["replan"] == 5
        and spec["flow_steps"] == 10
    )
    assert spec["trials"] == 50 and spec["workers"] == 5 and spec["pair_modes"]
    trial = [json.loads(line) for line in read(folder / "trials.jsonl").splitlines()]
    source = [json.loads(line) for line in read(test_path / "trials.jsonl").splitlines()]
    official = {(r["task"], r["index"]): r for r in source if r["mode"] == mode and r["task"] in tasks}
    assert len(trial) == len(official) == 50 * len(tasks)
    rows = []
    for t in tasks:
        meta = load(f"data/panda_gym-{t}/meta.json")
        results = sorted((r for r in trial if r["task"] == t), key=lambda r: r["index"])
        assert len(results) == 50
        for i, r in enumerate(results):
            d = meta["demo_records"][i if t in OLD else 0]
            m = r["motion"]
            ref = official[t, i]
            assert m["diagnostic"] == TAG and m["noise_index"] == i == r["index"]
            assert d["id"] == m["demo_id"] and d["seed"] == m["episode_seed"]
            assert r["initial_sha"] == d["rgb"] and m["condition"] == d["condition"]
            assert not m["initial_success"] and r["seed"] == ref["seed"]
            assert r["initial_sha"] != ref["initial_sha"]
            assert (r["success"] or r["steps"] == meta["horizon"]) and r["steps"] <= meta["horizon"]
            assert r["mode"] == mode and r["success"] == m["success"] and m["stopped"]
        assert len({r["initial_sha"] for r in results}) == (50 if t in OLD else 1)
        test = [official[t, i] for i in range(50)]
        assert len({r["motion"]["episode_seed"] for r in test}) == 50
        for i, r in enumerate(test):
            record = meta["eval_records"][i]
            assert r["initial_sha"] == record["rgb"] and r["motion"]["condition"] == record["condition"]
            assert r["motion"]["episode_seed"] == record["seed"] and not r["motion"].get("diagnostic")
        eligible = [r for r in test if not r["motion"]["initial_success"]]
        slot = str(t) if t in OLD else f"auto_new_{t}" if step else None
        row = dict(
            task=t,
            name=meta["name"],
            split=meta["split"],
            updates=step,
            train_scenes=len(meta["demo_records"]),
            noise_draws_per_scene=1 if t in OLD else 50,
            diagnostic_train_wins=sum(r["success"] for r in results),
            diagnostic_train_own=sum(r["head"] == slot for r in results) if slot else "",
            test_scenes=50,
            test_wins=sum(r["success"] for r in test),
            test_nontrivial=len(eligible),
            test_nontrivial_wins=sum(r["success"] for r in eligible),
        )
        rows.append(row)
        print(
            "TRAIN-DIAGNOSTIC",
            name,
            t,
            row["diagnostic_train_wins"],
            row["test_wins"],
            row["diagnostic_train_own"],
        )
    with (folder / "diagnostic.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("VERIFIED-TRAIN-DIAGNOSTIC", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-python", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[200, 2000])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--reference", type=Path, default=ROOT.parent)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--control-only", action="store_true")
    opts = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions for audit checks")
    cfg = parse(
        [
            "panda2",
            "eval",
            "--sim-python",
            str(opts.sim_python),
            "--reference",
            str(opts.reference),
            "--runs",
            str(opts.runs),
            "--steps",
            *map(str, opts.steps),
        ]
    )
    assert cfg.spec["pretrain"] == list(OLD) and cfg.spec["unseen"] == list(NEW)
    assert load(cfg.root / "experiment.json") == cfg.spec
    os.environ.update(environment(cfg))
    os.chdir(cfg.root)
    subprocess.run([str(cfg.sim_python), str(WORKER), "check"], check=True)
    if opts.check_only:
        return

    from benchmarks.sim import Pool
    from models.pi05 import evaluate

    out = Path("diagnostics/training_starts")
    for stage, module, args in jobs(cfg):
        if stage != "eval":
            continue
        assert module == "models.pi05.evaluate"
        a = evaluate.parse(list(map(str, args)))
        reference = a.out
        name = "source" if a.modes == ["auto_old"] else reference.name
        if name != "source":
            a.tasks = list(NEW)
            for tid in NEW:
                fit = load(a.adapt / f"t{tid}/d1-n1-b1/adapt.json")
                assert fit["task"] == tid and fit["demo_ids"] == [1] and fit["depth"] == 1
                assert fit["optimizer_steps"] == int(name[1:])
        assert a.workers == 5 and a.trials == 50
        a.out, a.trials = out / "control" / name, a.workers
        evaluate.run(a)
        control(a.out, reference, a.tasks, a.modes[0], a.workers)
        if opts.control_only:
            continue
        a = evaluate.parse(list(map(str, args)))
        a.tasks = list(NEW if name != "source" else OLD + NEW)
        a.out = out / name
        a.diagnostic = TAG
        print("TRAIN-STARTS-ONLY", name, flush=True)
        evaluate.run(a, pool_factory=partial(Pool, script=WORKER))
        table(name, a.out, reference)
    if not opts.control_only:
        print("VERIFIED-TRAIN-ALL")


if __name__ == "__main__":
    main()
