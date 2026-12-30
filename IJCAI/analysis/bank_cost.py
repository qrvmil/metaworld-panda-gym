"""Separate cost of fitting the source bank and adding 85 one-shot heads.

The shared and specialist clocks exclude checkpoint writes. The merge clock
comes from the merger. The head clock includes donor routing and prefix caching.
This is a sum of measured stages, not end-to-end job duration.
"""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

from analysis.efficiency import ROOT, load, spec
from report import require, write_csv


def item(device, stage, task, updates, elapsed, cache="", requested=""):
    require(device and 0 < elapsed < math.inf, "Invalid timer")
    return dict(
        gpu=device,
        stage=stage,
        task=task,
        updates=updates,
        seconds=elapsed,
        cache=cache,
        requested_updates=requested,
    )


def extract(root, bank, heads):
    cfg = spec(85)
    src = cfg["pretrain"]
    merged = load(bank / "meta.json")
    parent = load(root / merged["parent"] / "meta.json")
    require(
        merged["sources"] == src and merged["branch_steps"] == 500 and merged["step"] == 9600,
        "Unexpected source model",
    )
    require(parent["history"] == merged["history"] and parent["weights"] == "raw", "Different parent version")
    device = parent["gpu"]
    for t in [None] + src:
        record = parent if t is None else load(root / merged["branch_root"] / f"t{t}/s500/meta.json")
        steps = 9600 if t is None else 500
        tasks = src if t is None else [t]
        require(
            record["gpu"] == device
            and record["step"] == record["history"][-1]["step"] == steps
            and record["tasks"] == tasks
            and record["cross_only"]
            and record["sources"] == src
            and record["rank"] == 16
            and record["batch"] == 8
            and record["seed"] == 42,
            "Unexpected training metadata",
        )
        require(t is None or record["parent"] == merged["parent"], "Different specialist parent")
        yield item(
            device,
            "shared" if t is None else "specialist",
            "" if t is None else t,
            steps,
            record["history"][-1]["train_s"],
        )
    yield item(device, "merge", "", 0, merged["merge_s"])
    for t in cfg["unseen"]:
        info = load(heads / f"t{t}/d1-n1-b1/adapt.json")
        route = info["route"]
        require(
            info["gpu"] == device
            and (root / info["bank"]).resolve() == bank.resolve()
            and info["task"] == t
            and info["seed"] == 828
            and info["batch"] == 8
            and info["optimizer_steps"] == info["history"][-1]["step"] == 200
            and info["trainable"] == info["backward_params"] == 23074816
            and info["demo_ids"] == [1]
            and info["depth"] == 1
            and not info.get("sampling")
            and not info.get("action_offset")
            and info["mode"] == "frozen_prefix"
            and info["lr"] == 1e-4
            and info["warmup"] == 10
            and route["donor"] == info["donor"]
            and int(route["donor"]) in src
            and route["source_demo"] == 1
            and route["method"] == "shared",
            "Head adaptation protocol changed",
        )
        seconds = (info["total_ms"] + route["route_ms"]) / 1000
        yield item(device, "head", t, 200, seconds, info["cache"], info["requested_steps"])


def summarize(rows):
    cfg = spec(85)
    require(
        len(rows) == 92 and len({r["gpu"] for r in rows}) == 1, "Expected one GPU model and 92 stage timings"
    )
    for stage, tasks, steps in [
        ("shared", [""], 9600),
        ("specialist", cfg["pretrain"], 500),
        ("merge", [""], 0),
        ("head", cfg["unseen"], 200),
    ]:
        group = [r for r in rows if r["stage"] == stage]
        require(
            sorted(str(r["task"]) for r in group) == sorted(map(str, tasks)), "Missing or duplicate stage"
        )
        secs = [float(r["seconds"]) for r in group]
        require(
            all(0 < s < math.inf for s in secs) and all(int(r["updates"]) == steps for r in group),
            "Invalid timer or step",
        )
        if stage == "head":
            require(
                all(
                    int(r["requested_updates"]) >= steps and r["cache"] in ("gpu", "cpu", "stream")
                    for r in group
                ),
                "Invalid fit or cache",
            )
        yield dict(
            gpu=group[0]["gpu"],
            stage=stage,
            count=len(group),
            updates_each=steps,
            total_s=round(sum(secs), 5),
            mean_s=round(mean(secs), 5),
            median_s=round(median(secs), 5),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or (args.run / "results" if args.run else ROOT / "results")
    if args.run:
        require(load(args.run / "experiment.json") == spec(85), "Different task order")
        ckpt = args.run / "checkpoints"
        rows = list(extract(args.run, ckpt / "bank", ckpt / "head/s200"))
    else:
        with (ROOT / "results/data/bank_stages.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    report = list(summarize(rows))
    out.mkdir(exist_ok=True, parents=True)
    if args.run:
        (out / "data").mkdir(exist_ok=True)
        write_csv(out / "data/bank_stages.csv", rows)
    write_csv(out / "bank_cost.csv", report)


if __name__ == "__main__":
    main()
