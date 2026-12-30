"""Audit one-demo, 200-update costs and a warmed batch-one inference benchmark.

Without flags, rebuild the cost breakdown from the published measurements.
Use --runs runs after libero8 and libero12 head and sequential full SFT for
a fresh comparison. A GPU model name alone cannot establish physical identity.
Use --benchmark runs/libero85/results/inference.json for fresh inference data.
The sequential SFT clock includes setup, so its loop-only column is empty.
New measurements stay under the selected output directory.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from report import require, write_csv

ROOT = Path(__file__).resolve().parents[1]
ROUTE = (
    "lookup",
    "full_route",
    "first_chunk_with_route",
    "later_chunk",
    "cyclic",
    "same_mask",
    "different_mask",
)


def load(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def inference(bench):
    require(
        bench["graph_reused"] and bench["restored_source_output"], "Inference changed the original policy"
    )
    require(
        bench["resolution"] == 128 and bench.get("pre_resize") is None and len(bench["sample_sha"]) == 64,
        "Expected native frames",
    )
    require([z["heads"] for z in bench["levels"]] == [5, 13, 90], "Wrong bank sizes")
    for row in bench["levels"]:
        n = row["heads"]
        require(
            row["distinct_private_blocks"] == n - 5
            and row["pinned_added_bytes"] == 46149632 * (n - 5)
            and row["table_bytes"] == 16384 * n
            and sum(row["owners"].values()) == n,
            "Invalid bank memory or duplicate head",
        )
        timings = row["timing_ms"]
        expected = (100, 24, 24, 40, 2 * n) + ((40, 40) if n > 5 else ())
        require(set(timings) == set(ROUTE[: len(expected)]), "Missing or extra measurements")
        for key, count in zip(ROUTE[: len(expected)], expected, strict=True):
            info = timings[key]
            require(
                info["n"] == count and 0 <= info["p10"] <= info["median"] <= info["p90"] < math.inf,
                "Invalid timings",
            )
        yield dict(
            heads=n,
            extra_host_mib=row["pinned_added_bytes"] / 2**20,
            extra_cuda_mib=row["cuda_added_bytes"] / 2**20,
            peak_cuda_mib=row["peak_mib"],
            **{k + "_ms": timings[k]["median"] if k in timings else "" for k in ROUTE},
        )


def spec(n):
    return load(ROOT / f"experiments/libero{n}.json")


def task_cost(n, head, full, device):
    task = full["task"]
    require(head["task"] == task and head["gpu"] == device, "Unpaired device model or task")
    require(
        head["demo_ids"] == full["demo_ids"] == [1]
        and full["schedule_sha"] == head["schedule_sha"]
        and full["frames"] == head["frames"]
        and full["examples"] == head["examples"] == 1600,
        "Unmatched demonstration, minibatch schedule or budget",
    )
    require(
        head["optimizer_steps"] == head["history"][-1]["step"] == full["history"][-1]["step"] == 200,
        "Expected 200 steps",
    )
    require(
        head["trainable"] == head["backward_params"] == 23074816
        and head["depth"] == 1
        and head["mode"] == "frozen_prefix"
        and not head.get("sampling")
        and not head.get("action_offset")
        and head.get("isolated_block") is None
        and min(full["changed_probe_entries"].values()) > 0,
        "Wrong adaptation scope",
    )
    route = head["route"]
    require(
        route["method"] == "shared" and route["donor"] == head["donor"] and route["source_demo"] == 1,
        "Wrong route",
    )
    elapsed = head["total_ms"] / 1000 + route["route_ms"] / 1000
    last = full["history"][-1]
    return dict(
        panel=n,
        task=task,
        frames=full["frames"],
        sft_s=last["train_s"],
        head_s=elapsed,
        route_s=route["route_ms"] / 1000,
        cache_s=head["prefix_cache_ms"] / 1000,
        optimizer_init_s=head["optimizer_init_ms"] / 1000,
        head_train_s=head["train_ms"] / 1000,
        head_extra_s=elapsed - head["train_ms"] / 1000,
        sft_peak_gib=last["peak_mib"] / 1024,
        head_peak_gib=head["peak_mib"] / 1024,
    )


def paired(runs):
    devices = set()
    for n in (8, 12):
        root = runs / f"libero{n}"
        cfg = spec(n)
        tasks = cfg["unseen"]
        require(load(root / "experiment.json") == cfg, "Unexpected split")
        ckpt = root / "checkpoints"
        base = load(ckpt / "bank/meta.json")
        end = ckpt / f"full-sft/after_{tasks[-1]}"
        full = load(end / "meta.json")
        verified = load(end / "verified.json")
        settings = full["sft"]["settings"]
        require(
            verified["reload_equal"]
            and verified["action_sha"] == full["sft_probe_sha"]
            and full["sft"]["parent_parity"],
            "Full SFT did not pass the numerical reload check",
        )
        require(
            settings["tasks"] == full["targets_seen"] == tasks
            and not settings.get("reset_task")
            and settings["micro"] == 4,
            "Expected sequential full SFT",
        )
        require(
            base["sources"] == cfg["pretrain"]
            and settings["parent"] == base["parent"]
            and full["sft"]["parent_sha"] == sha(root / base["parent"] / "weights.safetensors"),
            "Different parent",
        )
        device = full["sft"]["device"]
        devices.add(device)
        require(len(devices) == 1, "Mismatched GPU models")
        for task, f in zip(tasks, full["sft_history"], strict=True):
            h = load(ckpt / f"head/s200/t{task}/d1-n1-b1/adapt.json")
            require(
                f["task"] == task
                and h["bank"] == "checkpoints/bank"
                and settings["data_root"] == h["data_root"] == "data",
                "Expected the same support archive and bank",
            )
            folder = root / f"data/libero_90-{task}"
            require(
                f["images_sha"] == sha(folder / "images.npy")
                and f["arrays_sha"] == sha(folder / "arrays.npz"),
                "Support archive changed",
            )
            yield task_cost(n, h, f, device)
    print("Matching training GPU model:", device)


def timing(rows):
    expected = {(n, t) for n in (8, 12) for t in spec(n)["unseen"]}
    require(
        len(rows) == 20 and {(int(r["panel"]), int(r["task"])) for r in rows} == expected,
        "Incomplete timing panel",
    )
    for r in rows:
        t = {k: float(v) for k, v in r.items() if k.endswith(("_s", "_gib"))}
        require(all(0 <= x < math.inf for x in t.values()), "Negative or nonfinite measurement")
        require(
            min(t["head_train_s"], t["sft_s"], t["sft_peak_gib"], t["head_peak_gib"]) > 0,
            "Missing training cost",
        )
        require(
            abs(t["head_s"] - t["head_train_s"] - t["head_extra_s"]) < 1e-6
            and abs(t["head_extra_s"] - t["cache_s"] - t["optimizer_init_s"] - t["route_s"]) < 0.01,
            "Training clock excludes a measured component",
        )
    for label, key in [("Bank + routed head", "head"), ("Sequential Full SFT", "sft")]:
        total = [float(r[key + "_s"]) for r in rows]
        loop = [float(r["head_train_s"]) for r in rows] if key == "head" else []
        yield dict(
            method=label,
            tasks=len(rows),
            updates=200,
            batch=8,
            mean_task_s=round(mean(total), 5),
            median_task_s=round(median(total), 5),
            fastest_task_s=round(min(total), 5),
            slowest_task_s=round(max(total), 5),
            mean_loop_ms_per_update=round(mean(loop) * 5, 4) if loop else "",
            amortized_ms_per_update=round(mean(total) * 5, 4),
            peak_allocated_gib=round(max(float(r[key + "_peak_gib"]) for r in rows), 5),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.runs or args.benchmark:
        out = args.out or ((args.runs or args.benchmark.parent) / "efficiency")
        out.mkdir(exist_ok=True, parents=True)
        if args.benchmark:
            b = load(args.benchmark)
            write_csv(out / "inference.csv", list(inference(b)))
            print(b["gpu"], b["sample_sha"])
        if args.runs:
            rows = list(paired(args.runs))
            report = list(timing(rows))
            write_csv(out / "timing.csv", rows)
            write_csv(out / "training_cost.csv", report)
    else:
        out = args.out or ROOT / "results"
        out.mkdir(exist_ok=True, parents=True)
        with (ROOT / "results/data/timing.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        write_csv(out / "training_cost.csv", list(timing(rows)))


if __name__ == "__main__":
    main()
