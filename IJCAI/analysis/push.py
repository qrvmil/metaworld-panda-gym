"""Descriptive analysis of the Push rollouts from the Pick and Place pretraining experiment.

Use --run runs/metaworld_pick to recompute from trajectories. Without --run, rebuild
the summary from the published per-start measurements. Directions use the first
observed displacement of at least 3 or 8 cm from the puck's initial position.
Lateral offsets use the environment's 5 cm goal tolerance. All subgroups are post hoc.
"""

import argparse
import csv
import json
from math import acos, degrees, dist, isfinite
from pathlib import Path
from statistics import median

from analysis.approach import approach
from report import read_trials, require, write_csv

ROOT = Path(__file__).resolve().parents[1]
STEPS = (0, 200, 500, 1000, 2000)
MOVES = (3, 8)


def error_degrees(origin, goal, positions, cm):
    v = [b - a for a, b in zip(origin, goal, strict=True)]
    scale = dist(origin, goal)
    require(scale > 0, "Goal and puck coincide")
    for pos in positions:
        length = dist(pos, origin)
        if length * 100 >= cm:
            dot = sum(x * (b - a) for x, a, b in zip(v, origin, pos, strict=True))
            return round(degrees(acos(max(-1, min(1, dot / (length * scale))))), 6)
    return ""


def extract(root):
    cfg = json.loads((root / "experiment.json").read_text())
    require(cfg == json.loads((ROOT / "experiments/metaworld_pick.json").read_text()), "Wrong split")
    tasks = cfg["pretrain"] + cfg["unseen"]
    meta = json.loads((root / "data/metaworld-109/meta.json").read_text())
    require(meta["train"] == [1] and meta["split"] == "unseen", "Expected one unseen Push demonstration")
    demo = meta["demo_records"][0]["info"]
    reference = {}
    for step in STEPS:
        tag = f"s{step}" if step else "before"
        target = "auto_new_109" if step else "110"
        folder = root / "results/head" / tag
        settings = json.loads((folder / "config.json").read_text())
        require(
            settings["bank"] == "checkpoints/bank" and settings["method"] == "shared", "Different shared bank"
        )
        if step:
            adapter = root / "checkpoints/head" / tag / "t109/d1-n1-b1"
            info = json.loads((adapter / "adapt.json").read_text())
            require(
                settings["adapt"] == f"checkpoints/head/{tag}" and settings["expand"] == cfg["unseen"],
                "Wrong bank expansion",
            )
            require(
                info["bank"] == settings["bank"]
                and info["donor"] == "110"
                and info["task"] == 109
                and info["depth"] == 1
                and info["demo_ids"] == [1]
                and info["mode"] == "frozen_prefix"
                and info["optimizer_steps"] == step
                and info["trainable"] == info["backward_params"] == 23074816
                and all(k.startswith("blocks.17.") for k in info["train_keys"]),
                "Expected one Push head from Pick and Place",
            )
        trials = read_trials(folder, cfg, tasks, "auto_new" if step else "auto_old")
        for idx in range(cfg["trials"]):
            trial = trials[109, idx]
            motion = trial["motion"]
            obs = meta["eval_records"][idx]["info"]
            state = (trial["initial_sha"], trial["seed"], motion["condition"], motion["episode_seed"])
            require(
                state == reference.setdefault(idx, state) and not motion["initial_success"],
                "Unpaired or already solved",
            )
            require(trial["head"] == target, "Unexpected route. Revisit the donor comparison")
            result = approach(trial, meta)
            require(result["xy_error"] is not None and not result["before_entry"], "Check the first approach")
            puck = obs["objects"][0]
            goal = obs["goal"]
            positions = [r[3:] for r in motion["tcp_object_m"]]
            yield dict(
                steps=step,
                start=idx,
                route=target,
                success=int(result["success"]),
                demo_dx_cm=round(100 * (demo["goal"][0] - demo["objects"][0][0]), 6),
                target_dx_cm=round(100 * (goal[0] - puck[0]), 6),
                entry_error_cm=round(result["xy_error"], 6),
                travel_cm=round(100 * max(dist(puck, p) for p in positions), 6),
                **{f"angle_{cm}cm_deg": error_degrees(puck, goal, positions, cm) for cm in MOVES},
            )


def rate(rows):
    return round(100 * sum(int(r["success"]) for r in rows) / len(rows), 4) if rows else ""


def summarize(rows):
    index = {(int(r["steps"]), int(r["start"])): r for r in rows}
    keys = {(step, i) for step in STEPS for i in range(50)}
    require(set(index) == keys and len(rows) == len(keys), "Expected a complete paired panel")
    require(len({float(r["demo_dx_cm"]) for r in rows}) == 1, "Changed demonstration")
    base = [index[0, i] for i in range(50)]
    for step in STEPS:
        after = [index[step, i] for i in range(50)]
        pairs = list(zip(base, after, strict=True))
        for a, b in pairs:
            require(
                float(a["target_dx_cm"]) == float(b["target_dx_cm"]) and isfinite(float(b["target_dx_cm"])),
                "Goal changed",
            )
            require(
                str(b["route"]) == ("auto_new_109" if step else "110") and str(b["success"]) in {"0", "1"},
                "Bad outcome or route",
            )
            require(
                0 <= float(b["entry_error_cm"]) < float("inf") and 0 <= float(b["travel_cm"]) < float("inf"),
                "Bad distance",
            )
            for cm in MOVES:
                v = b[f"angle_{cm}cm_deg"]
                require(
                    (v != "" and 0 <= float(v) <= 180 and float(b["travel_cm"]) >= cm)
                    or (v == "" and float(b["travel_cm"]) <= cm),
                    "Invalid angular error or missing observation",
                )
        lost = [b for a, b in pairs if int(a["success"]) > int(b["success"])]
        out = dict(
            steps=step,
            sr_pct=rate(after),
            gains=sum(int(b["success"]) > int(a["success"]) for a, b in pairs),
            losses=len(lost),
            losses_moved_8cm=sum(r["angle_8cm_deg"] != "" for r in lost),
            median_entry_error_cm=round(median(float(r["entry_error_cm"]) for r in after), 4),
        )
        for label, sign in [("left", -1), ("center", 0), ("right", 1)]:
            group = [r for r in after if side(float(r["target_dx_cm"])) == sign]
            out[label + "_n"] = len(group)
            out[label + "_sr_pct"] = rate(group)
        for cm in MOVES:
            f = f"angle_{cm}cm_deg"
            hit = [(float(a[f]), float(b[f])) for a, b in pairs if a[f] != "" and b[f] != ""]
            out[f"both_moved_{cm}cm"] = len(hit)
            for i, key in enumerate(["before", "after"]):
                out[f"{key}_{f}"] = round(median(v[i] for v in hit), 4) if hit else ""
        yield out


def side(dx):
    return -1 if dx < -5 else 1 if dx > 5 else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or (args.run / "results" if args.run else ROOT / "results")
    source = out / "data/metaworld_push_starts.csv"
    if args.run:
        rows = list(extract(args.run))
    else:
        with source.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    report = list(summarize(rows))
    if args.run:
        source.parent.mkdir(parents=True, exist_ok=True)
        write_csv(source, rows)
    write_csv(out / "metaworld_push.csv", report)


if __name__ == "__main__":
    main()
