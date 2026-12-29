"""Compare matched Panda scenes after adding Flip or enabling wrist control on every task."""

import argparse
from pathlib import Path
from statistics import mean

from analysis.paired import read
from analysis.transfer import check_bank, load, registration
from report import matched, require, write_csv

TARGETS = {0: "Reach", 2: "Slide", 4: "Stack"}


def validate_data(roots):
    left, right = [read(p / "experiment.json") for p in roots]
    pose = right.get("pose_all", False)
    require(
        right["pretrain"] == [1, 3, 5] and right["unseen"] == [0, 2, 4] and right["wrist_pretrain"],
        "Wrong source panel",
    )
    if pose:
        require(
            right == dict(left, pose_all=True) and not left.get("pose_all"), "Unexpected wrist experiment"
        )
    else:
        require(left["pretrain"] == [1, 3] and left["unseen"] == [0, 2, 4, 5], "Unexpected Flip experiment")
    for task in range(6):
        old, new = [read(r / f"data/panda_gym-{task}/meta.json") for r in roots]
        require(old["eval_records"] == new["eval_records"], f"Different test scenes for {task}")
        require(old["prompt"] == new["prompt"], "Instruction mismatch")
        if task != 5 or pose:
            keys = ["seed", "condition", "rgb", "info"]
            if not pose or task == 5:
                keys.extend(["actions_sha", "images_sha", "steps"])
            a, b = old["demo_records"], new["demo_records"]
            require(
                len(a) == len(b) and all(x[key] == y[key] for x, y in zip(a, b) for key in keys),
                f"Unmatched training examples for task {task}",
            )
        if pose:
            require(new["controller"] == new["name"].replace("-v3", "Joints-v3"), "Wrong controller")
        if task == 5:
            require(
                new["controller"] == "PandaFlipJoints-v3" and len(new["demo_records"]) == 50,
                "Flip pretraining data",
            )
            require(
                all(
                    r["success"]
                    and not r["info"]["initial_success"]
                    and r["terminal_fingers"] == 2
                    and r["terminal_height"] > 0.06
                    and r["wrist_rotation_rad"] >= 0.20
                    for r in new["demo_records"]
                ),
                "Invalid Flip demonstration",
            )
    for root in roots:
        cfg = read(root / "experiment.json")
        require(cfg["suite"] == "panda_gym" and cfg["trials"] == 50, "Wrong Panda experiment")
        check_bank(root, cfg)
        for t in TARGETS:
            m = read(root / f"data/panda_gym-{t}/meta.json")
            require(m["train"] == [1] and m["split"] == "unseen", "One-shot support expected")
    return [left, right]


def compare(roots, steps):
    configs = validate_data(roots)
    pose = bool(configs[1].get("pose_all"))
    require(len(steps) == len(set(steps)) and 0 not in steps, "Wrong step list")
    output = []
    initial = None
    for step in (0, *steps):
        pair = [load(root, cfg, step) for root, cfg in zip(roots, configs)]
        if not step:
            initial = pair
        else:
            for before, after in zip(initial, pair):
                matched(before, after)
        if pose:
            require(pair[0].keys() == pair[1].keys(), "Different episode sets")
            for key, a in pair[0].items():
                b = pair[1][key]
                require(
                    a["initial_sha"] == b["initial_sha"]
                    and all(
                        a["motion"][field] == b["motion"][field]
                        for field in ("episode_seed", "condition", "initial_success")
                    ),
                    f"Pose reset changed for {key}",
                )
        else:
            matched(*[{k: v for k, v in x.items() if k[0] != 5} for x in pair])
        for t, name in TARGETS.items():
            donor = registration(roots, t, step, configs)
            pairs = [(pair[0][t, i], pair[1][t, i]) for i in range(50)]
            eligible = [(a, b) for a, b in pairs if not a["motion"]["initial_success"]]
            slot = f"auto_new_{t}"
            output.append(
                dict(
                    intervention="pose_all" if pose else "add_flip",
                    steps=step,
                    task=name,
                    starts=len(pairs),
                    before_successes=sum(a["success"] for a, _ in pairs),
                    after_successes=sum(b["success"] for _, b in pairs),
                    gains=sum(b["success"] and not a["success"] for a, b in pairs),
                    losses=sum(a["success"] and not b["success"] for a, b in pairs),
                    nontrivial_starts=len(eligible),
                    before_nontrivial=sum(a["success"] for a, _ in eligible),
                    after_nontrivial=sum(b["success"] for _, b in eligible),
                    before_donor=donor[0],
                    after_donor=donor[1],
                    before_own=sum(a["head"] == slot for a, _ in pairs) if step else "",
                    after_own=sum(b["head"] == slot for _, b in pairs) if step else "",
                )
            )
    return output


def source_rates(records):
    """Report source checkpoints on all starts and by distance on the nontrivial starts."""
    output = []
    fields = ("shared", "ema_pretrain", "specialist", "bank", "expanded", "collector", "diagnostic_bank_80")
    for task in ("PandaPush-v3", "PandaPickAndPlace-v3"):
        rows = [r for r in records if r["task"] == task]
        require(len(rows) == len({r["seed"] for r in rows}) == 50, "Expected 50 distinct starts")
        for r in rows:
            require(all(int(r[f]) in (0, 1) for f in (*fields, "initial_success")), "Invalid indicator")
            require(int(r["bank"]) <= int(r["diagnostic_bank_80"]), "Inconsistent cutoff")
            require(float(r["distance_cm"]) >= 0, "Invalid object-to-goal distance")
        active = sorted(
            (r for r in rows if not int(r["initial_success"])), key=lambda r: float(r["distance_cm"])
        )
        k = len(active) // 2
        require(k > 0 and 2 * k == len(active), "Expected even nontrivial sample")
        a, b = (float(r["distance_cm"]) for r in active[k - 1 : k + 1])
        require(a < b, "Distance tie at the median")
        for label, group in (
            ("all", rows),
            ("nontrivial", active),
            ("near", active[:k]),
            ("far", active[k:]),
        ):
            output.append(
                dict(
                    task=task,
                    group=label,
                    starts=len(group),
                    median_split_cm=round((a + b) / 2, 4),
                    **{f + "_sr_pct": round(100 * mean(int(r[f]) for r in group), 4) for f in fields},
                )
            )
    require(len(records) == 100, "Unexpected source panel")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--steps", type=int, nargs="+", default=[200])
    parser.add_argument(
        "--pose", action="store_true", help="Compare the two three-source banks with different controllers."
    )
    args = parser.parse_args()
    names = ("panda3", "panda_pose") if args.pose else ("panda2", "panda3")
    roots = [args.runs / x for x in names]
    rows = compare(roots, args.steps)
    write_csv(roots[1] / "results/transfer.csv", rows)
    for step in (0, *args.steps):
        block = [r for r in rows if r["steps"] == step]
        rates = [100 * mean(r[k + "_successes"] / r["starts"] for r in block) for k in ("before", "after")]
        print(f"{step} steps    {names[0]} {rates[0]:.1f}%    {names[1]} {rates[1]:.1f}%")


if __name__ == "__main__":
    main()
