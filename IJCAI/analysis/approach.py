"""Measure where the gripper first descends near object height, using terminal logs only."""

from math import dist, isfinite
from statistics import linear_regression, median, pstdev

from report import require


def approach(trial, meta, trace=None):
    task = trial["task"]
    start = meta["eval_records"][trial["index"]]
    require(task == meta["task"] and task in (109, 110), "Expected Push or Pick and Place")
    motion = trial["motion"]
    require(
        start["seed"] == motion["episode_seed"] and start["condition"] == motion["condition"],
        "Physical start mismatch",
    )
    if trace is None:
        trace = motion["tcp_object_m"]
    require(
        len(trace) == trial["steps"] and all(len(r) == 6 and all(map(isfinite, r)) for r in trace),
        "Invalid gripper and object positions",
    )
    obj = start["info"]["objects"][0]
    goal = start["info"]["goal"]
    limit = {109: 0.05, 110: 0.07}[task]
    gaps = [dist(row[3:], goal) for row in trace]
    require(
        dist(obj, goal) > limit
        and not any(g <= limit for g in gaps[:-1])
        and (gaps[-1] <= limit) == trial["success"],
        "Object trajectory does not match the recorded outcome",
    )
    entry = next((i for i, row in enumerate(trace) if row[2] <= obj[2] + 0.03), None)
    shifted = [dist(row[3:], obj) for row in trace]
    return dict(
        x=obj[0] * 100,
        x_demo=meta["demo_records"][0]["info"]["objects"][0][0] * 100,
        x_hand=trace[entry][0] * 100 if entry is not None else None,
        xy_error=dist(trace[entry][:2], obj[:2]) * 100 if entry is not None else None,
        object_moved=max(shifted) >= 0.01,
        before_entry=entry is not None and max(shifted[: entry + 1]) > 0.01,
        success=trial["success"],
        correct=trial["head"] == (str(task) if meta["split"] == "pretrain" else f"auto_new_{task}"),
    )


def summarize(rows, label, step, meta):
    require(len(rows) == 50, "Incomplete task")
    active = [row for row in rows if row["x_hand"] is not None]
    one_shot = meta["split"] == "unseen"
    far = [row for row in rows if one_shot and abs(row["x"] - row["x_demo"]) >= 5]
    far_active = [row for row in far if row["x_hand"] is not None]
    x = [row["x"] for row in active]
    y = [row["x_hand"] for row in active]
    scaled = 10 * linear_regression(x, y).slope if len(set(x)) > 1 else None
    return dict(
        bank=label,
        task=meta["name"],
        split=meta["split"],
        steps=step,
        starts=len(rows),
        successes=sum(r["success"] for r in rows),
        correct_routes=sum(r["correct"] for r in rows),
        moved_1cm=sum(r["object_moved"] for r in rows),
        reached_height=len(active),
        object_moved_by_entry=sum(r["before_entry"] for r in active),
        hand_dx_per_10cm=round(scaled, 4) if scaled is not None else "",
        median_xy_error_cm=round(median(r["xy_error"] for r in active), 4) if active else "",
        far_x_starts=len(far) if one_shot else "",
        far_x_successes=sum(r["success"] for r in far) if one_shot else "",
        far_x_reached=len(far_active) if one_shot else "",
        far_x_closer_to_demo=sum(
            abs(r["x_hand"] - r["x_demo"]) < abs(r["x_hand"] - r["x"]) for r in far_active
        )
        if one_shot
        else "",
    )


def geometry(meta):
    rows = meta["demo_records"] + meta["eval_records"]
    delta = [
        [100 * (g - x) for x, g in zip(r["info"]["objects"][0], r["info"]["goal"], strict=True)] for r in rows
    ]
    return dict(
        task=meta["name"],
        split=meta["split"],
        demos=len(meta["demo_records"]),
        tests=len(meta["eval_records"]),
        **{
            f"goal_minus_object_{name}_sd_cm": round(pstdev(axis), 5)
            for name, axis in zip("xyz", zip(*delta), strict=True)
        },
    )
