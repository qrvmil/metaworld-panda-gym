"""Rebuild paired success and retention tables for LIBERO-90."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from report import require, write_csv

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("starts", "before", "after", "kept", "gained", "lost", "changed_route", "same_trace_on_same_route")


def compare_trials(model, offset, comparison, split, tasks, before, after, scenes):
    expected = {(t, i) for t in tasks for i in range(offset, offset + 20)}
    require(before.keys() == after.keys() == expected, "Different or incomplete paired starts")
    result = []
    fixed = comparison == "fixed_copy_to_tuned"
    for t in tasks:
        stats = dict.fromkeys(FIELDS, 0)
        for i in range(offset, offset + 20):
            k = t, i
            a, b = before[k], after[k]
            for x in (a, b):
                require(x["task"] == t and x["index"] == i and x["seed"] == 7, f"Wrong trial {k}")
                require(type(x["success"]) is bool and x["steps"] > 0, f"Bad outcome {k}")
                for key in ("initial_sha", "action_sha"):
                    require(re.fullmatch(r"[a-f0-9]{64}", x[key]), f"Invalid {key} {k}")
            require(a["initial_sha"] == b["initial_sha"], f"Different image {k}")
            require(a.get("state_sha") == b.get("state_sha"), f"Different state {k}")
            if model == "SmolVLA":
                require(
                    a.get("state_sha") and not a.get("reused_before"),
                    f"Unmatched state or stale baseline {k}",
                )
            if fixed:
                require(a["head"] == f"{t}_copy" and b["head"] == f"{t}_b1", f"Wrong fixed head {k}")
                changed = False
            else:
                mode = "auto_old" if comparison == "5_to_90" else "auto_new"
                require(a["mode"] == mode and b["mode"] == "auto_new", f"Wrong routing mode {k}")
                changed = str(a["head"]) != str(b["head"])
            win_a, win_b = a["success"], b["success"]
            same = a["action_sha"] == b["action_sha"]
            require(
                not same or (win_a == win_b and a["steps"] == b["steps"]), f"Identical trace conflict {k}"
            )
            stats["starts"] += 1
            stats["before"] += win_a
            stats["after"] += win_b
            stats["kept"] += win_a and win_b
            stats["gained"] += win_b and not win_a
            stats["lost"] += win_a and not win_b
            stats["changed_route"] += changed
            stats["same_trace_on_same_route"] += same and not changed
        result.append(
            dict(
                model=model,
                offset=offset,
                comparison=comparison,
                split=split,
                task=t,
                scene=scenes[t],
                **stats,
            )
        )
    return result


def aggregate_growth(rows, sources, targets):
    cohorts = {
        ("5_to_90", "pretrain"): sources,
        ("5_to_90", "unseen"): targets,
        ("13_to_90", "pretrain"): sources,
        ("13_to_90", "early"): targets[:8],
        ("fixed_copy_to_tuned", "unseen"): targets,
    }
    groups = defaultdict(list)
    for r in rows:
        key = (r["model"], int(r["offset"]), r["comparison"], r["split"])
        counts = {k: int(r[k]) for k in FIELDS}
        n = counts["starts"]
        require(n == 20 and all(0 <= v <= n for v in counts.values()), "Invalid episode counts")
        require(counts["before"] == counts["kept"] + counts["lost"], "Inconsistent baseline")
        require(counts["after"] == counts["kept"] + counts["gained"], "Inconsistent endpoint")
        require(counts["before"] + counts["gained"] <= n, "Too many transitions")
        require(counts["same_trace_on_same_route"] + counts["changed_route"] <= n, "Invalid route count")
        require(
            counts["same_trace_on_same_route"] + counts["lost"] + counts["gained"] <= n,
            "Trace count conflicts with outcomes",
        )
        groups[key].append((int(r["task"]), counts))
    expected = {
        (m, offset, c, s)
        for m, offset in (("pi0.5", 0), ("pi0.5", 20), ("SmolVLA", 20))
        for c, s in cohorts
        if not (m == "SmolVLA" and c == "fixed_copy_to_tuned")
    }
    require(set(groups) == expected, "Missing or unexpected comparison")
    result = []
    for (model, offset, comparison, split), items in groups.items():
        ids = sorted(t for t, _ in items)
        require(ids == sorted(cohorts[comparison, split]), "Duplicate, missing or unexpected task")
        counts = {k: sum(x[k] for _, x in items) for k in FIELDS}
        a, b = counts["before"], counts["after"]
        n = counts.pop("starts")
        result.append(
            dict(
                model=model,
                starts=f"{offset}-{offset + 19}",
                comparison=comparison,
                split=split,
                tasks=len(items),
                episodes=n,
                before_pct=round(100 * a / n, 4),
                after_pct=round(100 * b / n, 4),
                change_pp=round(100 * (b - a) / n, 4),
                kept_pct=round(100 * counts["kept"] / a, 4) if a else "",
                **counts,
            )
        )
    return result


def validate_counts(rows, routes, fixed):
    by_key = {(r["model"], int(r["task"])): r for r in routes}
    require(len(routes) == len(by_key) == 180, "Incomplete or repeated routing rows")
    by_task = {int(r["task"]): r for r in fixed}
    require(len(fixed) == len(by_task) == 85, "Incomplete or repeated fixed-head rows")
    for r in rows:
        if int(r["offset"]) != 20:
            continue
        key = (r["model"], int(r["task"]))
        if r["comparison"] == "5_to_90":
            ref = by_key[key]
            require(
                ref["split"] == r["split"]
                and all(int(r[k]) == int(ref[k]) for k in ("starts", "before", "after")),
                f"Unmatched routing baseline {key}",
            )
        if r["comparison"] == "fixed_copy_to_tuned":
            ref = by_task[key[1]]
            require(
                int(r["after"]) == int(ref["forced"]) and int(r["starts"]) == int(ref["starts"]),
                f"Unmatched fixed-head panel {key}",
            )


def dataset(directory, name):
    with (directory / "data" / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def rebuild(directory=ROOT / "results"):
    cfg = json.loads((ROOT / "experiments/libero85.json").read_text())
    rows = dataset(directory, "growth_tasks")
    totals = aggregate_growth(rows, cfg["pretrain"], cfg["unseen"])
    validate_counts(rows, dataset(directory, "routing"), dataset(directory, "forced"))
    write_csv(directory / "growth.csv", totals)


if __name__ == "__main__":
    rebuild()
