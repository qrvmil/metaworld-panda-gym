"""Separate success at acquisition, after further updates and at the end of each stream."""

import json
from collections import defaultdict

from analysis.growth import ROOT, dataset
from report import require, write_csv

FULL = "Full SFT"
PRIVATE = "Shared base + head"
BANK = "Bank + routed head"


def transitions(first, last, won, lost, same):
    require(all(0 <= v <= 20 for v in (first, last, won, lost, same)), "Invalid episode count")
    require(last - first == won - lost and lost <= first and first + won <= 20, "Inconsistent outcomes")
    require(same + won + lost <= 20, "Changed outcome with identical actions")


def summarize(model, method, split, start, end, rows):
    n = 20 * len(rows)
    before, after, gained, lost, same = map(sum, zip(*rows, strict=True))
    return dict(
        model=model,
        method=method,
        split=split,
        tasks=len(rows),
        first_measurement=start,
        second_measurement=end,
        episode_pairs=n,
        first_sr_pct=round(100 * before / n, 4),
        second_sr_pct=round(100 * after / n, 4),
        kept=before - lost,
        gained=gained,
        lost=lost,
        identical_actions=same,
    )


def pilot_stages(rows, pretrain, additions):
    expected = {(m, t) for m in (FULL, BANK) for t in pretrain + additions[:3]}
    groups = defaultdict(list)
    for r in rows:
        t, method = int(r["task"]), r["method"]
        key = method, t
        require(key in expected and int(r["starts"]) == 20, "Bad pilot cell")
        expected.remove(key)
        split = "pretrain" if t in pretrain else "unseen"
        require(r["split"] == split, "Bad pilot cohort")
        pair = tuple(int(r[k]) for k in ("after_three", "after_eight", "gained", "lost", "identical_actions"))
        transitions(*pair)
        groups[method, split].append(pair)
    require(not expected, "Incomplete pilot")
    return [summarize("pi0.5", m, s, "after 3", "after 8", p) for (m, s), p in groups.items()]


def smol_history(rows, private, pretrain, additions):
    require(len(additions) == 8 and len(pretrain) == 5, "Wrong stream length")
    positions = dict.fromkeys(pretrain, 0)
    positions.update({t: i for i, t in enumerate(additions, 1)})
    expected = {
        (i, t) for i in range(1, 9) for t, j in positions.items() if (j == 0 and i in (3, 7, 8)) or 0 < j <= i
    }
    cells = {}
    for r in rows:
        stage, t = int(r["after"]), int(r["task"])
        require((stage, t) in expected and int(r["n"]) == 20, "Bad history cell")
        expected.remove((stage, t))
        j = positions[t]
        require(
            int(r["last"]) == additions[stage - 1]
            and int(r["enrolled"]) == j
            and int(r["later_tasks"]) == stage - j
            and r["group"] == ("pretrain" if not j else "unseen"),
            "History has a different order",
        )
        pair = tuple(int(r[k]) for k in ("immediately", "final", "gained", "lost", "same_actions"))
        transitions(*pair)
        if j == stage:
            require(pair[-1] == 20, "Diagonal does not match immediate evaluation")
        cells[stage, t] = pair
    require(not expected, "Missing stages")
    for (_, t), pair in cells.items():
        require(pair[0] == cells[8, t][0], "Immediate evaluation changed between pairs")
    seen = set()
    private_old = []
    for r in private:
        t = int(r["task"])
        require(t not in seen and t in positions and int(r["starts"]) == 20, "Bad private comparison")
        seen.add(t)
        before, head, now, lost, won, same = (
            int(r[k])
            for k in (
                "parent",
                "private",
                "sft_at_entry",
                "sft_only",
                "private_only",
                "identical_from_parent",
            )
        )
        require(
            int(r["enrolled"]) == positions[t]
            and cells[8, t][0] == now
            and r["split"] == ("pretrain" if t in pretrain else "unseen"),
            "Private and sequential controls disagree",
        )
        require(0 <= int(r["correct_routes"]) <= 20 and 0 <= before <= 20 and 0 <= same <= 20, "Bad input")
        transitions(now, head, won, lost, 0)
        if t in pretrain:
            require(before == now, "Initial model mismatch")
            transitions(now, head, won, lost, same)
            private_old.append((now, head, won, lost, same))
    require(seen == set(positions), "Missing private tasks")
    return [
        summarize("SmolVLA", FULL, "pretrain", "before", "after 8", [cells[8, t] for t in pretrain]),
        summarize("SmolVLA", PRIVATE, "pretrain", "before", "after 8", private_old),
        summarize(
            "SmolVLA",
            FULL,
            "unseen",
            "on acquisition",
            "next task",
            [cells[positions[t] + 1, t] for t in additions[:-1]],
        ),
        summarize("SmolVLA", FULL, "unseen", "on acquisition", "after 8", [cells[8, t] for t in additions]),
    ]


def device_panels(rows, timing, panels):
    expected = {
        (n, m, t)
        for n, cfg in panels.items()
        for m in (FULL, PRIVATE, BANK)
        for t in cfg["pretrain"] + cfg["unseen"]
    }
    needed = {(n, t) for n, cfg in panels.items() for t in cfg["unseen"]}
    measured = [(int(r["panel"]), int(r["task"])) for r in timing]
    require(
        len(needed) == len(set(t for _, t in needed)) == len(measured) and set(measured) == needed,
        "Timing must cover both disjoint sequences",
    )
    scores = defaultdict(list)
    initial = {}
    for r in rows:
        n, m, t = int(r["panel"]), r["method"], int(r["task"])
        key = n, m, t
        require(key in expected and int(r["starts"]) == 20, "Wrong device panel")
        expected.remove(key)
        split = "pretrain" if t in panels[n]["pretrain"] else "unseen"
        require(r["split"] == split, "Wrong device panel split")
        pair = tuple(int(r[k]) for k in ("before", "after", "gained", "lost", "identical_actions"))
        transitions(*pair)
        if m != BANK:
            require(initial.setdefault((n, t), pair[0]) == pair[0], "Inconsistent shared base")
        scores[n, m, split].append(pair[1])
    require(not expected, "Incomplete device panels")
    out = []
    for panel in [*panels, "8 + 12"]:
        ids = panels if panel == "8 + 12" else [panel]
        for m in (FULL, PRIVATE, BANK):
            item = dict(panel=panel, method=m)
            for split in ("pretrain", "unseen"):
                hits = [v for i in ids for v in scores[i, m, split]]
                item[split + "_sr_pct"] = round(100 * sum(hits) / (20 * len(hits)), 4)
            out.append(item)
    return out


def same_device_intervals(rows, scenes):
    from analysis.robustness import interval

    by_task = defaultdict(dict)
    for r in rows:
        if r["split"] != "unseen":
            continue
        key = (int(r["panel"]), int(r["task"]))
        require(r["method"] not in by_task[key] and int(r["starts"]) == 20, "Duplicate or incomplete arm")
        by_task[key][r["method"]] = int(r["after"])
    require(len(by_task) == len({t for n, t in by_task}) == 20, "Missing or overlapping tasks")
    require(all(set(v) == {FULL, PRIVATE, BANK} for v in by_task.values()), "Missing arm")
    labels = {int(r["task"]): r["scene"] for r in scenes}
    require(len(labels) == len(scenes) == 90, "Invalid scene catalog")
    out = []
    for group in (8, 12, 20):
        for left, right in ((FULL, PRIVATE), (FULL, BANK), (PRIVATE, BANK)):
            pairs = [
                dict(before=v[left], after=v[right], starts=20, scene=labels[t])
                for (n, t), v in by_task.items()
                if n == group or group == 20
            ]
            require(len(pairs) == group, "Wrong stream size")
            summary = interval(pairs)
            out.append(
                dict(
                    panel="8 + 12" if group == 20 else group,
                    reference=left,
                    comparison=right,
                    scenes=summary["scenes"],
                    difference_pp=summary["delta_pp"],
                    low_pp=summary["scene_low_pp"],
                    high_pp=summary["scene_high_pp"],
                    tasks_won=sum(p["after"] > p["before"] for p in pairs),
                    tasks_tied=sum(p["after"] == p["before"] for p in pairs),
                    tasks_lost=sum(p["after"] < p["before"] for p in pairs),
                )
            )
    return out


def rebuild(directory=ROOT / "results"):
    cfg = {n: json.loads((ROOT / "experiments" / f"libero{n}.json").read_text()) for n in (8, 12)}
    pretrain, additions = cfg[8]["pretrain"], cfg[8]["unseen"]
    stages = pilot_stages(dataset(directory, "pilot_stages"), pretrain, additions)
    history = smol_history(
        dataset(directory, "smol_history"), dataset(directory, "smol_private"), pretrain, additions
    )
    matched = dataset(directory, "same_device")
    devices = device_panels(matched, dataset(directory, "timing"), cfg)
    comparisons = same_device_intervals(matched, dataset(directory, "task_selection"))
    write_csv(directory / "same_device_intervals.csv", comparisons)
    write_csv(directory / "retention.csv", [*stages, *history])
    write_csv(directory / "same_device.csv", devices)


if __name__ == "__main__":
    rebuild()
