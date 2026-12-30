"""Scene-clustered changes on matched starts and independent one-demo fits."""

import json
from itertools import product

import numpy as np

from analysis.growth import ROOT, aggregate_growth, dataset, validate_counts
from report import require, write_csv

DRAWS = 100000
BOOTSTRAP_SEED = 20261230


def cohort_checks(rows, sources, targets):
    plan = {int(r["task"]): r for r in rows}
    require(len(plan) == len(rows) == 90 and set(plan) == set(sources + targets), "Invalid LIBERO-90 catalog")
    source_scenes = {plan[t]["scene"] for t in sources}
    for t, r in plan.items():
        expected = (
            "pretrain"
            if t in sources
            else "discovery"
            if t in targets[:8]
            else "second"
            if t in targets[8:20]
            else "remaining"
        )
        require(r["group"] == expected and bool(r["scene"]), "Incorrect task group")
        require(int(r["selected_scene"]) == int(r["scene"] in source_scenes), "Wrong scene overlap")
        require(int(r["screen_prompt"]) in (0, 1), "Invalid text selection flag")
        keep = t in targets[8:] and not int(r["selected_scene"]) and not int(r["screen_prompt"])
        require(int(r["strict_subset"]) == int(keep), "Invalid exclusion flag")
    require(sum(int(r["strict_subset"]) for r in rows) == 52, "Expected 52 tasks after filtering")
    return plan


def interval(rows):
    scenes = sorted({r["scene"] for r in rows})
    require(len(scenes) > 1, "Insufficient scenes")
    counts = np.array(
        [
            [
                sum(int(r[field]) for r in rows if r["scene"] == scene)
                for field in ("before", "after", "starts")
            ]
            for scene in scenes
        ]
    )
    pairs = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(scenes), size=(DRAWS, len(scenes)))
    sample = counts[pairs].sum(axis=1)
    changes = 100 * (sample[:, 1] - sample[:, 0]) / sample[:, 2]
    low, high = np.percentile(changes, [2.5, 97.5])
    before, after, starts = map(int, counts.sum(axis=0))
    return dict(
        tasks=len(rows),
        scenes=len(scenes),
        episodes=starts,
        before_pct=round(100 * before / starts, 4),
        after_pct=round(100 * after / starts, 4),
        delta_pp=round(100 * (after - before) / starts, 4),
        scene_low_pp=round(float(low), 4),
        scene_high_pp=round(float(high), 4),
        tasks_with_zero_success=sum(int(r["after"]) == 0 for r in rows),
    )


def splits(rows, plan, targets):
    for r in rows:
        ref = plan[int(r["task"])]
        require(
            ref["scene"] == r["scene"] and int(r["strict_subset"]) == int(ref["strict_subset"]),
            "Scene or filter changed",
        )
    result = []
    subsets = {
        "all": targets,
        "outside_first_20": targets[20:],
        "outside_pilot_scene_and_prompt": [t for t in targets if int(plan[t]["strict_subset"])],
    }
    for model, offset in [("pi0.5", 20), ("SmolVLA", 20), ("pi0.5", 0)]:
        for comparison in ("5_to_90", "fixed_copy_to_tuned"):
            if model == "SmolVLA" and comparison == "fixed_copy_to_tuned":
                continue
            for name, ids in subsets.items():
                sample = [
                    r
                    for r in rows
                    if r["model"] == model
                    and int(r["offset"]) == offset
                    and r["comparison"] == comparison
                    and int(r["task"]) in ids
                ]
                require(sorted(int(r["task"]) for r in sample) == sorted(ids), "Wrong sensitivity sample")
                result.append(
                    dict(
                        model=model,
                        starts=f"{offset}-{offset + 19}",
                        comparison=comparison,
                        subset=name,
                        **interval(sample),
                    )
                )
    return result


def repeat_summary(rows, sources, pilot):
    demos = [1, 4, 7, 21, 10]
    seeds = [828, 1828]
    expected = set(product(demos, seeds, sources + pilot))
    keys = [(int(r["demo"]), int(r["train_seed"]), int(r["task"])) for r in rows]
    require(len(keys) == len(expected) and set(keys) == expected, "Missing or duplicate repeat")
    for r in rows:
        require(r["group"] == ("pretrain" if int(r["task"]) in sources else "unseen"), "Wrong split")
        require(
            int(r["starts"]) == 20 and all(0 <= int(r[k]) <= 20 for k in ("successes", "own_head")),
            "Bad repeat counts",
        )
    result = []
    for demo in demos + [None]:
        block = [r for r in rows if demo is None or int(r["demo"]) == demo]

        def rate(group):
            subset = [r for r in block if r["group"] == group]
            return round(
                100 * sum(int(r["successes"]) for r in subset) / sum(int(r["starts"]) for r in subset), 4
            )

        result.append(
            dict(
                demo=demo or "Mean",
                demos_per_fit=1,
                updates=200,
                train_seeds=len(seeds),
                starts_per_task=20,
                pretrain_pct=rate("pretrain"),
                unseen_pct=rate("unseen"),
            )
        )
    return result


def rebuild(directory=ROOT / "results"):
    cfg = json.loads((ROOT / "experiments/libero85.json").read_text())
    sources, targets = cfg["pretrain"], cfg["unseen"]
    rows = dataset(directory, "growth_tasks")
    aggregate_growth(rows, sources, targets)
    validate_counts(rows, dataset(directory, "routing"), dataset(directory, "forced"))
    plan = cohort_checks(dataset(directory, "task_selection"), sources, targets)
    repeated = repeat_summary(dataset(directory, "repeat_tasks"), sources, targets[:8])
    sensitivity = splits(rows, plan, targets)
    write_csv(directory / "sensitivity.csv", sensitivity)
    write_csv(directory / "one_demo_repeats.csv", repeated)


if __name__ == "__main__":
    rebuild()
