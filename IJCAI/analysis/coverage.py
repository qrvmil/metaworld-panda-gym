"""Descriptive task coverage and conditional paired tests on LIBERO-90.

Each model uses one fixed demo per new task. The two-sided exact tests treat
the 20 paired starts within a task as exchangeable under the null. The 170
task/model comparisons on starts 20-39 share a single Holm correction.
Thresholds describe this sample, not the policy's population success rate.
"""

import json

from analysis.growth import ROOT, aggregate_growth, dataset, validate_counts
from analysis.robustness import cohort_checks
from analysis.transfer import exact_mcnemar
from report import require, write_csv

MODELS = ("pi0.5", "SmolVLA")


def compare(rows, plan, targets):
    relevant = [
        r for r in rows if r["comparison"] == "5_to_90" and r["split"] == "unseen" and int(r["offset"]) == 20
    ]
    tests = []
    keys = set()
    for r in relevant:
        t = int(r["task"])
        key = (r["model"], t)
        require(key not in keys and t in targets and r["model"] in MODELS, "Duplicate or unexpected result")
        keys.add(key)
        n, before, after, kept, up, down = [
            int(r[k]) for k in ("starts", "before", "after", "kept", "gained", "lost")
        ]
        require(
            n == 20
            and min(kept, up, down) >= 0
            and kept + up + down <= n
            and before == kept + down
            and after == kept + up,
            "Invalid transition counts",
        )
        require(r["scene"] == plan[t]["scene"], "Incorrect task scene")
        tests.append(
            dict(
                model=r["model"],
                task=t,
                scene=r["scene"],
                starts=n,
                before=before,
                after=after,
                kept=kept,
                gained=up,
                lost=down,
                strict_subset=int(plan[t]["strict_subset"]),
                exact_p=exact_mcnemar(up, down),
                holm_p=1.0,
            )
        )
    require(len(keys) == len(MODELS) * len(targets), "Incomplete test family")
    adjusted = 0.0
    for i, r in enumerate(sorted(tests, key=lambda x: x["exact_p"])):
        adjusted = max(adjusted, min(1.0, (len(tests) - i) * r["exact_p"]))
        r["holm_p"] = adjusted
    return tests


def coverage(tests):
    for model in MODELS:
        for subset in ("all", "strict_subset"):
            data = [r for r in tests if r["model"] == model and (subset == "all" or r[subset])]
            for minimum in (1, 5, 10, 15, 20):
                yield dict(
                    model=model,
                    subset=subset,
                    tasks=len(data),
                    min_successes_of_20=minimum,
                    qualifying_before=sum(r["before"] >= minimum for r in data),
                    qualifying_after=sum(r["after"] >= minimum for r in data),
                    qualifying_from_zero=sum(r["before"] == 0 and r["after"] >= minimum for r in data),
                    fell_below=sum(r["before"] >= minimum and r["after"] < minimum for r in data),
                )


def rebuild(directory=ROOT / "results"):
    cfg = json.loads((ROOT / "experiments/libero85.json").read_text())
    src, dst = cfg["pretrain"], cfg["unseen"]
    rows = dataset(directory, "growth_tasks")
    aggregate_growth(rows, src, dst)
    validate_counts(rows, dataset(directory, "routing"), dataset(directory, "forced"))
    plan = cohort_checks(dataset(directory, "task_selection"), src, dst)
    tests = compare(rows, plan, dst)
    write_csv(directory / "task_coverage.csv", list(coverage(tests)))
    write_csv(directory / "task_tests.csv", tests)


if __name__ == "__main__":
    rebuild()
