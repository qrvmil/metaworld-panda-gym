"""Audit published first-observation choices on known tasks.

Read the eval split of qrvmil/metaworld-panda-gym at revision
92ad96319eeae3bb4435c7dd38ae0ca32db3ee16. The original paper's reported task
success and these specialist-selection counts are different measures.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_SHA = "110a8b60f249c6522d0e862099c00cba40580bec4d5fbb9cc1ea71d32c1cb35f"


def top(scores, field):
    value = max(x[field] for x in scores)
    return {x["expert"] for x in scores if x[field] == value}


def audit(rows, plan):
    result = []
    for suite, label in (("mw", "metaworld"), ("panda", "panda_gym")):
        spec = plan[label]
        names = spec["names"][: len(spec["sources"])]
        for idx, name in enumerate(names):
            correct = f"sft-{idx}"
            table = {}
            for item in rows:
                if item["suite"] != suite or item["task"] != name:
                    continue
                batch = table.setdefault(item["seed"], {})
                if item["mode"] in batch:
                    raise ValueError(f"Duplicate episode for {name}")
                batch[item["mode"]] = item
            if len(table) != 50 or any(set(x) != {"sft", "oracle", "routed"} for x in table.values()):
                raise ValueError(f"Incomplete evaluation for {name}")
            counts = dict(
                author_unique=0,
                author_with_ties=0,
                author_ties=0,
                selected=0,
                routed_success=0,
                oracle_success=0,
            )
            for batch in table.values():
                r = batch["routed"]
                q = json.loads(r["route_json"])
                if q["route_count"] != 1 or q["mode"] != "action-only-centroid":
                    raise ValueError("Unexpected routing mode")
                scores = q["scores"]
                if len(scores) != 5 or {x["expert"] for x in scores} != {f"sft-{i}" for i in range(5)}:
                    raise ValueError("Wrong set of candidates")
                if r["selected"] != q["selected_expert"] or r["selected"] not in top(scores, "score"):
                    raise ValueError("Published choice disagrees with final scores")
                winners = top(scores, "author_score")
                counts["author_unique"] += winners == {correct}
                counts["author_with_ties"] += correct in winners
                counts["author_ties"] += len(winners) > 1
                counts["selected"] += r["selected"] == correct
                counts["routed_success"] += r["success"]
                counts["oracle_success"] += batch["oracle"]["success"]
            result.append(dict(suite=label, task=name, starts=len(table), **counts))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, help="Path to eval/episodes.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "reference" / "routing.csv")
    args = parser.parse_args()
    if hashlib.sha256(args.episodes.read_bytes()).hexdigest() != EVAL_SHA:
        raise ValueError("Unexpected release of eval/episodes.parquet")
    import pyarrow.parquet as pq

    data = pq.read_table(
        args.episodes, columns=["mode", "route_json", "selected", "suite", "task", "success", "seed"]
    )
    plan = json.loads((ROOT / "benchmarks" / "reference.json").read_text())
    rows = audit(data.to_pylist(), plan)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for suite in ("metaworld", "panda_gym"):
        group = [r for r in rows if r["suite"] == suite]
        denom = sum(r["starts"] for r in group)
        print(
            suite,
            {
                name: round(100 * sum(r[name] for r in group) / denom, 2)
                for name in (
                    "author_unique",
                    "author_with_ties",
                    "selected",
                    "routed_success",
                    "oracle_success",
                )
            },
        )


if __name__ == "__main__":
    main()
