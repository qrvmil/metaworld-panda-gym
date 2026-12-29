"""Cross-check the preselected test-only rows against the pinned benchmark API."""

import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from libero.libero.benchmark import get_benchmark

SPLIT = "libero_industry_test"
if __name__ == "__main__":
    assert version("robosuite") == "1.4.0"
    suite = get_benchmark(SPLIT)(0)
    with Path(__file__).with_name("industry.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(suite.get_task_names()) == 36
    out = []
    for row in rows:
        i = int(row["official_test_index"])
        task = suite.get_task(i)
        assert task.name == row["task_id"] and task.problem_folder == row["suite"], (task, row)
        assert row["embodiment"] == "panda"
        assert all((Path("industry") / row[k]).is_file() for k in ("bddl_path", "init_state_path"))
        if int(row["pilot"]):
            states = np.asarray(suite.get_task_init_states(i, embodiment="panda"))
            assert len(states) >= 10, states.shape
            out.append(
                dict(
                    suite=SPLIT,
                    task=i,
                    name=task.name,
                    prompt=task.language,
                    starts=list(range(10)),
                    available=len(states),
                    horizon=int(row["takt_steps"]),
                    robot="Panda",
                    states_sha256=hashlib.sha256(states.tobytes()).hexdigest(),
                    revision=row["source_revision"],
                )
            )
    assert [r["task"] for r in out] == [0, 12, 24]
    Path("data/industry-test.json").write_text(json.dumps(out, indent=2) + "\n")
    print([(r["task"], r["prompt"], r["horizon"]) for r in out])
