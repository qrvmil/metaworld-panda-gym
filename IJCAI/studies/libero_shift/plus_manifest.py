"""Sample a balanced, predeclared subset of the official LIBERO-plus Object variants."""

import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from libero.libero import benchmark

CATEGORIES = ("Camera Viewpoints", "Robot Initial States", "Language Instructions")
root = Path("plus/libero/libero/benchmark")
with contextlib.redirect_stdout(io.StringIO()):
    suite = benchmark.get_benchmark_dict()["libero_object"]()
rows = json.loads((root / "task_classification.json").read_text())["libero_object"]
lookup = {name: i for i, name in enumerate(suite.get_task_names())}
assert len(lookup) == len(rows)
records = []
for task in (4, 3, 0):
    base = json.loads(Path(f"data/libero_object-{task}/meta.json").read_text())
    for category in CATEGORIES:
        group = [r for r in rows if r["category"] == category and r["name"].startswith(base["name"] + "_")]
        group = sorted(group, key=lambda x: (int(x["difficulty_level"]), x["name"]))
        print(task, category, len(group), flush=True)
        for j in np.linspace(0, len(group) - 1, 6).round().astype(int):
            r = group[j]
            i = lookup[r["name"]]
            t = suite.get_task(i)
            states = np.asarray(suite.get_task_init_states(i))
            prompt = t.language if category == "Language Instructions" else base["prompt"]
            assert len(prompt) > 0
            records.append(
                dict(
                    task=i,
                    name=t.name,
                    base_task=task,
                    category=category,
                    difficulty=int(r["difficulty_level"]),
                    suite="libero_object",
                    official_id=r["id"],
                    states_sha256=hashlib.sha256(states.tobytes()).hexdigest(),
                    starts=[0],
                    prompt=prompt,
                    expected_language=t.language,
                )
            )
assert len(records) == len({r["task"] for r in records}) == 54
Path("data/plus-object.json").write_text(json.dumps(records, indent=2))
print("complete", len(records))
