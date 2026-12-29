"""Evaluate the bank on fixed variants. No training on Plus or Industry."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from run import ROOT, attach

REVISIONS = {
    "plus": "4976dc30028e805ff8094b55501d532c48fec182",
    "industry": "ae0cede27f3408c407a96d5f88414491d48cb7bd",
}
SOURCES = (46, 50, 51, 78, 81)
CLEAN = (4, 3, 0)
ADDED = (48, 49, 52, 74, 28, 44, 70, 6)
INDUSTRY = {0: 384, 12: 280, 24: 387}
STAGES = {"plus": ("prepare", "adapt", "eval", "report"), "industry": ("prepare", "eval", "report")}


def configure(name, source, sim):
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISIONS[name]:
        raise ValueError(f"{name} requires revision {REVISIONS[name]}")
    attach(Path(name), source)
    config = Path("config").resolve()
    config.mkdir(exist_ok=True)
    data = Path("data")
    data.mkdir(exist_ok=True)
    root = source / "libero/libero"
    empty = config / "no_demos"
    empty.mkdir(exist_ok=True)
    paths = dict(
        benchmark_root=root,
        bddl_files=root / "bddl_files",
        init_states=root / "init_files",
        datasets=empty if name == "industry" else data.resolve(),
        assets=root / "assets",
    )
    target = config / "config.yaml"
    content = "".join(f"{key}: {json.dumps(str(value))}\n" for key, value in paths.items())
    if target.exists() and target.read_text() != content:
        raise ValueError("Existing simulator paths differ")
    target.write_text(content)
    os.environ["SIM"] = str(sim)
    os.environ["SIM_PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT), str(source), os.environ.get("SHIFT_EXTRA_PATH")))
    )
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.pop("SIM_BACKEND", None)
    if name == "industry":
        os.environ["SIM_BACKEND"] = "industry"


def industry_results(out):
    spec = json.loads((out / "config.json").read_text())
    assert spec["industry_updates"] == 0 and not spec["smoke"] and tuple(spec["expand"]) == ADDED
    assert (spec["seed"], spec["replan"], spec["flow_steps"], spec["workers"], spec["resolution"]) == (
        7,
        5,
        10,
        2,
        128,
    )
    assert [(t["task"], t["horizon"]) for t in spec["tasks"]] == list(INDUSTRY.items())
    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 30 and {(r["task"], r["index"]) for r in rows} == {
        (t, i) for t in INDUSTRY for i in range(10)
    }
    candidates = list(map(str, SOURCES)) + [f"auto_new_{t}" for t in ADDED]
    for row in rows:
        assert row["steps"] == INDUSTRY[row["task"]] and row["mode"] == "auto_new" and row["seed"] == 7
        assert list(row["scores"]) == candidates and max(row["scores"], key=row["scores"].get) == row["head"]
        assert all(0 <= row[k] <= 1 for k in ("pcr_transfer", "pcr_slotting"))
    stats = json.loads((out / "summary.json").read_text())
    rates = []
    for task in [*INDUSTRY, "all"]:
        batch = [r for r in rows if task == "all" or r["task"] == task]
        n = len(batch)
        success = sum(r["success"] for r in batch)
        assert (n, success) == (stats[str(task)]["n"], stats[str(task)]["success"])
        fractions = {key: sum(r[key] for r in batch) / n for key in ("pcr_transfer", "pcr_slotting")}
        assert all(abs(stats[str(task)][k] - v) < 1e-8 for k, v in fractions.items())
        rates.append(dict(task=task, starts=n, sr_pct=100 * success / n, **fractions))
    with (out / "test_only.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rates[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rates)
    return rates


def main(name, argv=None):
    if not __debug__:
        raise RuntimeError("Enable validation assertions")
    stages = STAGES[name]
    description = (
        "One demo per clean LIBERO-Object task. Transfer to 54 perturbations."
        if name == "plus"
        else "Evaluate eight already added LIBERO-90 heads on three Industry test tasks. No Industry demonstrations."
    )
    p = argparse.ArgumentParser(
        prog=f"python run.py libero_{name}",
        description=description,
        epilog=f"Expected inputs/libero_{name} checkout with simulator assets at {REVISIONS[name]}. Set SHIFT_EXTRA_PATH for optional fork dependencies.",
    )
    p.add_argument("stage", nargs="?", choices=("plan", *stages, "all"), default="plan")
    p.add_argument("--sim-python", type=Path, default=os.environ.get("SIM", sys.executable))
    p.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    a = p.parse_args(argv)
    inputs = a.inputs.resolve()
    parent = a.runs.resolve() / "libero8"
    out = a.runs.resolve() / f"libero_{name}"
    sim = a.sim_python.absolute()
    if a.stage == "plan":
        print(description)
        print("Source", parent, "after", "merge" if name == "plus" else "adapt")
        print("Stages", *stages)
        print("Output", out)
        return
    out.mkdir(exist_ok=True, parents=True)
    os.chdir(out)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    use = stages if a.stage == "all" else (a.stage,)
    if {"prepare", "eval"}.intersection(use):
        configure(name, inputs / f"libero_{name}", sim)
    if "prepare" in use:
        if name == "plus":
            from benchmarks.libero import prepare

            for task in CLEAN:
                path = Path(f"data/libero_object-{task}/meta.json")
                if not path.exists():
                    prepare(
                        task,
                        "libero_object",
                        0,
                        inputs / "libero/data",
                        inputs / "libero/init_files",
                        Path("data"),
                        support_only=1,
                    )
                meta = json.loads(path.read_text())
                assert meta["train"] == [1] and meta["task"] == task and meta["split"] == "unseen"
        env = dict(os.environ, PYTHONPATH=os.environ["SIM_PYTHONPATH"])
        subprocess.run([str(sim), "-m", f"studies.libero_shift.{name}_manifest"], env=env, check=True)
    if {"adapt", "eval"}.intersection(use):
        attach(Path("checkpoints/base"), inputs / "base")
        attach(Path("checkpoints/bank"), parent / "checkpoints/bank")
        attach(Path("data/paligemma_tokenizer.model"), inputs / "paligemma_tokenizer.model")
        for t in SOURCES + (ADDED if name == "industry" else ()):
            location = Path(f"data/libero_90-{t}")
            attach(location, parent / location)
        if name == "industry":
            attach(Path("checkpoints/head"), parent / "checkpoints/head")
    if "adapt" in use:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "models.pi05.finetune",
                "--suite",
                "libero_object",
                "--tasks",
                *map(str, CLEAN),
                "--bank",
                "checkpoints/bank",
                "--out",
                "checkpoints/head",
                "--steps",
                "200",
                "--save-at",
                "200",
                "--depths",
                "1",
                "--sizes",
                "1",
                "--first",
                "1",
            ],
            check=True,
        )
    if "eval" in use:
        if name == "industry":
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "studies.libero_shift.industry",
                    "--bank",
                    "checkpoints/bank",
                    "--adapt",
                    "checkpoints/head/s200",
                    "--workers",
                    "2",
                    "--expand",
                    *map(str, ADDED),
                    "--out",
                    "results",
                ],
                check=True,
            )
        else:
            from studies.libero_shift.plus import collect

            collect(Path("results"), Path("data/plus-object.json"))
    if "report" in use:
        if name == "industry":
            print(industry_results(Path("results"))[-1])
        else:
            from studies.libero_shift.plus import report

            stats = report(Path("results"), Path("data/plus-object.json"))
            if not stats["complete"]:
                raise ValueError("Incomplete Plus results")
            print("Checked", stats["rows"], "trials. See results/report.csv")
