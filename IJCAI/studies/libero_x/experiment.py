"""One demonstration per LIBERO-X task, with the original five LIBERO-90 routes."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from run import ROOT, attach
from studies.libero_x.evaluate import OLD, configuration, policy, report
from studies.libero_x.states import export
from studies.libero_x.support import CODE_REVISION, ID_OFFSET, SPECS, SUITE, convert, need

TASKS = [s[0] for s in SPECS]
STAGES = ("prepare", "adapt", "eval", "report")
SUPPORT = Path("data/x-support")
BANK = Path("checkpoints/bank")
HEADS = Path("checkpoints/head")
RESULTS = Path("results")


def parser():
    p = argparse.ArgumentParser(
        prog="python run.py libero_x",
        description=__doc__,
        epilog=f"""Use the five-task bank from run.py libero8 merge. The X source is the meituan/LIBERO-X
checkout at {CODE_REVISION} under inputs/libero_x/src.
For the pinned parquet files run python -m studies.libero_x.download --out inputs/libero_x/dataset.
Install studies/libero_x/requirements.txt in the policy environment.
Set LIBERO_CONFIG_PATH and SIM_PYTHONPATH for the original simulator. X runs in a separate process
with the X checkout first on its import path. The released support does not certify full-state
disjointness from evaluation. Each unseen task uses all ten released starts.""",
    )
    p.add_argument("stage", nargs="?", choices=("plan", *STAGES, "all"), default="plan")
    p.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--base-run", type=Path, help="A LIBERO-90 run containing the five-task bank")
    p.add_argument("--sim-python", type=Path, default=os.environ.get("SIM", sys.executable))
    p.add_argument("--x-sim-python", type=Path, help="Simulator interpreter with the LIBERO-X dependencies")
    return p


def layout(a):
    parent = (a.base_run or a.runs / "libero8").resolve()
    inputs = a.inputs.resolve()
    return parent, inputs, (a.runs / "libero_x").resolve()


def setup_sim(source, dataset, interpreter):
    root = source / "libero/libero"
    config = Path("config").resolve()
    config.mkdir(exist_ok=True)
    file = config / "config.yaml"
    paths = dict(
        benchmark_root=root,
        bddl_files=source / "libero/libero_x/bddl/LEVEL1",
        init_states=source / "libero/libero_x/init/LEVEL1",
        datasets=dataset,
        assets=root / "assets",
    )
    text = "".join(f"{key}: {json.dumps(str(path))}\n" for key, path in paths.items())
    if file.exists():
        need(file.read_text() == text, "Existing X simulator configuration differs")
    else:
        file.write_text(text)
    os.environ.update(
        SIM_BACKEND=SUITE,
        SIM=str(interpreter),
        SIM_PYTHONPATH=os.pathsep.join(map(str, [ROOT, source, source.parent / "deps"])),
        LIBERO_CONFIG_PATH=str(config),
        X_SOURCE_ROOT=str(source),
        X_INIT_CACHE=str(Path("states").resolve()),
        LIBERO_X_BDDL_ROOT=str(paths["bddl_files"]),
        LIBERO_X_INIT_ROOT=str(paths["init_states"]),
    )


def main(argv=None):
    a = parser().parse_args(argv)
    parent, inputs, output = layout(a)
    if a.stage == "plan":
        print("LIBERO-90 pretrain", OLD, "LIBERO-X unseen", TASKS)
        print("Source bank", parent / BANK)
        print("One demo per new head, 200 updates. Evaluate 20 starts per old task and 10 per X task.")
        print("Stages", *STAGES)
        print("Output", output)
        return
    if not __debug__:
        raise RuntimeError("Enable validation assertions")
    sim = a.sim_python.absolute()
    xsim = a.x_sim_python.absolute() if a.x_sim_python else sim
    source = inputs / "libero_x/src"
    dataset = inputs / "libero_x/dataset"
    output.mkdir(parents=True, exist_ok=True)
    stages = STAGES if a.stage == "all" else (a.stage,)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    os.environ["SIM_PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT), os.environ.get("SIM_PYTHONPATH")))
    )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.chdir(output)
    if "prepare" in stages:
        export(source, Path("states"))
        convert(dataset, source, SUPPORT, TASKS, "raw", dataset / "release_manifest.json")
    if set(stages) & {"adapt", "eval"}:
        attach(BANK, parent / BANK)
        attach(Path("checkpoints/base"), inputs / "base")
        attach(Path("data/paligemma_tokenizer.model"), inputs / "paligemma_tokenizer.model")
        for task in OLD:
            location = Path("data") / f"libero_90-{task}"
            attach(location, parent / location)
        need(
            json.loads((SUPPORT / "manifest.json").read_text())["original_tasks"] == TASKS, "Missing X tasks"
        )
    if "adapt" in stages:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "models.pi05.finetune",
                "--suite",
                SUITE,
                "--bank",
                str(BANK),
                "--data-root",
                str(SUPPORT),
                "--out",
                str(HEADS),
                "--tasks",
                *[str(ID_OFFSET + t) for t in TASKS],
                "--sizes",
                "1",
                "--first",
                "1",
                "--depths",
                "1",
                "--steps",
                "200",
                "--save-at",
                "200",
                "--seed",
                "828",
                "--method",
                "shared",
                "--lr",
                "0.0001",
                "--batch",
                "8",
                "--warmup",
                "10",
            ],
            check=True,
        )
    if "eval" in stages:
        need(bool(os.environ.get("LIBERO_CONFIG_PATH")), "Set LIBERO_CONFIG_PATH for retention evaluation")
        os.environ.pop("SIM_BACKEND", None)
        os.environ["SIM"] = str(sim)
        for stage in ("old", "new", "fixed"):
            if stage == "new":
                setup_sim(source, dataset, xsim)
            old = stage == "old"
            cfg = configuration(
                stage,
                SUPPORT,
                BANK,
                HEADS / "s200",
                RESULTS / stage,
                workers=5 if old else 2,
                trials=20 if old else 10,
            )
            policy(cfg, stage)
    if "report" in stages:
        report(RESULTS / "old", RESULTS / "new", RESULTS / "summary", RESULTS / "fixed")
