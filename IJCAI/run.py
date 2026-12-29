import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from report import report

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
PARENT = "checkpoints/pretrain/shared/s9600"
BANK = "checkpoints/bank"
STAGES = ("prepare", "pretrain", "merge", "adapt", "eval", "report")


def parse(argv=None):
    names = sorted(p.stem for p in EXPERIMENTS.glob("*.json"))
    p = argparse.ArgumentParser(
        description="One demonstration per unseen task. A plan runs by default.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""From IJCAI use python run.py --list for the complete experiment index.
SIM selects the simulator interpreter. Use --sim-python to override it.
For transfer studies prepare the LIBERO-90 bank first. For Industry run libero8 adapt as well.

Examples
  python run.py libero_x --help
  python run.py libero_plus --help
  python run.py libero_industry --help
  python run.py panda2
  python run.py libero85 --model smolvla
  python run.py panda2 all --sim-python /path/to/sim/bin/python
  python run.py panda3 all --steps 200 500 1000 2000 --sim-python /path/to/sim/bin/python
  python run.py panda_pose all --steps 200 500 1000 2000 --sim-python /path/to/sim/bin/python
  python run.py panda5 all --wrist --steps 200 500 1000 2000
  python run.py metaworld all --steps 200 500 1000 2000 --sim-python /path/to/sim/bin/python
  python run.py metaworld_pick all --steps 200 500 1000 2000 --sim-python /path/to/sim/bin/python
  python run.py libero8 adapt --method lora
  python run.py libero8 eval --method lora
  python run.py libero8 report --method lora

Inputs
  inputs/base/                      exported pi05_base tensors
  inputs/paligemma_tokenizer.model  tokenizer
  inputs/original/data/{mw,panda}/  numbered HDF5 folders with manifests
  inputs/libero/data/libero_90/      LIBERO demonstrations
  inputs/libero/init_files/          LIBERO reset states

For SmolVLA use models/smolvla/requirements.txt in its own Python 3.11 environment.
The SmolVLA prepare step downloads the pinned base model and tokenizer.
For pi0.5 install requirements.txt in the policy environment. Export the original weights
with python -m models.pi05.export /path/to/pi05_base/params inputs/base
From IJCAI/ use the repository's simulator in a separate Python 3.11 environment.
For PandaFlip follow the texture setup in ../README.md at the repository root.
  pip install -r ../requirements.txt
  for i in 0 1 2 3 4; do
      python ../collect.py panda "$i" --out inputs/original
  done
Use mw in place of panda for Meta-World. LIBERO requires its own simulator
and LIBERO_CONFIG_PATH. Keep the same simulator and saved demos for paired runs.
The wrist variant uses seven pose and grip values, mapped to eight joint controls.
Panda3 adds 50 wrist Flip demonstrations to Push and Pick and Place during pretraining.
It retains the original Reach, Slide and Stack controllers and test starts.
Panda_pose keeps the Panda3 split and uses pose increments with IK in all six tasks.
The native gripper stays blocked on Reach, Push and Slide. All test seeds are unchanged.
The pretrain stage saves raw and EMA weights. Specialists start from raw s9600.
Checkpoints and trial records stay under runs/<experiment>/.
""",
    )
    p.add_argument("experiment", choices=names)
    p.add_argument("-v", "--verbose", action="store_true", help="Print every command with its arguments.")
    p.add_argument("stage", choices=("plan", *STAGES, "all"), nargs="?", default="plan")
    p.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--sim-python", type=Path, default=Path(os.environ.get("SIM", sys.executable)))
    p.add_argument("--model", choices=("pi05", "smolvla"), default="pi05")
    p.add_argument("--method", choices=("head", "lora", "full-sft"), default="head")
    p.add_argument(
        "--depth",
        type=int,
        choices=(1, 3, 6),
        default=1,
        help="Train the head alone or the final 3 or 6 blocks.",
    )
    p.add_argument(
        "--no-surrogate",
        action="store_true",
        help="Copy the pretrain head and output layers without a donor mask. Keep inference routing.",
    )
    p.add_argument("--wrist", action="store_true", help="Use the movable wrist for PandaFlip only.")
    p.add_argument(
        "--steps", type=int, nargs="+", default=[200], help="Save and evaluate these steps of the same fit."
    )
    p.add_argument("--lora-lr", type=float, choices=(0.0001, 0.0003, 0.001), default=0.001)
    p.add_argument("--reset-task", type=int, help="Run independent full SFT for this unseen LIBERO ID.")
    p.add_argument("--workers", type=int)
    p.add_argument(
        "--resume-every",
        type=int,
        default=800,
        help="Save optimizer state every N pretrain steps. Use 0 for limited disk space.",
    )
    p.add_argument("--reference", type=Path, help="Checkout with the simulator, collect.py and configs/")
    a = p.parse_args(argv)
    a.spec_path = EXPERIMENTS / (a.experiment + ".json")
    a.spec = json.loads(a.spec_path.read_text())
    if a.no_surrogate and (a.method != "head" or a.model != "pi05" or a.depth != 1):
        p.error("--no-surrogate requires pi05 and head tuning")
    if a.model == "smolvla":
        if (
            a.experiment not in ("libero8", "libero85")
            or a.steps != [200]
            or a.depth != 1
            or a.wrist
            or a.reset_task is not None
            or a.method == "lora"
            or a.workers not in (4, None)
        ):
            p.error("SmolVLA uses LIBERO 8 or 85, four workers, and 200 steps for head tuning or Full SFT")
        a.spec.update(offset=20, workers=4)
    if a.workers is None:
        a.workers = a.spec.get("workers", 5)
    a.inputs = a.inputs.resolve()
    default_ref = ROOT.parent if (ROOT.parent / "sims.py").exists() else a.inputs / "metaworld-panda-gym"
    a.reference = (a.reference or default_ref).resolve()
    a.root = a.runs.resolve() / (a.experiment if a.model == "pi05" else f"smolvla-{a.experiment}")
    a.sim_python = a.sim_python.absolute()
    a.steps = sorted(set(a.steps))
    src, dst = a.spec["pretrain"], a.spec["unseen"]
    if not src or not dst or len(set(src + dst)) != len(src + dst):
        p.error("Use nonempty, disjoint task lists without duplicates")
    if a.resume_every < 0:
        p.error("--resume-every must be nonnegative")
    if min(a.steps) < 10 or a.workers < 1 or a.spec["trials"] % a.workers:
        p.error("Use at least 10 steps for warmup and a worker count dividing the trial count")
    if a.wrist and (a.spec["suite"] != "panda_gym" or 5 not in dst):
        p.error("--wrist requires PandaFlip as an unseen task")
    if a.method != "head" and (a.depth != 1 or len(a.steps) != 1):
        p.error("Depth and step sweeps apply to head tuning")
    if a.method == "full-sft" and (a.spec["suite"] != "libero_90" or a.steps != [200]):
        p.error("Full SFT uses LIBERO with 200 steps per task")
    if a.reset_task is not None and (a.method != "full-sft" or a.reset_task not in dst):
        p.error("--reset-task requires full SFT and a single unseen task ID")
    return a


def label(a):
    name = {
        "head": "head" if a.depth == 1 else f"last{a.depth}",
        "lora": f"lora-{a.lora_lr:g}",
        "full-sft": "full-sft",
    }[a.method]
    if a.reset_task is not None:
        name += f"-reset-{a.reset_task}"
    return name + ("-base" if a.no_surrogate else "") + ("-wrist" if a.wrist else "")


def options(**settings):
    args = []
    for key, value in settings.items():
        if value is False or value is None:
            continue
        args.append("--" + key.replace("_", "-"))
        if value is not True:
            args.extend(value if isinstance(value, (tuple, list)) else [value])
    return args


def jobs(a):
    if a.model == "smolvla":
        from models.smolvla.experiment import jobs as smol_jobs

        yield from smol_jobs(a)
        return
    cfg = a.spec
    suite, src = cfg["suite"], cfg["pretrain"]
    dst = cfg["unseen"] if a.reset_task is None else [a.reset_task]
    support = "data/wrist" if a.wrist else "data"
    out = f"checkpoints/{label(a)}"
    results = f"results/{label(a)}"

    if suite == "libero_90":
        yield (
            "prepare",
            "benchmarks.libero",
            options(
                experiment=a.spec_path, raw=a.inputs / "libero/data", init=a.inputs / "libero/init_files"
            ),
        )
    else:
        yield "prepare", "benchmarks.prepare", [suite]
        if a.wrist:
            yield "prepare", "benchmarks.wrist_demo", []

    common = dict(
        suite=suite,
        tasks=src,
        cross_only=True,
        seed=42,
        batch=8,
        loss_dims=32,
        rank=16,
        last=6,
        out="checkpoints/pretrain",
    )
    yield (
        "pretrain",
        "models.pi05.train",
        options(
            **common,
            frames=0,
            augment=True,
            ema=0.999,
            ema_device="cuda",
            lr=5e-5,
            lora_lr=2e-4,
            warmup=480,
            steps=9600,
            resume_every=a.resume_every,
        ),
    )
    yield (
        "merge",
        "models.pi05.train",
        options(
            **common, parent=PARENT, branches=True, steps=500, frames=64, lr=2e-5, lora_lr=1e-4, warmup=25
        ),
    )
    yield (
        "merge",
        "models.pi05.merge",
        options(root=common["out"], step=500, parent=PARENT, threshold=0.6, dest=BANK),
    )

    fit = dict(out=out, tasks=dst, data_root=support, steps=max(a.steps), batch=8, warmup=10, seed=828)
    if a.method == "head":
        yield (
            "adapt",
            "models.pi05.finetune",
            options(
                suite=suite,
                bank=BANK,
                base_head=PARENT if a.no_surrogate else None,
                **fit,
                first=1,
                sizes=1,
                depths=a.depth,
                method="shared",
                lr=1e-4,
                save_at=a.steps,
            ),
        )
    elif a.method == "lora":
        yield "adapt", "baselines.lora", options(suite=suite, bank=BANK, **fit, lr=a.lora_lr)
    else:
        yield (
            "adapt",
            "baselines.full_sft",
            options(**fit, parent=PARENT, micro=4, reset_task=a.reset_task is not None),
        )

    ev = dict(
        suite=suite,
        tasks=src + dst,
        task_root="data",
        resolution=cfg["resolution"],
        pair_modes=True,
        workers=a.workers,
        trials=cfg["trials"],
        offset=cfg.get("offset", 0),
        seed=7,
        replan=5,
        flow_steps=10,
    )
    if a.method == "full-sft":
        for tag, path in (("before", PARENT), ("s200", f"{out}/after_{dst[-1]}")):
            yield (
                "eval",
                "models.pi05.evaluate",
                options(**ev, modes="single", single=path, out=f"{results}/{tag}"),
            )
    else:
        ev.update(bank=BANK, method="shared")
        yield "eval", "models.pi05.evaluate", options(**ev, modes="auto_old", out=f"{results}/before")
        for step in a.steps:
            yield (
                "eval",
                "models.pi05.evaluate",
                options(
                    **ev,
                    modes="auto_new",
                    expand=dst,
                    base_head=PARENT if a.no_surrogate else None,
                    expand_root=support,
                    adapt=f"{out}/s{step}",
                    depth=a.depth,
                    lora=a.method == "lora",
                    out=f"{results}/s{step}",
                ),
            )


def attach(path, target):
    if not target.exists():
        raise FileNotFoundError(f"Missing input {target}")
    if path.exists() or path.is_symlink():
        if path.resolve() != target.resolve():
            raise ValueError(f"{path} already points to different inputs")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    path.symlink_to(target.resolve(), target_is_directory=target.is_dir())


def environment(a):
    env = os.environ.copy()
    sim = str(a.sim_python)
    env.update(
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        VLA_EXPERIMENT=str(a.spec_path),
        VLA_POSE_ALL="1" if a.spec.get("pose_all") else "0",
        VLA_WRIST="1" if a.wrist or a.spec.get("wrist_pretrain") else "0",
        SIM=sim,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    extra = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), extra)))
    env["SIM_PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("SIM_PYTHONPATH", extra))))
    if a.spec["suite"] == "libero_90":
        env.pop("SIM_BACKEND", None)
        env.setdefault("MUJOCO_GL", "egl")
    else:
        env.update(SIM_BACKEND=a.spec["suite"], REFERENCE_DIR=str(a.reference))
        if a.spec["suite"] == "metaworld":
            env.update(
                MUJOCO_GL="egl",
                PYOPENGL_PLATFORM="egl",
                LIBGL_ALWAYS_SOFTWARE="1",
                GALLIUM_DRIVER="llvmpipe",
                LP_NUM_THREADS="1",
            )
            mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
            if mesa.exists():
                env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa))
    return env


def run(a):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for experiment validation")
    plan = a.stage == "plan"
    src, dst = a.spec["pretrain"], a.spec["unseen"] if a.reset_task is None else [a.reset_task]
    print(a.model, a.experiment, label(a), "pretrain", src, "unseen", dst, "steps", a.steps, flush=True)
    if a.stage not in ("plan", "report"):
        a.root.mkdir(parents=True, exist_ok=True)
        record = a.root / "experiment.json"
        if record.exists() and json.loads(record.read_text()) != a.spec:
            raise ValueError("This run directory belongs to another split")
        if not record.exists():
            record.write_text(json.dumps(a.spec, indent=2) + "\n")
    env = environment(a)
    for stage, module, args in jobs(a):
        if a.stage not in ("plan", "all", stage):
            continue
        interpreter = (
            a.sim_python if module in {"benchmarks.prepare", "benchmarks.wrist_demo"} else sys.executable
        )
        cmd = [str(interpreter), "-m", module, *map(str, args)]
        print(stage, shlex.join(cmd) if a.verbose else module, flush=True)
        if plan:
            continue
        if module == "benchmarks.prepare":
            attach(a.root / "original", a.inputs / "original")
        if a.model == "pi05" and stage != "prepare":
            attach(a.root / "checkpoints/base", a.inputs / "base")
            attach(a.root / "data/paligemma_tokenizer.model", a.inputs / "paligemma_tokenizer.model")
        subprocess.run(cmd, cwd=a.root, env=env, check=True)
    if plan:
        print("report", a.root / "results" / label(a) / "summary.csv")
    if a.stage in ("report", "all"):
        if a.model == "smolvla":
            from models.smolvla.experiment import report as smol_report

            smol_report(a)
        else:
            report(a.root / "results" / label(a), a.spec, dst, a.steps, a.method)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args == ["--list"]:
        with (ROOT / "EXPERIMENTS.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                print(f"{row['Benchmark']} / {row['Experiment']}    {row['Command']}")
        return
    if args and args[0] in ("libero_controls", "libero_location20", "libero_location65"):
        from studies.libero_controls import main as controls

        return controls(args[0], args[1:])
    if args and args[0] == "libero_x":
        from studies.libero_x.experiment import main as transfer

        return transfer(args[1:])
    if args and args[0] in ("libero_plus", "libero_industry"):
        from studies.libero_shift.experiment import main as shifted

        return shifted(args[0].removeprefix("libero_"), args[1:])
    return run(parse(args))


if __name__ == "__main__":
    main()
