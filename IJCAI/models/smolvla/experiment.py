"""LIBERO experiments with the same task lists and separate SmolVLA checkpoints."""

from pathlib import Path

from report import matched, read_trials, summarize


def jobs(args):
    spec = args.spec
    yield (
        "prepare",
        "benchmarks.libero",
        [
            "--experiment",
            args.spec_path,
            "--raw",
            args.inputs / "libero/data",
            "--init",
            args.inputs / "libero/init_files",
        ],
    )
    yield (
        "prepare",
        "models.smolvla.data",
        [
            "--source-root",
            "data",
            "--target-root",
            "data",
            "--tasks",
            *spec["pretrain"],
            *spec["unseen"],
            "--stats",
        ],
    )
    yield "prepare", "models.smolvla.fetch", []
    yield "pretrain", "models.smolvla.train", ["parent", "--micro", 8]
    if args.method == "full-sft":
        yield "adapt", "models.smolvla.full", ["fit", "--micro", 2]
        for mode in ("parent", "full"):
            yield "eval", "models.smolvla.controls", [mode]
        return
    yield "merge", "models.smolvla.train", ["branches", "--micro", 8]
    yield "merge", "models.smolvla.bank", ["merge"]
    yield "adapt", "models.smolvla.bank", ["adapt"]
    for group in ("old", "new"):
        yield "eval", "models.smolvla.eval", [group]


def report(args):
    cfg = args.spec
    src, dst = cfg["pretrain"], cfg["unseen"]
    root = Path(args.root) / "results"
    if args.method == "full-sft":
        before, after = [
            read_trials(root / f"smol-{mode}", cfg, src + dst, "single", model="smolvla", run_root=args.root)
            for mode in ("parent", "full")
        ]
    else:

        def collect(mode):
            return read_trials(
                root / "smol-old", cfg, src, mode, model="smolvla", run_root=args.root
            ) | read_trials(root / "smol-new", cfg, dst, mode, model="smolvla", run_root=args.root)

        before, after = collect("auto_old"), collect("auto_new")
    matched(before, after)
    if any(not r.get("state_sha") or r["state_sha"] != after[k].get("state_sha") for k, r in before.items()):
        raise ValueError("Initial robot state changed between policies")
    dest = root / args.method
    dest.mkdir(exist_ok=True)
    summarize(dest, src, dst, [(0, before), (200, after)])
