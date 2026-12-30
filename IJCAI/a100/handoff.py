"""Launch the archived pi0.5 Full SFT recipe and collect verified final checkpoints."""

import argparse
import fcntl
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

PARENT = Path("checkpoints/augmented/shared/s9600")
DATA = Path("data/matched85-v1")
OUTPUT = Path("output")
RESET = [44, 70, 6, 20, 3, 25, 18, 86, 29, 30, 80]
FIT = dict(steps=200, batch=8, micro=4, warmup=10, seed=828, action_lr=2e-5, vlm_lr=2e-6, lora_lr=1e-4)


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protocol_digest():
    files = [
        HERE / name
        for name in ("inputs.sha256", "requirements.txt", "run.sh", "handoff.py", "reset_pairs.py")
    ]
    for package in ("baselines", "models/pi05"):
        files.extend(sorted((PROJECT / package).glob("*.py")))
    manifest = {str(f.relative_to(PROJECT)): sha(f) for f in files}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def inputs():
    require(sys.version_info >= (3, 11), "Use Python 3.11")
    print("Checking the input files ...")
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", HERE / "inputs.sha256"], check=True)
    plan = read(PROJECT / "experiments/libero85.json")
    old, new = plan["pretrain"], plan["unseen"]
    require(
        plan == read(DATA / "tasks.json") and plan["suite"] == "libero_90",
        "Task lists differ between data and code",
    )
    require(old == [46, 50, 51, 78, 81] and sorted(old + new) == list(range(90)), "Wrong LIBERO split")
    require(new[-1] == 21 and [t for t in new[:20] if t in RESET] == RESET, "Task order changed")
    parent = read(PARENT / "meta.json")
    require(len(list(Path("checkpoints/base").glob("*.safetensors"))) == 29, "Incomplete base model")
    require(parent["tasks"] == parent["sources"] == old and not parent.get("targets_seen"), "Wrong parent")
    require(
        parent["base"] == "checkpoints/base" and parent["cross_only"] and not parent["per_task"],
        "Incompatible source checkpoint",
    )
    return new


def environment(tasks, training):
    import torch

    from baselines.full_sft import Task, prompt_ids, support_identity

    for requirement in (HERE / "requirements.txt").read_text().splitlines():
        if "==" in requirement:
            package, expected = requirement.split("==")
            actual = str(torch.__version__) if package == "torch" else version(package)
            require(actual == expected, f"Install {requirement} from requirements.txt")

    require(torch.version.cuda == "12.6", "Use the CUDA 12.6 PyTorch build")
    if training:
        require(torch.cuda.is_available(), "CUDA unavailable. Use a GPU worker.")
        free, total = torch.cuda.mem_get_info()
        print(f"{torch.cuda.get_device_name()} | {free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
        require(free > 64 * 2**30, "Insufficient VRAM. Select a free 80 GB GPU.")
        props = torch.cuda.get_device_properties(0)
        uuid = getattr(props, "uuid", None)
        return dict(
            gpu=props.name,
            fingerprint=hashlib.sha256(str(uuid).encode()).hexdigest() if uuid else None,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
    else:
        from models.pi05.evaluate import Inference, Single, noise_for

        require(all(callable(f) for f in (Inference, Single, noise_for)), "Unavailable reset checks")
        for task_id in tasks:
            task = Task(task_id, root=DATA)
            require(task.meta["split"] == "unseen", f"Unexpected split for {task_id}")
            require(task.rgb.shape[1:] == (2, 128, 128, 3), f"Invalid cameras for {task_id}")
            require(prompt_ids(task.prompt), f"Invalid instruction for {task_id}")
            support_identity(SimpleNamespace(**FIT), task)
        print("Verified 5 source tasks, 85 one-demo tasks and their training schedules. No GPU run.")


def fit(folder, tasks, reset=False, stop=None):
    cmd = [
        sys.executable,
        "-m",
        "baselines.full_sft",
        "--parent",
        str(PARENT),
        "--data-root",
        str(DATA),
        "--out",
        str(folder),
        "--tasks",
        *map(str, tasks),
    ]
    for key, value in FIT.items():
        cmd += ["--" + key.replace("_", "-"), str(value)]
    if reset:
        cmd += ["--reset-task"]
    else:
        cmd += ["--resume", "--save-after", *map(str, range(10, len(tasks), 10))]
        if stop:
            cmd += ["--stop-after", str(stop)]
    subprocess.run(cmd, check=True)
    return cmd[1:]


def verified_files(folder, tasks, reset, parent_sha):
    checkpoint = folder / f"after_{tasks[-1]}"
    run, history, done = (read(folder / f"{n}.json") for n in ("run", "history", "complete"))
    meta = read(checkpoint / "meta.json")
    receipt = read(checkpoint / "verified.json")
    settings = run["settings"]
    require(run["parent_sha"] == parent_sha and run["parent_parity"] is True, "Source checkpoint mismatch")
    require(settings["parent"] == str(PARENT) and settings["data_root"] == str(DATA), "Unexpected inputs")
    require(all(settings[k] == v for k, v in FIT.items()), "Optimizer or batch settings changed")
    require(settings.get("reset_task", False) == reset and settings["smoke"] is False, "Wrong fit mode")
    require(settings["tasks"] == done["tasks"] == meta["targets_seen"] == tasks, "Incomplete sequence")
    require(meta["sft"] == run and meta["sft_history"] == history, "Inconsistent fit records")
    require(meta["full_sft"] == "pi05-all-active-v1" and done["smoke"] is False, "Unexpected model format")
    require([entry["task"] for entry in history] == tasks, "Incomplete training history")
    for row in history:
        require(
            row["demo_ids"] == [1] and row["examples"] == 1600 and row["history"][-1]["step"] == 200,
            f"Invalid update for task {row['task']}",
        )
    require(
        receipt["task"] == tasks[-1]
        and receipt["reload_equal"] is True
        and receipt["action_sha"] == meta["sft_probe_sha"]
        and receipt["meta_sha"] == sha(checkpoint / "meta.json"),
        "Checkpoint reload was not verified",
    )
    files = [folder / f"{name}.json" for name in ("run", "history", "complete")]
    files += [checkpoint / "meta.json", checkpoint / "verified.json"]
    checksums = {path: sha(path) for path in files}
    for part in ("vision", "language", "action"):
        path = checkpoint / f"{part}.safetensors"
        checksums[path] = sha(path)
        require(checksums[path] == meta["shards"][part]["sha256"], f"Corrupt shard {path}")
    return checksums


def probe_device(paired=False):
    arg = "--probe-pairs" if paired else "--probe-device"
    output = subprocess.check_output([sys.executable, __file__, arg], text=True)
    print(output.splitlines()[0])
    return json.loads(output.splitlines()[-1])


def pack(name, checksums):
    target = Path("return") / f"{name}.tar"
    target.parent.mkdir(exist_ok=True)
    manifest = "".join(f"{h}  {path.relative_to(OUTPUT)}\n" for path, h in checksums.items()).encode()
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        tmp = Path(temp) / target.name
        with tarfile.open(tmp, mode="w") as archive:
            for path in checksums:
                require(path.is_file() and not path.is_symlink(), f"Not a regular file {path}")
                item = tarfile.TarInfo(str(path.relative_to(OUTPUT)))
                item.size = path.stat().st_size
                with path.open("rb") as src:
                    archive.addfile(item, src)
            member = tarfile.TarInfo("SHA256SUMS")
            member.size = len(manifest)
            archive.addfile(member, io.BytesIO(manifest))
        digest = sha(tmp)
        tmp.replace(target)
    checksum = target.with_suffix(".tar.sha256")
    checksum.write_text(f"{digest}  {target.name}\n")
    print(f"Return both files: {target} and {checksum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["check", "train", "reset", "pack", "pack-reset"], default="train", nargs="?"
    )
    parser.add_argument("--stop-after", type=int, help="Absolute number of completed sequential tasks")
    args = parser.parse_args()
    if args.stop_after is not None and (args.mode != "train" or not 1 <= args.stop_after <= 85):
        parser.error("--stop-after accepts 1 through 85 in sequential mode")
    tasks = inputs()
    if args.mode == "check":
        return environment(tasks, training=False)
    reset = args.mode in ("reset", "pack-reset")
    name = "reset11" if reset else "full85"
    root = OUTPUT / name
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        packing = args.mode.startswith("pack")
        parent_sha = sha(PARENT / "weights.safetensors")
        if reset:
            from reset_pairs import pairs

            checksums = pairs(root, tasks, packing, parent_sha)
        else:
            if not packing and not (root / "complete.json").exists():
                probe_device()
                fit(root, tasks, stop=args.stop_after)
                if args.stop_after and args.stop_after < len(tasks):
                    receipt = root / f"after_{tasks[args.stop_after - 1]}" / "verified.json"
                    require(
                        read(receipt)["reload_equal"] is True
                        and len(read(root / "history.json")) == args.stop_after,
                        "Unexpected training boundary",
                    )
                    print(f"Saved after {args.stop_after} tasks. Continue with bash run.sh")
                    return
            checksums = verified_files(root, tasks, False, parent_sha)
        if packing:
            pack(name, checksums)
        else:
            print(
                f"Verified {name}. To collect the result run bash run.sh {'pack-reset' if reset else 'pack'}"
            )


if __name__ == "__main__":
    if sys.argv[1:] in (["--probe-device"], ["--probe-pairs"]):
        device = environment([], training=True)
        if sys.argv[1] == "--probe-pairs":
            from reset_pairs import check_parents

            check_parents(device)
        print(json.dumps(device))
    else:
        main()
