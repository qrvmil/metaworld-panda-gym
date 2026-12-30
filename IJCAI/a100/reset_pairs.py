"""Isolated Full SFT and head fits from a common, independently checked parent."""

import ctypes
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from handoff import (
    DATA,
    PARENT,
    RESET,
    fit,
    probe_device,
    protocol_digest,
    read,
    require,
    sha,
    verified_files,
)


def check_parents(device):
    """Run in a separate process, leaving the full device free for each fit."""
    import numpy as np
    import torch

    from baselines.full_sft import probe, probe_sample
    from models.pi05.data import Task
    from models.pi05.evaluate import Inference, Single, noise_for
    from models.pi05.head import reproducible_backward
    from models.pi05.parent_control import ParentControl

    raw = ctypes.create_string_buffer(16)
    cuda = ctypes.CDLL("libcuda.so.1")
    require(cuda.cuDeviceGetUuid(raw, torch.cuda.current_device()) == 0, "Cannot identify the selected GPU")
    gpu_id = "GPU-" + str(uuid.UUID(bytes=raw.raw))
    device.update(
        fingerprint=hashlib.sha256(gpu_id.encode()).hexdigest(),
        numpy=np.__version__,
        python=sys.version.split()[0],
        independent_parent_checks={},
    )
    reproducible_backward()
    torch.manual_seed(828)
    with torch.no_grad():
        direct, bank = Single(PARENT), ParentControl(PARENT)
        bank.activate("shared")
        for key in ("vision", "lang", "act"):
            require(getattr(direct, key) is not getattr(bank, key), "Aliased parent models")
        a = Inference(direct, 1, 10, graph=False)
        b = Inference(bank, 1, 10, graph=False)
        for tid in RESET:
            task = Task(tid, root=DATA)
            sample, ids = probe_sample(task, bank.norm)
            f = probe(direct.vision, direct.lang, direct.act, sample, ids)
            h = probe(bank.vision, bank.lang, bank.act, sample, ids)
            torch.testing.assert_close(f, h, rtol=0, atol=0)
            noise = torch.from_numpy(noise_for(task.suite, tid, 0, 7, 0)[None]).cuda()
            left = a(sample[0], task.text(direct.lang), noise)
            right = b(sample[0], task.text(bank.lang), noise)
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            device["independent_parent_checks"][str(tid)] = dict(
                probe=hashlib.sha256(f.numpy().tobytes()).hexdigest(),
                action=hashlib.sha256(left.cpu().float().numpy().tobytes()).hexdigest(),
            )


def fit_head(folder, task):
    cmd = [
        "-m",
        "models.pi05.finetune",
        "--bank",
        str(PARENT),
        "--first",
        "1",
        "--sizes",
        "1",
        "--depths",
        "1",
        "--save-at",
        "200",
        "--lr",
        "1e-4",
        "--data-root",
        str(DATA),
        "--tasks",
        str(task),
        "--steps",
        "200",
        "--batch",
        "8",
        "--seed",
        "828",
        "--warmup",
        "10",
        "--out",
        str(folder),
    ]
    subprocess.run([sys.executable, *cmd], check=True)
    return cmd


def put(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def measure(folder, t, arm, device, position, order, parent_sha):
    import numpy as np
    from safetensors import safe_open

    out = folder / arm
    started = time.monotonic()
    command = fit(out, [t], reset=True) if arm == "full" else fit_head(out, t)
    elapsed = time.monotonic() - started
    inputs = DATA / f"libero_90-{t}"
    n = len(np.load(inputs / "images.npy", mmap_mode="r"))
    draws = (np.random.default_rng(828).random((200, 8, 2))[:, :, 1] * n).astype(np.int64)
    schedule = hashlib.sha256(draws.tobytes()).hexdigest()
    if arm == "full":
        args = read(out / "run.json")
        done = read(out / "complete.json")
        (stamp,) = read(out / "history.json")
        require(
            args["parent_probe"] == device["independent_parent_checks"][str(t)]["probe"],
            f"Parent prediction changed for {t}",
        )
        require(args["device"] == device["gpu"] and args["parameters"] == 3235841808, "Unexpected Full SFT")
        require([v["step"] for v in stamp["checks"]] == [1, 200], "Full gradient audit failed")
        weights = read(out / f"after_{t}" / "meta.json")["shards"]
        metrics = dict(
            peak_mib=done["max_peak_mib"], seconds=done["total_train_s"], parameters=args["parameters"]
        )
    else:
        dest = out / "s200" / f"t{t}" / "d1-n1-b1"
        stamp = read(dest / "adapt.json")
        expected = dict(
            bank=str(PARENT),
            data_root=str(DATA),
            mode="frozen_prefix",
            depth=1,
            first=1,
            n=1,
            donor="shared",
            trainable=23074816,
            backward_params=23074816,
            optimizer_steps=200,
            seed=828,
            batch=8,
            warmup=10,
            lr=1e-4,
            deterministic=True,
            isolated_block=None,
            gpu=device["gpu"],
        )
        require(all(stamp[k] == v for k, v in expected.items()), "Head protocol changed")
        require(
            stamp["route"]
            == dict(method="unbranched", source_demo=1, donor="shared", scores={}, route_ms=0.0),
            "Head initialized by a different parent",
        )
        path = dest / "update.safetensors"
        with safe_open(str(path), framework="numpy") as tensors:
            require(set(tensors.keys()) == set(stamp["train_keys"]), "Changed head keys")
            slices = [tensors.get_slice(k) for k in tensors.keys()]
            require(
                sum(math.prod(x.get_shape()) for x in slices) == 23074816
                and all(x.get_dtype() == "BF16" for x in slices),
                "Wrong head tensor data",
            )
        weights = {"update": dict(bytes=path.stat().st_size, sha256=sha(path))}
        metrics = dict(
            peak_mib=stamp["peak_mib"], seconds=stamp["total_ms"] / 1000, parameters=stamp["trainable"]
        )
    require(
        stamp["task"] == t
        and stamp["frames"] == n
        and stamp["schedule_sha"] == schedule
        and stamp["demo_ids"] == [1]
        and stamp["examples"] == 1600,
        f"Support drift in {arm} on {t}",
    )
    put(
        folder / f"{arm}-fit.json",
        dict(
            task=t,
            arm=arm,
            position=position,
            execution_order=order.index(arm) + 1,
            command=command,
            run=device,
            parent_sha=parent_sha,
            frames=n,
            demo_ids=[1],
            examples=1600,
            images_sha=sha(inputs / "images.npy"),
            arrays_sha=sha(inputs / "arrays.npz"),
            schedule_sha=schedule,
            device=device["gpu"],
            wall_s=elapsed,
            weights=weights,
            stored_bytes=sum(v["bytes"] for v in weights.values()),
            **metrics,
        ),
    )


def pairs(root, tasks, packing, parent_sha):
    outputs = {}
    device = None
    manifest = protocol_digest()
    for t in RESET:
        i = tasks.index(t)
        order = ["head", "full"] if i % 2 == 0 else ["full", "head"]
        folder = root / f"t{t}"
        record = folder / "pair.json"
        fresh = not record.exists()
        if fresh:
            require(not packing, f"Missing pair for task {t}. Run bash run.sh reset")
            if device is None:
                device = probe_device(paired=True)
                device["code_sha"] = manifest
            if folder.exists():
                recovery = Path(tempfile.mkdtemp(dir=root, prefix=".interrupted-"))
                folder.rename(recovery / folder.name)
            folder.mkdir()
            print(f"Task {t}, original position {i}, order {order}")
            for arm in order:
                measure(folder, t, arm, device, i, order, parent_sha)
        files = verified_files(folder / "full", [t], True, parent_sha)
        head = folder / "head" / "s200" / f"t{t}" / "d1-n1-b1"
        for path in [
            folder / "full-fit.json",
            folder / "head-fit.json",
            head / "adapt.json",
            head / "update.safetensors",
        ]:
            files[path] = sha(path)
        a, b = [read(folder / f"{arm}-fit.json") for arm in order]
        require([a["execution_order"], b["execution_order"]] == [1, 2], "Incorrect execution order")
        require(a["run"] == b["run"] and a["run"]["code_sha"] == manifest, "Runtime or inputs changed")
        require(
            a["parent_sha"] == b["parent_sha"] == parent_sha and a["schedule_sha"] == b["schedule_sha"],
            "Unequal parents or schedules",
        )
        pair = dict(
            task=t, position=i, order=order, files={str(p.relative_to(folder)): h for p, h in files.items()}
        )
        if fresh:
            put(record, pair)
        require(read(record) == pair, f"Changed pair on task {t}")
        outputs.update(files)
        outputs[record] = sha(record)
    return outputs
