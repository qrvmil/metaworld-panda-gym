"""Audit paired LIBERO-90 retention and twelve LIBERO-X additions."""

import csv
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from studies.libero_x.support import (
    CODE_REVISION,
    DATA_REVISION,
    ID_OFFSET,
    SPECS,
    SUITE,
    dump,
    need,
    read,
    sha,
)

OLD = [46, 50, 51, 78, 81]
DEFAULT_BANK = Path("checkpoints/bank")
DEFAULT_ADAPT = Path("checkpoints/head/s200")


def load_catalog(root):
    manifest = read(root / "manifest.json")
    need(
        manifest["suite"] == SUITE
        and manifest["dataset_revision"] == DATA_REVISION
        and manifest["code_revision"] == CODE_REVISION,
        "Wrong LIBERO-X catalog",
    )
    original = manifest["original_tasks"]
    need(original and original == [s[0] for s in SPECS if s[0] in original], "Unknown or reordered X tasks")
    need(manifest["tasks"] == [ID_OFFSET + t for t in original], "Wrong internal X namespace")
    need(set(manifest["lookup"]) == set(map(str, manifest["tasks"])), "Incomplete X lookup")
    metas = {}
    for tid in manifest["tasks"]:
        entry = manifest["lookup"][str(tid)]
        need(entry["folder"] == f"{SUITE}-{tid}", "Wrong task folder")
        folder = root / entry["folder"]
        need(sha(folder / "meta.json") == entry["meta_sha256"], "Support metadata changed")
        m = read(folder / "meta.json")
        need(
            (m["task"], m["suite"], m["source_task_index"]) == (tid, SUITE, tid - ID_OFFSET),
            "Task identity changed",
        )
        need(
            m["train"] == [1] and m["support_only"] == 1 and m["native_resolution"] == 256,
            "Wrong one-demo archive",
        )
        need(
            m["orientation"] == manifest["orientation"]
            and m["controller"] == "OSC_POSE"
            and m["source_fps"] == 10
            and m["simulator_control_freq"] == 20,
            "Changed observation/action protocol",
        )
        need(
            m["starts"] == list(range(m["states_shape"][0])) and m["states_shape"][1] > 8, "Invalid X starts"
        )
        metas[tid] = m
    return manifest, metas


def subset(original, available):
    selected = available if original is None else original
    need(
        selected and len(set(selected)) == len(selected) and set(selected) <= set(available),
        "Choose available original HF task indices",
    )
    return [ID_OFFSET + t for t in available if t in selected]


def configuration(
    phase,
    support,
    bank=DEFAULT_BANK,
    adapt=DEFAULT_ADAPT,
    out=None,
    tasks=None,
    expand=None,
    workers=5,
    trials=None,
    offset=0,
):
    need(phase in ("new", "old", "fixed"), "Unknown policy phase")
    manifest, metas = load_catalog(Path(support))
    enrolled = subset(expand, manifest["original_tasks"])
    selected = OLD if phase == "old" else subset(tasks, manifest["original_tasks"])
    need(phase == "old" or set(selected) <= set(enrolled), "Evaluation tasks need registered heads")
    if trials is None:
        sizes = {len(metas[t]["starts"]) - offset for t in selected} if phase != "old" else {20}
        need(len(sizes) == 1, "Different init counts, provide an explicit common --trials")
        trials = sizes.pop()
    need(type(trials) is int and trials > 0 and offset >= 0 and workers > 0, "Invalid rollout partition")
    if phase != "old":
        need(all(offset + trials <= len(metas[t]["starts"]) for t in selected), "Insufficient X init states")
    modes = ["b1"] if phase == "fixed" else ["auto_old", "auto_new"]
    return SimpleNamespace(
        single=None,
        bank=Path(bank),
        branches=None,
        branch_step=500,
        adapt=Path(adapt),
        first=1,
        suite="libero_90" if phase == "old" else SUITE,
        tasks=selected,
        expand=enrolled,
        expand_suite=SUITE,
        expand_root=Path(support),
        task_root=Path("data") if phase == "old" else Path(support),
        modes=modes,
        method="shared",
        trials=trials,
        offset=offset,
        seed=7,
        workers=workers,
        horizon=400 if phase == "old" else 1200,
        flow_steps=10,
        replan=5,
        resolution=128 if phase == "old" else 256,
        graph=True,
        dense=False,
        pair_modes=True,
        save_initial=True,
        capture=0,
        out=Path(out or f"results/x-{phase}"),
        transfer_manifest_sha=sha(Path(support) / "manifest.json"),
        orientation=manifest["orientation"],
        transfer_protocol="X train dataset10fps, OSC_POSE20Hz, no temporal resampling",
    )


def runtime(phase, support):
    os.environ["TRACK_GRASP"] = os.environ["TRACK_MOTION"] = "0"
    if phase == "old":
        if os.environ.get("SIM_BACKEND") == SUITE:
            for target, backup in (
                ("SIM_PYTHONPATH", "X_BASE_SIM_PYTHONPATH"),
                ("LIBERO_CONFIG_PATH", "X_BASE_LIBERO_CONFIG_PATH"),
            ):
                need(
                    os.environ.get(backup),
                    "Old tasks require " + backup + " from the original LIBERO environment",
                )
                os.environ[target] = os.environ[backup]
            os.environ.pop("SIM_BACKEND", None)
        need(not os.environ.get("SIM_BACKEND"), "Old tasks require original LIBERO")
    else:
        need(os.environ.get("SIM_BACKEND") == SUITE, "Use SIM_BACKEND=libero_x for X tasks")
        os.environ["X_SUPPORT_ROOT"] = str(Path(support).resolve())
        os.environ.setdefault("X_SOURCE_ROOT", str(Path("x-transfer/src").resolve()))


def matched_initial(a, b):
    need(a["initial_sha"] == b["initial_sha"], "Independent modes received different RGB observations")
    pa, pb = a["grasp"]["x"], b["grasp"]["x"]
    for key in (
        "physics_sha",
        "components",
        "simulator_seed",
        "states_sha256",
        "bddl_sha256",
        "init_sha256",
        "orientation",
        "zero_warmup",
        "control_freq",
        "horizon",
    ):
        need(pa[key] == pb[key], "Independent modes have different physical reset " + key)
    need(pa["zero_warmup"] and pa["control_freq"] == 20 and pa["horizon"] == 1200, "Changed X reset protocol")


def json_rows(folder):
    path = folder / "trials.jsonl"
    return read(path, True) if path.exists() else []


def policy(cfg, phase):
    runtime(phase, cfg.expand_root)
    _, metas = load_catalog(cfg.expand_root)
    for tid in cfg.expand:
        path = cfg.adapt / f"t{tid}/d1-n1-b1"
        m = read(path / "adapt.json")
        need(
            (
                m["task"],
                m["suite"],
                m["demo_ids"],
                m["depth"],
                m["optimizer_steps"],
                m["batch"],
                m["seed"],
                m["warmup"],
            )
            == (tid, SUITE, [1], 1, 200, 8, 828, 10),
            "Different one-shot head protocol",
        )
        need(
            m["bank"] == str(cfg.bank) and m["mode"] == "frozen_prefix" and m["frames"] == metas[tid]["n"],
            "Different support or parent bank",
        )
        need(
            m["route"]["source_demo"] == 1
            and m["route"]["donor"] == m["donor"]
            and m["route"]["method"] == "shared"
            and m["donor"] in list(map(str, OLD)),
            "Different surrogate routing",
        )
        need(
            not m.get("sampling") and not m.get("action_offset") and m.get("isolated_block") is None,
            "Ablated head passed to the transfer evaluation",
        )
    from models.pi05.evaluate import run

    run(cfg)


def paired(before, after, physical=False):
    need(set(before) == set(after) and before, "Missing or different paired episodes")
    for k in before:
        need(before[k]["initial_sha"] == after[k]["initial_sha"], "Different initial camera hashes")
        if physical:
            matched_initial(before[k], after[k])
        if before[k]["action_sha"] == after[k]["action_sha"]:
            need(before[k]["success"] == after[k]["success"], "Same actions have different paired outcomes")
    n = len(before)
    return dict(
        n=n,
        before=sum(r["success"] for r in before.values()),
        after=sum(r["success"] for r in after.values()),
        gains=sum(not before[k]["success"] and after[k]["success"] for k in before),
        losses=sum(before[k]["success"] and not after[k]["success"] for k in before),
        same_actions=sum(before[k]["action_sha"] == after[k]["action_sha"] for k in before),
    )


def report(old_folder, new_folder, out, fixed_folder=None):
    groups, common, gpu = {}, None, None
    for name, folder, suite, res, horizon in (
        ("old", old_folder, "libero_90", 128, 400),
        ("new", new_folder, SUITE, 256, 1200),
    ):
        cfg, summary = read(folder / "config.json"), read(folder / "summary.json")
        need(
            (
                cfg["suite"],
                cfg["resolution"],
                cfg["horizon"],
                cfg["seed"],
                cfg["replan"],
                cfg["flow_steps"],
                cfg["first"],
            )
            == (suite, res, horizon, 7, 5, 10, 1),
            "Different evaluation protocol",
        )
        need(cfg["pair_modes"] and cfg["modes"] == ["auto_old", "auto_new"], "Both paired modes required")
        policy = (cfg["bank"], cfg["adapt"], cfg["expand"], cfg["expand_suite"], cfg["transfer_manifest_sha"])
        need(common is None or policy == common, "Different registered banks")
        need(gpu is None or summary["gpu"] == gpu, "Different inference GPUs")
        common, gpu = policy, summary["gpu"]
        tasks = cfg["tasks"]
        need(
            tasks == OLD if name == "old" else tasks == cfg["expand"], "Report must cover all enrolled tasks"
        )
        rows = json_rows(folder)
        pools = {
            mode: {(r["task"], r["index"]): r for r in rows if r["mode"] == mode} for mode in cfg["modes"]
        }
        expected = {(t, i) for t in tasks for i in range(cfg["offset"], cfg["offset"] + cfg["trials"])}
        need(
            len(rows) == 2 * len(expected) and all(set(pool) == expected for pool in pools.values()),
            "Incomplete policy trials",
        )
        for mode, pool in pools.items():
            labels = list(map(str, OLD)) + (
                [f"auto_new_{t}" for t in cfg["expand"]] if mode == "auto_new" else []
            )
            for row in pool.values():
                need(
                    row["suite"] == suite and row["seed"] == 7 and type(row["success"]) is bool,
                    "Different suite, seed or success type",
                )
                need(
                    list(row["scores"]) == labels
                    and all(np.isfinite(v) for v in row["scores"].values())
                    and row["head"] == max(row["scores"], key=row["scores"].get),
                    "Different router candidates or selection",
                )
            for task in tasks:
                cell = summary["cells"][f"{task}-{mode}"]
                need(
                    cell["n"] == cfg["trials"]
                    and cell["success"] == sum(r["success"] for r in pool.values() if r["task"] == task),
                    "Summary differs from raw trials",
                )
        stats = paired(pools["auto_old"], pools["auto_new"], physical=name == "new")
        stats.update(
            tasks=len(tasks),
            before_pct=100 * stats["before"] / stats["n"],
            after_pct=100 * stats["after"] / stats["n"],
            rerouted=sum(pools["auto_old"][k]["head"] != pools["auto_new"][k]["head"] for k in expected),
            by_task={
                str(t): paired(
                    {k: v for k, v in pools["auto_old"].items() if k[0] == t},
                    {k: v for k, v in pools["auto_new"].items() if k[0] == t},
                    physical=name == "new",
                )
                for t in tasks
            },
        )
        if name == "new" and fixed_folder is not None:
            label, extra, mode = "fixed", fixed_folder, "b1"
            raw = json_rows(extra)
            ecfg = read(extra / "config.json")
            need(
                (
                    ecfg["suite"],
                    ecfg["resolution"],
                    ecfg["horizon"],
                    ecfg["seed"],
                    ecfg["offset"],
                    ecfg["trials"],
                )
                == (SUITE, 256, 1200, 7, cfg["offset"], cfg["trials"]),
                "Different reference protocol",
            )
            need(
                ecfg["transfer_manifest_sha"] == cfg["transfer_manifest_sha"],
                "Reference used another support dataset",
            )
            reference = {(r["task"], r["index"]): r for r in raw if r["mode"] == mode}
            need(len(raw) == len(reference), "Duplicate or mixed reference trials")
            stats["automatic_vs_" + label] = paired(reference, pools["auto_new"], physical=True)
        groups[name] = stats
    total_tasks = sum(g["tasks"] for g in groups.values())
    rng = np.random.default_rng(20261226)
    samples = {}
    for label, group in groups.items():
        delta = [100 * (r["after"] - r["before"]) / r["n"] for r in group["by_task"].values()]
        samples[label] = rng.choice(delta, size=(10000, len(delta))).mean(1)
        group["delta_task_bootstrap_95_pp"] = np.quantile(samples[label], [0.025, 0.975]).tolist()
    all_samples = sum(groups[k]["tasks"] * samples[k] for k in groups) / total_tasks
    result = dict(
        gpu=gpu,
        old_tasks=OLD,
        new_tasks=common[2],
        groups=groups,
        all_tasks_mean_before_pct=sum(g["tasks"] * g["before_pct"] for g in groups.values()) / total_tasks,
        all_tasks_mean_after_pct=sum(g["tasks"] * g["after_pct"] for g in groups.values()) / total_tasks,
        scope="Each arrow compares the five-task initial bank with the final bank after all registered X additions. Equal weight per task. X init files can have fewer starts than old LIBERO tasks.",
        all_delta_task_bootstrap_95_pp=np.quantile(all_samples, [0.025, 0.975]).tolist(),
        interval_scope="Task resampling, stratified by original and added groups, conditional on one demonstration and one training seed",
        initial_source=(str(old_folder), str(new_folder)),
        bank=common[0],
        adapt=common[1],
        transfer_manifest_sha=common[4],
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    dump(out.with_suffix(".json"), result)
    with out.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "group",
                "tasks",
                "episodes",
                "before",
                "after",
                "before_pct",
                "after_pct",
                "gains",
                "losses",
                "same_actions",
                "rerouted",
            ],
        )
        writer.writeheader()
        for label, g in groups.items():
            writer.writerow(
                dict(
                    group=label,
                    tasks=g["tasks"],
                    episodes=g["n"],
                    **{
                        k: g[k]
                        for k in (
                            "before",
                            "after",
                            "before_pct",
                            "after_pct",
                            "gains",
                            "losses",
                            "same_actions",
                            "rerouted",
                        )
                    },
                )
            )
    print(
        "verified",
        out,
        "old",
        groups["old"]["before_pct"],
        groups["old"]["after_pct"],
        "new",
        groups["new"]["before_pct"],
        groups["new"]["after_pct"],
        flush=True,
    )
    return result
