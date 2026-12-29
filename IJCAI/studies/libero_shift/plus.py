"""Frozen native-128 LIBERO-Plus transfer with genuine old/expanded routing.

No Plus training or selection. `run` needs the policy CUDA environment and a SIM
Python configured for the Plus fork. `report` and imports need only CPU NumPy.
"""

import csv
import hashlib
import itertools
import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

BASE_TASKS = (4, 3, 0)
SOURCES = (46, 50, 51, 78, 81)
CATEGORIES = ("Camera Viewpoints", "Robot Initial States", "Language Instructions")
MODES = ("auto_old", "auto_new", "b1", "copy")
BANK = Path("checkpoints/bank")
ADAPT = Path("checkpoints/head/s200")
CLEAN = Path("data")
PROTOCOL = dict(
    suite="libero_object",
    seed=7,
    resolution=128,
    views=2,
    workers=1,
    horizon=280,
    replan=5,
    flow_steps=10,
    graph=True,
    dense=False,
    pair_modes=True,
    first=1,
    method="shared",
    expand=list(BASE_TASKS),
    modes=list(MODES),
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(data)
    return digest.hexdigest()


def digest_array(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


class View:
    """Use the manifest's policy prompt and its distinct simulator language."""

    def __init__(self, row):
        self.meta, self.id, self.suite = row, row["task"], row["suite"]

    def text(self, language):
        import torch

        from models.pi05.data import prompt_ids

        return language.text(torch.tensor(prompt_ids(self.meta["prompt"]), dtype=torch.long))


def manifest(path):
    rows = read(path)
    need(isinstance(rows, list) and len(rows) == 54, "Expected the frozen 54-variant Plus manifest")
    need(len({row["task"] for row in rows}) == 54, "Duplicate Plus task")
    need(
        [(row["base_task"], row["category"]) for row in rows]
        == [(task, category) for task in BASE_TASKS for category in CATEGORIES for _ in range(6)],
        "Changed manifest population/order (4,3,0 x 3 categories x 6)",
    )
    for row in rows:
        need(
            row["suite"] == "libero_object" and row["starts"] == [0] and type(row["task"]) is int,
            "Expected one official Plus start",
        )
        need(
            all(
                isinstance(row.get(name), str) and row[name]
                for name in ("name", "prompt", "expected_language")
            ),
            "Missing Plus language/name",
        )
        need(
            isinstance(row["states_sha256"], str) and len(row["states_sha256"]) == 64,
            "Missing official state fingerprint",
        )
        if row["category"] == "Language Instructions":
            need(row["prompt"] == row["expected_language"], "Language perturbation was removed")
    return rows


def bind_config(out, config):
    """Never overwrite the protocol of an existing run, including an empty run."""
    path = Path(out) / "config.json"
    if path.exists():
        need(read(path) == config, "Plus protocol/artifacts changed; use a separate output directory")
    else:
        need(not (Path(out) / "trials.jsonl").exists(), "Raw rows exist without a bound protocol")
        write(path, config)


def expected_heads(base, donors):
    return dict(
        auto_new=f"auto_new_{base}", b1=f"{base}_b1", copy=f"{base}_copy", donor=str(donors[str(base)])
    )


def validate_rows(rows, variants, config):
    lookup = {row["task"]: row for row in variants}
    seen = set()
    donors = config["donors"]
    for row in rows:
        pair = row["task"], row["mode"]
        need(
            pair not in seen and row["task"] in lookup and row["mode"] in MODES, "Duplicate/unknown Plus row"
        )
        seen.add(pair)
        meta = lookup[row["task"]]
        need(
            all(
                row.get(field) == meta[field]
                for field in (
                    "base_task",
                    "category",
                    "difficulty",
                    "suite",
                    "prompt",
                    "expected_language",
                    "official_id",
                    "name",
                    "states_sha256",
                )
            ),
            "Raw row differs from the frozen variant",
        )
        need(
            row["index"] == 0
            and row["seed"] == 7
            and type(row["success"]) is bool
            and type(row["steps"]) is int
            and 1 <= row["steps"] <= 280
            and (row["success"] or row["steps"] == 280),
            "Wrong outcome/start/budget",
        )
        need(
            all(
                isinstance(row.get(field), str)
                and len(row[field]) == 64
                and all(character in "0123456789abcdef" for character in row[field])
                for field in (
                    "initial_sha",
                    "action_sha",
                    "submitted_action_sha",
                    "issued_action_sha",
                    "trajectory_sha",
                )
            ),
            "Invalid raw fingerprints",
        )
        heads = expected_heads(row["base_task"], donors)
        mode = row["mode"]
        if mode.startswith("auto"):
            labels = [str(task) for task in SOURCES] + (
                [f"auto_new_{task}" for task in BASE_TASKS] if mode == "auto_new" else []
            )
            scores = row["scores"]
            need(
                isinstance(scores, dict)
                and list(scores) == labels
                and all(
                    isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                    for value in scores.values()
                )
                and row["head"] == max(scores, key=scores.get),
                "Wrong full-bank route/scores",
            )
        else:
            need(row["head"] == heads[mode] and row.get("scores") is None, "Wrong fixed head or donor slot")
        identity = (
            "trained:" + str(row["base_task"])
            if mode == "b1"
            else "source:" + heads["donor"]
            if mode == "copy"
            else "trained:" + row["head"].removeprefix("auto_new_")
            if row["head"].startswith("auto_new_")
            else "source:" + row["head"]
        )
        need(row["weight_identity"] == identity, "Wrong effective weight identity")
    return seen


def check_trajectory(out, row):
    """Bind every row to its actual executed actions and saved observation stream."""
    import numpy as np

    name = Path(row["trajectory"])
    need(not name.is_absolute() and ".." not in name.parts, "Unsafe trajectory path")
    path = Path(out) / name
    need(sha(path) == row["trajectory_sha"], "Trajectory file fingerprint changed")
    with np.load(path, allow_pickle=False) as data:
        actions, images, steps = data["actions"], data["rgb"], data["rgb_steps"]
        submitted, issued_lengths, executed_lengths = (
            data["submitted_actions"],
            data["issued_lengths"],
            data["executed_lengths"],
        )
        need(
            actions.dtype == np.float32 and actions.shape == (row["steps"], 7) and np.isfinite(actions).all(),
            "Invalid executed action trace",
        )
        need(
            images.dtype == np.uint8
            and images.ndim == 5
            and images.shape[1:] == (2, 128, 128, 3)
            and len(images) == len(steps) > 0
            and steps.dtype == np.int64
            and steps[0] == 0
            and (np.diff(steps) > 0).all()
            and steps[-1] <= row["steps"],
            "Invalid returned RGB stream",
        )
        need(
            digest_array(actions) == row["action_sha"] and digest_array(images[0]) == row["initial_sha"],
            "Raw actions/RGB disagree with trial hashes",
        )
        need(
            submitted.dtype == np.float32
            and submitted.ndim == 2
            and submitted.shape[1] == 7
            and np.isfinite(submitted).all()
            and digest_array(submitted) == row["submitted_action_sha"],
            "Invalid submitted action trace",
        )
        need(
            issued_lengths.dtype == executed_lengths.dtype == np.int64
            and issued_lengths.ndim == executed_lengths.ndim == 1
            and len(issued_lengths) == len(executed_lengths) > 0
            and (executed_lengths > 0).all()
            and (executed_lengths <= issued_lengths).all()
            and issued_lengths.sum() == len(submitted)
            and executed_lengths.sum() == len(actions),
            "Invalid action chunk accounting",
        )
        parts, offset = [], 0
        for issued, executed in zip(issued_lengths, executed_lengths):
            parts.append(submitted[offset : offset + executed])
            offset += issued
        need(
            np.array_equal(actions, np.concatenate(parts)),
            "Executed actions differ from submitted chunk prefixes",
        )
        legacy = submitted
        need(
            digest_array(legacy) == row["issued_action_sha"],
            "Original action digest disagrees with saved chunks",
        )


def load_rows(out, variants, config, verify=True):
    path = Path(out) / "trials.jsonl"
    rows = (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    )
    validate_rows(rows, variants, config)
    if verify:
        for row in rows:
            check_trajectory(out, row)
    return rows


def violations(rows):
    by_task, issues = {}, []
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    for task, group in by_task.items():
        if len({row["initial_sha"] for row in group}) != 1:
            issues.append(
                dict(
                    kind="initial_sha_mismatch",
                    task=task,
                    arms={row["mode"]: row["initial_sha"] for row in group},
                )
            )
        for a, b in itertools.combinations(group, 2):
            if a["initial_sha"] != b["initial_sha"] or a["weight_identity"] != b["weight_identity"]:
                continue
            if a["action_sha"] != b["action_sha"] or (a["success"], a["steps"]) != (b["success"], b["steps"]):
                issues.append(
                    dict(
                        kind="same_weights_trajectory_mismatch",
                        task=task,
                        modes=[a["mode"], b["mode"]],
                        weight_identity=a["weight_identity"],
                        action_sha=[a["action_sha"], b["action_sha"]],
                        success=[a["success"], b["success"]],
                        steps=[a["steps"], b["steps"]],
                    )
                )
    return issues


def paired(group, reference, method, excluded=(), expected_tasks=None):
    table = {(row["task"], row["mode"]): row for row in group}
    ids = sorted({row["task"] for row in group} if expected_tasks is None else expected_tasks)
    result = dict(
        reference=reference,
        method=method,
        expected=len(ids),
        matched=0,
        missing=0,
        initial_sha_mismatch=0,
        excluded_protocol=0,
        wins=0,
        losses=0,
        both_success=0,
        both_failure=0,
    )
    for task in ids:
        a, b = table.get((task, reference)), table.get((task, method))
        if a is None or b is None:
            result["missing"] += 1
        elif a["initial_sha"] != b["initial_sha"]:
            result["initial_sha_mismatch"] += 1
        elif task in excluded:
            result["excluded_protocol"] += 1
        else:
            result["matched"] += 1
            outcome = (
                "wins"
                if b["success"] and not a["success"]
                else "losses"
                if a["success"] and not b["success"]
                else "both_success"
                if a["success"]
                else "both_failure"
            )
            result[outcome] += 1
    result["delta_pp"] = (
        100 * (result["wins"] - result["losses"]) / result["matched"] if result["matched"] else None
    )
    return result


def summarize(rows, variants, donors):
    issues = violations(rows)
    invalid = {item["task"] for item in issues}
    labels = [("all", "all", variants)]
    labels += [
        ("category", category, [row for row in variants if row["category"] == category])
        for category in CATEGORIES
    ]
    labels += [
        ("base_task", base, [row for row in variants if row["base_task"] == base]) for base in BASE_TASKS
    ]
    labels += [
        (
            "base_task_category",
            f"{base}: {category}",
            [row for row in variants if row["base_task"] == base and row["category"] == category],
        )
        for base in BASE_TASKS
        for category in CATEGORIES
    ]
    groups, rates, contrasts = [], [], []
    for scope, label, subset in labels:
        tasks = {row["task"] for row in subset}
        group = [row for row in rows if row["task"] in tasks]
        value = dict(
            scope=scope,
            label=label,
            expected_variants=len(tasks),
            observed_variants=len({row["task"] for row in group}),
            invalid_variants=len(tasks & invalid),
            rates={},
            observed_contrasts=[],
            protocol_valid_contrasts=[],
        )
        oracle = {row["task"]: row for row in group if row["mode"] == "b1"}
        comparable_routes = [
            row
            for row in group
            if row["mode"] == "auto_new"
            and row["task"] in oracle
            and row["initial_sha"] == oracle[row["task"]]["initial_sha"]
        ]
        value["oracle_control"] = dict(
            matched=len(comparable_routes),
            rescue_wrong_route=sum(
                not row["success"]
                and oracle[row["task"]]["success"]
                and row["head"] != f"auto_new_{row['base_task']}"
                for row in comparable_routes
            ),
            rescue_correct_route=sum(
                not row["success"]
                and oracle[row["task"]]["success"]
                and row["head"] == f"auto_new_{row['base_task']}"
                for row in comparable_routes
            ),
        )
        for mode in MODES:
            arm = [row for row in group if row["mode"] == mode]
            success = sum(row["success"] for row in arm)
            route = [row for row in arm if mode == "auto_new"]
            correct = sum(row["head"] == f"auto_new_{row['base_task']}" for row in route)
            donor_route = [row for row in arm if mode.startswith("auto")]
            donor_match = sum(row["head"] == str(donors[str(row["base_task"])]) for row in donor_route)
            stats = dict(
                n=len(arm),
                expected=len(tasks),
                success=success,
                sr_pct=100 * success / len(arm) if arm else None,
                task_head_route_n=len(route),
                correct_task_head_routes=correct,
                correct_route_sr_pct=100
                * sum(row["success"] for row in route if row["head"] == f"auto_new_{row['base_task']}")
                / correct
                if correct
                else None,
                incorrect_task_head_routes=len(route) - correct,
                incorrect_route_failures=sum(
                    not row["success"] for row in route if row["head"] != f"auto_new_{row['base_task']}"
                ),
                correct_route_failures=sum(
                    not row["success"] for row in route if row["head"] == f"auto_new_{row['base_task']}"
                ),
                selected_heads=dict(Counter(row["head"] for row in arm)),
                donor_route_n=len(donor_route),
                donor_agreement=donor_match,
                protocol_valid_n=sum(row["task"] not in invalid for row in arm),
            )
            value["rates"][mode] = stats
            rates.append(dict(scope=scope, label=label, mode=mode, **stats))
        for reference in ("auto_old", "b1"):
            for mode in MODES:
                if mode == reference or reference == "b1" and mode != "auto_new":
                    continue
                for eligibility, exclude in (("observed", ()), ("protocol_valid", invalid)):
                    result = paired(group, reference, mode, exclude, tasks)
                    value[eligibility + "_contrasts"].append(result)
                    contrasts.append(dict(scope=scope, label=label, eligibility=eligibility, **result))
        groups.append(value)
    return (
        dict(
            complete=len(rows) == 54 * len(MODES),
            expected_rows=54 * len(MODES),
            rows=len(rows),
            protocol_valid=not issues,
            violation_count=len(issues),
            invalid_tasks=sorted(invalid),
            violations=issues,
            groups=groups,
        ),
        rates,
        contrasts,
    )


def csv_write(path, rows, fields=()):
    names = list(dict.fromkeys(list(fields) + [name for row in rows for name in row]))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(
            {
                name: json.dumps(value, separators=(",", ":")) if isinstance(value, (dict, list)) else value
                for name, value in row.items()
            }
            for row in rows
        )


def report(out, manifest_path):
    out = Path(out)
    variants, config = manifest(manifest_path), read(out / "config.json")
    need(
        config["protocol"] == PROTOCOL and config["manifest_sha"] == sha(manifest_path),
        "Report protocol/manifest changed",
    )
    rows = load_rows(out, variants, config)
    summary, rates, contrasts = summarize(rows, variants, config["donors"])
    summary.update(
        format="plus-routed-native-v1",
        config=config,
        trials_sha=sha(out / "trials.jsonl") if rows else None,
        routing_sha=sha(out / "routing.json") if (out / "routing.json").exists() else None,
        interpretation=dict(
            correct_route="auto_new chose the clean trained head for this base task. auto_old has no trained Object heads; donor agreement is reported separately.",
            pairing="Within-variant initial_sha must match. Observed outcomes are retained, and protocol_valid contrasts also exclude variants with a same-weight trajectory violation.",
            uncertainty="One official start per selected variant. Descriptive transfer control, not a population-wide LIBERO-Plus benchmark.",
            images="Two native 128x128 RGB views. NPZ preserves every returned observation at its actual step, not unobserved simulator states.",
            actions="action_sha hashes only executed float32 actions. submitted_action_sha hashes all submitted chunks, preserved in NPZ with issued/executed lengths. issued_action_sha retains the original evaluator digest.",
        ),
    )
    write(out / "report.json", summary)
    csv_write(out / "report.csv", rates)
    csv_write(out / "report-pairs.csv", contrasts)
    bad = set(summary["invalid_tasks"])
    csv_write(
        out / "report-trials.csv",
        [
            dict(
                row,
                protocol_valid=row["task"] not in bad,
                correct_task_head_route=row["head"] == f"auto_new_{row['base_task']}"
                if row["mode"] == "auto_new"
                else None,
            )
            for row in rows
        ],
        fields=("task", "base_task", "category", "mode", "head", "success", "steps", "protocol_valid"),
    )
    csv_write(
        out / "report-violations.csv",
        summary["violations"],
        fields=("kind", "task", "modes", "weight_identity", "action_sha", "success", "steps", "arms"),
    )
    return summary


class TracePool:
    """Capture actual executed actions, including a terminal partial action chunk."""

    def __init__(self, pool):
        self.pool = pool
        self.tracks, self.motion = pool.tracks, pool.motion
        self.steps, self.actions, self.images, self.image_steps = 0, [], [], []
        self.submitted, self.executed_counts = [], []

    def call(self, requests):
        import numpy as np

        need(set(requests) == {0}, "Plus protocol uses exactly one worker")
        request = requests[0]
        if request[0] == "reset":
            need(len(request) == 8 and request[-1] in MODES, "Reset must include its paired arm")
        previous = self.steps
        response = self.pool.call(requests)
        rgb, steps, success = response[0]
        if request[0] == "reset":
            self.steps, self.actions, self.images, self.image_steps = 0, [], [], []
            self.submitted, self.executed_counts = [], []
            need(steps == 0 and not success, "Unexpected reset outcome")
        else:
            issued = np.asarray(request[1], dtype=np.float32)
            count = steps - previous
            need(
                issued.ndim == 2 and issued.shape[1] == 7 and 1 <= count <= len(issued),
                "Invalid executed action count",
            )
            self.actions.append(issued[:count].copy())
            self.submitted.append(issued.copy())
            self.executed_counts.append(count)
            self.steps = steps
        if rgb is not None:
            need(rgb.dtype == np.uint8 and rgb.shape == (2, 128, 128, 3), "Expected one native RGB view pair")
            self.images.append(rgb.copy())
            self.image_steps.append(steps)
        return response

    def save(self, out, meta, mode, row):
        import numpy as np

        need(self.actions and self.images and self.steps == row["steps"], "Incomplete runtime trajectory")
        actions = np.concatenate(self.actions)
        submitted = np.concatenate(self.submitted)
        name = Path("trajectories") / f"t{meta['task']}-{mode}.npz"
        path = Path(out) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                actions=actions,
                rgb=np.stack(self.images),
                rgb_steps=np.asarray(self.image_steps, dtype=np.int64),
                submitted_actions=submitted,
                issued_lengths=np.asarray([len(chunk) for chunk in self.submitted], dtype=np.int64),
                executed_lengths=np.asarray(self.executed_counts, dtype=np.int64),
            )
        temporary.replace(path)
        need(digest_array(self.images[0]) == row["initial_sha"], "Captured reset differs from policy reset")
        row.update(
            issued_action_sha=row.get("action_sha"),
            action_sha=digest_array(actions),
            submitted_action_sha=digest_array(submitted),
            trajectory=str(name),
            trajectory_sha=sha(path),
            returned_observations=len(self.images),
        )


def checkpoint_proof(variants):
    """Freeze local input files before any simulator/model work; no downloads."""
    files = [
        BANK / "meta.json",
        BANK / "shared.safetensors",
        BANK / "vlm.safetensors",
        Path("data/paligemma_tokenizer.model"),
    ]
    for task in SOURCES:
        files += [BANK / f"head_{task}.safetensors", BANK / f"mask_{task}.safetensors"]
    cached = BANK / "prototypes-shared.safetensors"
    if cached.exists():
        files.append(cached)
    else:
        for task in SOURCES:
            files += [
                Path("data") / f"libero_90-{task}" / name
                for name in ("meta.json", "arrays.npz", "images.npy")
            ]
    base_weights = sorted(Path("checkpoints/base").glob("*.safetensors"))
    need(base_weights, "Missing frozen base weights")
    files += base_weights
    donors = {}
    for task in BASE_TASKS:
        folder = ADAPT / f"t{task}" / "d1-n1-b1"
        meta = read(folder / "adapt.json")
        need(
            meta["task"] == task
            and meta["suite"] == "libero_object"
            and meta["demo_ids"] == [1]
            and meta["depth"] == 1
            and meta["n"] == 1
            and meta["optimizer_steps"] == 200
            and meta["mode"] == "frozen_prefix"
            and meta.get("isolated_block") is None
            and meta["data_root"] == str(CLEAN)
            and not meta.get("sampling")
            and not meta.get("action_offset")
            and str(meta["bank"]) == str(BANK)
            and str(meta["donor"]) in {str(t) for t in SOURCES}
            and meta["route"]["method"] == "shared"
            and meta["route"]["source_demo"] == 1
            and str(meta["route"]["donor"]) == str(meta["donor"]),
            "Wrong clean trained Object head",
        )
        donors[str(task)] = str(meta["donor"])
        files += [folder / "adapt.json", folder / "update.safetensors"]
        clean = CLEAN / f"libero_object-{task}"
        data = read(clean / "meta.json")
        need(
            all(
                row["prompt"] == data["prompt"]
                for row in variants
                if row["base_task"] == task and row["category"] != "Language Instructions"
            ),
            "Non-language prompt differs from clean task",
        )
        files += [clean / name for name in ("meta.json", "arrays.npz", "images.npy")]
    bank = read(BANK / "meta.json")
    need(bank["sources"] == list(SOURCES) and bank["cross_only"], "Wrong source bank")
    root = Path(__file__).resolve().parents[2]
    files.append(Path(__file__))
    files.extend(root / "models/pi05" / name for name in ("evaluate.py", "bank.py", "data.py", "policy.py"))
    files.append(root / "benchmarks/sim.py")
    return donors, {str(path): sha(path) for path in files}, cached if cached.exists() else None


def setup_model(donors, cache):
    import numpy as np
    import torch

    from models.pi05.bank import Bank, Router
    from models.pi05.data import Task

    model = Bank(BANK)
    router = Router(model, "shared")
    router.fit_sources(cache=cache)
    need(router.keys == [str(task) for task in SOURCES], "Changed source router order")
    expanded = router.subset(router.keys)
    with torch.no_grad():
        for task in BASE_TASKS:
            data = Task(task, "libero_object", root=CLEAN)
            need(
                data.rgb.dtype == np.uint8 and data.rgb.shape[1:] == (2, 128, 128, 3),
                "Clean support images must be native 128",
            )
            indices = np.flatnonzero(data.ids == 1)
            need(
                len(indices) == data.meta["lengths"][1]
                and np.array_equal(data.arrays["steps"][indices], np.arange(len(indices)))
                and np.array_equal(data.arrays["actions"][indices], data.arrays["chunks"][indices, 0]),
                "Wrong clean demo1 action order",
            )
            name = f"auto_new_{task}"
            meta = model.add_file(name, ADAPT / f"t{task}" / "d1-n1-b1")
            need(str(meta["donor"]) == donors[str(task)], "Head donor changed after validation")
            rgb, _ = data.batch(data.rows([1], 1))
            expanded.fit(name, model.vision(rgb), data.text(model.lang))
            model.heads[f"{task}_b1"] = model.heads[name]
            model.owner[f"{task}_b1"] = model.owner[name]
            model.add(f"{task}_copy", donors[str(task)], {})
    need(
        expanded.keys == [str(task) for task in SOURCES] + [f"auto_new_{task}" for task in BASE_TASKS],
        "Changed expanded router order",
    )
    return model, {"auto_old": router, "auto_new": expanded}


def collect(out, manifest_path):
    import numpy as np
    import torch

    from benchmarks.sim import Pool
    from models.pi05.evaluate import Inference, run_batch

    variants, out = manifest(manifest_path), Path(out)
    donors, proof, cache = checkpoint_proof(variants)
    config = dict(
        format="plus-routed-native-v1",
        protocol=PROTOCOL,
        bank=str(BANK),
        adapt=str(ADAPT),
        clean_root=str(CLEAN),
        manifest_sha=sha(manifest_path),
        artifacts=proof,
        donors=donors,
        simulator={
            name: os.environ.get(name)
            for name in ("SIM", "SIM_PYTHONPATH", "SIM_BACKEND", "SIM_CUDA_VISIBLE_DEVICES", "MUJOCO_GL")
        },
        torch=torch.__version__,
        numpy=np.__version__,
    )
    bind_config(out, config)
    rows = load_rows(out, variants, config)
    need(not rows or (out / "routing.json").exists(), "Saved router prototypes missing on restart")
    done = {(row["task"], row["mode"]) for row in rows}
    if len(done) == 54 * len(MODES):
        return report(out, manifest_path)
    torch.manual_seed(PROTOCOL["seed"])
    model, routers = setup_model(donors, cache)
    prototypes = {
        mode: dict(
            keys=router.keys,
            prototypes={name: value.float().cpu().tolist() for name, value in router.protos.items()},
        )
        for mode, router in routers.items()
    }
    if (out / "routing.json").exists():
        need(read(out / "routing.json") == prototypes, "Routing prototypes changed on restart")
    else:
        write(out / "routing.json", prototypes)
    cfg = SimpleNamespace(**PROTOCOL, capture=0, save_initial=False, out=out)
    infer = Inference(model, 1, 10, True)
    with Pool(1, res=128, sparse=True) as pool, (out / "trials.jsonl").open("a", buffering=1) as stream:
        traced = TracePool(pool)
        for meta in variants:
            for mode in MODES:
                if (meta["task"], mode) in done:
                    continue
                cfg.current_mode = mode
                started = time.monotonic()
                router = routers.get(mode)
                slot = f"{meta['base_task']}_{mode}" if router is None else None
                records, _, replans = run_batch(model, infer, traced, View(meta), [0], router, slot, cfg)
                need(len(records) == 1, "Expected one Plus rollout")
                row = records[0]
                row["replans"] = replans
                row.update(
                    {
                        name: meta[name]
                        for name in (
                            "base_task",
                            "category",
                            "difficulty",
                            "prompt",
                            "expected_language",
                            "official_id",
                            "name",
                            "states_sha256",
                        )
                    }
                )
                row.update(
                    mode=mode,
                    seconds=time.monotonic() - started,
                    weight_identity="trained:" + str(meta["base_task"])
                    if mode == "b1"
                    else "source:" + donors[str(meta["base_task"])]
                    if mode == "copy"
                    else "trained:" + row["head"].removeprefix("auto_new_")
                    if row["head"].startswith("auto_new_")
                    else "source:" + row["head"],
                )
                traced.save(out, meta, mode, row)
                validate_rows([row], variants, config)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                done.add((meta["task"], mode))
                issues = violations([old for old in rows if old["task"] == meta["task"]])
                write(
                    out / "violations.json",
                    issues + [item for item in violations(rows) if item["task"] != meta["task"]],
                )
                print(
                    "plus-routed",
                    meta["base_task"],
                    meta["task"],
                    mode,
                    row["head"],
                    row["success"],
                    len(done),
                    "violations",
                    len(issues),
                    flush=True,
                )
    return report(out, manifest_path)
