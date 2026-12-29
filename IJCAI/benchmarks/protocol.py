"""Frozen splits for independent two-view experiments, not official suite scores."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

PANEL = Path(__file__).with_name("reference.json")
PLAN = json.loads(PANEL.read_text())
SUITES = ("metaworld", "panda_gym")
NATIVE_TRAIN = {s: tuple(PLAN[s]["sources"]) for s in SUITES}
NATIVE_TEST = {s: tuple(PLAN[s]["unseen"]) for s in SUITES}
SOURCES = NATIVE_TRAIN.copy()
UNSEEN = NATIVE_TEST.copy()
PROMPTS = {}
DEMO_COUNT = PLAN["source_demos"]
TRIALS = PLAN["eval_starts"]
SEED = PLAN["eval_noise_seed"]
VERSION = PLAN["protocol"]
SCENE_FILE = {s: "scene.py" for s in SUITES}
REFERENCE = PLAN.get("reference")
RESOLUTION = PLAN.get("resolution", 128)
REF_DIR = Path(os.environ.get("REFERENCE_DIR", Path(__file__).resolve().parents[1] / "reference"))
SPECS = {}
WRIST_SOURCE = False
POSE_ALL = False


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def put(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def start_seed(suite, tid, part, index):
    require(tid in SOURCES[suite] + UNSEEN[suite] and 0 <= index < 1000, (suite, tid, index))
    if REFERENCE and part == "eval":
        return SPECS[tid]["eval_seeds"][index]
    if REFERENCE and part == "demo" and tid in NATIVE_TRAIN[suite]:
        return SPECS[tid]["train_seeds"][index]
    base = {"demo": 1_000_000, "eval": 3_000_000, "probe": 5_000_000, "check": 7_000_000}[part]
    return base + int(tid) * 1000 + int(index)


def condition_id(meta):
    fields = {k: np.round(meta[k], 6).tolist() for k in ("ee", "objects", "goal")}
    return digest(canonical(fields))


def split(suite, tid):
    require(tid in SOURCES[suite] + UNSEEN[suite], (suite, tid))
    return "pretrain" if tid in SOURCES[suite] else "unseen"


def scene(suite, tid):
    from benchmarks.scene import Scene

    return Scene(suite, tid)


def check_images(x):
    require(
        x.shape == (2, RESOLUTION, RESOLUTION, 3)
        and x.dtype == np.uint8
        and np.ptp(x[0]) > 5
        and np.ptp(x[1]) > 5
        and not np.array_equal(x[0], x[1]),
        "Invalid views",
    )


def decode(suite, action):
    a = np.asarray(action, np.float32)
    require(a.shape[-1] == 7 and np.isfinite(a).all(), "Bad prediction")
    return a[..., [0, 1, 2, 6]].clip(-1, 1)


def stats(tasks, suite):
    require(tuple(tasks) == SOURCES[suite], "Source tasks only")
    for tid, t in tasks.items():
        expected = 2 if t.meta["setup_only"] else DEMO_COUNT
        require(
            t.suite == suite
            and t.meta["split"] == "pretrain"
            and t.meta["protocol"] == VERSION
            and len(t.train) == expected,
            tid,
        )
    actions = np.concatenate([t.arrays["actions"] for t in tasks.values()])
    require(np.isfinite(actions).all(), "Invalid command")
    for tid, t in tasks.items():
        rotation = t.arrays["actions"][:, 3:6]
        if WRIST_SOURCE and suite == "panda_gym" and (tid == 5 or POSE_ALL):
            require(
                t.meta.get("controller") == SPECS[tid]["name"].replace("-v3", "Joints-v3")
                and np.any(rotation),
                "Missing wrist supervision",
            )
        else:
            require((rotation == 0).all(), "Unexpected rotation")
    lo, hi = np.quantile(actions, [0.01, 0.99], axis=0)
    flat = hi - lo < 1e-6
    lo[flat], hi[flat] = -1.0, 1.0
    return lo, hi


def validate():
    global WRIST_SOURCE, POSE_ALL
    require(__debug__ and RESOLUTION == 256 and DEMO_COUNT == TRIALS == 50, "Reference protocol")
    for path, checksum in PLAN["sha256"].items():
        require(file_sha(REF_DIR / path) == checksum, "Reference drift: " + path)
    for suite in SUITES:
        cfg = json.loads((REF_DIR / "configs" / f"{suite}.json").read_text())
        keys = NATIVE_TRAIN[suite] + NATIVE_TEST[suite]
        require(
            cfg["resolution"] == RESOLUTION
            and list(cfg["tasks"]) == PLAN[suite]["names"]
            and len(keys) == len(cfg["tasks"]),
            "Reference order",
        )
        for tid, (name, spec) in zip(keys, cfg["tasks"].items()):
            seen = tid in NATIVE_TRAIN[suite]
            train, test = spec.get("train_seeds", []), spec["eval_seeds"]
            require(
                seen == (spec["split"] == "seen")
                and len(set(test)) == TRIALS
                and len(test) == TRIALS
                and len(set(train)) == len(train) == (DEMO_COUNT if seen else 0)
                and not set(train).intersection(test),
                name,
            )
            SPECS[tid] = dict(spec, name=name, native=cfg["suite"])
            PROMPTS[tid] = spec["prompt"]
    if spec_path := os.environ.get("VLA_EXPERIMENT"):
        split_config = json.loads(Path(spec_path).read_text())
        suite = split_config["suite"]
        src, dst = tuple(split_config["pretrain"]), tuple(split_config["unseen"])
        require(src and dst and len(set(src + dst)) == len(src + dst), "Duplicate task")
        WRIST_SOURCE = bool(split_config.get("wrist_pretrain"))
        POSE_ALL = bool(split_config.get("pose_all"))
        require(not POSE_ALL or WRIST_SOURCE, "The pose panel requires the Flip source")
        extra = set()
        if suite == "metaworld" and 110 in src:
            require(
                src == (100, 110, 102, 103, 104) and dst == (105, 106, 107, 108, 109),
                "Pick and Place must replace Drawer Close, with Push and four fixed controls held out",
            )
            extra = {110}
        if WRIST_SOURCE:
            require(
                suite == "panda_gym" and src == (1, 3, 5) and dst == (0, 2, 4), "Wrong wrist pretrain split"
            )
            extra = {5}
        require(
            set(src) <= set(NATIVE_TRAIN[suite]) | extra, "Pretrain tasks must have source demonstrations"
        )
        require(set(src + dst) <= set(NATIVE_TRAIN[suite] + NATIVE_TEST[suite]), "Unknown environment")
        SOURCES[suite], UNSEEN[suite] = src, dst


validate()
