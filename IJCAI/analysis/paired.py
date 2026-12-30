"""Compare both initializations of a pi0.5 head on the same starts and support data."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from report import candidates, matched, read_trials, require, write_csv


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_fits(cfg, donor, base, steps):
    common = set()
    evidence = {}
    sources = set(map(str, cfg["pretrain"]))
    for task in cfg["unseen"]:
        rel = Path(f"s{steps}/t{task}/d1-n1-b1")
        m, n = [read(folder / rel / "adapt.json") for folder in (donor, base)]
        expected = dict(
            task=task,
            suite=cfg["suite"],
            demo_ids=[1],
            depth=1,
            first=1,
            n=1,
            optimizer_steps=steps,
            seed=828,
            batch=8,
            examples=8 * steps,
            warmup=10,
            lr=1e-4,
            trainable=23074816,
            backward_params=23074816,
            loss_dims=32,
            deterministic=True,
            mode="frozen_prefix",
            isolated_block=None,
        )
        for key, value in expected.items():
            require(m[key] == n[key] == value, f"Unexpected {key} for task {task}")
        for key in (
            "rows_sha",
            "schedule_sha",
            "train_keys",
            "optimizer",
            "betas",
            "weight_decay",
            "clip",
            "bank",
            "frames",
            "unique_frames",
        ):
            require(m[key] == n[key], f"{key} changed for task {task}")
        require(
            all(not x.get(k) for x in (m, n) for k in ("sampling", "action_offset")), "Unexpected ablation"
        )
        route = m["route"]
        scores = route["scores"]
        require(
            route["method"] == "shared"
            and set(scores) == sources
            and route["source_demo"] == 1
            and m["donor"] == route["donor"]
            and scores[m["donor"]] == max(scores.values()),
            "Wrong donor",
        )
        route = n["route"]
        require(
            n["donor"] == route["donor"] == "shared"
            and route["method"] == "no_surrogate"
            and route["source_demo"] == 1
            and route["scores"] == {}
            and route["specialist_mask"] is False
            and route["output"] == "shared_parent",
            "A specialist was used in the control",
        )
        common.add(route["init_sha"])
        evidence[task] = dict(
            donor=m["donor"],
            frames=m["frames"],
            schedule_sha=m["schedule_sha"],
            rows_sha=m["rows_sha"],
            donor_update=digest(donor / rel / "update.safetensors"),
            base_update=digest(base / rel / "update.safetensors"),
        )
    require(len(common) == 1 and len(next(iter(common))) == 64, "Training did not start from a common head")
    for field in ("base_update", "donor_update"):
        require(len({x[field] for x in evidence.values()}) == len(evidence), "Update reused across new tasks")
    return dict(init_sha=common.pop(), training=evidence)


def compare(cfg, donor, base, steps):
    matched(donor, base)
    labels = candidates(cfg, "auto_new")
    source_heads = set(map(str, cfg["pretrain"]))
    rows = []
    for task, own in labels.items():
        pairs = [(r, base[k]) for k, r in donor.items() if k[0] == task]
        require(len(pairs) == cfg["trials"], f"Missing data for task {task}")
        for a, b in pairs:
            require(
                a["scores"] == b["scores"] and a["head"] == b["head"],
                f"Routing changed at {(task, a['index'])}",
            )
            if a["head"] in source_heads:
                for key in ("action_sha", "steps", "success", "motion"):
                    require(a.get(key) == b.get(key), f"Source policy changed at {(task, a['index'])}")
        hard = [(a, b) for a, b in pairs if a.get("motion", {}).get("initial_success") is False]
        rows.append(
            dict(
                steps=steps,
                split="pretrain" if task in cfg["pretrain"] else "unseen",
                task=task,
                starts=len(pairs),
                donor_successes=sum(a["success"] for a, _ in pairs),
                base_successes=sum(b["success"] for _, b in pairs),
                donor_only=sum(a["success"] and not b["success"] for a, b in pairs),
                base_only=sum(b["success"] and not a["success"] for a, b in pairs),
                own_head=sum(a["head"] == own for a, b in pairs),
                source_routes=sum(a["head"] in source_heads for a, b in pairs),
                nontrivial_starts=len(hard) if hard else "",
                donor_nontrivial=sum(a["success"] for a, _ in hard) if hard else "",
                base_nontrivial=sum(b["success"] for _, b in hard) if hard else "",
            )
        )
    require(len(donor) == len(rows) * cfg["trials"], "Unexpected trials")
    return rows


def audit(root, step, donor_fits, donor_evals):
    cfg = read(root / "experiment.json")
    out = root / "results/head-base"
    proof = check_fits(cfg, donor_fits, root / "checkpoints/head-base", step)
    tasks = cfg["pretrain"] + cfg["unseen"]
    new = out / f"s{step}"
    base = read_trials(new, cfg, tasks, "auto_new", run_root=root)
    donor = {}
    configs = read(new / "config.json")
    for directory, ids in donor_evals:
        record = read(directory / "config.json")
        for field in ("bank", "method", "expand", "workers", "first", "graph", "dense", "panel_sha"):
            require(record.get(field) == configs.get(field), f"Evaluation differs in {field}")
        values = read_trials(directory, cfg, ids, "auto_new", run_root=root)
        require(not donor.keys() & values.keys(), "Duplicate donor entries")
        donor.update(values)
    rows = compare(cfg, donor, base, step)
    proof["rollouts"] = [digest(folder / "trials.jsonl") for folder in [new, *(x[0] for x in donor_evals)]]
    proof["pairs"] = len(donor)
    (out / f"verified-{step}.json").write_text(json.dumps(proof, indent=2) + "\n")
    write_csv(out / f"paired-{step}.csv", rows)
    for split in ("pretrain", "unseen"):
        cells = [r for r in rows if r["split"] == split]
        rates = [100 * mean(r[arm + "_successes"] / r["starts"] for r in cells) for arm in ("donor", "base")]
        print(
            root.name,
            step,
            split,
            "donor %.2f%% base %.2f%%" % tuple(rates),
            "discordant",
            [sum(r[arm + "_only"] for r in cells) for arm in ("donor", "base")],
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory with both head and head-base results")
    parser.add_argument("--steps", type=int, nargs="+", default=[200])
    args = parser.parse_args()
    cfg = read(args.run / "experiment.json")
    for step in args.steps:
        audit(
            args.run,
            step,
            args.run / "checkpoints/head",
            [(args.run / f"results/head/s{step}", cfg["pretrain"] + cfg["unseen"])],
        )


if __name__ == "__main__":
    main()
