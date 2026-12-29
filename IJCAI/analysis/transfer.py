"""Checks shared by the matched pretraining experiments."""

import argparse
from math import comb
from pathlib import Path

from analysis.paired import digest, read
from report import matched, read_trials, require, write_csv


def check_bank(root, cfg):
    source = read(root / "checkpoints/bank/meta.json")
    suite = cfg["suite"]
    require(
        source["sources"] == cfg["pretrain"]
        and source["source_data_sha"]
        == {str(t): digest(root / f"data/{suite}-{t}/meta.json") for t in cfg["pretrain"]}
        and source["step"] == 9600
        and source["branch_steps"] == 500
        and not source.get("targets_seen"),
        "Bank was trained on the wrong split",
    )
    return source


def load(root, cfg, step):
    mode = "auto_new" if step else "auto_old"
    folder = root / "results/head" / (f"s{step}" if step else "before")
    return read_trials(folder, cfg, cfg["pretrain"] + cfg["unseen"], mode)


def registration(roots, task, step, configs):
    if not step:
        return ["", ""]
    fits = [read(root / f"checkpoints/head/s{step}/t{task}/d1-n1-b1/adapt.json") for root in roots]
    fields = ["train_keys", "optimizer", "warmup", "lr", "seed", "batch", "loss_dims"]
    if not configs[1].get("pose_all"):
        fields.extend(["rows_sha", "schedule_sha", "frames"])
    for k in fields:
        require(fits[0][k] == fits[1][k], f"Different {k} at {task}")
    for root, fit, cfg in zip(roots, fits, configs):
        src = cfg["pretrain"]
        meta = read(root / f"data/{cfg['suite']}-{task}/meta.json")
        require(
            fit["task"] == task
            and fit["demo_ids"] == [1]
            and fit["depth"] == 1
            and fit["seed"] == 828
            and fit["frames"] == meta["lengths"][0]
            and fit["optimizer_steps"] == step
            and fit["trainable"] == fit["backward_params"] == 23074816,
            "Wrong head budget",
        )
        scores = fit["route"]["scores"]
        require(
            set(scores) == set(map(str, src)) and scores[fit["donor"]] == max(scores.values()),
            "Source selection",
        )
    return [r["donor"] for r in fits]


def expansion(root, cfg, step, before, after):
    """Match starts within a bank. Report control changes and initially solved scenes separately."""
    matched(before, after)
    require(step > 0 and cfg["trials"] == 50, "Expected a 50-start head run")
    rows = []
    for split in ("pretrain", "unseen"):
        for t in cfg[split]:
            meta = read(root / f"data/{cfg['suite']}-{t}/meta.json")
            demos = meta["demo_records"]
            require(len(demos) == (50 if split == "pretrain" else 1), "Wrong support count")
            slot = str(t) if split == "pretrain" else f"auto_new_{t}"
            pairs = [(before[t, i], after[t, i]) for i in range(50)]
            for i, (a, b) in enumerate(pairs):
                start = meta["eval_records"][i]
                require(
                    a["motion"]["episode_seed"] == start["seed"]
                    and a["motion"]["condition"] == start["condition"]
                    and a["motion"]["initial_success"] == start["info"]["initial_success"]
                    and a["initial_sha"] == start["rgb"],
                    f"Mismatched scene {t}/{i}",
                )
                for r in (a, b):
                    require(
                        len(r["action_sha"]) == 64 and len(r["motion"]["native_action_sha"]) == 64,
                        "Missing action hashes",
                    )
            active = [(a, b) for a, b in pairs if not a["motion"]["initial_success"]]
            rows.append(
                dict(
                    experiment=root.name,
                    steps=step,
                    split=split,
                    task=meta["name"],
                    starts=len(pairs),
                    source_successes=sum(a["success"] for a, _ in pairs),
                    expanded_successes=sum(b["success"] for _, b in pairs),
                    gains=sum(b["success"] and not a["success"] for a, b in pairs),
                    losses=sum(a["success"] and not b["success"] for a, b in pairs),
                    correct_routes=sum(b["head"] == slot for _, b in pairs),
                    retained_route=sum(a["head"] == b["head"] for a, b in pairs),
                    same_commands=sum(a["action_sha"] == b["action_sha"] for a, b in pairs),
                    same_native=sum(
                        a["motion"]["native_action_sha"] == b["motion"]["native_action_sha"] for a, b in pairs
                    ),
                    nontrivial_starts=len(active),
                    nontrivial_before=sum(a["success"] for a, _ in active),
                    nontrivial_after=sum(b["success"] for _, b in active),
                )
            )
    return rows


def exact_mcnemar(gains, losses):
    require(type(gains) is int and type(losses) is int and min(gains, losses) >= 0, "Invalid counts")
    n = gains + losses
    return min(1.0, sum(comb(n, k) for k in range(min(gains, losses) + 1)) * 2 / (2**n))


def paired_tests(rows, family):
    """Two-sided matched tests, conditional on one bank and demonstration. Holm within family."""
    seen = set()
    out = []
    for row in rows:
        key = (row["task"], int(row["steps"]))
        require(key not in seen and key[1] > 0, "Duplicate or unadapted evaluation")
        seen.add(key)
        n, g, lost = map(int, (row["starts"], row["gains"], row["losses"]))
        require(n == 50 and g + lost <= n, "Expected one task on 50 paired starts")
        out.append(
            dict(
                family=family,
                task=key[0],
                steps=key[1],
                paired_starts=n,
                gained=g,
                lost=lost,
                change_pp=100 * (g - lost) / n,
                exact_p=exact_mcnemar(g, lost),
                holm_p=1.0,
            )
        )
    tasks = {t for t, _ in seen}
    steps = {s for _, s in seen}
    require(out and len(out) == len(tasks) * len(steps), "Incomplete task-by-step panel")
    previous = 0.0
    for i, r in enumerate(sorted(out, key=lambda item: item["exact_p"])):
        previous = max(previous, min(1.0, (len(out) - i) * r["exact_p"]))
        r["holm_p"] = previous
    return out


def audit(root, steps):
    """Report what was retained and what improved at each measured checkpoint."""
    from analysis.approach import approach, geometry, summarize

    cfg = read(root / "experiment.json")
    require(cfg["suite"] in ("metaworld", "panda_gym"), "Expected a 50-start simulator run")
    require(steps and len(set(steps)) == len(steps) and min(steps) > 0, "Invalid step count")
    check_bank(root, cfg)
    old = load(root, cfg, 0)
    transfer, positions = [], []
    out = root / "results/head"
    for step in steps:
        new = load(root, cfg, step)
        transfer.extend(expansion(root, cfg, step, old, new))
        if cfg["suite"] == "metaworld":
            for task in (109, 110):
                meta = read(root / f"data/metaworld-{task}/meta.json")
                rows = [new[task, i] for i in range(cfg["trials"])]
                traced = ["tcp_object_m" in row["motion"] for row in rows]
                require(all(traced) or not any(traced), f"Partial motion logs for task {task}")
                if all(traced):
                    positions.append(summarize([approach(row, meta) for row in rows], root.name, step, meta))
    write_csv(out / "expansion.csv", transfer)
    unseen = [r for r in transfer if r["split"] == "unseen"]
    write_csv(out / "paired_tests.csv", paired_tests(unseen, root.name))
    if cfg["suite"] == "metaworld":
        write_csv(
            out / "geometry.csv",
            [geometry(read(root / f"data/metaworld-{t}/meta.json")) for t in cfg["pretrain"] + cfg["unseen"]],
        )
        if positions:
            write_csv(out / "approach.csv", positions)
    return transfer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Audit pretrain retention and unseen gains on matched starts."
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", type=int, nargs="+", default=[200])
    args = parser.parse_args()
    audit(args.run, args.steps)
    print(args.run / "results/head/expansion.csv")
