"""Compare the two five-task banks on the same scenes. Push stays held out in both."""

import argparse
from pathlib import Path

from analysis.paired import read
from analysis.transfer import check_bank, load, registration
from report import matched, read_trials, require, write_csv

STANDARD = [100, 101, 102, 103, 104]
WITH_PICK = [100, 110, 102, 103, 104]
CONTROLS = [105, 106, 107, 108]
PUSH = 109


def validate(roots):
    configs = [read(root / "experiment.json") for root in roots]
    panels = [(STANDARD, CONTROLS + [PUSH, 110]), (WITH_PICK, CONTROLS + [PUSH])]
    data = []
    banks = []
    for root, cfg, (src, dst) in zip(roots, configs, panels, strict=True):
        require(
            cfg == dict(suite="metaworld", pretrain=src, unseen=dst, trials=50, resolution=256),
            "Unexpected Meta-World split",
        )
        banks.append(check_bank(root, cfg))
        meta = {t: read(root / f"data/metaworld-{t}/meta.json") for t in src + dst}
        train, test = [], []
        for t, m in meta.items():
            n = 50 if t in src else 1
            require(
                m["task"] == t
                and m["split"] == ("pretrain" if t in src else "unseen")
                and m["train"] == list(range(1, n + 1))
                and len(m["demo_records"]) == n
                and len(m["eval_records"]) == 50,
                f"Unexpected support for {t}",
            )
            require(
                all(r["success"] and not r["info"]["initial_success"] for r in m["demo_records"]),
                "A demonstration is unsuccessful or starts solved",
            )
            train.extend(m["demo_records"])
            test.extend(m["eval_records"])
        for key in ("seed", "condition", "rgb"):
            a, b = [{r[key] for r in part} for part in (train, test)]
            require(not (a & b) and len(a) == len(train) and len(b) == len(test), f"Repeated {key}")
        data.append(meta)
    for k in (
        "seed",
        "rank",
        "last",
        "scale",
        "cross_only",
        "lr",
        "lora_lr",
        "warmup",
        "total",
        "batch",
        "loss_dims",
        "augment",
        "ema_decay",
        "mask_threshold",
    ):
        require(banks[0][k] == banks[1][k], f"Pretraining changed {k}")
    for t, new in data[1].items():
        old = data[0][t]
        require(
            old["eval_records"] == new["eval_records"] and old["prompt"] == new["prompt"],
            f"Task or reset mismatch for {t}",
        )
        require(
            old["demo_records"] == new["demo_records"][: len(old["demo_records"])],
            f"Different demonstrations for {t}",
        )
    return configs


def panel(root, cfg, step):
    folder = root / "results/head" / f"s{step}"
    if step and (folder / "retention").is_dir():
        before = read_trials(folder / "retention", cfg, cfg["pretrain"], "auto_new")
        added = read_trials(folder / "unseen", cfg, cfg["unseen"], "auto_new")
        return before | added
    return load(root, cfg, step)


def paired_counts(left, right, tasks, step):
    pairs = [(left[t, i], right[t, i]) for t in tasks for i in range(50)]
    for a, b in pairs:
        require(a["task"] == b["task"] and a["index"] == b["index"], "Unpaired task")
        require(
            a["motion"]["native_action_dim"] == b["motion"]["native_action_dim"] == 4,
            "Wrong action dimensions",
        )
    counts = dict(
        starts=len(pairs),
        standard=sum(a["success"] for a, _ in pairs),
        pick_bank=sum(b["success"] for _, b in pairs),
        gains=sum(b["success"] and not a["success"] for a, b in pairs),
        losses=sum(a["success"] and not b["success"] for a, b in pairs),
    )
    for k, side in (("standard", 0), ("pick_bank", 1)):
        counts[k + "_correct_routes"] = (
            sum(pair[side]["head"] == f"auto_new_{pair[side]['task']}" for pair in pairs) if step else ""
        )
    return counts


def compare(roots, steps):
    configs = validate(roots)
    require(steps and len(steps) == len(set(steps)) and min(steps) > 0, "Invalid steps")
    initial = None
    output = []
    for step in (0, *steps):
        pair = [panel(root, cfg, step) for root, cfg in zip(roots, configs)]
        if initial is None:
            initial = pair
        else:
            for a, b in zip(initial, pair):
                matched(a, b)
        left, right = pair
        matched({k: v for k, v in left.items() if k[0] != 101}, right)
        for t in CONTROLS + [PUSH]:
            registration(roots, t, step, configs)
        for name, ids in (("Push", [PUSH]), ("Controls", CONTROLS), ("All common unseen", CONTROLS + [PUSH])):
            output.append(dict(steps=step, panel=name, **paired_counts(left, right, ids, step)))
    return output


def rates(rows):
    out = []
    for row in rows:
        n = int(row["starts"])
        a, b, gains, losses = [int(row[k]) for k in ("standard", "pick_bank", "gains", "losses")]
        require(
            n == {"Push": 50, "Controls": 200, "All common unseen": 250}[row["panel"]]
            and 0 <= losses <= a <= n
            and 0 <= gains <= b <= n
            and b - a == gains - losses
            and a + gains <= n,
            "Inconsistent Meta-World outcomes",
        )
        out.append(
            dict(
                steps=int(row["steps"]),
                panel=row["panel"],
                standard_sr_pct=round(100 * a / n, 2),
                pick_bank_sr_pct=round(100 * b / n, 2),
                change_pp=round(100 * (b - a) / n, 2),
            )
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--steps", type=int, nargs="+", default=[200])
    args = p.parse_args()
    roots = [args.runs / x for x in ("metaworld", "metaworld_pick")]
    rows = compare(roots, args.steps)
    write_csv(roots[1] / "results/transfer.csv", rows)
    for r in rates(rows):
        print(r["steps"], r["panel"], r["standard_sr_pct"], r["pick_bank_sr_pct"])
