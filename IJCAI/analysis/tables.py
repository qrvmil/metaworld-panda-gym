"""Rebuild the submission tables from the checked task counts with python -m analysis.tables."""

import csv
import json
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean

from analysis.metaworld import rates as metaworld_rates
from analysis.panda import source_rates
from report import require, write_csv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PAPER = ROOT / "paper"


def read(name, folder="data"):
    with (OUT / folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def groups(rows, *keys):
    values = defaultdict(list)
    for row in rows:
        values[tuple(row[k] for k in keys)].append(row)
    return values.items()


def rate(rows, field="successes", denominator="starts"):
    values = []
    for r in rows:
        s, n = int(r[field]), int(r[denominator])
        require(0 <= s <= n and n > 0, f"Bad counts for {field}")
        values.append(100 * s / n)
    return mean(values)


def two_splits(block, counts, field="successes"):
    rates = {}
    seen = set()
    for part in ("pretrain", "unseen"):
        cells = [r for r in block if r["split"] == part]
        tasks = {r["task"] for r in cells}
        require(len(cells) == len(tasks) == counts[part], f"Missing or duplicate {part} tasks")
        require(not seen & tasks, "Task overlap")
        seen.update(tasks)
        rates[part + "_sr_pct"] = round(rate(cells, field), 4)
    require(len(seen) == len(block), "Unexpected split")
    return rates


def summarize_libero():
    rows = []
    for (model, count, method, offset), block in groups(
        read("libero"), "model", "unseen_tasks", "method", "offset"
    ):
        spec = json.loads((ROOT / "experiments" / f"libero{count}.json").read_text())
        for part in ("pretrain", "unseen"):
            require(
                {int(r["task"]) for r in block if r["split"] == part} == set(spec[part]), "Task set changed"
            )
        require(all(int(r["starts"]) == spec["trials"] for r in block), "Start count changed")
        require(int(offset) == (20 if model == "SmolVLA" else spec.get("offset", 0)), "Wrong reset offset")
        rates = two_splits(block, dict(pretrain=len(spec["pretrain"]), unseen=int(count)))
        rows.append(
            dict(
                benchmark="LIBERO",
                model=model,
                method=method,
                pretrain_tasks=5,
                unseen_tasks=int(count),
                pretrain_starts=20,
                unseen_starts=20,
                offset=int(offset),
                demos=1,
                steps=200,
                **rates,
            )
        )
    return rows


def summarize_sims():
    rows = []
    for (suite, k, controller, demos, steps), block in groups(
        read("simulators"), "suite", "pretrain_tasks", "controller", "demos", "steps"
    ):
        is_mw = suite == "Meta-World"
        require(
            suite in {"Panda-Gym", "Meta-World"} and controller in {"fixed", "wrist_flip", "pose_all"},
            "Unknown panel",
        )
        panel = "metaworld" if is_mw else "panda" + k
        if controller == "pose_all":
            require(not is_mw and k == "3", "Pose control applies to the three-source Panda split")
            panel = "panda_pose"
        spec = json.loads((ROOT / "experiments" / f"{panel}.json").read_text())
        counts = {part: len(spec[part]) for part in ("pretrain", "unseen")}
        require(counts["pretrain"] == int(k) and all(int(r["starts"]) == 50 for r in block), "Panel mismatch")
        options = json.loads((ROOT / "benchmarks/reference.json").read_text())[spec["suite"]]
        for part in counts:
            expected = {options["names"][t - (100 if is_mw else 0)] for t in spec[part]}
            require({r["task"] for r in block if r["split"] == part} == expected, "Unexpected simulator task")
        rates = two_splits(block, counts)
        hard = {}
        for part in counts:
            subset = [r for r in block if r["split"] == part]
            valid = all(r["nontrivial_starts"] != "" for r in subset)
            hard[part + "_nontrivial_sr_pct"] = (
                round(rate(subset, "nontrivial_successes", "nontrivial_starts"), 4) if valid else ""
            )
        rows.append(
            dict(
                benchmark=suite,
                pretrain_tasks=int(k),
                unseen_tasks=counts["unseen"],
                controller=controller,
                demos=int(demos),
                steps=int(steps),
                **rates,
                **hard,
            )
        )
    return rows


def summarize_donors():
    rows = []
    for key, block in groups(
        read("paired"), "benchmark", "pretrain_tasks", "unseen_tasks", "intervention", "offset", "steps"
    ):
        suite, k, n, treatment, offset, step = key
        label = {"LIBERO": "libero" + n, "Meta-World": "metaworld", "Panda-Gym": "panda" + k}[suite]
        cfg = json.loads((ROOT / "experiments" / (label + ".json")).read_text())
        counts = {part: len(cfg[part]) for part in ("pretrain", "unseen")}
        require(
            counts == {"pretrain": int(k), "unseen": int(n)}
            and treatment in ("full", "initial_weights_only"),
            "Unexpected comparison",
        )
        for part in counts:
            require(
                {int(r["task"]) for r in block if r["split"] == part} == set(cfg[part]), "Wrong task list"
            )
        for r in block:
            a, b, w, losses = (
                int(r[x]) for x in ("donor_successes", "base_successes", "donor_only", "base_only")
            )
            require(
                int(r["starts"]) == cfg["trials"]
                and a - b == w - losses
                and 0 <= w <= a
                and 0 <= losses <= b
                and b + w <= int(r["starts"]),
                "Discordant counts",
            )
        donor = two_splits(block, counts, "donor_successes")
        base = two_splits(block, counts, "base_successes")
        unseen = [r for r in block if r["split"] == "unseen"]
        gap = rate(unseen, "donor_successes") - rate(unseen, "base_successes")
        rows.append(
            dict(
                benchmark=suite,
                pretrain_tasks=int(k),
                unseen_tasks=int(n),
                intervention=treatment,
                offset=int(offset),
                steps=int(step),
                starts_per_task=cfg["trials"],
                pretrain_base_pct=base["pretrain_sr_pct"],
                pretrain_donor_pct=donor["pretrain_sr_pct"],
                unseen_base_pct=base["unseen_sr_pct"],
                unseen_donor_pct=donor["unseen_sr_pct"],
                donor_minus_base_pp=round(gap, 4),
                unseen_base_only=sum(int(r["base_only"]) for r in unseen),
                unseen_donor_only=sum(int(r["donor_only"]) for r in unseen),
            )
        )
    return rows


def one_shot(source, metaworld):
    panels = {}
    for (suite, k, controller), group in groups(source, "suite", "pretrain_tasks", "controller"):
        rows = [r for r in group if int(r["demos"]) in (0, 1)]
        if suite == "Meta-World":
            panels["metaworld"] = rows
        else:
            panel = {
                "fixed": "panda" + k,
                "wrist_flip": "panda3" if k == "3" else "panda2_wrist_flip",
                "pose_all": "panda_pose",
            }[controller]
            panels[panel] = rows
    if metaworld:

        def signature(rows):
            return sorted(
                (r["split"], r["task"], int(r["steps"]), int(r["starts"]), int(r["successes"])) for r in rows
            )

        standard = [r for r in metaworld if r["bank"] == "standard"]
        require(signature(panels["metaworld"]) == signature(standard), "Different Meta-World baseline counts")
        pick = [r for r in metaworld if r["bank"] == "pick"]
        if pick:
            panels["metaworld_pick"] = pick
    rows = []
    for panel, block in panels.items():
        spec = json.loads((ROOT / "experiments" / (panel.removesuffix("_wrist_flip") + ".json")).read_text())
        reference = json.loads((ROOT / "benchmarks/reference.json").read_text())[spec["suite"]]
        steps = sorted({int(r["steps"]) for r in block})
        require(steps == [0, 200, 500, 1000, 2000][: len(steps)], "Missing step")
        for part in ("pretrain", "unseen"):
            section = [r for r in block if r["split"] == part]
            expected = [
                reference["names"][t - (100 if spec["suite"] == "metaworld" else 0)] for t in spec[part]
            ]
            require({r["task"] for r in section} == set(expected), "Wrong task list")
            for name in [*expected, "Mean"]:
                records = [r for r in section if r["task"] == name or name == "Mean"]
                out = dict(experiment=panel, split=part, task=name.removesuffix("-v3"))
                for step in (0, 200, 500, 1000, 2000):
                    values = [r for r in records if int(r["steps"]) == step]
                    if step in steps:
                        require(
                            len(values)
                            == len({r["task"] for r in values})
                            == (len(expected) if name == "Mean" else 1)
                            and all(int(r["starts"]) == 50 for r in values),
                            "Missing rollout counts",
                        )
                    out["source_bank_pct" if not step else f"head_{step}_pct"] = (
                        round(rate(values), 2) if values else ""
                    )
                rows.append(out)
    return rows


def by_simulator(sims, paired):
    for suite, file in (("Meta-World", "metaworld"), ("Panda-Gym", "panda")):
        records = []
        for r in sims:
            if r["benchmark"] != suite:
                continue
            common = dict(
                pretrain_tasks=r["pretrain_tasks"],
                unseen_tasks=r["unseen_tasks"],
                controller=r["controller"],
                demos=r["demos"],
                steps=r["steps"],
            )
            records.append(
                dict(
                    **common,
                    method="Bank + routed head" if r["demos"] else "Source bank",
                    pretrain_sr_pct=r["pretrain_sr_pct"],
                    unseen_sr_pct=r["unseen_sr_pct"],
                    unseen_nontrivial_sr_pct=r["unseen_nontrivial_sr_pct"],
                )
            )
            if r["controller"] != "fixed" or r["demos"] != 1:
                continue
            for row in paired:
                if (
                    row["benchmark"] != suite
                    or row["pretrain_tasks"] != r["pretrain_tasks"]
                    or row["steps"] != r["steps"]
                ):
                    continue
                require(
                    row["unseen_donor_pct"] == r["unseen_sr_pct"]
                    and row["pretrain_donor_pct"] == r["pretrain_sr_pct"],
                    "Donor rates changed",
                )
                valid = [
                    x
                    for x in read("paired")
                    if x["benchmark"] == suite
                    and int(x["pretrain_tasks"]) == r["pretrain_tasks"]
                    and int(x["steps"]) == r["steps"]
                    and x["split"] == "unseen"
                ]
                require(len(valid) == r["unseen_tasks"], "Incomplete comparison")
                hard = rate(valid, "base_nontrivial", "nontrivial_starts")
                records.append(
                    dict(
                        **common,
                        method="Bank + base head",
                        pretrain_sr_pct=row["pretrain_base_pct"],
                        unseen_sr_pct=row["unseen_base_pct"],
                        unseen_nontrivial_sr_pct=round(hard, 4),
                    )
                )
        write_csv(OUT / (file + ".csv"), records)


def panda_transfer(rows):
    results = []
    for (change, step), block in groups(rows, "intervention", "steps"):
        require(change in {"add_flip", "pose_all"}, "Unknown Panda comparison")
        require(
            len(block) == 3 and {r["task"] for r in block} == {"Reach", "Slide", "Stack"},
            "Unmatched unseen tasks",
        )
        for r in block:
            a, b, gains, losses = [
                int(r[k]) for k in ("before_successes", "after_successes", "gains", "losses")
            ]
            require(
                int(r["starts"]) == 50
                and 0 <= gains <= b
                and 0 <= losses <= a
                and b - a == gains - losses
                and a + gains <= 50,
                "Bad paired outcomes",
            )
            require(0 < int(r["nontrivial_starts"]) <= 50, "Missing eligible starts")
            for side in ("before", "after"):
                eligible = int(r[side + "_nontrivial"])
                excluded_wins = int(r[side + "_successes"]) - eligible
                require(0 <= excluded_wins <= 50 - int(r["nontrivial_starts"]), "Wrong initial successes")
        for name, sub in [(r["task"], [r]) for r in block] + [("Mean", block)]:
            a, b = (rate(sub, k + "_successes") for k in ("before", "after"))
            c, d = (rate(sub, k + "_nontrivial", "nontrivial_starts") for k in ("before", "after"))
            results.append(
                dict(
                    intervention=change,
                    steps=int(step),
                    task=name,
                    from_panel="panda2" if change == "add_flip" else "panda3",
                    to_panel="panda3" if change == "add_flip" else "panda_pose",
                    from_sr_pct=round(a, 4),
                    to_sr_pct=round(b, 4),
                    change_pp=round(b - a, 4),
                    from_nontrivial_pct=round(c, 4),
                    to_nontrivial_pct=round(d, 4),
                    gained_pct=round(rate(sub, "gains"), 4),
                    lost_pct=round(rate(sub, "losses"), 4),
                )
            )
    return results


def summarize_routes():
    rows = []
    fixed = {r["task"]: r for r in read("forced")}
    for (model, split), block in groups(read("routing"), "model", "split"):
        require(len(block) == (5 if split == "pretrain" else 85), "Incomplete routing panel")
        for r in block:
            n, correct, win, both = (int(r[k]) for k in ("starts", "own_head", "after", "own_head_success"))
            require(
                0 <= both <= min(correct, win) and 0 <= win - both <= n - correct, "Inconsistent route counts"
            )
            r["wrong_head_failure"] = n - correct - (win - both)
            r["own_head_failure"] = correct - both
        known = ""
        if model == "pi0.5" and split == "unseen":
            require(set(fixed) == {r["task"] for r in block}, "Missing forced-head task")
            for r in block:
                f = fixed[r["task"]]
                require(
                    f["starts"] == r["starts"] and f["routed"] == r["after"], "Forced and routed runs differ"
                )
                require(
                    f["matching_choice"] == f["identical_plan_on_match"] == r["own_head"],
                    "Wrong head activated",
                )
                require(
                    int(f["forced"]) - int(f["routed"]) == int(f["gains"]) - int(f["losses"]),
                    "Wrong paired outcome",
                )
            known = round(rate(fixed.values(), "forced"), 4)
        wins = rate(block, "after")
        wrong = rate(block, "wrong_head_failure")
        fail = sum(int(r["starts"]) - int(r["after"]) for r in block)
        rows.append(
            dict(
                model=model,
                split=split,
                tasks=len(block),
                before_sr_pct=round(rate(block, "before"), 4),
                after_sr_pct=round(wins, 4),
                forced_head_sr_pct=known,
                own_head_pct=round(rate(block, "own_head"), 4),
                failures_with_own_head_pct=round(100 * sum(r["own_head_failure"] for r in block) / fail, 4)
                if fail
                else "",
                max_sr_fixing_only_wrong_choices_pct=round(wins + wrong, 4),
            )
        )
    return rows


def summarize_cost():
    timing = read("timing")
    table = []
    for panel in (8, 12, 20):
        rows = [r for r in timing if panel == 20 or int(r["panel"]) == panel]
        require(len(rows) == len({r["task"] for r in rows}) == panel, "Missing timings")
        for label, key in [("Full SFT", "sft"), ("Bank + routed head", "head")]:
            average = mean(float(r[key + "_s"]) for r in rows)
            peak = max(float(r[key + "_peak_gib"]) for r in rows)
            table.append(dict(tasks=panel, method=label, mean_s=round(average, 5), peak_gib=round(peak, 5)))
    return table


def summarize_controls():
    table = []
    controls = read("controls")
    require(len(controls) == len({r["task"] for r in controls}) == 20, "Missing controls")
    for mode in ("b1", "b3", "b6", "n10", "n20", "n40"):
        for r in controls:
            r["starts"] = 10
        table.append(
            dict(
                blocks=int(mode[1:]) if mode.startswith("b") else 1,
                demos=int(mode[1:]) if mode.startswith("n") else 1,
                unseen_sr_pct=round(rate(controls, mode), 4),
            )
        )
    return table


def tex(caption, label, headers, rows, align):
    require(rows and all(len(r) == len(headers) == len(align) for r in rows), "Broken table")
    return "\n".join(
        [
            r"\begin{table}[tbp]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + align + r"@{}}",
            r"\toprule",
            " & ".join(headers) + r" \\",
            r"\midrule",
            *(" & ".join(map(str, row)) + r" \\" for row in rows),
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{" + caption + "}",
            r"\label{tab:" + label + "}",
            r"\end{table}",
            "",
        ]
    )


def render(summary, cost, sims, routes, controls, paired):
    def model(s):
        return r"$\pi_{0.5}$" if s == "pi0.5" else s

    def pct(x):
        return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)) if x != "" else "--"

    names = {"Full SFT": "Full SFT", "Shared base + head": "Base + head", "Bank + routed head": "Bank + head"}
    primary = [
        (
            model(r["model"]),
            r["unseen_tasks"],
            names[r["method"]],
            pct(r["pretrain_sr_pct"]),
            pct(r["unseen_sr_pct"]),
        )
        for r in summary
        if r["benchmark"] == "LIBERO" and r["method"] in names
    ]
    content = tex(
        r"LIBERO-90 success (\%) on the same starts 20--39. Automatic selection among five source heads or 90 heads after one demonstration and 200 updates per new task.",
        "growth",
        ["Model", "Tasks", "5 heads", "90 heads"],
        [
            (
                model(r["model"]),
                ("Pretrain" if r["split"] == "pretrain" else "Unseen") + f" ({r['tasks']})",
                pct(r["before_sr_pct"]),
                pct(r["after_sr_pct"]),
            )
            for r in routes
        ],
        "llrr",
    )
    content += tex(
        r"LIBERO success (\%) after one demonstration and 200 updates per new task. Pretrain covers five tasks. Full SFT updates one policy sequentially. Base + head starts from the same policy. The bank starts from five specialists. The 85-task panel includes the smaller panels. We use starts 0--19 for $\pi_{0.5}$ on 8 and 12 new tasks and 20--39 elsewhere.",
        "libero",
        ["Model", "New", "Method", "Pretrain", "Unseen"],
        primary,
        "lrlrr",
    )
    content += tex(
        r"$\pi_{0.5}$, A100 PCIe 80 GB, 20 LIBERO tasks. Mean seconds per task at 200 updates and maximum allocated memory. Sequential full SFT. Head timing includes routing and caching. Excludes bank construction, loading, saving and evaluation.",
        "cost",
        ["Method", "Seconds", "Peak GiB"],
        [
            (r["method"].replace("routed ", ""), f"{r['mean_s']:.2f}", f"{r['peak_gib']:.2f}")
            for r in cost
            if r["tasks"] == 20
        ],
        "lrr",
    )
    transfer = []
    for r in sims:
        if r["controller"] != "fixed" or r["demos"] > 1 or r["steps"] not in (0, 200):
            continue
        transfer.append(
            (
                r["benchmark"],
                f"{r['pretrain_tasks']}+{r['unseen_tasks']}",
                r["steps"],
                pct(r["pretrain_sr_pct"]),
                pct(r["unseen_sr_pct"]),
            )
        )
    content += tex(
        r"Separate evaluations in Meta-World and Panda-Gym. Each uses its own source bank. The split gives pretrain and unseen task counts. These runs use the native fixed wrist. Step 0 uses only source heads. Step 200 adds one head per new task. Success (\%) includes all 50 held-out starts per task.",
        "transfer",
        ["Benchmark", "Split", "Steps", "Pretrain", "Unseen"],
        transfer,
        "llrrr",
    )
    PAPER.mkdir(parents=True, exist_ok=True)
    (PAPER / "results.tex").write_text(content)
    aux = tex(
        r"Routing on the 85 unseen LIBERO tasks (\%). Own head measures selection accuracy. Forced runs use the head of the requested task on the same initial states. A dash indicates a missing run.",
        "routes",
        ["Model", "Own head", "Routed SR", "Forced SR"],
        [
            (
                model(r["model"]),
                pct(r["own_head_pct"]),
                pct(r["after_sr_pct"]),
                pct(r["forced_head_sr_pct"]),
            )
            for r in routes
            if r["split"] == "unseen"
        ],
        "lrrr",
    )
    aux += tex(
        r"Matched controls on 20 LIBERO tasks with ten starts each. The task slot, first demonstration and budget of 200 updates are fixed. One block denotes the action head. Each row changes one factor relative to the first row.",
        "depth",
        ["Blocks", "Demonstrations", r"Unseen (\%)"],
        [(r["blocks"], r["demos"], pct(r["unseen_sr_pct"])) for r in controls],
        "rrr",
    )
    support = [
        (
            r["benchmark"],
            f"{r['pretrain_tasks']}+{r['unseen_tasks']}",
            pct(r["unseen_base_pct"]),
            pct(r["unseen_donor_pct"]),
            pct(r["donor_minus_base_pp"]),
        )
        for r in paired
        if r["intervention"] == "full" and r["steps"] == 200
    ]
    aux += tex(
        r"One-shot adaptation on unseen tasks with $\pi_{0.5}$ after 200 steps. Base uses the shared head and readout without a specialist mask. Donor uses the selected specialist's head, readout and mask. Both update only the head and keep inference routing. $\Delta$ is donor minus base in percentage points. LIBERO uses starts 0--19. Its 85-task bank includes the smaller task sets.",
        "donor",
        ["Benchmark", "Split", r"Base (\%)", r"Donor (\%)", r"$\Delta$"],
        support,
        "llrrr",
    )
    inf = read("inference")
    aux += tex(
        r"Warm inference on one RTX 4090, batch size one. Median latency in milliseconds on the first observation of LIBERO task 48. The first chunk includes routing. Host memory counts additional pinned storage for private heads.",
        "inference",
        ["Heads", "Route", "First", "Later", "Host GiB"],
        [
            (
                r["heads"],
                *(
                    "%.2f" % float(r[k])
                    for k in ("full_route_ms", "first_chunk_with_route_ms", "later_chunk_ms")
                ),
                f"{float(r['extra_host_mib']) / 1024:.2f}",
            )
            for r in inf
        ],
        "rrrrr",
    )
    (PAPER / "ablations.tex").write_text(aux)


def main():
    summary = summarize_libero()
    cost = summarize_cost()
    sims = summarize_sims()
    routes = summarize_routes()
    controls = summarize_controls()
    paired = summarize_donors()
    by_simulator(sims, paired)
    mw = read("metaworld_panels") if (OUT / "data/metaworld_panels.csv").is_file() else []
    write_csv(OUT / "one_shot.csv", one_shot(read("simulators"), mw))
    if (OUT / "data/metaworld_transfer.csv").is_file():
        write_csv(OUT / "metaworld_transfer.csv", metaworld_rates(read("metaworld_transfer")))
    if (OUT / "data/panda_sources.csv").is_file():
        write_csv(OUT / "panda_sources.csv", source_rates(read("panda_sources")))
    if (OUT / "data/panda_transfer.csv").is_file():
        write_csv(OUT / "panda_transfer.csv", panda_transfer(read("panda_transfer")))
    for r in sims:
        if r["demos"] == 1 and r["steps"] == 200 and r["controller"] == "fixed":
            summary.append(
                dict(
                    benchmark=r["benchmark"],
                    model="pi0.5",
                    method="Bank + routed head",
                    pretrain_tasks=r["pretrain_tasks"],
                    unseen_tasks=r["unseen_tasks"],
                    pretrain_starts=50,
                    unseen_starts=50,
                    offset=0,
                    demos=1,
                    steps=200,
                    pretrain_sr_pct=r["pretrain_sr_pct"],
                    unseen_sr_pct=r["unseen_sr_pct"],
                )
            )
    x = read("libero_x")
    require(
        all(int(r["starts"]) == (20 if r["split"] == "pretrain" else 10) for r in x), "Wrong LIBERO-X trials"
    )
    summary.append(
        dict(
            benchmark="LIBERO to LIBERO-X",
            model="pi0.5",
            method="Bank + routed head",
            pretrain_tasks=5,
            unseen_tasks=12,
            pretrain_starts=20,
            unseen_starts=10,
            offset=0,
            demos=1,
            steps=200,
            **two_splits(x, dict(pretrain=5, unseen=12), "after"),
        )
    )
    for name, rows in [
        ("summary", summary),
        ("cost", cost),
        ("steps", sims),
        ("routing", routes),
        ("controls", controls),
        ("surrogate", paired),
    ]:
        write_csv(OUT / (name + ".csv"), rows)
    render(summary, cost, sims, routes, controls, paired)
    print(OUT / "summary.csv")


if __name__ == "__main__":
    main()
