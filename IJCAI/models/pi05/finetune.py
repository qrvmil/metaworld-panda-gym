"""One demonstration, many optimizer steps on a private copy of the action head.

The frozen VLM can be evaluated once per unique support frame. The first expert
layers depend on flow time and noise, so they run fresh under no_grad each step.
"""

import argparse
import hashlib
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from models.pi05.bank import Router, bytes_used
from models.pi05.data import Task, read
from models.pi05.head import reproducible_backward, route_support, sample_path, save_update, selected, sync
from models.pi05.meter import Energy, difference
from models.pi05.parent_control import ParentControl, load_bank
from models.pi05.policy import BF, N, Prefix, flow, velocity_loss


def support_schedule(task, demo, n, steps, batch, seed, *, late20=False):
    """Uniform by default. In the late20 control only the final two samples change."""
    demos, rows = task.support(n, demo, None)
    assert demos[0] == demo and not set(demos) & set(task.meta["validation"])
    assert int(task.ids[rows[0]]) == demo
    lengths = np.array([np.sum(task.ids[rows] == d) for d in demos])
    offsets = np.cumsum(lengths) - lengths
    rng = np.random.default_rng(seed)
    draws = rng.random((steps, batch, 2))
    which = (draws[..., 0] * len(demos)).astype(np.int64)
    positions = offsets[which] + (draws[..., 1] * lengths[which]).astype(np.int64)
    if late20:
        if n != 1 or batch != 8:
            raise ValueError("late20 requires exactly one demonstration and batch size 8")
        start = (4 * len(rows)) // 5
        positions[:, -2:] = start + (draws[:, -2:, 1] * (len(rows) - start)).astype(np.int64)
    schedule = rows[positions]
    assert set(task.ids[schedule].ravel()) == set(demos)
    return demos, rows, schedule


@contextmanager
def trainable_tail(bank, donor, depth, backward="cut", isolated=False):
    assert backward in ("cut", "freeze", "dense")
    bank.activate(donor)
    original = [(p, p.detach()) for p in bank.act.parameters()]
    assert all(v.dtype == BF and not p.requires_grad and p.grad is None for p, v in original)
    try:
        params = bank.act.select(depth, train_all=backward == "dense", isolated=isolated)
        assert params and all(p.dtype == torch.float32 for p in params.values())
        assert not any(p.requires_grad for p in bank.lang.parameters())
        yield {k: p for k, p in params.items() if selected(k, depth)}, params
    finally:
        for p, v in original:
            if p.requires_grad:
                p.grad = None
                p.requires_grad_(False)
                p.data = v
        assert all(p.data_ptr() == v.data_ptr() for p, v in original)


class PrefixCache:
    def __init__(self, bank, task, schedule, cache, batch):
        self.bank, self.task = bank, task
        self.text = task.text(bank.lang)
        self.schedule = schedule
        self.unique_rows, inv = np.unique(schedule, return_inverse=True)
        self.inverse = inv.reshape(schedule.shape)
        estimate = len(self.unique_rows) * N * 2 * (512 + self.text.shape[1]) * 256 * 2
        if cache == "auto":
            cache = "gpu" if estimate <= 2304 * 2**20 else "cpu" if estimate <= 6144 * 2**20 else "stream"
        self.mode = cache
        self.buffer = None
        self.bytes = 0
        if cache != "stream":
            self.fill(batch)
            assert self.bytes == estimate

    @torch.no_grad()
    def online(self, rows):
        rgb = torch.from_numpy(self.task.rgb[rows]).cuda(non_blocking=True)
        return self.bank.lang(self.bank.vision(rgb), self.text)

    @torch.no_grad()
    def fill(self, batch):
        n = len(self.unique_rows)
        for start in range(0, n, batch):
            indices = self.unique_rows[start : start + batch]
            pad = np.pad(indices, (0, batch - len(indices)), mode="edge")
            p = self.online(pad)
            data = torch.stack([torch.stack((k, v), dim=1) for k, v in p.kv], dim=1)
            assert not data.requires_grad and data.dtype == BF
            if self.buffer is None:
                self.cs = p.cs
                device = "cuda" if self.mode == "gpu" else "cpu"
                self.buffer = torch.empty((n, *data.shape[1:]), dtype=BF, device=device)
                self.bytes = self.buffer.numel() * self.buffer.element_size()
            self.buffer[start : start + len(indices)].copy_(data[: len(indices)])
            del data, p
        self.gather = torch.as_tensor(self.inverse, dtype=torch.long, device=self.buffer.device)

    @torch.no_grad()
    def get(self, i):
        if self.buffer is None:
            return self.online(self.schedule[i])
        packed = torch.index_select(self.buffer, 0, self.gather[i])
        if self.mode == "cpu":
            packed = packed.cuda(non_blocking=True)
        return Prefix([(z[:, 0], z[:, 1]) for z in packed.unbind(1)], self.cs)


def slot_meta(task, donor, demo, n, depth):
    return dict(task=task.id, suite=task.suite, donor=str(donor), first=demo, n=n, depth=depth)


def next_action_windows(task, schedule):
    """Keep the original image draws. After observation k the next command is k+1."""
    truth = task.arrays["actions"]
    steps = task.arrays["steps"]
    if task.train != [1] or len(truth) < 2 or not np.array_equal(steps, np.arange(len(truth))):
        raise ValueError("The shift control requires exactly one complete, ordered support episode")
    if not np.all(task.ids == 1) or len(task.ids) != len(truth):
        raise ValueError("Do not cross an episode boundary")
    target = np.minimum(schedule[..., None] + 1 + np.arange(10), len(truth) - 1)
    chunks = truth[target]
    assert np.array_equal(chunks, task.arrays["chunks"][np.minimum(schedule + 1, len(truth) - 1)])
    return chunks


def fit(bank, task, route, depth, n, a):
    donor = str(route["donor"])
    demo = int(route["source_demo"])
    if route["method"] == "no_surrogate":
        assert donor == "shared" and route["init_sha"] == bank.base_head_sha and bank.owner[donor] is None
    else:
        assert donor in bank.source_keys
    assert task.suite != bank.meta.get("suite", "libero_90") or task.id not in bank.sources
    isolated = getattr(a, "isolated", False)
    if isolated:
        assert 1 <= depth <= N and n == 1 and getattr(a, "backward", "cut") == "cut"
    else:
        assert depth in (0, 1, 3, 6)
    late20 = getattr(a, "late20", False)
    shifted = getattr(a, "next_action", False)
    assert not (shifted and late20)
    demos, rows, schedule = support_schedule(task, demo, n, a.steps, a.batch, a.seed, late20=late20)
    backward = getattr(a, "backward", "cut")
    base = slot_meta(task, donor, demo, n, depth)
    base.update(
        bank=str(a.bank),
        lr=a.lr,
        seed=a.seed,
        batch=a.batch,
        demo_ids=demos,
        frames=len(rows),
        rows_sha=hashlib.sha256(rows.tobytes()).hexdigest(),
        data_root=str(a.data_root),
        mode="frozen_prefix" if backward == "cut" else "profile_" + backward,
        cache_requested=a.cache,
        requested_steps=a.steps,
        optimizer="AdamW(fused)",
        betas=[0.9, 0.95],
        weight_decay=0.0001,
        clip=1.0,
        warmup=a.warmup,
        loss_dims=32,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    base["isolated_block"] = N - depth + 1 if isolated else None
    if shifted:
        assert depth == 1 and not isolated and backward == "cut" and demos == [1] and n == 1
        shifted_chunks = next_action_windows(task, schedule)
        base.update(
            action_offset=1,
            target_sha=hashlib.sha256(shifted_chunks.tobytes()).hexdigest(),
            padded_final_observations=int(np.count_nonzero(schedule == len(rows) - 1)),
        )
    if late20:
        assert depth == 1 and not isolated and backward == "cut"
        base["sampling"] = "late20"
        base["late_first_timestep"] = 4 * len(rows) // 5
        base["late_slots_per_batch"] = 2
    final = sample_path(a.out / f"s{a.steps}", task.id, demo, n, depth)
    if (final / "adapt.json").exists():
        prev = read(final / "adapt.json")
        assert prev.get("sampling") == base.get("sampling"), "Cannot mix uniform and late20 runs"
        assert prev.get("action_offset", 0) == base.get("action_offset", 0), (
            "Cannot mix aligned and unshifted labels"
        )
        assert all(prev.get(k) == v for k, v in base.items()), (
            "Use another output path for the modified protocol"
        )
        assert all(
            (sample_path(a.out / f"s{s}", task.id, demo, n, depth) / "update.safetensors").exists()
            for s in a.save_at
        )
        print("reusing", str(final))
        return
    energy = Energy()
    meter = energy.read()
    bank.activate(donor)
    begin = sync()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with trainable_tail(bank, donor, depth, backward, isolated) as (params, all_grads):
        if isolated:
            assert all(k.startswith(f"blocks.{N - depth}.") for k in params)
        optimizer = torch.optim.AdamW(
            list(params.values()), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0001, fused=True
        )
        cache_start = sync()
        cache = PrefixCache(bank, task, schedule, a.cache, a.batch)
        actions = bank.norm.scale(
            torch.from_numpy(shifted_chunks if shifted else task.arrays["chunks"][schedule]).cuda()
        )
        gen = torch.Generator(device="cuda").manual_seed(a.seed + 1)
        nparams = sum(p.numel() for p in params.values())
        start = sync()
        base.update(
            trainable=nparams,
            backward_params=sum(p.numel() for p in all_grads.values()),
            train_keys=list(params),
            optimizer_init_ms=1000 * (cache_start - begin),
            prefix_cache_ms=1000 * (start - cache_start),
            cache=cache.mode,
            cache_bytes=cache.bytes,
            gpu=torch.cuda.get_device_name(),
        )
        print(
            "fit",
            task.id,
            demo,
            "donor",
            donor,
            "n",
            n,
            "blocks",
            depth,
            "cache",
            cache.mode,
            round(cache.bytes / 2**20, 1),
            "MiB",
        )
        measurements = []
        loss_hist = []
        paused = 0.0
        for i in range(a.steps):
            step = i + 1
            if backward == "dense":
                bank.act.zero_grad(set_to_none=True)
            else:
                optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                p = cache.get(i)
                xt, t, target = flow(actions[i], gen)
            if backward == "cut":
                inp = bank.act.detach_before(p, xt, t, depth)
                del p, xt, t
                if i == 0:
                    assert not inp.x.requires_grad and not inp.cond.requires_grad
                    assert not any(k.requires_grad or v.requires_grad for k, v in inp.prefix.kv)
                pred = bank.act.tail(inp)
                del inp
            else:
                pred = bank.act(p, xt, t)
                del p, xt, t
            loss = velocity_loss(pred, target, 32)
            loss.backward()
            if i == 0 or step in a.save_at:
                grads = {k for k, p in bank.act.named_parameters() if p.grad is not None}
                assert grads == set(all_grads), grads ^ set(all_grads)
                assert all(p.grad is None for p in bank.lang.parameters())
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, foreach=True)
            if step <= a.warmup:
                optimizer.param_groups[0]["lr"] = a.lr * step / a.warmup
            optimizer.step()
            measurements.append(torch.stack([loss.detach(), velocity_loss(pred.detach(), target, 7), norm]))
            del pred, loss, target
            if step in a.save_at or step % 50 == 0:
                stats = torch.stack(measurements).mean(0).tolist()
                measurements.clear()
                if not all(math.isfinite(x) for x in stats):
                    raise FloatingPointError((task.id, step, stats))
                loss_hist.append(dict(step=step, mse=stats[0], mse7=stats[1], grad=stats[2]))
                now = sync()
                print(
                    "step",
                    task.id,
                    depth,
                    n,
                    step,
                    "loss7",
                    round(stats[1], 5),
                    "ms/step",
                    round(1000 * (now - start - paused) / step, 2),
                )
                if step not in a.save_at:
                    continue
                elapsed = now - begin - paused
                peak = torch.cuda.max_memory_allocated()
                joules = difference(meter, energy.read())
                update = {k: p.detach().to(device="cpu", dtype=BF, copy=True) for k, p in params.items()}
                exported = sync()
                usage = schedule[:step]
                meta = dict(
                    **base,
                    optimizer_steps=step,
                    examples=step * a.batch,
                    unique_frames=len(np.unique(usage)),
                    schedule_sha=hashlib.sha256(usage.tobytes()).hexdigest(),
                    total_ms=1000 * elapsed,
                    train_ms=1000 * (now - start - paused),
                    export_ms=1000 * (exported - now),
                    peak_mib=peak / 2**20,
                    increment_mib=(peak - resident) / 2**20,
                    gpu_j_including_previous_saves=joules,
                    update_bytes=bytes_used(update),
                    history=loss_hist,
                )
                dest = sample_path(a.out / f"s{step}", task.id, demo, n, depth)
                save_update(dest, meta, update, route)
                del update
                paused += sync() - now
        del optimizer, cache, actions
    sync()


def copy_record(a, task, route):
    donor = route["donor"]
    first = route["source_demo"]
    for folder in [a.out] + [a.out / f"s{s}" for s in a.save_at]:
        dest = sample_path(folder, task.id, first, 1, "copy")
        meta = dict(
            task=task.id, suite=task.suite, donor=donor, depth=None, demo_ids=[first], n=1, optimizer_steps=0
        )
        if (dest / "adapt.json").exists():
            stored = read(dest / "adapt.json")
            assert all(stored[k] == v for k, v in meta.items())
        else:
            save_update(dest, meta, {}, route)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", type=int, required=True)
    parser.add_argument("--suite", default="libero_90")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--first", type=int, nargs="+", default=[1])
    parser.add_argument("--depths", type=int, nargs="+", default=[1])
    parser.add_argument(
        "--isolated", action="store_true", help="Only train the first block of the selected tail"
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[1])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--save-at", type=int, nargs="*", default=[])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=828)
    parser.add_argument("--cache", choices=["auto", "stream", "gpu", "cpu"], default="auto")
    parser.add_argument("--method", choices=["shared", "head", "svd"], default="shared")
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--base-head", type=Path)
    control = parser.add_mutually_exclusive_group()
    control.add_argument(
        "--late20",
        action="store_true",
        help="Use six uniform samples and two from the final fifth of one demonstration",
    )
    control.add_argument(
        "--next-action",
        action="store_true",
        help="Supervise the same frames with actions from k+1, repeating the last action at the end",
    )
    args = parser.parse_args()
    args.save_at = sorted(set([args.steps] + [s for s in args.save_at if 0 < s <= args.steps]))
    assert args.steps > 0 and args.batch > 0 and args.lr > 0 and 0 <= args.warmup <= args.steps
    assert args.depths == [1] or args.sizes == [1], "Depth and demo count are separate controls"
    if args.late20 or args.next_action:
        assert args.first == [1] and args.sizes == [1] and args.depths == [1] and not args.isolated
        assert (args.batch, args.steps, args.save_at, args.method, args.random) == (
            8,
            200,
            [200],
            "shared",
            False,
        )
        assert args.out.name == ("late20" if args.late20 else "next_action"), (
            "Separate control output required"
        )
    if args.next_action:
        assert args.suite == "libero_90"
        assert (args.lr, args.seed, args.warmup) == (1e-4, 828, 10)
    if args.isolated:
        assert args.sizes == [1] and all(0 < d <= N for d in args.depths)
        assert args.out.name == "locations", "Keep single-block location controls in a separate directory"
    reproducible_backward()
    bank = load_bank(args.bank)
    if args.base_head:
        if isinstance(bank, ParentControl) or args.random or args.depths != [1] or args.method != "shared":
            raise ValueError("Base head requires a bank, shared routing and a single trainable head")
        bank.install_base_head(args.base_head)
        router = None
    elif isinstance(bank, ParentControl):
        assert not args.random and args.method == "shared"
        router = None
    else:
        router = Router(bank, args.method)
        router.fit_sources(cache=args.bank / f"prototypes-{args.method}.safetensors")
    for tid in args.tasks:
        task = Task(tid, args.suite, root=args.data_root)
        if task.meta.get("split") != "unseen" or tid in bank.sources:
            raise ValueError(f"{tid} is not held out in this experiment")
        for demo in args.first:
            route = (
                route_support(bank, router, task, demo)
                if router
                else dict(donor="shared", source_demo=demo, method="unbranched", scores={}, route_ms=0.0)
            )
            if args.base_head:
                route.update(
                    method="no_surrogate",
                    init_sha=bank.base_head_sha,
                    specialist_mask=False,
                    output="shared_parent",
                )
                bank.activate("shared", force=True)
                assert bank.mask is None
            if args.random:
                route["original_donor"] = route["donor"]
                route["donor"] = str(
                    np.random.default_rng(42 + tid).choice(
                        [k for k in bank.source_keys if k != route["donor"]]
                    )
                )
                route["method"] = "random_other"
            copy_record(args, task, route)
            for n in args.sizes:
                for depth in args.depths:
                    fit(bank, task, route, depth, n, args)
                    if args.base_head:
                        assert bank.mask is None and all(
                            torch.equal(bank.params[k].detach().cpu(), w)
                            for k, w in bank.heads["shared"].items()
                        )
    print("complete")


if __name__ == "__main__":
    main()
