"""Standard FP32 AdamW, with chunk-local CUDA moments parked in pinned CPU memory.

Parameters stay intact: chunk_numel is a soft limit when one Parameter is larger.
Only exp_avg/exp_avg_sq move. Fused CUDA step counters remain FP32 CUDA tensors.
All transfers and updates use the caller's single current CUDA stream.
"""

import math
from dataclasses import dataclass, field

import torch
from torch import nn

MOMENTS = ("exp_avg", "exp_avg_sq")


@dataclass
class _Chunk:
    group: str
    params: list
    optimizer: object
    offloaded: bool
    host: dict = field(default_factory=dict)

    @property
    def numel(self):
        return sum(parameter.numel() for parameter in self.params)


class OffloadAdamW:
    def __init__(
        self,
        groups: dict[str, list[nn.Parameter]],
        rates: dict[str, float],
        *,
        chunk_numel=16_000_000,
        offload=("vision", "language", "embedding"),
        fused=True,
    ):
        if not isinstance(chunk_numel, int) or isinstance(chunk_numel, bool) or chunk_numel <= 0:
            raise ValueError("chunk_numel must be a positive integer")
        if set(groups) != set(rates):
            raise ValueError("Every group requires exactly one learning rate")
        self.rates = {key: float(value) for key, value in rates.items()}
        if any(not math.isfinite(value) or value < 0 for value in self.rates.values()):
            raise ValueError("Learning rates must be finite and nonnegative")
        self.chunk_numel, self.fused = chunk_numel, bool(fused)
        self.offload = tuple(offload)
        self._chunks, self._parameters, self._oversized = [], [], []
        self._stream = None
        self._steps = 0
        self._uploads = self._downloads = 0
        self._last_scale = None
        self._group_numel = {}
        seen, devices = set(), set()
        pending = []
        for name, values in groups.items():
            values = list(values)
            self._group_numel[name] = 0
            current, size = [], 0
            for parameter in values:
                if not isinstance(parameter, nn.Parameter) or parameter.dtype != torch.float32:
                    raise ValueError("Only FP32 nn.Parameter objects are supported")
                if id(parameter) in seen:
                    raise ValueError("A Parameter may occur in only one optimizer group")
                if parameter.device.type not in ("cpu", "cuda"):
                    raise ValueError("Only CPU and CUDA parameters are supported")
                seen.add(id(parameter))
                devices.add(parameter.device)
                self._parameters.append(parameter)
                self._group_numel[name] += parameter.numel()
                if current and size + parameter.numel() > chunk_numel:
                    pending.append((name, current))
                    current, size = [], 0
                current.append(parameter)
                size += parameter.numel()
                if parameter.numel() > chunk_numel:
                    self._oversized.append(dict(group=name, numel=parameter.numel()))
            if current:
                pending.append((name, current))
        if len(devices) != 1:
            raise ValueError("Use one nonempty CPU or CUDA device per OffloadAdamW")
        self.device = next(iter(devices))
        for name, values in pending:
            optimizer = torch.optim.AdamW(
                values,
                lr=self.rates[name],
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=0.0001,
                fused=self.fused,
                foreach=False,
            )
            self._chunks.append(
                _Chunk(name, values, optimizer, self.device.type == "cuda" and name in self.offload)
            )

    def _check_stream(self):
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device).cuda_stream
            if self._stream is None:
                self._stream = stream
            elif stream != self._stream:
                raise RuntimeError("OffloadAdamW requires the same current CUDA stream for all steps")

    def zero_grad(self, set_to_none=True):
        self._check_stream()
        for chunk in self._chunks:
            chunk.optimizer.zero_grad(set_to_none=set_to_none)

    def _upload(self, chunk):
        if not chunk.offloaded:
            return
        for parameter in chunk.params:
            if parameter.grad is None:
                continue
            state = chunk.optimizer.state.get(parameter, {})
            for key in MOMENTS:
                moment = state.get(key)
                if moment is not None and moment.device.type == "cpu":
                    if not moment.is_pinned() or moment.dtype != torch.float32:
                        raise RuntimeError("Offloaded moments must be pinned FP32 CPU tensors")
                    state[key] = moment.to(parameter.device, non_blocking=True)
                    self._uploads += moment.numel() * moment.element_size()

    def _park(self, chunk):
        if not chunk.offloaded:
            return
        for parameter in chunk.params:
            state = chunk.optimizer.state.get(parameter, {})
            for key in MOMENTS:
                moment = state.get(key)
                if moment is None or moment.device.type != "cuda":
                    continue
                buffers = chunk.host.setdefault(parameter, {})
                if key not in buffers:
                    buffers[key] = torch.empty_like(
                        moment, device="cpu", dtype=torch.float32, pin_memory=True
                    )
                buffers[key].copy_(moment, non_blocking=False)
                state[key] = buffers[key]
                self._downloads += moment.numel() * moment.element_size()

    @torch.no_grad()
    def step(self, scale: float):
        scale = float(scale)
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("Learning-rate scale must be finite and nonnegative")
        if any(not math.isfinite(rate * scale) for rate in self.rates.values()):
            raise ValueError("Scaled learning rates must remain finite")
        if any(parameter.grad is not None and parameter.grad.is_sparse for parameter in self._parameters):
            raise ValueError("AdamW does not support sparse gradients")
        self._check_stream()
        for chunk in self._chunks:
            chunk.optimizer.param_groups[0]["lr"] = self.rates[chunk.group] * scale
            try:
                self._upload(chunk)
                chunk.optimizer.step()
                if self.fused and self.device.type == "cuda":
                    for parameter in chunk.params:
                        state = chunk.optimizer.state.get(parameter)
                        if state:
                            step = state["step"]
                            if step.device != parameter.device or step.dtype != torch.float32:
                                raise RuntimeError("Fused AdamW step counters must stay FP32 on CUDA")
            finally:
                self._park(chunk)
        self._steps += 1
        self._last_scale = scale

    def stats(self):
        cpu, cuda, pinned, cuda_steps = 0, 0, 0, 0
        for chunk in self._chunks:
            for state in chunk.optimizer.state.values():
                for key, value in state.items():
                    if not isinstance(value, torch.Tensor):
                        continue
                    size = value.numel() * value.element_size()
                    if value.device.type == "cpu":
                        cpu += size
                        if value.is_pinned():
                            pinned += size
                    else:
                        cuda += size
                        if key == "step":
                            cuda_steps += size
        offloaded = [chunk for chunk in self._chunks if chunk.offloaded]
        resident_numel = sum(chunk.numel for chunk in self._chunks if not chunk.offloaded)
        return dict(
            device=str(self.device),
            fused=self.fused,
            steps=self._steps,
            last_scale=self._last_scale,
            groups=dict(self._group_numel),
            rates=dict(self.rates),
            chunks=len(self._chunks),
            offloaded_chunks=len(offloaded),
            resident_chunks=len(self._chunks) - len(offloaded),
            parameter_numel=sum(self._group_numel.values()),
            parameter_bytes=sum(
                parameter.numel() * parameter.element_size() for parameter in self._parameters
            ),
            gradient_bytes=sum(
                parameter.grad.numel() * parameter.grad.element_size()
                for parameter in self._parameters
                if parameter.grad is not None
            ),
            cpu_state_bytes=cpu,
            pinned_cpu_state_bytes=pinned,
            cuda_state_bytes=cuda,
            cuda_step_bytes=cuda_steps,
            transferred_to_cuda_bytes=self._uploads,
            transferred_to_cpu_bytes=self._downloads,
            chunk_numel_soft_limit=self.chunk_numel,
            max_chunk_numel=max((chunk.numel for chunk in self._chunks), default=0),
            max_chunk_bytes=max((chunk.numel * 8 for chunk in offloaded), default=0),
            max_chunk_bytes_definition="Upper bound of FP32 exp_avg plus exp_avg_sq for one offloaded chunk",
            resident_moment_bytes_upper_bound=resident_numel * 8,
            oversized_parameters=list(self._oversized),
            cuda_stream=self._stream,
        )
