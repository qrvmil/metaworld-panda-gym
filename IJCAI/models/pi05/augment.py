"""Training-only image perturbations for a separately identified source recovery run."""

import math

import torch
from torch.nn import functional as F

from models.pi05.policy import Vision


@torch.no_grad()
def augment(rgb, gen):
    """Approximate OpenPI image augmentation in torch. No spatial change to the wrist."""
    b, views, h, w, c = rgb.shape
    assert views == 2 and c == 3 and rgb.dtype == torch.uint8
    x = rgb.flatten(0, 1).permute(0, 3, 1, 2).float()
    if (h, w) != (224, 224):
        x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False, antialias=True).round_()
    x = x.div_(255)

    def uniform(shape, span):
        return (torch.rand(shape, device=x.device, generator=gen) * 2 - 1) * span

    angles = uniform((b,), math.pi / 36)
    offset = uniform((b, 2), 0.05)
    cs, sn = angles.cos() * 0.95, angles.sin() * 0.95
    theta = torch.stack([cs, -sn, offset[:, 0], sn, cs, offset[:, 1]], dim=1).view(-1, 2, 3)
    front = x[::2]
    grid = F.affine_grid(theta, front.shape, align_corners=False)
    x[::2] = F.grid_sample(front, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    shape = (2 * b, 1, 1, 1)
    x = x * (1 + uniform(shape, 0.3))
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (1 + uniform(shape, 0.4)) + mean
    gray = x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114
    x = (x - gray) * (1 + uniform(shape, 0.5)) + gray
    return x.clamp_(0, 1).mul_(255).round_().byte().permute(0, 2, 3, 1).reshape(b, 2, 224, 224, 3)


class AugmentedVision(Vision):
    def __init__(self, path, seed, device="cuda"):
        super().__init__(path, device=device)
        self.generator = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def forward(self, rgb):
        return super().forward(augment(rgb, self.generator))
