import math
import random
import torch
import torch.nn.functional as F


def hflip(x, y, p=0.5):
    flip = (torch.rand(x.shape[0], device=x.device) < p).view(-1, 1, 1, 1)
    return torch.where(flip, x.flip(3), x), torch.where(flip, y.flip(3), y)


def random_scale_shift(x, y, scale=(0.85, 1.15), shift=0.1):
    b = x.shape[0]
    s = torch.empty(b, device=x.device).uniform_(*scale)
    tx = torch.empty(b, device=x.device).uniform_(-shift, shift) * 2
    ty = torch.empty(b, device=x.device).uniform_(-shift, shift) * 2
    zeros = torch.zeros(b, device=x.device)
    theta = torch.stack([torch.stack([1 / s, zeros, tx], dim=1), torch.stack([zeros, 1 / s, ty], dim=1)], dim=1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return x, y


def color_jitter(x, brightness=0.2, contrast=0.2):
    b = x.shape[0]
    c = 1 + torch.empty(b, 1, 1, 1, device=x.device).uniform_(-contrast, contrast)
    br = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-brightness, brightness)
    return x * c + br


def random_erase(x, p=0.5, area=(0.02, 0.15)):
    b, _, h, w = x.shape
    x = x.clone()
    for i in range(b):
        if random.random() < p:
            a = random.uniform(*area) * h * w
            ratio = random.uniform(0.3, 3.3)
            eh = min(h, int(round(math.sqrt(a * ratio))))
            ew = min(w, int(round(math.sqrt(a / ratio))))
            y0 = random.randint(0, h - eh)
            x0 = random.randint(0, w - ew)
            x[i, :, y0:y0 + eh, x0:x0 + ew] = torch.randn(3, eh, ew, device=x.device)
    return x


def cutmix(x, y, p=0.5, max_side=0.5):
    if random.random() > p:
        return x, y
    b, _, h, w = x.shape
    perm = torch.randperm(b, device=x.device)
    ratio = max_side * math.sqrt(random.random())
    ch, cw = int(h * ratio), int(w * ratio)
    cy, cx = random.randint(0, h), random.randint(0, w)
    y0, y1 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
    x0, x1 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
    x, y = x.clone(), y.clone()
    x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
    y[:, :, y0:y1, x0:x1] = y[perm, :, y0:y1, x0:x1]
    return x, y


def build_augment(name):
    if name == "none":
        return None
    if name == "geo":
        def augment(x, y):
            x, y = hflip(x, y)
            return random_scale_shift(x, y)
        return augment
    if name == "full":
        def augment(x, y):
            x, y = hflip(x, y)
            x, y = random_scale_shift(x, y)
            x = color_jitter(x)
            x = random_erase(x)
            return cutmix(x, y)
        return augment
    raise ValueError(name)