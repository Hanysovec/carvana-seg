import math
import torch
import torch.nn.functional as F
from torch import nn


class BCEDiceLoss(nn.Module):
    def __init__(self, dice_weight=1.0, eps=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits, target):
        bce = self.bce(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(1, 2, 3))
        denom = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return bce + self.dice_weight * (1 - dice.mean())


class BoundaryBCEDiceLoss(nn.Module):
    def __init__(self, band=2, boundary_weight=4.0, dice_weight=1.0, eps=1.0):
        super().__init__()
        self.band = band
        self.boundary_weight = boundary_weight
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits, target):
        with torch.no_grad():
            k = self.band
            dil = F.max_pool2d(target, 2 * k + 1, stride=1, padding=k)
            ero = 1 - F.max_pool2d(1 - target, 2 * k + 1, stride=1, padding=k)
            w = 1 + self.boundary_weight * (dil - ero)
        bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * w).sum() / w.sum()
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(1, 2, 3))
        denom = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return bce + self.dice_weight * (1 - dice.mean())


def build_loss(name):
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "bce_dice":
        return BCEDiceLoss()
    if name == "bce_dice_boundary":
        return BoundaryBCEDiceLoss()
    raise ValueError(name)


def build_optimizer(model, name, lr, weight_decay):
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        decay, no_decay = [], []
        for p in model.parameters():
            if p.requires_grad:
                (no_decay if p.ndim <= 1 else decay).append(p)
        groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr)
    raise ValueError(name)


def build_scheduler(optimizer, name, total_steps, warmup_steps, min_lr_ratio=0.01):
    if name == "none":
        return None
    if name != "cosine":
        raise ValueError(name)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cos = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cos

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)