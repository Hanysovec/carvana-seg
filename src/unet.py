import torch
from torch import nn


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype) < keep
        return x * mask / keep


class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, drop_path=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU()
        self.drop_path = DropPath(drop_path)
        if in_c == out_c:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c))

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(self.drop_path(out) + self.shortcut(x))


class ResUNet(nn.Module):
    def __init__(self, channels=(8, 16, 32, 64, 128), drop_path=0.0, dropout=0.0):
        super().__init__()
        self.enc = nn.ModuleList()
        in_c = 3
        for c in channels:
            self.enc.append(ResBlock(in_c, c, drop_path))
            in_c = c
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout2d(dropout)
        rev = list(reversed(channels))
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for a, b in zip(rev[:-1], rev[1:]):
            self.up.append(nn.ConvTranspose2d(a, b, 2, stride=2))
            self.dec.append(ResBlock(2 * b, b, drop_path))
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = self.drop(skips.pop())
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)