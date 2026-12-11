from torch import nn
from .unet import ResUNet


class BaselineSegNet(nn.Module):
    def __init__(self, channels=(16, 32, 64)):
        super().__init__()
        enc, in_c = [], 3
        for c in channels[:-1]:
            enc += [nn.Conv2d(in_c, c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            in_c = c
        enc += [nn.Conv2d(in_c, channels[-1], 3, padding=1), nn.ReLU()]
        rev = list(reversed(channels))
        dec = []
        for a, b in zip(rev[:-1], rev[1:]):
            dec += [nn.ConvTranspose2d(a, b, 2, stride=2), nn.ReLU()]
        dec += [nn.Conv2d(channels[0], 1, 1)]
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))

def build_model(cfg):
    if cfg.model == "baseline":
        return BaselineSegNet(cfg.channels)
    if cfg.model == "resunet":
        return ResUNet(cfg.channels, cfg.drop_path, cfg.dropout, cfg.se, cfg.attn)
    raise ValueError(cfg.model)