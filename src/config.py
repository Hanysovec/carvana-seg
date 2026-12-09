from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass
class Config:
    name: str = "baseline"
    seed: int = 0
    size: tuple = (256, 384)
    batch_size: int = 16
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 0.0
    num_workers: int = 2
    channels: tuple = (16, 32, 64, 128, 256)
    loss: str = "bce"
    optimizer: str = "adam"
    scheduler: str = "none"
    warmup_epochs: int = 0
    grad_clip: float = 0.0
    model: str = "baseline"
    drop_path: float = 0.0
    dropout: float = 0.0
    aug: str = "none"
    se: bool = False
    attn: bool = False

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        d["size"] = tuple(d["size"])
        d["channels"] = tuple(d["channels"])
        return cls(**d)