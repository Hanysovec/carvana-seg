import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.data import list_stems, load_split, stems_for
from src.dataset import CarvanaDataset
from src.model import BaselineSegNet
from src.runlog import RunLogger
from src.trainer import fit_cfg
from src.utils import set_seed
from src.model import build_model

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = Config.load(args.config)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    set_seed(cfg.seed)

    data = ROOT / "data"
    stems = list_stems(data / "train")
    split = load_split(ROOT / "splits" / "split_v1.json")
    train_stems = stems_for(stems, split["train"])
    val_stems = stems_for(stems, split["val"])

    train_ds = CarvanaDataset(data, train_stems, size=cfg.size)
    val_ds = CarvanaDataset(data, val_stems, size=cfg.size)
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)

    logger = RunLogger(ROOT / "runs", cfg)
    model = build_model(cfg).to(device)
    fit_cfg(model, train_loader, val_loader, cfg, device, ckpt_path=logger.dir / "best.pt", logger=logger)


if __name__ == "__main__":
    main()