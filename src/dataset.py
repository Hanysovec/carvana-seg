from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class CarvanaDataset(Dataset):
    def __init__(self, root, stems, size=(256, 384), preload=False):
        self.img_dir = Path(root) / "train"
        self.mask_dir = Path(root) / "train_masks"
        self.stems = list(stems)
        self.size = size
        self.mean = torch.tensor(MEAN).view(3, 1, 1)
        self.std = torch.tensor(STD).view(3, 1, 1)
        self.cache = [self._load(s) for s in self.stems] if preload else None

    def _load(self, stem):
        h, w = self.size
        img = Image.open(self.img_dir / f"{stem}.jpg").convert("RGB")
        img = img.resize((w, h), Image.Resampling.BILINEAR)
        mask = Image.open(self.mask_dir / f"{stem}_mask.gif")
        mask = mask.resize((w, h), Image.Resampling.NEAREST)
        img = torch.from_numpy(np.array(img)).permute(2, 0, 1)
        mask = torch.from_numpy(np.array(mask)).unsqueeze(0)
        return img, mask

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        if self.cache is not None:
            img, mask = self.cache[idx]
        else:
            img, mask = self._load(self.stems[idx])
        img = (img.float() / 255.0 - self.mean) / self.std
        return img, mask.float()