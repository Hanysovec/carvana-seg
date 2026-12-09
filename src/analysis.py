from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

from .config import Config
from .model import build_model
from .utils import denormalize

EPS = 1e-7


def load_run(prefix, runs_dir, device):
    runs = sorted(Path(runs_dir).glob(f"{prefix}-2*"))
    if not runs:
        raise FileNotFoundError(prefix)
    run = runs[-1]
    cfg = Config.load(run / "config.json")
    model = build_model(cfg)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    return model.to(device).eval(), cfg, run


def view_angle(stem):
    return int(stem.split("_")[1])


def _band(mask, k):
    pool = lambda t: F.max_pool2d(t, 2 * k + 1, stride=1, padding=k)
    return (pool(mask) - (1 - pool(1 - mask))) > 0


@torch.no_grad()
def per_sample_stats(model, ds, device, batch_size=16, threshold=0.5, bands=(1, 2, 4)):
    model.eval()
    rows = []
    for start in range(0, len(ds), batch_size):
        idx = list(range(start, min(start + batch_size, len(ds))))
        x = torch.stack([ds[i][0] for i in idx]).to(device)
        y = torch.stack([ds[i][1] for i in idx]).to(device)
        logits = model(x)
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none").flatten(1).mean(1)
        pred = (torch.sigmoid(logits) > threshold).float()
        err = pred != y
        inter = (pred * y).flatten(1).sum(1)
        psum = pred.flatten(1).sum(1)
        tsum = y.flatten(1).sum(1)
        dice = (2 * inter + EPS) / (psum + tsum + EPS)
        n_err = err.flatten(1).sum(1)
        in_band = {k: (err & _band(y, k)).flatten(1).sum(1) for k in bands}
        for j, i in enumerate(idx):
            row = {
                "index": i,
                "stem": ds.stems[i],
                "angle": view_angle(ds.stems[i]),
                "bce": bce[j].item(),
                "dice": dice[j].item(),
                "err_px": int(n_err[j].item()),
                "fp_px": int(((pred[j] == 1) & (y[j] == 0)).sum().item()),
                "fn_px": int(((pred[j] == 0) & (y[j] == 1)).sum().item()),
                "car_px": int(tsum[j].item()),
            }
            for k in bands:
                row[f"band{k}"] = int(in_band[k][j].item())
            rows.append(row)
    return rows


def worst(rows, n=5, key="bce"):
    reverse = key == "bce"
    return sorted(rows, key=lambda r: r[key], reverse=reverse)[:n]


def boundary_share(rows, k=2):
    total = sum(r["err_px"] for r in rows)
    return sum(r[f"band{k}"] for r in rows) / max(total, 1)


def error_split(rows):
    fp = sum(r["fp_px"] for r in rows)
    fn = sum(r["fn_px"] for r in rows)
    return fp / max(fp + fn, 1), fn / max(fp + fn, 1)


def dice_by_angle(rows):
    out = {}
    for r in rows:
        out.setdefault(r["angle"], []).append(r["dice"])
    return {a: float(np.mean(v)) for a, v in sorted(out.items())}


@torch.no_grad()
def show_worst(model, ds, rows, device, threshold=0.5):
    model.eval()
    n = len(rows)
    fig, ax = plt.subplots(4, n, figsize=(3.2 * n, 9))
    ax = np.array(ax).reshape(4, n)
    for c, r in enumerate(rows):
        x, y = ds[r["index"]]
        prob = torch.sigmoid(model(x.unsqueeze(0).to(device)))[0, 0].cpu()
        pred = (prob > threshold).float()
        ax[0, c].imshow(denormalize(x.unsqueeze(0))[0].permute(1, 2, 0))
        ax[0, c].set_title(f"{r['stem']}\nBCE {r['bce']:.4f}  Dice {r['dice']:.4f}", fontsize=9)
        ax[1, c].imshow(y[0], cmap="gray")
        ax[2, c].imshow(pred, cmap="gray")
        diff = np.zeros(pred.shape + (3,))
        diff[(pred == 1) & (y[0] == 0)] = [1, 0, 0]
        diff[(pred == 0) & (y[0] == 1)] = [0, 0.4, 1]
        ax[3, c].imshow(diff)
        for rr in range(4):
            ax[rr, c].axis("off")
    for rr, name in enumerate(["image", "ground truth", "prediction", "red = false pos, blue = false neg"]):
        ax[rr, 0].text(-0.02, 0.5, name, transform=ax[rr, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    plt.tight_layout()
    plt.show()


def plot_angles(by_angle):
    angles = list(by_angle)
    plt.figure(figsize=(8, 3.5))
    plt.bar(angles, [by_angle[a] for a in angles])
    lo = min(by_angle.values())
    plt.ylim(max(0.0, lo - 0.01), 1.0)
    plt.xticks(angles)
    plt.xlabel("view index (NN in id_NN)")
    plt.ylabel("mean Dice")
    plt.tight_layout()
    plt.show()


@torch.no_grad()
def fullres_dice(model, ds, device, indices=None, threshold=0.5):
    model.eval()
    indices = range(len(ds)) if indices is None else indices
    out = {}
    for i in indices:
        x, _ = ds[i]
        stem = ds.stems[i]
        mask = np.array(Image.open(ds.mask_dir / f"{stem}_mask.gif"))
        h, w = mask.shape
        prob = torch.sigmoid(model(x.unsqueeze(0).to(device)))
        prob = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu()
        pred = (prob > threshold).numpy()
        t = mask.astype(bool)
        inter = (pred & t).sum()
        out[stem] = float((2 * inter + EPS) / (pred.sum() + t.sum() + EPS))
    return out
