import torch
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F
from PIL import Image
from .dataset import MEAN, STD
import random


def denormalize(x):
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def show_batch(x, y, n=8):
    x = denormalize(x[:n])
    fig, ax = plt.subplots(2, n, figsize=(2.5 * n, 5))
    for i in range(n):
        ax[0, i].imshow(x[i].permute(1, 2, 0))
        ax[1, i].imshow(y[i, 0], cmap="gray")
        ax[0, i].axis("off")
        ax[1, i].axis("off")
    plt.show()

def seg_counts(logits, target, threshold=0.5):
    pred = (torch.sigmoid(logits) > threshold).float()
    inter = (pred * target).sum().item()
    return inter, pred.sum().item(), target.sum().item()


def dice_iou(inter, pred_sum, target_sum, eps=1e-7):
    dice = (2 * inter + eps) / (pred_sum + target_sum + eps)
    iou = (inter + eps) / (pred_sum + target_sum - inter + eps)
    return dice, iou

def show_predictions(x, y, pred, n=4):
    x = denormalize(x[:n])
    fig, ax = plt.subplots(4, n, figsize=(3 * n, 9))
    for i in range(n):
        ax[0, i].imshow(x[i].permute(1, 2, 0))
        ax[1, i].imshow(y[i, 0], cmap="gray")
        ax[2, i].imshow(pred[i, 0], cmap="gray")
        ax[3, i].imshow((pred[i, 0] != y[i, 0]).float(), cmap="Reds")
        for r in range(4):
            ax[r, i].axis("off")
    plt.show()

def plot_history(history):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for key, a in zip(("loss", "dice"), ax):
        a.plot([m[key] for m in history["train"]], label="train")
        a.plot([m[key] for m in history["val"]], label="val")
        a.set_title(key)
        a.legend()
    plt.show()

@torch.no_grad()
def show_cutouts(model, ds, indices, img_dir, device, threshold=0.5):
    model.eval()
    n = len(indices)
    fig, ax = plt.subplots(2, n, figsize=(4 * n, 6))
    for k, i in enumerate(indices):
        x, _ = ds[i]
        prob = torch.sigmoid(model(x.unsqueeze(0).to(device)))
        img = Image.open(img_dir / f"{ds.stems[i]}.jpg").convert("RGB")
        prob = F.interpolate(prob, size=(img.height, img.width), mode="bilinear", align_corners=False)
        mask = (prob[0, 0] > threshold).cpu().numpy()
        arr = np.array(img)
        out = np.full_like(arr, [0, 255, 0], dtype=np.uint8)
        out[mask] = arr[mask]
        ax[0, k].imshow(arr)
        ax[1, k].imshow(out)
        ax[0, k].axis("off")
        ax[1, k].axis("off")
    plt.show()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def show_overlay(x, y, n=8):
    x = denormalize(x[:n])
    fig, ax = plt.subplots(1, n, figsize=(3 * n, 2.5))
    for i in range(n):
        ax[i].imshow(x[i].permute(1, 2, 0))
        ax[i].imshow(y[i, 0], alpha=0.4, cmap="Reds")
        ax[i].axis("off")
    plt.show()