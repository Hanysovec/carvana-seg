import torch
import time
import random
from .utils import seg_counts, dice_iou


def summarize(loss_sum, n, inter, pred_sum, target_sum, pixels):
    dice, iou = dice_iou(inter, pred_sum, target_sum)
    acc = 1 - (pred_sum + target_sum - 2 * inter) / pixels
    return {"loss": loss_sum / n, "dice": dice, "iou": iou, "acc": acc}


def train_one_epoch(model, loader, criterion, optimizer, device, scheduler=None, grad_clip=0.0, augment=None):
    model.train()
    loss_sum, n, pixels = 0.0, 0, 0
    inter = pred_sum = target_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if augment is not None:
            x, y = augment(x, y)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
        pixels += y.numel()
        i, p, t = seg_counts(logits.detach(), y)
        inter += i
        pred_sum += p
        target_sum += t
    return summarize(loss_sum, n, inter, pred_sum, target_sum, pixels)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, n, pixels = 0.0, 0, 0
    inter = pred_sum = target_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
        pixels += y.numel()
        i, p, t = seg_counts(logits, y)
        inter += i
        pred_sum += p
        target_sum += t
    return summarize(loss_sum, n, inter, pred_sum, target_sum, pixels)

def fit(model, train_loader, val_loader, epochs, device, lr=1e-3, ckpt_path=None, logger=None):
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train": [], "val": []}
    best = 0.0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va = evaluate(model, val_loader, criterion, device)
        history["train"].append(tr)
        history["val"].append(va)
        if ckpt_path is not None and va["dice"] > best:
            best = va["dice"]
            torch.save(model.state_dict(), ckpt_path)
        seconds = time.time() - t0
        if logger is not None:
            logger.log({
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": tr["loss"],
                "train_dice": tr["dice"],
                "val_loss": va["loss"],
                "val_dice": va["dice"],
                "val_iou": va["iou"],
                "seconds": round(seconds, 1),
            })
        print(epoch, round(tr["loss"], 4), round(tr["dice"], 4), round(va["loss"], 4), round(va["dice"], 4), f"{seconds:.0f}s")
    return history

@torch.no_grad()
def per_sample_dice(model, loader, device):
    model.eval()
    out = []
    for x, y in loader:
        p = (torch.sigmoid(model(x.to(device))) > 0.5).float().cpu()
        inter = (p * y).sum(dim=(1, 2, 3))
        denom = p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
        out.append((2 * inter + 1e-7) / (denom + 1e-7))
    return torch.cat(out)

@torch.no_grad()
def evaluate_perturbed(model, loader, device, perturb, seed=0):
    model.eval()
    random.seed(seed)
    torch.manual_seed(seed)
    inter = pred_sum = target_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x, y = perturb(x, y)
        logits = model(x)
        i, p, t = seg_counts(logits, y)
        inter += i
        pred_sum += p
        target_sum += t
    return dice_iou(inter, pred_sum, target_sum)