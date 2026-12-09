import time
import torch
from .engine import train_one_epoch, evaluate
from .optim import build_loss, build_optimizer, build_scheduler
from .augment import build_augment


def fit_cfg(model, train_loader, val_loader, cfg, device, ckpt_path=None, logger=None):
    criterion = build_loss(cfg.loss)
    optimizer = build_optimizer(model, cfg.optimizer, cfg.lr, cfg.weight_decay)
    steps = len(train_loader)
    scheduler = build_scheduler(optimizer, cfg.scheduler, cfg.epochs * steps, cfg.warmup_epochs * steps)
    augment = build_augment(cfg.aug)
    history = {"train": [], "val": []}
    best = 0.0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        lr_start = optimizer.param_groups[0]["lr"]
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device, scheduler=scheduler, grad_clip=cfg.grad_clip, augment=augment)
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
                "lr": lr_start,
                "train_loss": tr["loss"],
                "train_dice": tr["dice"],
                "val_loss": va["loss"],
                "val_dice": va["dice"],
                "val_iou": va["iou"],
                "seconds": round(seconds, 1),
            })
        print(epoch, round(tr["loss"], 4), round(tr["dice"], 4), round(va["loss"], 4), round(va["dice"], 4), f"{seconds:.0f}s")
    return history