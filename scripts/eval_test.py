import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import load_run, per_sample_stats, worst, boundary_share, error_split, dice_by_angle, show_worst, plot_angles, fullres_dice
from src.data import list_stems, load_split, stems_for
from src.dataset import CarvanaDataset

PREFIXES = ["baseline", "a1-geo", "b1-boundary"]
FINAL = "b1-boundary"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
data = ROOT / "data"
stems = list_stems(data / "train")
split = load_split(ROOT / "splits" / "split_v1.json")
test_stems = stems_for(stems, split["test"])
print("test images:", len(test_stems), "cars:", len(split["test"]))

out_dir = ROOT / "slides_figures"
out_dir.mkdir(exist_ok=True)
summary = {}

for prefix in PREFIXES:
    model, cfg, run = load_run(prefix, ROOT / "runs", device)
    ds = CarvanaDataset(data, test_stems, size=cfg.size)
    rows = per_sample_stats(model, ds, device)
    tp = sum(r["car_px"] - r["fn_px"] for r in rows)
    pred_px = sum(r["car_px"] - r["fn_px"] + r["fp_px"] for r in rows)
    car_px = sum(r["car_px"] for r in rows)
    dice = 2 * tp / (pred_px + car_px)
    iou = tp / (pred_px + car_px - tp)
    summary[prefix] = {"run": run.name, "dice": dice, "iou": iou, "mean_sample_dice": sum(r["dice"] for r in rows) / len(rows)}
    print(prefix, run.name, f"Dice {dice:.5f}  IoU {iou:.5f}  mean-per-image Dice {summary[prefix]['mean_sample_dice']:.5f}")
    if prefix == FINAL:
        w = worst(rows, n=5, key="bce")
        print("worst5:", [(r["stem"], round(r["bce"], 4), round(r["dice"], 4)) for r in w])
        shares = {k: boundary_share(rows, k) for k in (1, 2, 4)}
        fp, fn = error_split(rows)
        by_angle = dice_by_angle(rows)
        print("boundary share:", {k: round(v, 4) for k, v in shares.items()})
        print("FP/FN:", round(fp, 3), round(fn, 3))
        print("by angle:", {a: round(v, 5) for a, v in by_angle.items()})
        full = fullres_dice(model, ds, device)
        print("full-res mean Dice:", sum(full.values()) / len(full))
        show_worst(model, ds, w, device)
        plt.gcf().savefig(out_dir / "test_worst5.png", dpi=150)
        plt.close("all")
        plot_angles(by_angle)
        plt.gcf().savefig(out_dir / "test_angles.png", dpi=150)
        plt.close("all")
        summary["final_analysis"] = {"shares": shares, "fp": fp, "fn": fn, "by_angle": by_angle, "fullres": sum(full.values()) / len(full), "worst5": [(r["stem"], r["bce"], r["dice"]) for r in w]}

(ROOT / "runs" / "test_eval.json").write_text(json.dumps(summary, indent=2))
print("saved runs/test_eval.json")
