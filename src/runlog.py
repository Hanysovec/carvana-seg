import csv
import json
import platform
import subprocess
import time
from pathlib import Path
import torch


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


class RunLogger:
    def __init__(self, root, cfg):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = Path(root) / f"{cfg.name}-{stamp}"
        self.dir.mkdir(parents=True)
        cfg.save(self.dir / "config.json")
        root = _git("rev-parse", "--show-toplevel")
        dirty = bool(_git("-C", root, "status", "--porcelain", "--", "src")) if root else None
        env = {
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "git_commit": _git("rev-parse", "--short", "HEAD"),
            "git_dirty": dirty,
        }
        (self.dir / "env.json").write_text(json.dumps(env, indent=2))
        self.csv_path = self.dir / "metrics.csv"
        self.fields = None

    def log(self, row):
        if self.fields is None:
            self.fields = list(row.keys())
            with open(self.csv_path, "w", newline="") as f:
                csv.DictWriter(f, self.fields).writeheader()
        with open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, self.fields).writerow(row)