import json
import random
from pathlib import Path


def list_stems(img_dir):
    return sorted(p.stem for p in Path(img_dir).glob("*.jpg"))


def car_id(stem):
    return stem.split("_")[0]


def split_cars(stems, val_frac=0.15, test_frac=0.15, seed=2026):
    ids = sorted({car_id(s) for s in stems})
    random.Random(seed).shuffle(ids)
    n_test = round(test_frac * len(ids))
    n_val = round(val_frac * len(ids))
    return {
        "test": sorted(ids[:n_test]),
        "val": sorted(ids[n_test:n_test + n_val]),
        "train": sorted(ids[n_test + n_val:]),
    }


def stems_for(stems, ids):
    ids = set(ids)
    return [s for s in stems if car_id(s) in ids]


def save_split(split, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(split, indent=1))


def load_split(path):
    return json.loads(Path(path).read_text())