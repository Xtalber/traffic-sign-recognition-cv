"""Data loader for Traffic Sign Recognition (Torchvision GTSRB)."""
from pathlib import Path
import numpy as np
import pandas as pd
from torchvision.datasets import GTSRB


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    base = Path(data_dir) if data_dir else Path("data/raw")
    base.mkdir(parents=True, exist_ok=True)
    ds = GTSRB(root=str(base), split="train", download=True)
    # Sample up to 3000 images across classes and resize to 16x16 grayscale features for fast reproducible training
    rng = np.random.default_rng(42)
    indices = rng.choice(len(ds), size=min(3000, len(ds)), replace=False)
    rows = []
    targets = []
    for idx in indices:
        img, label = ds[int(idx)]
        arr = np.asarray(img.convert("L").resize((16, 16)), dtype=np.float32).flatten() / 255.0
        rows.append(arr)
        targets.append(int(label))
    df = pd.DataFrame(rows, columns=[f"px_{i}" for i in range(256)])
    df["target"] = targets
    return df, "target"
