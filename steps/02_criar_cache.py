"""Nivel 2: redimensiona todas as imagens uma unica vez."""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.image_cache import build_cache, load_cache  # noqa: E402


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "data_v2.yaml").read_text())
    split = yaml.safe_load((ROOT / "configs" / "split_v1.yaml").read_text())
    folds = pd.read_csv(ROOT / split["output_csv"])
    print(f"[DEBUG] {len(folds)} imagens, lado {cfg['image_size']}")
    build_cache(folds, cfg["image_size"], cfg["n_threads"], ROOT / cfg["cache_dir"])
    images, index = load_cache(ROOT / cfg["cache_dir"])
    print(f"[DEBUG] cache {images.shape}, {images.nbytes / 1e9:.2f} GB, indice {len(index)}")


if __name__ == "__main__":
    main()
