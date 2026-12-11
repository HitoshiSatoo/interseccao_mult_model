"""Nivel 1 (I/O): imagens redimensionadas em um unico arquivo (leitura unica do disco)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm


def build_cache(table, image_size, n_threads, cache_dir):
    """Grava images.npy (N, lado, lado, 3; uint8) e index.csv. Retorna a pasta."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = table["path"].tolist()
    partial = cache_dir / "images.partial.npy"
    array = np.lib.format.open_memmap(
        partial, mode="w+", dtype=np.uint8, shape=(len(paths), image_size, image_size, 3)
    )

    def load(i):
        with Image.open(paths[i]) as img:
            # mesma operacao do transforms.Resize do torchvision em imagem PIL
            resized = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
        array[i] = np.asarray(resized)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(tqdm(pool.map(load, range(len(paths))), total=len(paths), desc="cache"))
    array.flush()
    del array
    pd.DataFrame({"stem": table["stem"], "cache_row": range(len(paths))}).to_csv(
        cache_dir / "index.csv", index=False
    )
    partial.replace(cache_dir / "images.npy")
    return cache_dir


def load_cache(cache_dir):
    """Retorna (array de imagens em RAM, DataFrame stem -> cache_row)."""
    cache_dir = Path(cache_dir)
    return np.load(cache_dir / "images.npy"), pd.read_csv(cache_dir / "index.csv")
