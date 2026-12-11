"""Nivel 1 (I/O): associa cada imagem do LC25000 ao grupo da imagem original."""
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def load_images_with_groups(images_root, groups_csv, tissue="lung"):
    """Retorna um DataFrame: path, stem, label, group_id (uma linha por imagem).

    Falha se faltar imagem, sobrar imagem sem grupo ou houver nome repetido.
    """
    groups = pd.read_csv(groups_csv)
    groups = groups.loc[groups["tissue"] == tissue, ["stem", "label", "group_id"]]
    expected = set(groups["stem"])

    files = [
        {"path": str(p), "stem": p.stem}
        for p in tqdm(Path(images_root).rglob("*"), desc="lendo imagens")
        if p.suffix.lower() in IMAGE_SUFFIXES and p.stem in expected
    ]
    images = pd.DataFrame(files, columns=["path", "stem"])

    repeated = int(images["stem"].duplicated().sum())
    missing = len(expected - set(images["stem"]))
    if repeated or missing:
        raise ValueError(
            f"{missing} imagens do CSV nao encontradas; {repeated} nomes repetidos em {images_root}"
        )
    return images.merge(groups, on="stem", how="left", validate="one_to_one")
