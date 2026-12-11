"""Nivel 0 (puro): divisao em folders sem separar variantes da mesma imagem."""
from sklearn.model_selection import StratifiedGroupKFold


def assign_folds(images, n_folds, seed):
    """Retorna uma copia de `images` com a coluna `folder` (0 a n_folds - 1)."""
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = images.sort_values("stem").reset_index(drop=True)
    out["folder"] = -1
    for folder, (_, idx) in enumerate(splitter.split(out, out["label"], out["group_id"])):
        out.loc[idx, "folder"] = folder
    return out
