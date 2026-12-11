"""Nivel 0 (puro): contagens de vazamento entre treino, validacao e teste."""
import torch


def round_partitions(folds, test_folder):
    """Treino, validacao e teste de uma rodada (mesma regra do FoldDataModule)."""
    val_folder = (test_folder + 1) % folds["folder"].nunique()
    return {
        "treino": folds[~folds.folder.isin([test_folder, val_folder])],
        "validacao": folds[folds.folder == val_folder],
        "teste": folds[folds.folder == test_folder],
    }


def original_notebook_split(images, train_frac, val_frac, seed):
    """Refaz o random_split do notebook (ordem do ImageFolder: classe, nome do arquivo)."""
    ordered = images.assign(file=images["path"].str.rsplit("/", n=1).str[-1])
    ordered = ordered.sort_values(["label", "file"]).reset_index(drop=True)
    n_train, n_val = int(train_frac * len(ordered)), int(val_frac * len(ordered))
    perm = torch.randperm(len(ordered), generator=torch.Generator().manual_seed(seed)).tolist()
    return {
        "treino": ordered.iloc[perm[:n_train]],
        "validacao": ordered.iloc[perm[n_train:n_train + n_val]],
        "teste": ordered.iloc[perm[n_train + n_val:]],
    }


def leakage_row(parts):
    """Tamanhos, fotos originais em comum e arquivos identicos entre as particoes."""
    train, val, test = parts["treino"], parts["validacao"], parts["teste"]
    row = {}
    for name, part in parts.items():
        row[f"imagens_{name}"] = len(part)
        row[f"fotos_{name}"] = part["group_id"].nunique()
    for a, b, tag in ((train, val, "treino_validacao"), (train, test, "treino_teste"),
                      (val, test, "validacao_teste")):
        row[f"fotos_em_comum_{tag}"] = len(set(a.group_id) & set(b.group_id))
        row[f"arquivos_identicos_{tag}"] = len(set(a.md5) & set(b.md5))
    row["pct_teste_com_variante_no_treino"] = 100 * test.group_id.isin(set(train.group_id)).mean()
    return row
