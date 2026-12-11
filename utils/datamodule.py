"""Nivel 1 (I/O): Dataset e DataModule sobre o cache em RAM (sem /dev/shm)."""
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from utils.image_cache import load_cache


class ImageTable(Dataset):
    def __init__(self, table, images, class_to_idx, mean, std):
        self.rows = table["cache_row"].tolist()
        self.targets = [class_to_idx[name] for name in table["label"]]
        self.images = images
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[self.rows[i]].copy()).permute(2, 0, 1)
        x = (x.float().div(255) - self.mean) / self.std
        return x, torch.tensor(self.targets[i])


class FoldDataModule(pl.LightningDataModule):
    """Rodada k: teste = folder k, validacao = folder seguinte, treino = demais."""

    def __init__(self, folds, test_folder, cfg):
        super().__init__()
        self.images, index = load_cache(cfg["cache_dir"])
        folds = folds.merge(index, on="stem", how="left", validate="one_to_one")
        if folds["cache_row"].isna().any():
            raise ValueError("cache incompleto: recrie com steps/02_criar_cache.py")
        folds["cache_row"] = folds["cache_row"].astype(int)
        if self.images.shape[1] != cfg["image_size"]:
            raise ValueError("cache criado com outro image_size")

        n_folds = folds["folder"].nunique()
        val_folder = (test_folder + 1) % n_folds
        self.test_df = folds[folds.folder == test_folder].reset_index(drop=True)
        self.val_df = folds[folds.folder == val_folder].reset_index(drop=True)
        self.train_df = folds[~folds.folder.isin([test_folder, val_folder])].reset_index(drop=True)
        self.classes = sorted(folds["label"].unique())
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.cfg = cfg

    def _loader(self, table, shuffle):
        dataset = ImageTable(
            table, self.images, self.class_to_idx, self.cfg["mean"], self.cfg["std"]
        )
        return DataLoader(
            dataset,
            batch_size=self.cfg["batch_size"],
            shuffle=shuffle,
            num_workers=0,  # /dev/shm sem escrita nesta maquina
        )

    def train_dataloader(self):
        return self._loader(self.train_df, True)

    def val_dataloader(self):
        return self._loader(self.val_df, False)

    def test_dataloader(self):
        return self._loader(self.test_df, False)
