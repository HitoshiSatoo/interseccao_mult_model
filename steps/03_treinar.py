"""Nivel 2: treina uma rede em uma rodada e salva as predicoes de validacao e teste."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpu import pick_free_gpu  # noqa: E402


def predict_table(trainer, model, loader, table, classes):
    """Predicoes do melhor checkpoint, uma linha por imagem."""
    import torch

    batches = trainer.predict(model, dataloaders=loader, ckpt_path="best")
    probs = torch.cat([p for p, _ in batches]).float().numpy()
    targets = torch.cat([y for _, y in batches]).numpy()
    out = table[["stem", "label", "group_id"]].reset_index(drop=True).copy()
    if [classes[t] for t in targets] != out["label"].tolist():
        raise RuntimeError("ordem das predicoes nao bate com a tabela")
    for i, name in enumerate(classes):
        out[f"prob_{name}"] = probs[:, i]
    out["pred"] = [classes[i] for i in probs.argmax(axis=1)]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--folder", type=int, required=True)
    parser.add_argument("--config", default="configs/train_v2.yaml")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = pick_free_gpu()
    os.environ["TORCH_HOME"] = str(ROOT / "data" / "torch_home")
    os.environ["TMPDIR"] = str(ROOT / "data" / "tmp")
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    print(f"[DEBUG] GPU {os.environ['CUDA_VISIBLE_DEVICES']}")

    import pandas as pd
    import pytorch_lightning as pl
    import yaml
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger

    from utils.datamodule import FoldDataModule
    from utils.model import CancerClassifier

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    if args.model not in cfg["models"]:
        raise ValueError(f"{args.model} nao esta em {cfg['models']}")
    data_cfg = yaml.safe_load((ROOT / cfg["data_config"]).read_text())
    data_cfg["cache_dir"] = str(ROOT / data_cfg["cache_dir"])
    split = yaml.safe_load((ROOT / cfg["split_config"]).read_text())
    folds = pd.read_csv(ROOT / split["output_csv"])

    run = f"{args.model}_folder{args.folder}"
    out_dir = ROOT / cfg["output_dir"]
    done = out_dir / "predicoes" / f"{run}_test.csv"
    if done.exists():
        print(f"[DEBUG] {run} ja concluido: {done}")
        return

    pl.seed_everything(cfg["seed"], workers=True)
    dm = FoldDataModule(folds, args.folder, data_cfg)
    print(f"[DEBUG] {run}: treino {len(dm.train_df)}, val {len(dm.val_df)}, teste {len(dm.test_df)}")
    model = CancerClassifier(args.model, len(dm.classes), cfg["lr"], cfg["pretrained"])

    checkpoint = ModelCheckpoint(
        dirpath=out_dir / "checkpoints" / run, filename="melhor",
        monitor=cfg["monitor"], mode="min", save_top_k=1, save_weights_only=True,
        enable_version_counter=False,
    )
    trainer = pl.Trainer(
        max_epochs=cfg["max_epochs"], accelerator="auto", devices=1, deterministic="warn",
        callbacks=[checkpoint], logger=CSVLogger(out_dir / "logs", name=run, version=0),
    )
    trainer.fit(model, datamodule=dm)
    print(f"[DEBUG] melhor {cfg['monitor']}={checkpoint.best_model_score:.6f}")

    done.parent.mkdir(parents=True, exist_ok=True)
    loaders = {"val": (dm.val_dataloader(), dm.val_df), "test": (dm.test_dataloader(), dm.test_df)}
    for stage, (loader, table) in loaders.items():
        preds = predict_table(trainer, model, loader, table, dm.classes)
        preds.to_csv(done.parent / f"{run}_{stage}.csv", index=False)
        errors = int((preds["pred"] != preds["label"]).sum())
        print(f"[DEBUG] {stage}: {errors} erros em {len(preds)}")


if __name__ == "__main__":
    main()
