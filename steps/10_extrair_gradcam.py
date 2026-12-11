"""Nivel 2: extrai os mapas Grad-CAM das quatro redes para validacao e teste de cada rodada."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpu import pick_free_gpu  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gradcam_v1.yaml")
    args = parser.parse_args()

    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = pick_free_gpu()
    except FileNotFoundError:
        print("[DEBUG] nvidia-smi ausente: usando CPU")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from tqdm.auto import tqdm

    from utils.datamodule import ImageTable
    from utils.gradcam import full_map, gradcam_batch
    from utils.image_cache import load_cache
    from utils.model import build_network

    def read(path):
        return yaml.safe_load((ROOT / path).read_text())

    cfg = read(args.config)
    train = read(cfg["train_config"])
    data = read(train["data_config"])
    split = read(train["split_config"])
    train_dir = ROOT / train["output_dir"]
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cache, index = load_cache(ROOT / data["cache_dir"])
    folds = pd.read_csv(ROOT / split["output_csv"]).merge(index, on="stem", validate="one_to_one")
    classes = sorted(folds["label"].unique())
    class_to_idx = {name: i for i, name in enumerate(classes)}
    models = train["models"]
    n_folds = split["n_folds"]

    for k in tqdm(range(n_folds), desc="rodadas"):
        target = out_dir / f"mapas_rodada{k}.npz"
        if target.exists():
            print(f"[DEBUG] rodada {k + 1} ja extraida: {target}")
            continue
        folder_of = {"test": k, "val": (k + 1) % n_folds}
        table = pd.concat([folds[folds.folder == folder_of[s]].assign(split=s)
                           for s in cfg["splits"]], ignore_index=True)
        images = ImageTable(table, cache, class_to_idx, data["mean"], data["std"])
        cams, probs = [], []
        for name in models:
            net = build_network(name, len(classes), pretrained=False)
            checkpoint = torch.load(train_dir / "checkpoints" / f"{name}_folder{k}" / "melhor.ckpt",
                                    map_location="cpu", weights_only=False)
            net.load_state_dict({key.removeprefix("model."): value
                                 for key, value in checkpoint["state_dict"].items()})
            net.eval().to(device)
            maps, outputs = [], []
            for start in tqdm(range(0, len(images), cfg["batch_size"]),
                              desc=f"{name} rodada {k + 1}", leave=False):
                batch = range(start, min(start + cfg["batch_size"], len(images)))
                x = torch.stack([images[i][0] for i in batch]).to(device)
                cam, prob = gradcam_batch(net, cfg["layers"][name], x)
                maps.append(cam)
                outputs.append(prob)
            cams.append(np.concatenate(maps))
            probs.append(np.concatenate(outputs))

            # conferencia: a rede carregada tem de repetir as predicoes do treino
            predicted = np.array(classes)[probs[-1].argmax(axis=1)]
            for s in cfg["splits"]:
                saved = pd.read_csv(train_dir / "predicoes" / f"{name}_folder{k}_{s}.csv")
                now = pd.Series(predicted[table.split == s], index=table.stem[table.split == s])
                mismatch = float((now.loc[saved.stem].to_numpy() != saved.pred.to_numpy()).mean())
                if mismatch > cfg["max_pred_mismatch"]:
                    raise RuntimeError(f"{name} rodada {k + 1} {s}: {100 * mismatch:.2f}% "
                                       "das predicoes diferem do treino")

        cams = np.stack(cams, axis=1).astype(np.float32)        # (N, redes, h, w)
        probs = np.stack(probs, axis=1).astype(np.float32)      # (N, redes, classes)
        partial = out_dir / f"mapas_rodada{k}.partial.npz"
        np.savez_compressed(partial, cams=cams, probs=probs, stem=table.stem.to_numpy(str),
                            label=table.label.to_numpy(str), split=table.split.to_numpy(str),
                            group_id=table.group_id.to_numpy(), models=np.array(models),
                            classes=np.array(classes))
        partial.replace(target)
        empty = (cams.reshape(len(cams), len(models), -1).max(axis=2) <= 0).sum(axis=0)
        print(f"[DEBUG] rodada {k + 1}: {len(table)} imagens; mapas todos zerados por rede: "
              + ", ".join(f"{m} {int(c)}" for m, c in zip(models, empty)))

    # figura de conferencia: primeira imagem de teste (ordem do nome) de cada classe
    # que as quatro redes acertam, na rodada 1
    saved = np.load(out_dir / "mapas_rodada0.npz")
    correct = (saved["probs"].argmax(axis=2) ==
               np.array([class_to_idx[c] for c in saved["label"]])[:, None]).all(axis=1)
    rows = []
    for name in classes:
        eligible = np.where(correct & (saved["split"] == "test") & (saved["label"] == name))[0]
        rows.append(min(eligible, key=lambda i: saved["stem"][i]))
    fig, axes = plt.subplots(len(rows), len(models) + 2,
                             figsize=(3 * (len(models) + 2), 3 * len(rows)), squeeze=False)
    cache_row = dict(zip(folds.stem, folds.cache_row))
    for line, i in zip(axes, rows):
        image = cache[cache_row[saved["stem"][i]]]
        maps = [full_map(saved["cams"][i, m], data["image_size"]) for m in range(len(models))]
        mask = np.prod([m > cfg["tau_check"] for m in maps], axis=0)
        panels = [("imagem: " + str(saved["label"][i]), None), *zip(models, maps),
                  ("intersecao", mask.astype(float))]
        for ax, (title, heat) in zip(line, panels):
            ax.imshow(image)
            if heat is not None:
                ax.imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "conferencia.png", dpi=130)
    print(f"[DEBUG] salvo em {out_dir}")


if __name__ == "__main__":
    main()
