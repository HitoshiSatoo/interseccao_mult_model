"""Nivel 2: une grupos que mostram o mesmo campo de tecido e refaz os folders."""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpu import pick_free_gpu  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/merge_v1.yaml")
    args = parser.parse_args()

    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = pick_free_gpu()
    except FileNotFoundError:
        print("[DEBUG] nvidia-smi ausente: usando CPU")
    os.environ["TORCH_HOME"] = str(ROOT / "data" / "torch_home")

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from PIL import Image
    from tqdm.auto import tqdm

    from utils.folds import assign_folds
    from utils.image_cache import load_cache
    from utils.merge_groups import merge_groups
    from utils.near_dup import count_inliers, embed, sift_features

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)

    def read(path):
        return yaml.safe_load((ROOT / path).read_text())

    cfg = read(args.config)
    audit = read(cfg["audit_config"])
    split_in, split_out = read(cfg["input_split_config"]), read(cfg["output_split_config"])
    data = read(audit["data_config"])
    audit_dir = ROOT / audit["output_dir"]
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    threshold = int(pd.read_csv(audit_dir / "resumo.csv")["limiar"].iloc[0])

    cache, index = load_cache(ROOT / data["cache_dir"])
    table = pd.read_csv(ROOT / split_in["output_csv"]).merge(index, on="stem", validate="one_to_one")
    n = len(table)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[DEBUG] {n} imagens, {table.group_id.nunique()} grupos, limiar {threshold}, {device}")
    emb = embed(cache[table["cache_row"].to_numpy()], data["mean"], data["std"],
                audit["batch_size"], device, audit["pretrained"]).to(device)

    # candidatos: vizinhos mais parecidos que a anotacao diz serem de OUTRA foto
    group = torch.tensor(table["group_id"].to_numpy(), device=device)
    pairs = set()
    for start in range(0, n, 1000):
        sim = emb[start:start + 1000] @ emb.T
        sim = sim.masked_fill(group[None, :] == group[start:start + 1000][:, None], -2)
        best = sim.topk(cfg["top_k"], dim=1).indices.cpu().tolist()
        pairs.update(tuple(sorted((start + i, j))) for i, row in enumerate(best) for j in row)
    pairs = sorted(pairs)

    with ThreadPoolExecutor(audit["n_threads"]) as pool:
        feats = list(tqdm(pool.map(lambda p: sift_features(p, audit["sift_side"],
                                                           audit["n_features"]), table["path"]),
                          total=n, desc="pontos SIFT"))

        def one(pair):
            i, j = pair
            return max(count_inliers(view, feats[j][0], audit["ratio"], audit["reproj_px"])
                       for view in feats[i])

        inliers = list(tqdm(pool.map(one, pairs), total=len(pairs), desc="conferindo pares"))

    left, right = map(np.array, zip(*pairs))
    columns = {name: table[name].to_numpy() for name in ("path", "label", "group_id")}
    found = pd.DataFrame({
        "imagem_a": columns["path"][left], "imagem_b": columns["path"][right],
        "classe_a": columns["label"][left], "classe_b": columns["label"][right],
        "grupo_a": columns["group_id"][left], "grupo_b": columns["group_id"][right],
        "pontos": inliers,
    })
    found = found[found.pontos >= threshold]

    previous = pd.read_csv(audit_dir / "pares_suspeitos.csv")
    label_of = table.groupby("group_id")["label"].first()
    previous["classe_a"] = previous.grupo_a.map(label_of)
    previous["classe_b"] = previous.grupo_b.map(label_of)
    found = pd.concat([found, previous[found.columns]], ignore_index=True)

    mixed = found[found.classe_a != found.classe_b]
    mixed.to_csv(out_dir / "pares_classes_diferentes.csv", index=False)
    same = found[found.classe_a == found.classe_b].sort_values("pontos")
    same.to_csv(out_dir / "pares_unidos.csv", index=False)

    mapping = merge_groups(table.group_id.unique().tolist(), zip(same.grupo_a, same.grupo_b))
    table["group_id_anotacao"] = table["group_id"]
    table["group_id"] = table["group_id"].map(mapping)
    sizes = table.groupby("group_id")["group_id_anotacao"].agg(["size", "nunique"])
    print(f"[DEBUG] grupos: {table.group_id_anotacao.nunique()} -> {table.group_id.nunique()}")
    print(f"[DEBUG] grupos unidos: {int((sizes['nunique'] > 1).sum())}; maior grupo: "
          f"{int(sizes['size'].max())} imagens ({int(sizes['nunique'].max())} grupos no maximo)")
    print(f"[DEBUG] pares entre classes diferentes (nao unidos): {len(mixed)}")
    print("[DEBUG] grupos por classe:\n" + table.groupby("label").group_id.nunique().to_string())

    folds = assign_folds(table.drop(columns=["folder", "cache_row"]),
                         split_out["n_folds"], split_out["seed"])
    if (folds.groupby("group_id").folder.nunique() > 1).any() or (folds.folder < 0).any():
        raise RuntimeError("divisao invalida")
    folds.to_csv(ROOT / split_out["output_csv"], index=False)
    print("[DEBUG] imagens por folder e classe:\n"
          + folds.groupby(["folder", "label"]).size().unstack().to_string())

    shown = same.drop_duplicates(["grupo_a", "grupo_b"]).head(cfg["n_examples"])
    if len(shown):
        fig, axes = plt.subplots(len(shown), 2, figsize=(7, 3.3 * len(shown)), squeeze=False)
        for row, item in zip(axes, shown.itertuples()):
            for ax, path, grp in ((row[0], item.imagem_a, item.grupo_a),
                                  (row[1], item.imagem_b, item.grupo_b)):
                ax.imshow(Image.open(path))
                ax.set_title(f"grupo {grp} | {item.pontos} pontos", fontsize=9)
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "pares_mais_fracos.png", dpi=110)
    print(f"[DEBUG] salvo em {ROOT / split_out['output_csv']} e {out_dir}")


if __name__ == "__main__":
    main()
