"""Nivel 2: procura a mesma foto em folders diferentes sem usar os grupos da anotacao."""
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
    parser.add_argument("--config", default="configs/audit_v1.yaml")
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

    from utils.image_cache import load_cache
    from utils.near_dup import count_inliers, embed, sift_features

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    split = yaml.safe_load((ROOT / cfg["split_config"]).read_text())
    data = yaml.safe_load((ROOT / cfg["data_config"]).read_text())
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])

    cache, index = load_cache(ROOT / data["cache_dir"])
    folds = pd.read_csv(ROOT / split["output_csv"]).merge(index, on="stem", validate="one_to_one")
    n = len(folds)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[DEBUG] {n} imagens, dispositivo {device}")
    emb = embed(cache[folds["cache_row"].to_numpy()], data["mean"], data["std"],
                cfg["batch_size"], device, cfg["pretrained"]).to(device)

    def top_k(queries, same_folder):
        """Vizinhos mais parecidos, no mesmo folder (sem a propria) ou nos outros."""
        folder = torch.tensor(folds["folder"].to_numpy(), device=device)
        pairs = []
        for start in range(0, len(queries), 1000):
            q = torch.tensor(queries[start:start + 1000], device=device)
            sim = emb[q] @ emb.T
            allowed = folder[None, :] == folder[q][:, None]
            if not same_folder:
                allowed = ~allowed
            allowed[torch.arange(len(q), device=device), q] = False
            best = sim.masked_fill(~allowed, -2).topk(cfg["top_k"], dim=1).indices.cpu()
            pairs += [(int(i), int(j)) for i, row in zip(q.cpu(), best) for j in row]
        return pairs

    with ThreadPoolExecutor(cfg["n_threads"]) as pool:
        feats = list(tqdm(pool.map(lambda p: sift_features(p, cfg["sift_side"], cfg["n_features"]),
                                   folds["path"]), total=n, desc="pontos SIFT"))

        def score(pairs, desc):
            def one(pair):
                i, j = pair
                return max(count_inliers(view, feats[j][0], cfg["ratio"], cfg["reproj_px"])
                           for view in feats[i])
            return np.array(list(tqdm(pool.map(one, pairs), total=len(pairs), desc=desc)))

        # 1) alarme falso: pares de classes diferentes
        labels = folds["label"].to_numpy()
        a, b = rng.integers(0, n, (2, 2 * cfg["n_calib"]))
        keep = labels[a] != labels[b]
        null = score(list(zip(a[keep][:cfg["n_calib"]], b[keep][:cfg["n_calib"]])), "calibracao")
        threshold = int(null.max()) + 1
        print(f"[DEBUG] limiar = {threshold} pontos (maximo em {len(null)} pares distintos + 1)")

        # 2) sensibilidade: variantes conhecidas, no mesmo folder
        sample = rng.choice(n, size=min(cfg["n_sens"], n), replace=False).tolist()
        pairs = top_k(sample, same_folder=True)
        found = score(pairs, "sensibilidade") >= threshold
        group = folds["group_id"].to_numpy()
        hit = {i for (i, j), ok in zip(pairs, found) if ok and group[i] == group[j]}
        sensitivity = len(hit) / len(sample)
        print(f"[DEBUG] sensibilidade: {100 * sensitivity:.1f}% das imagens acham uma variante")

        # 3) auditoria: vizinhos em outros folders
        pairs = top_k(list(range(n)), same_folder=False)
        inliers = score(pairs, "auditoria")

    left, right = map(np.array, zip(*pairs))
    result = pd.DataFrame({
        "imagem_a": folds["path"].to_numpy()[left], "imagem_b": folds["path"].to_numpy()[right],
        "folder_a": folds["folder"].to_numpy()[left], "folder_b": folds["folder"].to_numpy()[right],
        "grupo_a": group[left], "grupo_b": group[right], "pontos": inliers,
    })
    flagged = result[result.pontos >= threshold].sort_values("pontos", ascending=False)
    flagged.to_csv(out_dir / "pares_suspeitos.csv", index=False)
    affected = len(set(flagged.imagem_a))
    pd.DataFrame([{
        "limiar": threshold, "sensibilidade": sensitivity, "pares_testados": len(result),
        "pares_suspeitos": len(flagged), "imagens_afetadas": affected,
        "pares_de_grupos_suspeitos": len({tuple(sorted(p)) for p in
                                          zip(flagged.grupo_a, flagged.grupo_b)}),
    }]).to_csv(out_dir / "resumo.csv", index=False)
    print(f"[DEBUG] {len(flagged)} pares suspeitos em {len(result)}; {affected} imagens afetadas")

    shown = flagged.drop_duplicates(["grupo_a", "grupo_b"]).head(cfg["n_examples"])
    if len(shown) == 0:
        shown = result.nlargest(cfg["n_examples"], "pontos")
    fig, axes = plt.subplots(len(shown), 2, figsize=(7, 3.3 * len(shown)), squeeze=False)
    for row, item in zip(axes, shown.itertuples()):
        for ax, path, folder in ((row[0], item.imagem_a, item.folder_a),
                                 (row[1], item.imagem_b, item.folder_b)):
            ax.imshow(Image.open(path))
            ax.set_title(f"folder {folder + 1} | {item.pontos} pontos", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "pares_para_conferir.png", dpi=110)
    print(f"[DEBUG] salvo em {out_dir}")


if __name__ == "__main__":
    main()
