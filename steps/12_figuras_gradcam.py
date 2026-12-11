"""Nivel 2: figuras 2D, relevos 3D e histogramas de uma imagem por classe."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SHORT = {"lung_aca": "ACA", "lung_scc": "SCC", "lung_n": "N"}
PRETTY = {"resnet18": "ResNet18", "vgg16": "VGG16", "densenet121": "DenseNet121",
          "efficientnet_b0": "EfficientNet-B0"}
TEXT = {
    "en": {"original": "Original image", "shared": "Shared region: {:.1f}% of the image",
           "none": "Shared region: none", "x": "Activation", "y": "Pixels (%)",
           "inter": "Shared region", "bars": ["outside", "inside"]},
    "pt": {"original": "Imagem original", "shared": "Região comum: {:.1f}% da imagem",
           "none": "Região comum: nenhuma", "x": "Ativação", "y": "Pixels (%)",
           "inter": "Região comum", "bars": ["fora", "dentro"]},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/figures_cam_v1.yaml")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import yaml
    from tqdm.auto import tqdm

    from utils.figures_cam import heat_overlay, median_image, region_overlay
    from utils.gradcam import full_map
    from utils.image_cache import load_cache

    def read(path):
        return yaml.safe_load((ROOT / path).read_text())

    cfg = read(args.config)
    overlap = read(cfg["overlap_config"])
    cam_cfg = read(overlap["gradcam_config"])
    data = read(read(cam_cfg["train_config"])["data_config"])
    tau, size, dpi = overlap["tau_main"], data["image_size"], cfg["dpi"]
    fig_dir = ROOT / overlap["latex_dir"] / cfg["figures_subdir"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    cache, index = load_cache(ROOT / data["cache_dir"])
    cache_row = dict(zip(index.stem, index.cache_row))
    per_image = pd.read_csv(ROOT / overlap["output_dir"] / "por_imagem.csv")

    chosen = []
    for label, short in tqdm(SHORT.items(), desc="classes"):
        row = median_image(per_image, label)
        saved = np.load(ROOT / cam_cfg["output_dir"] / f"mapas_rodada{int(row['round'])}.npz")
        i = int(np.flatnonzero((saved["stem"] == row.stem) & (saved["split"] == overlap["split"]))[0])
        models = [str(m) for m in saved["models"]]
        maps = {m: full_map(saved["cams"][i, j], size) for j, m in enumerate(models)}
        mask = np.logical_and.reduce([h > tau for h in maps.values()])
        if not np.isclose(mask.mean(), row.inter_area):
            raise RuntimeError(f"{row.stem}: area recalculada difere de por_imagem.csv")
        image = np.asarray(cache[cache_row[row.stem]])
        chosen.append(dict(stem=row.stem, label=label, round=int(row["round"]) + 1,
                           shared_area_percent=100 * mask.mean(),
                           class_median_percent=100 * per_image[(per_image.label == label)
                                                                & per_image.all_correct].inter_area.median()))
        plt.imsave(fig_dir / f"original_{short}.png", image)

        # ---- relevos 3D (sem texto: servem para os dois idiomas)
        x, y = np.meshgrid(np.arange(size), np.arange(size))
        for name, heat in [*maps.items(), ("intersecao", mask.astype(float))]:
            fig = plt.figure(figsize=(4, 4))
            ax = fig.add_subplot(111, projection="3d")
            ax.plot_surface(x, y, heat, cmap="jet", vmin=0, vmax=1, linewidth=0,
                            rcount=size, ccount=size)
            ax.set_zlim(0, 1)
            ax.invert_yaxis()   # linha 0 da imagem ao fundo: relevo na mesma orientacao da imagem
            ax.view_init(elev=cfg["view_elev"], azim=cfg["view_azim"])
            ax.tick_params(labelsize=7)
            fig.savefig(fig_dir / f"relevo_{short}_{name}.png", dpi=dpi)
            plt.close(fig)

        for lang, text in TEXT.items():
            # ---- sobreposicoes 2D
            fig, axes = plt.subplots(2, 3, figsize=(9, 6.2))
            title = (text["shared"].format(100 * mask.mean()) if mask.any() else text["none"])
            if lang == "pt":
                title = title.replace(".", ",")
            panels = [(text["original"], image)]
            panels += [(PRETTY[m], heat_overlay(image, h, cfg["image_weight"])) for m, h in maps.items()]
            panels += [(title, region_overlay(image, mask, cfg["image_weight"]))]
            for ax, (name, picture) in zip(axes.flat, panels):
                ax.imshow(picture)
                ax.set_title(name, fontsize=10)
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(fig_dir / f"gradcam_{short}_{lang}.png", dpi=dpi)
            plt.close(fig)

            # ---- histogramas
            fig, grid = plt.subplots(2, 3, figsize=(9, 5.2))
            axes = grid.flat
            for ax, (name, heat) in zip(axes, maps.items()):
                ax.hist(heat.ravel(), bins=cfg["hist_bins"], range=(0, 1),
                        weights=np.full(heat.size, 100 / heat.size))
                ax.axvline(tau, color="gray", linestyle="--", linewidth=1)
                ax.set_title(PRETTY[name], fontsize=10)
                ax.set_xlabel(text["x"])
            axes[0].set_ylabel(text["y"])
            axes[3].set_ylabel(text["y"])
            axes[len(maps)].bar(text["bars"], [100 * (1 - mask.mean()), 100 * mask.mean()], color="tab:green")
            axes[len(maps)].set_title(text["inter"], fontsize=10)
            axes[len(maps)].set_ylim(0, 100)
            for unused in grid.flat[len(maps) + 1:]:
                unused.axis("off")
            fig.tight_layout()
            fig.savefig(fig_dir / f"histograma_{short}_{lang}.png", dpi=dpi)
            plt.close(fig)

    chosen = pd.DataFrame(chosen)
    chosen.to_csv(ROOT / overlap["output_dir"] / "imagens_das_figuras.csv", index=False)
    print("[DEBUG] imagens escolhidas:")
    print(chosen.round(2).to_string(index=False))
    print(f"[DEBUG] figuras em {fig_dir}")


if __name__ == "__main__":
    main()
