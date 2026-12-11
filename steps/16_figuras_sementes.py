"""Nivel 2: figuras para o artigo mostrando como a regiao de consenso varia com a semente."""
import argparse
import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ORDER = ["lung_aca", "lung_scc", "lung_n"]
TEXT = {
    "en": {"classes": {"lung_aca": "Adenocarcinoma", "lung_scc": "Squamous cell\ncarcinoma",
                       "lung_n": "Normal tissue"},
           "image": "Image", "seed": "Seed {}", "agree": "Agreement\nbetween seeds",
           "count": ["1 seed", "2 seeds", "3 seeds"], "iou": "mean IoU {:.2f}",
           "none": "no region", "single": "region (seed columns)", "x": "IoU of the shared region between two seeds",
           "y": "Images (%)", "status": ["in both seeds", "in only one", "in neither"],
           "ylabel2": "Image and seed-pair combinations (%)"},
    "pt": {"classes": {"lung_aca": "Adenocarcinoma", "lung_scc": "Carcinoma\nescamoso",
                       "lung_n": "Tecido normal"},
           "image": "Imagem", "seed": "Semente {}", "agree": "Concordância\nentre sementes",
           "count": ["1 semente", "2 sementes", "3 sementes"], "iou": "IoU média {:.2f}",
           "none": "sem região", "single": "região (colunas das sementes)", "x": "IoU da região comum entre duas sementes",
           "y": "Imagens (%)", "status": ["nas duas sementes", "em só uma", "em nenhuma"],
           "ylabel2": "Combinações de imagem e par de sementes (%)"},
}
SEED_COUNT_COLORS = ["#ffd92f", "#ff7f00", "#d7191c"]


# ---------- Nivel 0 (puro) ----------
def median_examples(per_image):
    """Por classe, a imagem cuja IoU media entre os pares e a mediana (empate: nome)."""
    mean = per_image.groupby(["label", "stem"], as_index=False).iou_consenso.mean()
    mean = mean.dropna(subset=["iou_consenso"])
    chosen = {}
    for label, one in mean.groupby("label"):
        ranked = one.sort_values(["iou_consenso", "stem"]).reset_index(drop=True)
        row = ranked.iloc[len(ranked) // 2]
        chosen[label] = (row.stem, float(row.iou_consenso))
    return chosen


def overlay(image, mask, color, alpha):
    """Pinta os pixels de `mask` com `color` sobre a imagem (uint8)."""
    out = image.astype(float)
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color)
    return out.astype(np.uint8)


# ---------- Nivel 1 (I/O) ----------
def read(path):
    return yaml.safe_load((ROOT / path).read_text())


def load_step15():
    spec = importlib.util.spec_from_file_location("passo15", ROOT / "steps" / "15_regioes_por_semente.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_png(fig, path, dpi):
    """PNG sem canal alfa, para o Overleaf compilar mais rapido."""
    from PIL import Image
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    Image.open(path).convert("RGB").save(path)


# ---------- Nivel 2 ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/figuras_sementes_v1.yaml")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    from utils.gradcam import full_map
    from utils.image_cache import load_cache

    cfg = read(args.config)
    regions = read(cfg["regions_config"])
    seeds_cfg = read(regions["seeds_config"])
    cam_base = read(regions["base_gradcam_config"])
    over_base = read(regions["base_overlap_config"])
    train = read(cam_base["train_config"])
    data_cfg = read(train["data_config"])
    n_folds = read(train["split_config"])["n_folds"]
    tau, size = over_base["tau_main"], data_cfg["image_size"]
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)

    step15 = load_step15()
    seeds = [train["seed"], *seeds_cfg["extra_seeds"]]
    dirs = {train["seed"]: cam_base["output_dir"],
            **{s: f"{regions['output_dir']}/seed{s}/gradcam" for s in seeds_cfg["extra_seeds"]}}
    maps = {s: step15.load_test_maps(dirs[s], n_folds) for s in tqdm(seeds, desc="mapas")}
    table = maps[seeds[0]][0]
    row_in_table = {stem: i for i, stem in enumerate(table.stem)}

    per_image = pd.read_csv(ROOT / regions["output_dir"] / "comparacao_por_imagem.csv")
    chosen = median_examples(per_image)
    cache, index = load_cache(ROOT / data_cfg["cache_dir"])
    cache_row = dict(zip(index.stem, index.cache_row))

    examples = []
    for label in ORDER:
        stem, value = chosen[label]
        i = row_in_table[stem]
        regions_by_seed = [np.logical_and.reduce([full_map(raw, size) > tau for raw in maps[s][1][i]])
                           for s in seeds]
        examples.append((label, stem, value, cache[cache_row[stem]], regions_by_seed))
        print(f"[DEBUG] {label}: {stem} IoU media {value:.3f}; area por semente (%): "
              + ", ".join(f"{100 * r.mean():.1f}" for r in regions_by_seed))
    pd.DataFrame([dict(label=l, stem=s, iou_media=v, **{f"area_semente{k}": r.mean() for k, r in zip(seeds, regs)})
                  for l, s, v, _, regs in examples]).to_csv(out / "exemplos_escolhidos.csv", index=False)

    colors = [tuple(255 * c for c in to_rgb(h)) for h in SEED_COUNT_COLORS]
    single = (0, 255, 255)
    files = []
    for lang, text in tqdm(TEXT.items(), desc="figuras"):
        def dec(value, lang=lang):
            return value.replace(".", ",") if lang == "pt" else value

        # ---- figura 1: exemplos (imagem, uma coluna por semente, sobreposicao)
        titles = [text["image"], *[text["seed"].format(s) for s in seeds], text["agree"]]
        fig, axes = plt.subplots(len(examples), len(titles), figsize=(2.3 * len(titles), 2.35 * len(examples)))
        for line, (label, stem, value, image, regs) in zip(axes, examples):
            line[0].imshow(image)
            for ax, region in zip(line[1:-1], regs):
                ax.imshow(overlay(image, region, single, cfg["overlay_alpha"]))
                if not region.any():
                    ax.text(0.5, 0.04, text["none"], transform=ax.transAxes, ha="center", va="bottom",
                            fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
            votes = np.sum(regs, axis=0)
            agreement = image
            for n, color in enumerate(colors, start=1):
                agreement = overlay(agreement, votes == n, color, cfg["agreement_alpha"])
            line[-1].imshow(agreement)
            for ax in line:
                ax.set_xticks([])
                ax.set_yticks([])
            line[0].set_ylabel(f"{text['classes'][label]}\n{dec(text['iou'].format(value))}", fontsize=10)
        for ax, title in zip(axes[0], titles):
            ax.set_title(title, fontsize=10)
        keys = [Patch(color=[c / 255 for c in single], alpha=cfg["overlay_alpha"], label=text["single"]),
                *[Patch(color=c, label=l) for c, l in zip(SEED_COUNT_COLORS, text["count"])]]
        fig.legend(handles=keys, loc="lower right", ncol=len(keys), frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        path = out / f"sementes_exemplos_{lang}.png"
        save_png(fig, path, cfg["dpi"])
        plt.close(fig)
        files.append(path)

        # ---- figura 2: todas as imagens
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
        edges = np.linspace(0, 1, cfg["hist_bins"] + 1)
        for label in ORDER:
            values = per_image[per_image.label == label].iou_consenso.dropna()
            share = 100 * np.histogram(values, bins=edges)[0] / len(values)
            left.step(edges, np.append(share, share[-1]), where="post",
                      label=text["classes"][label].replace("\n", " "))
        left.set_xlabel(text["x"])
        left.set_ylabel(text["y"])
        left.set_xlim(0, 1)
        left.xaxis.set_major_formatter(lambda v, _: dec(f"{v:.1f}"))
        left.legend(frameon=False, fontsize=8)
        names = [text["classes"][label] for label in ORDER]
        bottom = np.zeros(len(ORDER))
        for column, name, color in zip(["presente_nas_duas", "vazia_em_uma_so", "vazia_nas_duas"],
                                       text["status"], ["#2c7bb6", "#fdae61", "#d9d9d9"]):
            share = np.array([100 * per_image[per_image.label == label][column].mean() for label in ORDER])
            right.bar(names, share, bottom=bottom, color=color, label=name)
            for x, (low, height) in enumerate(zip(bottom, share)):
                if height >= 4:
                    right.text(x, low + height / 2, f"{height:.0f}", ha="center", va="center", fontsize=8)
            bottom += share
        right.set_ylabel(text["ylabel2"], fontsize=8)
        right.set_ylim(0, 100)
        right.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False, fontsize=8)
        right.tick_params(axis="x", labelsize=8)
        fig.tight_layout()
        path = out / f"sementes_todas_{lang}.png"
        save_png(fig, path, cfg["dpi"])
        plt.close(fig)
        files.append(path)

    archive = out / "figuras_sementes.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for path in [*files, out / "exemplos_escolhidos.csv"]:
            bundle.write(path, path.name)
    print(f"[DEBUG] enviar este arquivo: {archive}")


if __name__ == "__main__":
    main()
