"""Nivel 2: regiao de consenso presente em TODAS as sementes de treino (por imagem)."""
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

from utils.overlap import mean_ci  # noqa: E402
from utils.stats import group_weights  # noqa: E402

TEXT = {
    "en": {"classes": {"lung_aca": "Adenocarcinoma", "lung_scc": "Squamous cell\ncarcinoma"},
           "image": "Image", "seed": "Seed {}", "common": "In all seeds",
           "area": "shared by all: {:.2f}%"},
    "pt": {"classes": {"lung_aca": "Adenocarcinoma", "lung_scc": "Carcinoma\nescamoso"},
           "image": "Imagem", "seed": "Semente {}", "common": "Em todas as sementes",
           "area": "comum a todas: {:.2f}%"},
}
SEED_COLOR = (0, 255, 255)
COMMON_COLOR = (215, 25, 28)


# ---------- Nivel 0 (puro) ----------
def measures(regions):
    """regions (sementes, H, W) booleanas de uma imagem -> medidas da regiao comum."""
    votes = regions.sum(axis=0)
    common = votes == len(regions)
    majority = votes > len(regions) / 2
    areas = regions.mean(axis=(1, 2))
    union = (votes > 0).sum()
    return {
        "area_comum": float(common.mean()),
        "area_comum_acaso": float(np.prod(areas)),
        "area_maioria": float(majority.mean()),
        "area_media_semente": float(areas.mean()),
        "tem_comum": float(common.any()),
        "tem_maioria": float(majority.any()),
        "regiao_em_todas_sementes": float(regions.any(axis=(1, 2)).all()),
        "sem_regiao_em_nenhuma": float(union == 0),
        "iou_todas_sementes": float(common.sum() / union) if union else np.nan,
        "fracao_mantida": float(common.mean() / areas.mean()) if areas.mean() > 0 else np.nan,
    }


def pick_examples(per_image, label, quantiles):
    """Imagens da classe nos quantis da area comum, entre as que tem regiao comum."""
    eligible = per_image[(per_image.label == label) & (per_image.tem_comum == 1)]
    ranked = eligible.sort_values(["area_comum", "stem"]).stem.tolist()
    positions = sorted({int(round(q * (len(ranked) - 1))) for q in quantiles}) if ranked else []
    return [ranked[i] for i in positions]


# ---------- Nivel 1 (I/O) ----------
def load_step(name):
    path = next((ROOT / "steps").glob(f"{name}_*.py"))
    spec = importlib.util.spec_from_file_location(f"passo{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------- Nivel 2 ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/regioes_comuns_v1.yaml")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from utils.gradcam import full_map
    from utils.image_cache import load_cache

    step15, step16 = load_step("15"), load_step("16")
    read = step16.read
    cfg = read(args.config)
    regions_cfg = read(cfg["regions_config"])
    seeds_cfg = read(regions_cfg["seeds_config"])
    cam_base = read(regions_cfg["base_gradcam_config"])
    over_base = read(regions_cfg["base_overlap_config"])
    train = read(cam_base["train_config"])
    data_cfg = read(train["data_config"])
    n_folds = read(train["split_config"])["n_folds"]
    tau, size = over_base["tau_main"], data_cfg["image_size"]
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)

    seeds = [train["seed"], *seeds_cfg["extra_seeds"]]
    dirs = {train["seed"]: cam_base["output_dir"],
            **{s: f"{regions_cfg['output_dir']}/seed{s}/gradcam" for s in seeds_cfg["extra_seeds"]}}
    maps = {s: step15.load_test_maps(dirs[s], n_folds) for s in tqdm(seeds, desc="mapas")}
    table = maps[seeds[0]][0]
    for s in seeds:
        if not maps[s][0].stem.equals(table.stem) or maps[s][2] != maps[seeds[0]][2]:
            raise RuntimeError(f"semente {s}: redes ou imagens diferentes da semente base")

    def seed_regions(i):
        """(sementes, H, W): regiao comum as quatro redes em cada semente."""
        return np.stack([np.logical_and.reduce([full_map(raw, size) > tau for raw in maps[s][1][i]])
                         for s in seeds])

    common = np.zeros((len(table), size, size), bool)
    rows = []
    for i in tqdm(range(len(table)), desc="regiao comum"):
        regions = seed_regions(i)
        common[i] = regions.all(axis=0)
        rows.append(dict(stem=table.stem[i], label=table.label[i], group_id=table.group_id[i],
                         redes_corretas=all(bool(maps[s][0].all_correct[i]) for s in seeds),
                         **measures(regions)))
    per_image = pd.DataFrame(rows)
    per_image.to_csv(out / "regiao_comum_por_imagem.csv", index=False)
    np.savez_compressed(out / "mascaras_comuns.npz", stem=table.stem.to_numpy().astype(str),
                        bits=np.packbits(common.reshape(len(table), -1), axis=1), size=size)

    groups, first_row = np.unique(table.group_id, return_index=True)
    weights = group_weights(table.label.to_numpy()[first_row], over_base["n_boot"], over_base["seed"])
    group_index = np.searchsorted(groups, per_image.group_id.to_numpy())
    tumor = per_image.label.isin(cfg["tumor_classes"])
    strata = {label: per_image.label == label for label in sorted(per_image.label.unique())}
    strata["tumor"] = tumor
    strata["tumor_redes_corretas"] = tumor & per_image.redes_corretas
    names = [c for c in per_image.columns if c not in ("stem", "label", "group_id", "redes_corretas")]
    summary = []
    for stratum, keep in tqdm(strata.items(), desc="resumo"):
        for name in names:
            values = np.where(keep.to_numpy(), per_image[name].to_numpy(), np.nan)
            mean, low, high = mean_ci(values, group_index, weights, over_base["alpha"])
            summary.append(dict(estrato=stratum, medida=name, media=mean, ic_inf=low, ic_sup=high,
                                n_definidas=int(np.isfinite(values).sum())))
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "regiao_comum_resumo.csv", index=False)

    # exemplos: so classes com tumor, escolhidos por quantil (nao a olho)
    cache, index = load_cache(ROOT / data_cfg["cache_dir"])
    cache_row = dict(zip(index.stem, index.cache_row))
    row_in_table = {stem: i for i, stem in enumerate(table.stem)}
    examples = [(label, stem) for label in cfg["tumor_classes"]
                for stem in pick_examples(per_image, label, cfg["example_quantiles"])]
    if not examples:
        raise RuntimeError("nenhuma imagem com tumor tem regiao comum a todas as sementes")
    files = []
    for lang, text in tqdm(TEXT.items(), desc="figuras"):
        titles = [text["image"], *[text["seed"].format(s) for s in seeds], text["common"]]
        fig, axes = plt.subplots(len(examples), len(titles), squeeze=False,
                                 figsize=(2.3 * len(titles), 2.4 * len(examples)))
        for line, (label, stem) in zip(axes, examples):
            i = row_in_table[stem]
            regions = seed_regions(i)
            image = cache[cache_row[stem]]
            line[0].imshow(image)
            for ax, region in zip(line[1:-1], regions):
                ax.imshow(step16.overlay(image, region, SEED_COLOR, cfg["overlay_alpha"]))
            line[-1].imshow(step16.overlay(image, common[i], COMMON_COLOR, cfg["overlay_alpha"]))
            area = text["area"].format(100 * common[i].mean())
            line[-1].set_xlabel(area.replace(".", ",") if lang == "pt" else area, fontsize=9)
            for ax in line:
                ax.set_xticks([])
                ax.set_yticks([])
            line[0].set_ylabel(text["classes"][label], fontsize=10)
        for ax, title in zip(axes[0], titles):
            ax.set_title(title, fontsize=10)
        fig.tight_layout()
        path = out / f"regioes_comuns_{lang}.png"
        step16.save_png(fig, path, cfg["dpi"])
        plt.close(fig)
        files.append(path)

    archive = out / "regioes_comuns.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for path in [*files, out / "regiao_comum_resumo.csv"]:
            bundle.write(path, path.name)

    show = summary.pivot_table(index="medida", columns="estrato", values="media")
    print(f"[DEBUG] regiao presente nas {len(seeds)} sementes (tau = {tau}); areas e proporcoes em 0-1")
    print(show.round(4).to_string())
    print("[DEBUG] intervalos de 95% (imagens com tumor)")
    print(summary[summary.estrato == "tumor"][["medida", "media", "ic_inf", "ic_sup", "n_definidas"]]
          .round(4).to_string(index=False))
    print("[DEBUG] exemplos:", ", ".join(stem for _, stem in examples))
    print(f"[DEBUG] enviar este arquivo: {archive}")


if __name__ == "__main__":
    main()
