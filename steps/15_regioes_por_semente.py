"""Nivel 2: mede se a regiao de consenso muda quando muda a semente do treino."""
import argparse
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.overlap import mean_ci, ratio  # noqa: E402
from utils.stats import group_weights  # noqa: E402

CLASSES = {"lung_aca": "Adenocarcinoma", "lung_n": "Tecido normal",
           "lung_scc": "Carcinoma escamoso"}


# ---------- Nivel 0 (puro) ----------
def iou(a, b):
    """IoU de duas mascaras; indefinida (NaN) quando as duas sao vazias."""
    return float(ratio((a & b).sum(), (a | b).sum()))


def compare(masks_a, masks_b):
    """masks (redes, H, W) de duas sementes -> medidas da mesma imagem."""
    a, b = masks_a.all(axis=0), masks_b.all(axis=0)
    p, q = a.mean(), b.mean()
    single = [iou(x, y) for x, y in zip(masks_a, masks_b)]
    chance = [float(ratio(x.mean() * y.mean(), x.mean() + y.mean() - x.mean() * y.mean()))
              for x, y in zip(masks_a, masks_b)]
    return {
        "iou_consenso": iou(a, b),
        "iou_consenso_acaso": float(ratio(p * q, p + q - p * q)),
        "iou_mesma_rede": float(pd.Series(single).mean()),
        "iou_mesma_rede_acaso": float(pd.Series(chance).mean()),
        "area_a": float(p), "area_b": float(q),
        "vazia_nas_duas": float(not a.any() and not b.any()),
        "vazia_em_uma_so": float(a.any() != b.any()),
        "presente_nas_duas": float(a.any() and b.any()),
    }


# ---------- Nivel 1 (I/O) ----------
def read(path):
    return yaml.safe_load((ROOT / path).read_text())


def write_yaml(path, data):
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / path).write_text(yaml.safe_dump(data, sort_keys=False))


def run_step(script, config):
    cmd = [sys.executable, str(ROOT / "steps" / script), "--config", config]
    print(f"[DEBUG] {script} --config {config}", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def load_test_maps(directory, n_folds):
    """Mapas 7x7 de teste das cinco rodadas, ordenados pelo nome da imagem."""
    parts, cams, models, classes = [], [], None, None
    for k in range(n_folds):
        saved = np.load(ROOT / directory / f"mapas_rodada{k}.npz")
        keep = saved["split"] == "test"
        models, classes = list(saved["models"]), np.array(saved["classes"])
        label = saved["label"][keep]
        pred = classes[saved["probs"][keep].argmax(axis=2)]
        parts.append(pd.DataFrame({"stem": saved["stem"][keep], "label": label,
                                   "group_id": saved["group_id"][keep],
                                   "all_correct": (pred == label[:, None]).all(axis=1)}))
        cams.append(saved["cams"][keep])
    table = pd.concat(parts, ignore_index=True)
    if table.stem.duplicated().any():
        raise RuntimeError(f"{directory}: imagem repetida no teste")
    order = np.argsort(table.stem.to_numpy())
    return table.iloc[order].reset_index(drop=True), np.concatenate(cams)[order], models


def save_example_figure(path, table, masks, per_image, pair, data_cfg, dpi):
    """Uma imagem por classe (a de IoU mediana) com o contorno da regiao em cada semente."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from utils.image_cache import load_cache

    cache, index = load_cache(ROOT / data_cfg["cache_dir"])
    row_of = dict(zip(index.stem, index.cache_row))
    first = per_image[per_image.par == pair].reset_index(drop=True)
    colors = dict(zip(masks, ["yellow", "cyan", "lime"]))
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(4 * len(CLASSES), 4.4))
    for ax, (name, pretty) in zip(axes, CLASSES.items()):
        eligible = first[(first.label == name) & first.iou_consenso.notna()]
        ax.axis("off")
        if eligible.empty:
            ax.set_title(f"{pretty}: sem regiao")
            continue
        ranked = eligible.sort_values(["iou_consenso", "stem"])
        i = ranked.index[len(ranked) // 2]
        ax.imshow(cache[row_of[table.stem[i]]])
        for seed, stack in masks.items():
            region = stack[i]
            if region.any() and not region.all():
                ax.contour(region.astype(float), levels=[0.5], colors=colors[seed], linewidths=2)
        ax.set_title(pretty)
    fig.legend(handles=[Line2D([], [], color=c, lw=2, label=f"semente {s}")
                        for s, c in colors.items()], loc="lower center", ncol=len(colors))
    fig.suptitle("Regiao comum as quatro redes em cada semente")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ---------- Nivel 2 ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/seeds_regioes_v1.yaml")
    args = parser.parse_args()

    from utils.gradcam import full_map

    cfg = read(args.config)
    seeds_cfg = read(cfg["seeds_config"])
    cam_base = read(cfg["base_gradcam_config"])
    over_base = read(cfg["base_overlap_config"])
    train_base = read(cam_base["train_config"])
    data_cfg = read(train_base["data_config"])
    n_folds = read(train_base["split_config"])["n_folds"]
    tau, size = over_base["tau_main"], data_cfg["image_size"]
    out = cfg["output_dir"]
    (ROOT / out).mkdir(parents=True, exist_ok=True)

    base_seed = train_base["seed"]
    cam_dirs = {base_seed: cam_base["output_dir"]}
    summary_dirs = {base_seed: over_base["output_dir"]}
    for seed in seeds_cfg["extra_seeds"]:
        cam_cfg = f"{out}/configs/gradcam_seed{seed}.yaml"
        over_cfg = f"{out}/configs/overlap_seed{seed}.yaml"
        write_yaml(cam_cfg, dict(cam_base, version=f"{cfg['version']}_seed{seed}", splits=["test"],
                                 train_config=f"{seeds_cfg['output_dir']}/configs/train_seed{seed}.yaml",
                                 output_dir=f"{out}/seed{seed}/gradcam"))
        write_yaml(over_cfg, dict(over_base, version=f"{cfg['version']}_seed{seed}",
                                  gradcam_config=cam_cfg, output_dir=f"{out}/seed{seed}/overlap",
                                  latex_dir=f"{out}/seed{seed}/latex"))
        run_step("10_extrair_gradcam.py", cam_cfg)
        run_step("11_metricas_intersecao.py", over_cfg)
        cam_dirs[seed] = f"{out}/seed{seed}/gradcam"
        summary_dirs[seed] = f"{out}/seed{seed}/overlap"

    tables, cams, models = {}, {}, {}
    for seed, directory in cam_dirs.items():
        tables[seed], cams[seed], models[seed] = load_test_maps(directory, n_folds)
    table = tables[base_seed]
    for seed in cam_dirs:
        if models[seed] != models[base_seed] or not tables[seed].stem.equals(table.stem):
            raise RuntimeError(f"semente {seed}: redes ou imagens diferentes da semente base")

    pairs = list(combinations(cam_dirs, 2))
    consensus = {s: np.zeros((len(table), size, size), bool) for s in cam_dirs}
    rows = []
    for i in tqdm(range(len(table)), desc="comparando sementes"):
        masks = {s: np.stack([full_map(raw, size) > tau for raw in cams[s][i]]) for s in cam_dirs}
        for s in cam_dirs:
            consensus[s][i] = masks[s].all(axis=0)
        for a, b in pairs:
            rows.append(dict(stem=table.stem[i], label=table.label[i], group_id=table.group_id[i],
                             corretas_nas_duas=bool(tables[a].all_correct[i] and tables[b].all_correct[i]),
                             par=f"{a} x {b}", **compare(masks[a], masks[b])))
    per_image = pd.DataFrame(rows)
    per_image.to_csv(ROOT / out / "comparacao_por_imagem.csv", index=False)

    groups, first_row = np.unique(table.group_id, return_index=True)
    weights = group_weights(table.label.to_numpy()[first_row], over_base["n_boot"], over_base["seed"])
    measures = [c for c in per_image.columns
                if c not in ("stem", "label", "group_id", "corretas_nas_duas", "par")]
    summary = []
    for a, b in tqdm(pairs, desc="resumo"):
        one = per_image[per_image.par == f"{a} x {b}"].reset_index(drop=True)
        group_index = np.searchsorted(groups, one.group_id.to_numpy())
        strata = {name: (one.label == name).to_numpy() for name in CLASSES}
        strata["todas"] = np.ones(len(one), bool)
        strata["redes_corretas"] = one.corretas_nas_duas.to_numpy()
        for stratum, keep in strata.items():
            for measure in measures:
                values = np.where(keep, one[measure].to_numpy(), np.nan)
                mean, low, high = mean_ci(values, group_index, weights, over_base["alpha"])
                summary.append(dict(par=f"{a} x {b}", estrato=stratum, medida=measure, media=mean,
                                    ic_inf=low, ic_sup=high,
                                    n_definidas=int(np.isfinite(values).sum())))
    summary = pd.DataFrame(summary)
    summary.to_csv(ROOT / out / "comparacao_resumo.csv", index=False)

    wanted = ["inter_area", "empty", "iou_pairs", "iou_all"]
    per_seed = []
    for seed, directory in summary_dirs.items():
        one = pd.read_csv(ROOT / directory / "resumo_por_classe.csv")
        one = one[one.measure.isin(wanted) & one.stratum.isin([*CLASSES, "all"])]
        per_seed.append(one.assign(semente=seed))
    per_seed = pd.concat(per_seed, ignore_index=True)
    per_seed.to_csv(ROOT / out / "resumo_por_semente.csv", index=False)

    save_example_figure(ROOT / out / "exemplos_sementes.png", table, consensus, per_image,
                        f"{pairs[0][0]} x {pairs[0][1]}", data_cfg, cfg["figure_dpi"])

    pd.set_option("display.width", 200)
    print(f"[DEBUG] medidas por semente (tau = {tau})")
    print(per_seed.pivot_table(index=["measure", "stratum"], columns="semente", values="mean")
          .round(4).to_string())
    print("[DEBUG] comparacao entre sementes (media por imagem)")
    print(summary.pivot_table(index=["medida", "estrato"], columns="par", values="media")
          .round(4).to_string())
    print("[DEBUG] intervalos de 95% (todas as imagens)")
    print(summary[summary.estrato == "todas"][["par", "medida", "media", "ic_inf", "ic_sup", "n_definidas"]]
          .round(4).to_string(index=False))
    print(f"[DEBUG] salvo em {ROOT / out}")


if __name__ == "__main__":
    main()
