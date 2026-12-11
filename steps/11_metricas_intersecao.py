"""Nivel 2: IoU, areas e intersecoes vazias em todo o teste; sensibilidade ao tau e ablacao."""
import argparse
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRETTY = {"resnet18": "ResNet18", "vgg16": "VGG16", "densenet121": "DenseNet121",
          "efficientnet_b0": "EfficientNet-B0"}

TEXT = {
    "en": {
        "classes": {"lung_aca": "Adenocarcinoma", "lung_n": "Normal tissue",
                    "lung_scc": "Squamous cell carcinoma"},
        "all": "All images", "measure": "Measure", "area": "Region area, {} (\\%)",
        "iou": "IoU, {} and {}", "iou_pairs": "Mean IoU of the network pairs",
        "pairs_chance": "Same, expected by chance", "iou_all": "IoU of all four regions",
        "inter": "Area shared by all four (\\%)", "chance": "Same, expected by chance (\\%)",
        "empty": "Images with no shared area (\\%)", "mean_area": "Region area of the mean map (\\%)",
        "iou_mean": "IoU, shared area and mean-map region",
        "cap_main": "Overlap of the Grad-CAM regions on the test images ($\\tau={}$). Values are "
                    "means over images with 95\\% confidence intervals (bootstrap over source-image groups).",
        "cap_abl": "Effect of the networks included, all test images ($\\tau={}$).",
        "cap_tau": "Sensitivity to the threshold $\\tau$ (four networks, all test images).",
        "nets": "Networks", "iou_short": "IoU", "inter_short": "Shared area (\\%)",
        "empty_short": "No shared area (\\%)", "pair_short": "Mean pairwise IoU",
        "x": "Threshold", "y_area": "Area shared by the four networks (%)",
        "y_empty": "Images with no shared area (%)",
    },
    "pt": {
        "classes": {"lung_aca": "Adenocarcinoma", "lung_n": "Tecido normal",
                    "lung_scc": "Carcinoma de células escamosas"},
        "all": "Todas", "measure": "Medida", "area": "Área da região, {} (\\%)",
        "iou": "IoU, {} e {}", "iou_pairs": "IoU média dos pares de redes",
        "pairs_chance": "Idem, esperada ao acaso", "iou_all": "IoU das quatro regiões",
        "inter": "Área comum às quatro (\\%)", "chance": "Idem, esperada ao acaso (\\%)",
        "empty": "Imagens sem área comum (\\%)", "mean_area": "Área da região do mapa médio (\\%)",
        "iou_mean": "IoU, área comum e região do mapa médio",
        "cap_main": "Sobreposição das regiões Grad-CAM nas imagens de teste ($\\tau={}$). Médias por "
                    "imagem com intervalos de confiança de 95\\% (bootstrap por grupo de imagem de origem).",
        "cap_abl": "Efeito das redes incluídas, todas as imagens de teste ($\\tau={}$).",
        "cap_tau": "Sensibilidade ao limiar $\\tau$ (quatro redes, todas as imagens de teste).",
        "nets": "Redes", "iou_short": "IoU", "inter_short": "Área comum (\\%)",
        "empty_short": "Sem área comum (\\%)", "pair_short": "IoU média dos pares",
        "x": "Limiar", "y_area": "Área comum às quatro redes (%)",
        "y_empty": "Imagens sem área comum (%)",
    },
}


def tex_table(header, rows, caption, label):
    """Nivel 0: monta uma tabela booktabs."""
    body = "\n".join("        " + " & ".join(row) + " \\\\" for row in rows)
    return "\n".join([
        "\\begin{table}[H]", "    \\centering", f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}", "    \\resizebox{\\textwidth}{!}{%",
        f"    \\begin{{tabular}}{{l{'c' * (len(header) - 1)}}}", "        \\toprule",
        "        " + " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\",
        "        \\midrule", body, "        \\bottomrule", "    \\end{tabular}}",
        "\\end{table}", ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/overlap_v1.yaml")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import yaml
    from tqdm.auto import tqdm

    from utils.gradcam import full_map
    from utils.overlap import code_counts, inter_union, mean_ci, ratio
    from utils.stats import group_weights

    def read(path):
        return yaml.safe_load((ROOT / path).read_text())

    cfg = read(args.config)
    cam_cfg = read(cfg["gradcam_config"])
    train = read(cam_cfg["train_config"])
    size = read(train["data_config"])["image_size"]
    n_folds = read(train["split_config"])["n_folds"]
    taus, tau_main = cfg["taus"], cfg["tau_main"]
    main_t = taus.index(tau_main)
    out_dir = ROOT / cfg["output_dir"]
    latex_dir = ROOT / cfg["latex_dir"]
    fig_dir = latex_dir / "figuras" / "resultados"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    counts, tables, models = [], [], None
    for k in range(n_folds):
        saved = np.load(ROOT / cam_cfg["output_dir"] / f"mapas_rodada{k}.npz")
        models = list(saved["models"])
        classes = list(saved["classes"])
        rows = np.flatnonzero(saved["split"] == cfg["split"])
        cams, probs = saved["cams"][rows], saved["probs"][rows]
        label, pred = saved["label"][rows], np.array(classes)[probs.argmax(axis=2)]
        tables.append(pd.DataFrame({"stem": saved["stem"][rows], "label": label,
                                    "group_id": saved["group_id"][rows], "round": k,
                                    "all_correct": (pred == label[:, None]).all(axis=1)}))
        for image in tqdm(cams, desc=f"rodada {k + 1}/{n_folds}"):
            maps = np.stack([full_map(raw, size) for raw in image])
            counts.append(np.stack([code_counts(maps, t) for t in taus]))
    table = pd.concat(tables, ignore_index=True)
    if table.stem.duplicated().any():
        raise RuntimeError("uma imagem apareceu no teste de mais de uma rodada")
    counts = np.stack(counts)                      # (N, taus, 2^(n+1))
    np.savez_compressed(out_dir / "contagens.npz", counts=counts, stem=table.stem.to_numpy(str),
                        taus=np.array(taus), models=np.array(models))

    n, pixels = len(models), size * size
    mean_bit = n
    subsets = [c for r in range(2, n + 1) for c in combinations(range(n), r)]
    pairs = [c for c in subsets if len(c) == 2]

    def measures(t):
        """Medidas por imagem no limiar de indice t."""
        c = counts[:, t]
        area = {m: inter_union(c, (m,))[0] / pixels for m in range(n)}
        out = {f"area_{models[m]}": area[m] for m in range(n)}
        pair_values, pair_chance = [], []
        for i, j in pairs:
            inter, union = inter_union(c, (i, j))
            value = ratio(inter, union)
            out[f"iou_{models[i]}__{models[j]}"] = value
            pair_values.append(value)
            pair_chance.append(ratio(area[i] * area[j], area[i] + area[j] - area[i] * area[j]))
        out["iou_pairs"] = pd.DataFrame(np.array(pair_values).T).mean(axis=1).to_numpy()
        out["pairs_chance"] = pd.DataFrame(np.array(pair_chance).T).mean(axis=1).to_numpy()
        inter, union = inter_union(c, tuple(range(n)))
        out["iou_all"] = ratio(inter, union)
        out["inter_area"] = inter / pixels
        out["chance_area"] = np.prod([area[m] for m in range(n)], axis=0)
        out["empty"] = (inter == 0).astype(float)
        mean_area = inter_union(c, (mean_bit,))[0]
        out["mean_area"] = mean_area / pixels
        out["iou_mean"] = ratio(*inter_union_pair(c, tuple(range(n)), mean_bit))
        return pd.DataFrame(out)

    def inter_union_pair(c, bits, other):
        """Intersecao e uniao entre a regiao comum de `bits` e a regiao do bit `other`."""
        both = inter_union(c, bits + (other,))[0]
        first = inter_union(c, bits)[0]
        second = inter_union(c, (other,))[0]
        return both, first + second - both

    per_image = measures(main_t)
    pd.concat([table, per_image], axis=1).to_csv(out_dir / "por_imagem.csv", index=False)

    groups, group_index = np.unique(table.group_id, return_inverse=True)
    group_labels = table.groupby("group_id").label.first().loc[groups]
    weights = group_weights(group_labels, cfg["n_boot"], cfg["seed"])

    # ---- resumo por classe e por acerto das redes
    strata = {name: (table.label == name).to_numpy() for name in classes}
    strata["all"] = np.ones(len(table), bool)
    strata["four_correct"] = table.all_correct.to_numpy()
    strata["any_wrong"] = ~table.all_correct.to_numpy()
    summary = []
    for stratum, keep in strata.items():
        for column in per_image:
            values = np.where(keep, per_image[column].to_numpy(), np.nan)
            mean, low, high = mean_ci(values, group_index, weights, cfg["alpha"])
            summary.append(dict(stratum=stratum, measure=column, mean=mean, low=low, high=high,
                                n_images=int(keep.sum()),
                                n_undefined=int(keep.sum() - np.isfinite(values).sum())))
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "resumo_por_classe.csv", index=False)
    lookup = summary.set_index(["stratum", "measure"])

    # ---- ablacao: todos os subconjuntos de 2, 3 e 4 redes
    ablation = []
    c = counts[:, main_t]
    for subset in tqdm(subsets, desc="ablacao"):
        inter, union = inter_union(c, subset)
        for stratum in classes + ["all"]:
            keep = strata[stratum]
            row = dict(networks="+".join(models[i] for i in subset), size=len(subset), stratum=stratum)
            for key, values in (("iou", ratio(inter, union)), ("area", inter / pixels),
                                ("empty", (inter == 0).astype(float))):
                mean, low, high = mean_ci(np.where(keep, values, np.nan), group_index,
                                          weights, cfg["alpha"])
                row.update({key: mean, f"{key}_low": low, f"{key}_high": high})
            ablation.append(row)
    ablation = pd.DataFrame(ablation)
    ablation.to_csv(out_dir / "ablacao_redes.csv", index=False)

    # ---- sensibilidade ao limiar
    sensitivity = []
    for t, tau in enumerate(tqdm(taus, desc="limiares")):
        values = measures(t)
        for stratum in classes + ["all"]:
            keep = strata[stratum]
            row = dict(tau=tau, stratum=stratum)
            for column in ("inter_area", "iou_all", "iou_pairs", "empty"):
                row[column] = float(np.nanmean(values[column].to_numpy()[keep]))
            sensitivity.append(row)
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(out_dir / "sensibilidade_tau.csv", index=False)

    # ---- tabelas e figura para o Overleaf
    percent = ("area_", "inter_area", "chance_area", "empty", "mean_area")

    def cell(stratum, measure):
        row = lookup.loc[(stratum, measure)]
        scale, digits = (100, 1) if measure.startswith(percent) else (1, 2)
        return (f"{scale * row['mean']:.{digits}f} [{scale * row.low:.{digits}f}, "
                f"{scale * row.high:.{digits}f}]")

    columns = classes + ["all"]
    for lang, text in TEXT.items():
        labels = [(f"area_{m}", text["area"].format(PRETTY[m])) for m in models]
        labels += [(f"iou_{models[i]}__{models[j]}",
                    text["iou"].format(PRETTY[models[i]], PRETTY[models[j]])) for i, j in pairs]
        labels += [(key, text[key]) for key in ("iou_pairs", "pairs_chance", "iou_all")]
        labels += [("inter_area", text["inter"]), ("chance_area", text["chance"]),
                   ("empty", text["empty"]), ("mean_area", text["mean_area"]),
                   ("iou_mean", text["iou_mean"])]
        names = [text["classes"][c_] for c_ in classes] + [text["all"]]
        main_rows = [[label] + [cell(s, key) for s in columns] for key, label in labels]
        (latex_dir / f"tabela_consenso_{lang}.tex").write_text(tex_table(
            [text["measure"]] + names, main_rows, text["cap_main"].format(tau_main), "tab:consensus"))

        every = ablation[ablation.stratum == "all"]
        abl_rows = [[" + ".join(PRETTY[m] for m in r.networks.split("+")),
                     f"{r.iou:.2f} [{r.iou_low:.2f}, {r.iou_high:.2f}]",
                     f"{100 * r.area:.1f} [{100 * r.area_low:.1f}, {100 * r.area_high:.1f}]",
                     f"{100 * r.empty:.1f} [{100 * r.empty_low:.1f}, {100 * r.empty_high:.1f}]"]
                    for r in every.itertuples()]
        (latex_dir / f"tabela_ablacao_{lang}.tex").write_text(tex_table(
            [text["nets"], text["iou_short"], text["inter_short"], text["empty_short"]],
            abl_rows, text["cap_abl"].format(tau_main), "tab:ablation"))

        tau_rows = [[f"{r.tau:.1f}", f"{r.iou_pairs:.2f}", f"{r.iou_all:.2f}",
                     f"{100 * r.inter_area:.1f}", f"{100 * r.empty:.1f}"]
                    for r in sensitivity[sensitivity.stratum == "all"].itertuples()]
        (latex_dir / f"tabela_limiar_{lang}.tex").write_text(tex_table(
            ["$\\tau$", text["pair_short"], text["iou_short"], text["inter_short"],
             text["empty_short"]], tau_rows, text["cap_tau"], "tab:tau"))

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, column, ylabel in ((axes[0], "inter_area", text["y_area"]),
                                   (axes[1], "empty", text["y_empty"])):
            for name in classes:
                one = sensitivity[sensitivity.stratum == name]
                ax.plot(one.tau, 100 * one[column], marker="o", label=text["classes"][name])
            ax.axvline(tau_main, color="gray", linestyle="--", linewidth=1)
            ax.set_xlabel(text["x"])
            ax.set_ylabel(ylabel)
        axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / f"sensibilidade_limiar_{lang}.png", dpi=cfg["dpi"])
        plt.close(fig)

    show = ["iou_pairs", "pairs_chance", "iou_all", "inter_area", "chance_area", "empty", "iou_mean"]
    print("[DEBUG] medias (tau =", tau_main, ")")
    print(summary[summary.measure.isin(show)].pivot(index="measure", columns="stratum", values="mean")
          .loc[show].round(3).to_string())
    print("[DEBUG] imagens por grupo:", {s: int(k.sum()) for s, k in strata.items()})
    print("[DEBUG] sensibilidade (todas):")
    print(sensitivity[sensitivity.stratum == "all"].drop(columns="stratum").round(3).to_string(index=False))
    print("[DEBUG] ablacao (todas):")
    print(ablation[ablation.stratum == "all"][["networks", "iou", "area", "empty"]]
          .round(3).to_string(index=False))
    print(f"[DEBUG] salvo em {out_dir} e {latex_dir}")


if __name__ == "__main__":
    main()
