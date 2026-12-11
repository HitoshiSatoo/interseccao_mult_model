"""Nivel 2: queda de confianca ao ocultar a regiao comum x regiao igual em posicao aleatoria."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpu import pick_free_gpu  # noqa: E402

PRETTY = {"resnet18": "ResNet18", "vgg16": "VGG16", "densenet121": "DenseNet121",
          "efficientnet_b0": "EfficientNet-B0"}
TEXT = {
    "en": {"classes": {"lung_aca": "Adenocarcinoma", "lung_n": "Normal tissue",
                       "lung_scc": "Squamous cell carcinoma"},
           "mean": "Mean of the networks", "all": "All images",
           "head": ["Network", "Images", "Drop, shared region", "Drop, random position",
                    "Difference", "Class changed, shared (\\%)", "Class changed, random (\\%)"],
           "caption": "Occlusion test on the test images with a non-empty shared region ($\\tau={}$). "
                      "Drops are in percentage points of the probability of the originally predicted "
                      "class, with 95\\% confidence intervals (bootstrap over source-image groups)."},
    "pt": {"classes": {"lung_aca": "Adenocarcinoma", "lung_n": "Tecido normal",
                       "lung_scc": "Carcinoma de células escamosas"},
           "mean": "Média das redes", "all": "Todas as imagens",
           "head": ["Rede", "Imagens", "Queda, região comum", "Queda, posição aleatória",
                    "Diferença", "Mudou de classe, comum (\\%)", "Mudou de classe, aleatória (\\%)"],
           "caption": "Teste de ocultação nas imagens de teste com região comum não vazia ($\\tau={}$). "
                      "Quedas em pontos percentuais da probabilidade da classe prevista originalmente, "
                      "com intervalos de confiança de 95\\% (bootstrap por grupo de imagem de origem)."},
}


def number(value, lang):
    """Nivel 0: uma casa decimal, com virgula em portugues."""
    text = f"{value:.1f}"
    return text.replace(".", "{,}") if lang == "pt" else text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/occlusion_v1.yaml")
    args = parser.parse_args()

    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = pick_free_gpu()
    except FileNotFoundError:
        print("[DEBUG] nvidia-smi ausente: usando CPU")

    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from tqdm.auto import tqdm

    from utils.datamodule import ImageTable
    from utils.gradcam import full_map
    from utils.image_cache import load_cache
    from utils.model import build_network
    from utils.occlusion import occlude, probabilities, random_shifts
    from utils.overlap import mean_ci
    from utils.stats import group_weights

    def read(path):
        return yaml.safe_load((ROOT / path).read_text())

    cfg = read(args.config)
    overlap = read(cfg["overlap_config"])
    cam_cfg = read(overlap["gradcam_config"])
    train = read(cam_cfg["train_config"])
    data = read(train["data_config"])
    n_folds = read(train["split_config"])["n_folds"]
    tau, size, n_random = overlap["tau_main"], data["image_size"], cfg["n_random"]
    train_dir = ROOT / train["output_dir"]
    out_dir = ROOT / cfg["output_dir"]
    latex_dir = ROOT / overlap["latex_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    latex_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cache, index = load_cache(ROOT / data["cache_dir"])
    index = index.set_index("stem").cache_row

    rows = []
    for k in tqdm(range(n_folds), desc="rodadas"):
        saved = np.load(ROOT / cam_cfg["output_dir"] / f"mapas_rodada{k}.npz")
        models = [str(m) for m in saved["models"]]
        classes = [str(c) for c in saved["classes"]]
        test = np.flatnonzero(saved["split"] == overlap["split"])
        cams = saved["cams"][test]
        table = pd.DataFrame({"stem": saved["stem"][test], "label": saved["label"][test],
                              "group_id": saved["group_id"][test]})
        table["cache_row"] = index.loc[table.stem].to_numpy()

        masks = np.stack([np.logical_and.reduce([full_map(raw, size) > tau for raw in image])
                          for image in tqdm(cams, desc="regioes", leave=False)])
        keep = np.flatnonzero(masks.any(axis=(1, 2)))
        table, masks = table.iloc[keep].reset_index(drop=True), masks[keep]
        rng = np.random.default_rng([cfg["seed"], k])
        shifted = np.stack([random_shifts(m, n_random, rng) for m in masks])   # (N, K, H, W)
        images = ImageTable(table, cache, {c: i for i, c in enumerate(classes)},
                            data["mean"], data["std"])

        for name in models:
            net = build_network(name, len(classes), pretrained=False)
            checkpoint = torch.load(train_dir / "checkpoints" / f"{name}_folder{k}" / "melhor.ckpt",
                                    map_location="cpu", weights_only=False)
            net.load_state_dict({key.removeprefix("model."): value
                                 for key, value in checkpoint["state_dict"].items()})
            net.eval().to(device)
            clean, shared, rand = [], [], []
            for start in tqdm(range(0, len(table), cfg["batch_size"]),
                              desc=f"{name} rodada {k + 1}", leave=False):
                batch = range(start, min(start + cfg["batch_size"], len(table)))
                x = torch.stack([images[i][0] for i in batch]).to(device)
                part = slice(batch.start, batch.stop)
                clean.append(probabilities(net, x))
                shared.append(probabilities(net, occlude(x, torch.from_numpy(masks[part]).to(device))))
                rand.append(np.stack([probabilities(net, occlude(
                    x, torch.from_numpy(shifted[part, r]).to(device))) for r in range(n_random)], axis=1))
            clean, shared, rand = np.concatenate(clean), np.concatenate(shared), np.concatenate(rand)
            pred = clean.argmax(axis=1)
            at = np.arange(len(pred))
            rows.append(table[["stem", "label", "group_id"]].assign(
                round=k, model=name, area=masks.mean(axis=(1, 2)),
                drop_shared=100 * (clean[at, pred] - shared[at, pred]),
                drop_random=100 * (clean[at, pred, None] - rand[at, :, pred]).mean(axis=1),
                changed_shared=100.0 * (shared.argmax(axis=1) != pred),
                changed_random=100.0 * (rand.argmax(axis=2) != pred[:, None]).mean(axis=1)))
        print(f"[DEBUG] rodada {k + 1}: {len(table)} imagens com regiao comum, "
              f"{len(test) - len(table)} sem")

    long = pd.concat(rows, ignore_index=True)
    long["difference"] = long.drop_shared - long.drop_random
    long.to_csv(out_dir / "por_imagem_e_rede.csv", index=False)
    measures = ["drop_shared", "drop_random", "difference", "changed_shared", "changed_random"]
    mean_models = long.groupby(["stem", "label", "group_id"], as_index=False)[measures].mean()

    every = long.drop_duplicates("stem")
    groups = np.sort(every.group_id.unique())
    group_labels = every.groupby("group_id").label.first().loc[groups]
    weights = group_weights(group_labels, overlap["n_boot"], overlap["seed"])
    position = pd.Series(np.arange(len(groups)), index=groups)

    selections = [(name, "all", long[long.model == name]) for name in models]
    selections.append(("mean", "all", mean_models))
    selections += [("mean", c, mean_models[mean_models.label == c]) for c in classes]
    summary = []
    for model, stratum, frame in selections:
        index_of_group = position.loc[frame.group_id].to_numpy()
        row = dict(model=model, stratum=stratum, n_images=len(frame))
        for key in measures:
            mean, low, high = mean_ci(frame[key].to_numpy(float), index_of_group,
                                      weights, overlap["alpha"])
            row.update({key: mean, f"{key}_low": low, f"{key}_high": high})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "resumo.csv", index=False)

    for lang, text in TEXT.items():
        body = []
        for r in summary.to_dict("records"):
            if r["stratum"] != "all":
                label = text["classes"][r["stratum"]]
            else:
                label = PRETTY.get(r["model"], text["mean"])
            cells = [f"{number(r[k], lang)} [{number(r[k + '_low'], lang)}; "
                     f"{number(r[k + '_high'], lang)}]"
                     for k in ("drop_shared", "drop_random", "difference")]
            cells += [number(r["changed_shared"], lang), number(r["changed_random"], lang)]
            body.append("        " + " & ".join([label, str(r["n_images"])] + cells) + " \\\\")
        n_rows = len(models) + 1
        body.insert(n_rows, "        \\midrule\n        \\multicolumn{7}{l}{\\emph{"
                    + text["mean"] + "}} \\\\")
        tau_text = str(tau).replace(".", "{,}") if lang == "pt" else str(tau)
        (latex_dir / f"tabela_ocultacao_{lang}.tex").write_text("\n".join([
            "\\begin{table}[H]", "    \\centering",
            f"    \\caption{{{text['caption'].format(tau_text)}}}", "    \\label{tab:occlusion}",
            "    \\resizebox{\\textwidth}{!}{%", "    \\begin{tabular}{lcccccc}", "        \\toprule",
            "        " + " & ".join(f"\\textbf{{{h}}}" for h in text["head"]) + " \\\\",
            "        \\midrule", *body, "        \\bottomrule", "    \\end{tabular}}",
            "\\end{table}", ""]))

    print("[DEBUG] quedas em pontos percentuais; mudanca de classe em %")
    print(summary[["model", "stratum", "n_images"] + measures].round(2).to_string(index=False))
    print("[DEBUG] intervalo de 95% da diferenca (regiao comum - aleatoria):")
    print(summary[["model", "stratum", "difference_low", "difference_high"]]
          .round(2).to_string(index=False))
    print(f"[DEBUG] salvo em {out_dir} e {latex_dir}")


if __name__ == "__main__":
    main()
