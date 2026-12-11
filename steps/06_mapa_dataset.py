"""Nivel 2: distribuicao do dataset e auditoria de vazamento (tabelas e figuras PT/EN)."""
import argparse
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.audit import leakage_row, original_notebook_split, round_partitions  # noqa: E402

TEXT = {
    "pt": {
        "classes": {"lung_aca": "Adenocarcinoma", "lung_n": "Tecido normal",
                    "lung_scc": "Carcinoma escamoso"},
        "a": "Imagens por folder", "b": "Fotos originais por folder",
        "c": "Variantes geradas de cada foto original",
        "d": "Imagens de teste com variante da mesma foto no treino",
        "images": "Imagens", "photos": "Fotos originais", "variants": "Variantes por foto",
        "folder": "Folder", "original": "Divisão\nanterior", "round": "Rodada",
    },
    "en": {
        "classes": {"lung_aca": "Adenocarcinoma", "lung_n": "Normal tissue",
                    "lung_scc": "Squamous cell carcinoma"},
        "a": "Images per fold", "b": "Original photographs per fold",
        "c": "Variants generated from each original photograph",
        "d": "Test images with a variant of the same photograph in training",
        "images": "Images", "photos": "Original photographs", "variants": "Variants per photograph",
        "folder": "Fold", "original": "Previous\nsplit", "round": "Round",
    },
}


def plot(folds, audit, text, path, dpi):
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    names = text["classes"]
    images = folds.groupby(["folder", "label"]).size().unstack().rename(columns=names)
    photos = folds.groupby(["folder", "label"]).group_id.nunique().unstack().rename(columns=names)
    for axis, data, title, ylabel in ((ax[0, 0], images, text["a"], text["images"]),
                                      (ax[0, 1], photos, text["b"], text["photos"])):
        data.set_axis(data.index + 1).plot.bar(ax=axis, rot=0, legend=False)
        axis.set(title=title, xlabel=text["folder"], ylabel=ylabel)
        axis.set_ylim(0, data.to_numpy().max() * 1.3)
        axis.legend(fontsize=8, ncol=3, loc="upper center")

    sizes = folds.groupby(["label", "group_id"]).size()
    bins = range(int(sizes.min()), int(sizes.max()) + 2)
    ax[1, 0].hist([sizes[label] for label in names], bins=bins, label=list(names.values()))
    ax[1, 0].set(title=text["c"], xlabel=text["variants"], ylabel=text["photos"])
    ax[1, 0].set_yscale("log")
    ax[1, 0].legend(fontsize=8)

    labels = [text["original"]] + [f"{text['round']} {i}" for i in range(1, len(audit))]
    bars = ax[1, 1].bar(labels, audit["pct_teste_com_variante_no_treino"],
                        color=["tab:red"] + ["tab:blue"] * (len(audit) - 1))
    ax[1, 1].bar_label(bars, fmt="%.1f%%")
    ax[1, 1].set(title=text["d"], ylabel="%", ylim=(0, 112))
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/report_v1.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    split = yaml.safe_load((ROOT / cfg["split_config"]).read_text())
    folds = pd.read_csv(ROOT / split["output_csv"])
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    folds["md5"] = [hashlib.md5(Path(p).read_bytes()).hexdigest()
                    for p in tqdm(folds["path"], desc="assinatura dos arquivos")]
    repeated = int(folds["md5"].duplicated().sum())
    print(f"[DEBUG] {len(folds)} imagens, {folds.group_id.nunique()} fotos originais, "
          f"{repeated} arquivos repetidos")

    old = original_notebook_split(folds, **cfg["original_split"])
    rows = [{"divisao": "anterior (por imagem)", **leakage_row(old)}]
    for k in range(split["n_folds"]):
        rows.append({"divisao": f"rodada {k + 1} (por foto)",
                     **leakage_row(round_partitions(folds, k))})
    audit = pd.DataFrame(rows)
    audit.to_csv(out_dir / "auditoria_vazamento.csv", index=False)

    distribution = folds.groupby(["folder", "label"]).agg(
        imagens=("stem", "size"), fotos_originais=("group_id", "nunique"))
    distribution.to_csv(out_dir / "distribuicao_por_folder.csv")
    for lang, text in TEXT.items():
        plot(folds, audit, text, out_dir / f"mapa_dataset_{lang}", cfg["dpi"])

    print("[DEBUG] auditoria\n" + audit.set_index("divisao").T.round(1).to_string())
    print(f"[DEBUG] salvo em {out_dir}")


if __name__ == "__main__":
    main()
