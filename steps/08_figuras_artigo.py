"""Nivel 2: gera as figuras e a tabela por classe que o main.tex e o main_pt.tex esperam."""
import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"resnet18": "ResNet18", "vgg16": "VGG16",
         "densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0"}
TEXT = {
    "en": {"classes": {"lung_aca": "Adenocarcinoma", "lung_n": "Normal", "lung_scc": "Squamous"},
           "decimal": ".", "true": "True class", "pred": "Predicted class", "model": "Model", "class": "Class",
           "metrics": ["Precision", "Recall", "F1-score"],
           "caption": "Precision, recall and F1-score (\\%) per class, pooled over the five test folds."},
    "pt": {"classes": {"lung_aca": "Adenocarcinoma", "lung_n": "Normal", "lung_scc": "Escamoso"},
           "decimal": ",", "true": "Classe real", "pred": "Classe prevista", "model": "Modelo", "class": "Classe",
           "metrics": ["Precisão", "Sensibilidade", "F1"],
           "caption": "Precisão, sensibilidade e F1 (\\%) por classe, reunidos nos cinco folders de teste."},
}


def class_metrics(matrix):
    """Nivel 0: matriz (real x prevista) -> (precisao, sensibilidade, F1) por classe, em %."""
    diag = np.diag(matrix)
    precision = diag / matrix.sum(axis=0)
    recall = diag / matrix.sum(axis=1)
    return 100 * np.stack([precision, recall, 2 * precision * recall / (precision + recall)], axis=1)


def plot_confusions(matrices, text, path, dpi):
    rows = (len(matrices) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(9, 4.3 * rows), squeeze=False)
    for ax, (model, table) in zip(axes.flat, matrices.items()):
        values = table.to_numpy()
        share = values / values.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (i, j), count in np.ndenumerate(values):
            ax.text(j, i, f"{count}\n{100 * share[i, j]:.1f}%", ha="center", va="center",
                    fontsize=9, color="white" if share[i, j] > 0.5 else "black")
        names = [text["classes"][c] for c in table.columns]
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set(title=NAMES[model], xlabel=text["pred"], ylabel=text["true"])
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def latex_table(matrices, text):
    lines = [r"\begin{table}[H]", r"    \centering", f"    \\caption{{{text['caption']}}}",
             r"    \label{tab:per_class}", r"    \small", r"    \begin{tabular}{llccc}",
             r"        \toprule",
             "        " + " & ".join(f"\\textbf{{{h}}}" for h in
                                     [text["model"], text["class"], *text["metrics"]]) + r" \\",
             r"        \midrule"]
    for model, table in matrices.items():
        for i, (name, row) in enumerate(zip(table.columns, class_metrics(table.to_numpy()))):
            cells = [NAMES[model] if i == 0 else "", text["classes"][name]]
            cells += [f"{v:.2f}".replace(".", text["decimal"]) for v in row]
            lines.append("        " + " & ".join(cells) + r" \\")
    lines += [r"        \bottomrule", r"    \end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/figures_v1.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    out_dir = ROOT / cfg["output_dir"]
    fig_dir = out_dir / "figuras" / "resultados"
    fig_dir.mkdir(parents=True, exist_ok=True)

    matrices = {m: pd.read_csv(ROOT / cfg["eval_dir"] / f"confusao_{m}.csv", index_col=0)
                for m in cfg["models"]}
    for lang, text in TEXT.items():
        plot_confusions(matrices, text, fig_dir / f"matrizes_confusao_{lang}.png", cfg["dpi"])
        (out_dir / f"tabela_por_classe_{lang}.tex").write_text(latex_table(matrices, text),
                                                               encoding="utf-8")
        shutil.copy(ROOT / cfg["report_dir"] / f"mapa_dataset_{lang}.png", fig_dir)
    print("[DEBUG] copie para o Overleaf o conteudo de", out_dir)
    for path in sorted(out_dir.rglob("*.*")):
        print("[DEBUG]  ", path.relative_to(out_dir))


if __name__ == "__main__":
    main()
