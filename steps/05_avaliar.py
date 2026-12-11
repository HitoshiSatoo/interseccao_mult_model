"""Nivel 2: metricas com intervalo de confianca por grupo e comparacao entre redes."""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.stats import accuracy_and_macro_f1, group_confusions, group_weights  # noqa: E402


def interval(samples, alpha):
    return np.quantile(samples, [alpha / 2, 1 - alpha / 2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_v1.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    train = yaml.safe_load((ROOT / cfg["train_config"]).read_text())
    split = yaml.safe_load((ROOT / train["split_config"]).read_text())
    folds = pd.read_csv(ROOT / split["output_csv"])
    pred_dir = ROOT / train["output_dir"] / "predicoes"
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = sorted(folds["label"].unique())
    table = folds.groupby("group_id")["label"].first()
    groups = table.index.to_numpy()
    weights = group_weights(table.to_numpy(), cfg["n_boot"], cfg["seed"])
    print(f"[DEBUG] {len(folds)} imagens, {len(groups)} grupos, {cfg['n_boot']} reamostragens")

    rows, boot, points = [], {}, {}
    for model in train["models"]:
        parts = []
        for folder in range(split["n_folds"]):
            part = pd.read_csv(pred_dir / f"{model}_folder{folder}_test.csv")
            part["folder"] = folder
            parts.append(part)
        preds = pd.concat(parts, ignore_index=True)
        if preds["stem"].duplicated().any() or set(preds["stem"]) != set(folds["stem"]):
            raise RuntimeError(f"{model}: cada imagem deve aparecer exatamente uma vez")

        conf = group_confusions(preds, classes, groups)
        acc, f1 = accuracy_and_macro_f1(conf.sum(axis=0))
        boot_acc, boot_f1 = accuracy_and_macro_f1(np.einsum("bg,gij->bij", weights, conf))
        per_folder = (preds["pred"] == preds["label"]).groupby(preds["folder"]).mean()
        points[model], boot[model] = acc, boot_acc
        lo_a, hi_a = interval(boot_acc, cfg["alpha"])
        lo_f, hi_f = interval(boot_f1, cfg["alpha"])
        rows.append({
            "rede": model, "erros": int((preds["pred"] != preds["label"]).sum()),
            "acuracia": acc, "acc_ic_inf": lo_a, "acc_ic_sup": hi_a,
            "f1_macro": f1, "f1_ic_inf": lo_f, "f1_ic_sup": hi_f,
            "acc_media_folders": per_folder.mean(), "acc_dp_folders": per_folder.std(),
        })
        matrix = pd.DataFrame(conf.sum(axis=0).astype(int), index=classes, columns=classes)
        matrix.to_csv(out_dir / f"confusao_{model}.csv", index_label="real/predito")

    pairs = list(combinations(train["models"], 2))
    comparisons = []
    for a, b in pairs:
        diff = boot[a] - boot[b]
        lo, hi = interval(diff, cfg["alpha"])
        lo_c, hi_c = interval(diff, cfg["alpha"] / len(pairs))  # Bonferroni
        comparisons.append({
            "rede_a": a, "rede_b": b, "diferenca": points[a] - points[b],
            "ic_inf": lo, "ic_sup": hi, "ic_corrigido_inf": lo_c, "ic_corrigido_sup": hi_c,
            "difere_apos_correcao": bool(lo_c > 0 or hi_c < 0),
        })

    summary, compare = pd.DataFrame(rows), pd.DataFrame(comparisons)
    summary.to_csv(out_dir / "resumo_por_rede.csv", index=False)
    compare.to_csv(out_dir / "comparacao_entre_redes.csv", index=False)
    pd.set_option("display.width", 200)
    print("[DEBUG] resumo\n" + summary.round(4).to_string(index=False))
    print("[DEBUG] comparacoes\n" + compare.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
