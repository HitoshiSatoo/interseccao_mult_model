"""Nivel 2: repete o treino com outras sementes e resume a variacao da acuracia."""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def summarize(table):
    """Nivel 0: media, desvio, minimo e maximo da acuracia por rede."""
    grouped = table.groupby("rede", sort=False)[["acuracia", "f1_macro"]]
    return grouped.agg(["mean", "std", "min", "max"]).reset_index()


def run_step(script, config):
    """Roda um passo ja existente e para no primeiro erro."""
    cmd = [sys.executable, str(ROOT / "steps" / script), "--config", config]
    print(f"[DEBUG] {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def write_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def check_complete(train):
    """O passo 04 nao retorna erro quando uma rodada falha; confere os arquivos."""
    split = yaml.safe_load((ROOT / train["split_config"]).read_text())
    pred = ROOT / train["output_dir"] / "predicoes"
    missing = [f"{m}_folder{k}" for m in train["models"] for k in range(split["n_folds"])
               if not (pred / f"{m}_folder{k}_test.csv").exists()]
    if missing:
        raise RuntimeError(f"rodadas sem resultado: {missing}; ver logs/{train['version']}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/seeds_v1.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    base_train = yaml.safe_load((ROOT / cfg["base_train_config"]).read_text())
    base_eval = yaml.safe_load((ROOT / cfg["base_eval_config"]).read_text())
    out_dir = ROOT / cfg["output_dir"]
    if base_train["seed"] in cfg["extra_seeds"]:
        raise ValueError("extra_seeds nao pode repetir a semente da rodada base")

    eval_dirs = {base_train["seed"]: base_eval["output_dir"]}
    for seed in cfg["extra_seeds"]:
        name = f"seed{seed}"
        train_cfg = f"{cfg['output_dir']}/configs/train_{name}.yaml"
        eval_cfg = f"{cfg['output_dir']}/configs/eval_{name}.yaml"
        train = dict(base_train, version=f"{cfg['version']}_{name}", seed=seed,
                     output_dir=f"{cfg['output_dir']}/{name}/train")
        evaluation = dict(base_eval, version=f"{cfg['version']}_{name}", train_config=train_cfg,
                          output_dir=f"{cfg['output_dir']}/{name}/eval")
        write_yaml(ROOT / train_cfg, train)
        write_yaml(ROOT / eval_cfg, evaluation)
        run_step("04_treinar_tudo.py", train_cfg)
        check_complete(train)
        run_step("05_avaliar.py", eval_cfg)
        eval_dirs[seed] = evaluation["output_dir"]

    parts = []
    for seed, directory in eval_dirs.items():
        part = pd.read_csv(ROOT / directory / "resumo_por_rede.csv")
        part["semente"] = seed
        parts.append(part[["rede", "semente", "erros", "acuracia", "f1_macro"]])
    table = pd.concat(parts, ignore_index=True)
    summary = summarize(table)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "acuracia_por_semente.csv", index=False)
    summary.columns = ["_".join(c).strip("_") for c in summary.columns]
    summary.to_csv(out_dir / "resumo_sementes.csv", index=False)
    print("[DEBUG] por semente\n" + table.round(4).to_string(index=False))
    print("[DEBUG] resumo\n" + summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
