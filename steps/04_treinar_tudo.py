"""Nivel 2: roda todas as redes em todos os folders, um processo por rodada."""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_v2.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    split = yaml.safe_load((ROOT / cfg["split_config"]).read_text())
    n_folds = split.get("n_folds")
    if n_folds is None:
        raise ValueError(f"n_folds ausente em {cfg['split_config']}")

    log_dir = ROOT / "logs" / cfg["version"]
    log_dir.mkdir(parents=True, exist_ok=True)
    runs = [(model, folder) for model in cfg["models"] for folder in range(n_folds)]
    failed = []
    for model, folder in tqdm(runs, desc="rodadas"):
        run = f"{model}_folder{folder}"
        log = log_dir / f"{run}.log"
        with log.open("w") as handle:
            code = subprocess.run(
                [sys.executable, str(ROOT / "steps" / "03_treinar.py"),
                 "--model", model, "--folder", str(folder), "--config", args.config],
                stdout=handle, stderr=subprocess.STDOUT,
            ).returncode
        if code:
            failed.append(run)
            tqdm.write(f"[DEBUG] {run} FALHOU, ver {log}")
        else:
            lines = [l for l in log.read_text().splitlines() if "[DEBUG]" in l]
            tqdm.write(f"[DEBUG] {run}: " + " | ".join(l.split("[DEBUG] ")[1] for l in lines[-3:]))
    print(f"[DEBUG] {len(runs) - len(failed)} de {len(runs)} rodadas concluidas; falhas: {failed}")


if __name__ == "__main__":
    main()
