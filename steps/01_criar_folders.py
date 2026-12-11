"""Nivel 2: gera e salva a divisao em folders a partir do config versionado."""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.folds import assign_folds  # noqa: E402
from utils.lc25000_groups import load_images_with_groups  # noqa: E402


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "split_v1.yaml").read_text())
    output = ROOT / cfg["output_csv"]
    images = load_images_with_groups(
        ROOT / cfg["images_root"], ROOT / cfg["groups_csv"], cfg["tissue"]
    )
    print(f"[DEBUG] {len(images)} imagens, {images.group_id.nunique()} grupos")

    folds = assign_folds(images, cfg["n_folds"], cfg["seed"])
    leaked = int((folds.groupby("group_id").folder.nunique() > 1).sum())
    if leaked or (folds.folder < 0).any():
        raise RuntimeError(f"divisao invalida: {leaked} grupos em mais de um folder")
    print(f"[DEBUG] grupos em mais de um folder: {leaked}")
    print("[DEBUG] imagens por folder e classe:")
    print(folds.groupby(["folder", "label"]).size().unstack())
    print("[DEBUG] grupos por folder e classe:")
    print(folds.groupby(["folder", "label"]).group_id.nunique().unstack())

    output.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output, index=False)
    print(f"[DEBUG] salvo em {output}")


if __name__ == "__main__":
    main()
