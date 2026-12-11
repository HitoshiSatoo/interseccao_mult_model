"""Baixa o LC25000 (Kaggle) para data/ e as anotacoes de grupo (GitHub) para external/."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLUG = "andrewmvd/lung-and-colon-cancer-histopathological-images"
GROUPS_REPO = "https://github.com/GeorgeBatch/LC25000-clean"


def main():
    os.environ["KAGGLEHUB_CACHE"] = str(ROOT / "data" / "kagglehub")  # antes do import
    import kagglehub

    path = Path(kagglehub.dataset_download(SLUG))
    print(f"[DEBUG] dataset em {path}")
    for name in ("lung_aca", "lung_n", "lung_scc"):
        total = sum(1 for _ in path.rglob(f"{name}/*.jpeg"))
        print(f"[DEBUG] {name}: {total} imagens (esperado: 5000)")

    target = ROOT / "external" / "LC25000-clean"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", GROUPS_REPO, str(target)], check=True)
    csv = target / "kaggle" / "lc25000_image_groups.csv"
    if not csv.exists():
        raise FileNotFoundError(csv)
    print(f"[DEBUG] anotacoes de grupo em {csv}")


if __name__ == "__main__":
    main()
