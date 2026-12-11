#!/usr/bin/env bash
# Roda o pipeline completo, na ordem. Execute com o ambiente Python ja ativado.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

run() { echo "== $*"; python "$@" 2>&1 | tee "logs/$(basename "$1" .py).log"; }

run scripts/00_baixar_dataset.py
run steps/01_criar_folders.py
run steps/02_criar_cache.py
run steps/07_auditoria_independente.py --config configs/audit_v1.yaml
run steps/09_unir_grupos.py --config configs/merge_v1.yaml
python steps/07_auditoria_independente.py --config configs/audit_v2.yaml 2>&1 | tee logs/07_auditoria_v2.log
run steps/04_treinar_tudo.py --config configs/train_v3.yaml
run steps/05_avaliar.py --config configs/eval_v2.yaml
run steps/06_mapa_dataset.py --config configs/report_v2.yaml
run steps/08_figuras_artigo.py --config configs/figures_v2.yaml
run steps/10_extrair_gradcam.py --config configs/gradcam_v1.yaml
run steps/11_metricas_intersecao.py --config configs/overlap_v1.yaml
run steps/12_figuras_gradcam.py --config configs/figures_cam_v1.yaml
run steps/13_teste_ocultacao.py --config configs/occlusion_v1.yaml
