# Multi-network Grad-CAM intersection for lung histopathology

[Versão em português](README_pt.md)

Code for the paper *Deep Learning-Based Classification and Interpretability of Lung Cancer in
Histopathological Images*. Four networks (ResNet18, VGG16, DenseNet121, EfficientNet-B0) classify the lung
images of LC25000 (adenocarcinoma, squamous cell carcinoma, normal tissue). Each Grad-CAM map is binarised
(τ = 0.6) and the shared region is the intersection of the four.

The notebook `histograma-intersecao-tcc.ipynb` is the earlier analysis, with a random per-image split. It is
kept for the record; **do not use its numbers**.

## Pipeline overview

![pipeline](docs/pipeline_en.png)

## 1. Requirements

Linux, Python 3, an NVIDIA GPU with `nvidia-smi` (training picks the GPU with the most free memory), `git`.

```bash
git clone https://github.com/HitoshiSatoo/interseccao_mult_model
cd interseccao_mult_model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Package versions in `requirements.txt` are not pinned.

## 2. Download the images and the group annotations

```bash
cd interseccao_mult_model
python scripts/00_baixar_dataset.py
```

| What | Source | Destination |
|---|---|---|
| LC25000 images (we use the 15,000 lung images) | [Kaggle: andrewmvd](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images) | `data/kagglehub/` |
| Source group of each image (`lc25000_image_groups.csv`) | [GeorgeBatch/LC25000-clean](https://github.com/GeorgeBatch/LC25000-clean) | `external/LC25000-clean/` |

If Kaggle asks for authentication, create a token under *Settings → API*. Never commit it.
If the download is not `versions/1`, edit `images_root` in `configs/split_v1.yaml` and `split_v2.yaml`.

## 3. Group-wise splitting

LC25000 was built by augmenting 750 lung images, so a random per-image split puts rotated or mirrored copies
of the same picture in both training and test.

1. **Published annotations** (step 01): each image gets the `group_id` of Batchkala et al.; five folders are
   stratified by class and grouped by `group_id` (`StratifiedGroupKFold`). 740 groups.
2. **Independent audit** (step 07): looks for the same picture across folders without using the groups. A
   ResNet50 proposes candidates and SIFT with RANSAC confirms them; the threshold comes from pairs of different
   classes. Our run still found 1,098 suspect pairs (343 images).
3. **Group merging** (step 09): groups showing the same field are merged (740 → 705) and folders rebuilt.
4. **Second audit** (step 07, `audit_v2`): 0 suspect pairs. It uses the same detector as the merging, so it is
   not independent proof that no duplicate remains.

LC25000 has no patient or slide identifiers, so a patient-level split is not possible.
In each round one folder is test, another is validation and the rest are training.

## 4. Running

```bash
cd interseccao_mult_model
tmux new -s lung 'bash scripts/rodar_tudo.sh; exec bash'
```

Or step by step. **Pass the `--config` shown**: some script defaults point to older versions.

| Order | Script | Config | Purpose | Output |
|---|---|---|---|---|
| 1 | `steps/01_criar_folders.py` | `split_v1` | split by published groups | `outputs/folders_split_v1.csv` |
| 2 | `steps/02_criar_cache.py` | `data_v2` | resize all images to 224 × 224 once | `data/cache_224/` |
| 3 | `steps/07_auditoria_independente.py` | `audit_v1` | audit of the published split | `outputs/audit_v1/` |
| 4 | `steps/09_unir_grupos.py` | `merge_v1` | merge groups, rebuild folders | `outputs/folders_split_v2.csv` |
| 5 | `steps/07_auditoria_independente.py` | `audit_v2` | check the new split | `outputs/audit_v2/` |
| 6 | `steps/04_treinar_tudo.py` (calls `03_treinar.py`) | `train_v3` | 4 networks × 5 folders | `outputs/train_v3/` |
| 7 | `steps/05_avaliar.py` | `eval_v2` | metrics, 95% group bootstrap intervals | `outputs/eval_v2/` |
| 8 | `steps/06_mapa_dataset.py` | `report_v2` | dataset and leakage map | `outputs/report_v2/` |
| 9 | `steps/08_figuras_artigo.py` | `figures_v2` | confusion matrices, per-class table | `outputs/overleaf/` |
| 10 | `steps/10_extrair_gradcam.py` | `gradcam_v1` | Grad-CAM maps | `outputs/gradcam_v1/` |
| 11 | `steps/11_metricas_intersecao.py` | `overlap_v1` | IoU, shared area, τ sensitivity, ablation | `outputs/overlap_v1/` |
| 12 | `steps/12_figuras_gradcam.py` | `figures_cam_v1` | 2D figures, 3D reliefs, histograms | `outputs/overleaf/` |
| 13 | `steps/13_teste_ocultacao.py` | `occlusion_v1` | confidence drop when the shared region is hidden | `outputs/occlusion_v1/` |

Grad-CAM layers: `layer4[-1]` (ResNet18), `features[-1]` (VGG16), `features.norm5` (DenseNet121),
`features[-1]` (EfficientNet-B0).

## 5. Layout

`utils/` pure and I/O functions; `steps/` one script per stage; `configs/` versioned parameters (`train_v1`,
`train_v2`, `eval_v1`, `report_v1`, `figures_v1` predate the group merging and are kept as history).
`data/`, `external/`, `outputs/`, `logs/` are created at run time and ignored by Git. Code comments and log
messages are in Portuguese. The data loader uses `num_workers=0` (restriction of the machine used).

## 6. References

- Borkowski AA et al. *Lung and Colon Cancer Histopathological Image Dataset (LC25000)*. arXiv:1912.12142, 2019.
- Batchkala G, Li B, Rittscher J. *Evaluating histopathology foundation models for few-shot tissue clustering:
  an application to LC25000 augmented dataset cleaning*. DEMI/MICCAI 2024. doi:10.1007/978-3-031-73748-0_2

Repeat training with other seeds (`configs/seeds_v1.yaml`): `python steps/14_repetir_sementes.py`

Compare the consensus regions between seeds: `python steps/15_regioes_por_semente.py`

Figures showing the variation between seeds: `python steps/16_figuras_sementes.py`

Regions present in all seeds, with example figures: `python steps/17_regioes_comuns.py`
