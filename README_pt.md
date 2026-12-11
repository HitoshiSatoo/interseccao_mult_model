# Interseção de mapas Grad-CAM de várias redes em histopatologia de pulmão

[English version](README.md)

Código do artigo *Deep Learning-Based Classification and Interpretability of Lung Cancer in Histopathological Images*.
Quatro redes (ResNet18, VGG16, DenseNet121, EfficientNet-B0) classificam as imagens de pulmão do LC25000
(adenocarcinoma, carcinoma escamoso, tecido normal). Cada mapa Grad-CAM é binarizado (τ = 0,6) e a
região comum é a interseção dos quatro: só fica o que todas as redes apontam.

O notebook `histograma-intersecao-tcc.ipynb` é a análise anterior, com divisão aleatória por imagem. Ele
fica no repositório como registro; **não use seus números**.

## Visão geral do pipeline

![pipeline](docs/pipeline_pt.png)

## 1. Requisitos

- Linux, Python 3, GPU NVIDIA com `nvidia-smi` (o treino escolhe sozinho a GPU com mais memória livre).
- `git` e `pip`.

```bash
git clone https://github.com/HitoshiSatoo/interseccao_mult_model
cd interseccao_mult_model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

As versões em `requirements.txt` não estão fixadas.

## 2. Download dos dados e das anotações de grupo

```bash
cd interseccao_mult_model
python scripts/00_baixar_dataset.py
```

O script faz duas coisas:

| O quê | Origem | Destino |
|---|---|---|
| Imagens LC25000 (usamos as 15.000 de pulmão) | [Kaggle: andrewmvd](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images) | `data/kagglehub/` |
| Grupo de origem de cada imagem (`lc25000_image_groups.csv`) | [GeorgeBatch/LC25000-clean](https://github.com/GeorgeBatch/LC25000-clean) | `external/LC25000-clean/` |

Se o Kaggle pedir autenticação, crie um token em *Settings → API* da sua conta. Nunca o coloque no repositório.
Se a versão baixada não for `versions/1`, ajuste `images_root` em `configs/split_v1.yaml` e `split_v2.yaml`.

## 3. Separação por grupo (por que e como)

O LC25000 foi criado por aumento de dados a partir de 750 imagens de pulmão. Separar imagem por imagem
coloca cópias giradas ou espelhadas da mesma foto no treino e no teste. É como testar um receptor com o
mesmo sinal usado na calibração.

1. **Anotação publicada** (passo 01): cada imagem recebe o `group_id` de Batchkala et al.; os 5 folders são
   estratificados por classe e agrupados por `group_id` (`StratifiedGroupKFold`). São 740 grupos.
2. **Auditoria independente** (passo 07): procura a mesma foto em folders diferentes sem usar os grupos.
   Uma ResNet50 propõe candidatos e o SIFT com RANSAC confirma. O limiar vem de pares de classes diferentes.
   Na nossa execução ainda houve 1.098 pares suspeitos (343 imagens).
3. **União de grupos** (passo 09): grupos que mostram o mesmo campo são unidos (740 → 705) e os folders refeitos.
4. **Nova auditoria** (passo 07, `audit_v2`): 0 pares suspeitos. Ela usa o mesmo detector da união, então não é
   uma prova independente de que não resta nenhuma duplicata.

O LC25000 não identifica pacientes nem lâminas, portanto não há separação por paciente.

Em cada rodada, um folder é teste, outro é validação e os demais são treino.

## 4. Como rodar

Tudo de uma vez, em um terminal com tmux:

```bash
cd interseccao_mult_model
tmux new -s pulmao 'bash scripts/rodar_tudo.sh; exec bash'
```

Ou passo a passo. **Informe o `--config` indicado**: os valores padrão de alguns scripts são de versões antigas.

| Ordem | Script | Config | O que faz | Saída |
|---|---|---|---|---|
| 1 | `steps/01_criar_folders.py` | `split_v1` | divisão pelos grupos publicados | `outputs/folders_split_v1.csv` |
| 2 | `steps/02_criar_cache.py` | `data_v2` | redimensiona as imagens para 224 × 224 uma vez | `data/cache_224/` |
| 3 | `steps/07_auditoria_independente.py` | `audit_v1` | auditoria da divisão publicada | `outputs/audit_v1/` |
| 4 | `steps/09_unir_grupos.py` | `merge_v1` | une grupos e refaz os folders | `outputs/folders_split_v2.csv` |
| 5 | `steps/07_auditoria_independente.py` | `audit_v2` | confere a divisão nova | `outputs/audit_v2/` |
| 6 | `steps/04_treinar_tudo.py` (chama `03_treinar.py`) | `train_v3` | 4 redes × 5 folders | `outputs/train_v3/` |
| 7 | `steps/05_avaliar.py` | `eval_v2` | métricas, intervalos de 95% por bootstrap de grupos | `outputs/eval_v2/` |
| 8 | `steps/06_mapa_dataset.py` | `report_v2` | mapa do dataset e do vazamento | `outputs/report_v2/` |
| 9 | `steps/08_figuras_artigo.py` | `figures_v2` | matrizes de confusão e tabela por classe | `outputs/overleaf/` |
| 10 | `steps/10_extrair_gradcam.py` | `gradcam_v1` | mapas Grad-CAM das 4 redes | `outputs/gradcam_v1/` |
| 11 | `steps/11_metricas_intersecao.py` | `overlap_v1` | IoU, área comum, sensibilidade a τ, ablação | `outputs/overlap_v1/` |
| 12 | `steps/12_figuras_gradcam.py` | `figures_cam_v1` | figuras 2D, relevos 3D, histogramas | `outputs/overleaf/` |
| 13 | `steps/13_teste_ocultacao.py` | `occlusion_v1` | queda de confiança ao ocultar a região comum | `outputs/occlusion_v1/` |

Camadas do Grad-CAM: `layer4[-1]` (ResNet18), `features[-1]` (VGG16), `features.norm5` (DenseNet121),
`features[-1]` (EfficientNet-B0).

## 5. Organização

- `utils/`: funções puras e de leitura/escrita.
- `steps/`: um script por etapa.
- `configs/`: parâmetros versionados (`.yaml`). Os arquivos `train_v1`, `train_v2`, `eval_v1`, `report_v1` e
  `figures_v1` são de rodadas anteriores à união de grupos e ficam como histórico.
- `data/`, `external/`, `outputs/`, `logs/`: criados na execução, fora do Git.

Observação: o carregador de dados usa `num_workers=0`, porque a máquina usada não permitia escrita em
`/dev/shm`. Em outra máquina, aumentar o valor em `utils/datamodule.py` acelera o treino.

## 6. Referências

- Borkowski AA et al. *Lung and Colon Cancer Histopathological Image Dataset (LC25000)*. arXiv:1912.12142, 2019.
- Batchkala G, Li B, Rittscher J. *Evaluating histopathology foundation models for few-shot tissue clustering:
  an application to LC25000 augmented dataset cleaning*. DEMI/MICCAI 2024. doi:10.1007/978-3-031-73748-0_2

Repetir o treino com outras sementes (`configs/seeds_v1.yaml`): `python steps/14_repetir_sementes.py`

Comparar as regiões de consenso entre sementes: `python steps/15_regioes_por_semente.py`

Figuras da variação entre sementes: `python steps/16_figuras_sementes.py`

Regiões presentes em todas as sementes, com figuras de exemplo: `python steps/17_regioes_comuns.py`
