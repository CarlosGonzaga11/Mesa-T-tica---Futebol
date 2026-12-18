# Relatório Ciclo 7 — Expansão do Dataset (StatsBomb Open Data)

- **Dataset expandido:** `dataset_expandido_xg.csv` (**7389** finalizações de **294** jogos)
- **Validação na Copa 2022 (1494 chutes):** 5-fold `StratifiedKFold` sem vazamento (cada fold treina em 4/5 da Copa 2022 + 100% dos 5895 chutes externos) e teste *zero-shot* (treinando apenas nos dados externos).
- **Tempo de treino/avaliação:** 25.9s

## 1. Composição do Dataset Expandido

| Competição (`origem_comp`) | Chutes |
| :--- | ---: |
| Copa_2018 | 1706 |
| Copa_2022 | 1494 |
| Euro_2024 | 1340 |
| Euro_2020 | 1289 |
| Copa_America_2024 | 790 |
| La_Liga_20_21 | 770 |

## 2. Comparação Direta na Copa 2022 (1.494 chutes)

| Modelo | Brier Score (↓) | Log Loss (↓) | ROC-AUC (↑) | xG médio (%) | MAE vs StatsBomb |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Modelo anterior (só Copa 2022) | 0.0860 | 0.2970 | 0.8214 | 13.01% | 5.17 pp |
| **Novo vencedor CV+Externos (`HGB_lr0.03_d4_leaves15_raw (sem cal)`)** | **0.0836** | **0.2867** | **0.8415** | **12.05%** | **3.64 pp** |
| Novo vencedor Zero-Shot (só externos) | 0.0841 | 0.2883 | 0.8382 | 11.74% | 3.74 pp |
| StatsBomb xG Oficial | 0.0829 | 0.2836 | 0.8440 | 12.58% | 0.00 pp |

- **Ganho vs. modelo anterior:** Brier `-0.0024` | Log Loss `-0.0103` | ROC-AUC `+0.0201`
- **Distância restante para StatsBomb oficial:** Brier `+0.0007` | Log Loss `+0.0031` | ROC-AUC `-0.0025`
- **Atualizou `melhor_modelo_xg.joblib`?** SIM — salvo em `melhor_modelo_xg.joblib` (treinado nos 7389 chutes)

## 3. Todos os Candidatos Avaliados (CV+Externos na Copa 2022)

| Candidato | Brier (↓) | Log Loss (↓) | ROC-AUC (↑) | Zero-Shot Brier |
| :--- | ---: | ---: | ---: | ---: |
| `HGB_lr0.03_d4_leaves15_raw (sem cal)` | 0.0836 | 0.2867 | 0.8415 | 0.0841 |
| `HGB_lr0.03_d3_raw (sem cal)` | 0.0840 | 0.2864 | 0.8408 | 0.0849 |
| `HGB_lr0.03_d3 + cal_sigmoid` | 0.0841 | 0.2868 | 0.8404 | 0.0848 |
| `HGB_lr0.03_d4 + cal_sigmoid` | 0.0842 | 0.2873 | 0.8395 | 0.0848 |
| `HGB_lr0.03_d4_leaves15 + cal_sigmoid` | 0.0843 | 0.2878 | 0.8387 | 0.0848 |
