# Relatório Ciclo 12 — Experimento de Features & Ensembles (xG Tático)

- **Dataset:** `dataset_expandido_xg.csv` (7389 finalizações | Copa 2022 = 1494 | Externos = 5895)
- **Protocolo:** mesmo 5-fold `StratifiedKFold` sem vazamento do Ciclo 7 (avaliação final nos 1.494 chutes da Copa 2022)
- **Tempo total:** 118.0s

## 1. Comparação Direta na Copa 2022 (1.494 chutes)

| Modelo | Brier Score (↓) | Log Loss (↓) | ROC-AUC (↑) | xG médio (%) | MAE vs StatsBomb |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Ciclo 7 (`HGB_lr0.03_d4_leaves15_raw`) | 0.0836 | 0.2867 | 0.8415 | 12.05% | 3.64 pp |
| **Vencedor Ciclo 12 (`PolyLogReg`)** | **0.0828** | **0.2839** | **0.8403** | **12.13%** | **3.56 pp** |
| Vencedor Ciclo 12 Zero-Shot (só externos) | 0.0833 | 0.2846 | 0.8401 | 11.90% | 3.54 pp |
| StatsBomb xG Oficial | 0.0829 | 0.2836 | 0.8440 | 12.58% | 0.00 pp |

- **Ganho vs. Ciclo 7:** Brier `-0.0008` | Log Loss `-0.0028` | ROC-AUC `-0.0013`
- **Distância para o StatsBomb oficial:** Brier `-0.0001` | Log Loss `+0.0003` | ROC-AUC `-0.0038`
- **Atualizou `melhor_modelo_xg.joblib`?** SIM — salvo em `melhor_modelo_xg.joblib` (100% compatível com as 15 features)

## 2. Teste de Novas Features Geométricas/Táticas (sobre HGB atual)

| Feature testada | Brier (↓) | Δ Brier | Log Loss (↓) | ROC-AUC (↑) |
| :--- | ---: | ---: | ---: | ---: |
| `angulo_x_sem_cone` | 0.0833 | -0.0004 | 0.2855 | 0.8426 |
| `razao_def_cone_dist` | 0.0836 | -0.0001 | 0.2866 | 0.8413 |
| `pressao_e_perto_gol` | 0.0838 | +0.0002 | 0.2871 | 0.8408 |
| `gk_pos_relativa` | 0.0843 | +0.0006 | 0.2889 | 0.8377 |
| `log_dist_gol` | 0.0836 | +0.0000 | 0.2867 | 0.8415 |

## 3. Ranking de Modelos & Ensembles (5-fold CV+Externos na Copa 2022)

| Candidato | Brier (↓) | Log Loss (↓) | ROC-AUC (↑) | MAE vs StatsBomb |
| :--- | ---: | ---: | ---: | ---: |
| `PolyLogReg` | 0.0828 | 0.2839 | 0.8403 | 3.56 pp |
| `Vote_HGB_SplineLR (2:1)` | 0.0835 | 0.2850 | 0.8422 | 3.30 pp |
| `Vote_2HGB_RF_PolyLR (3:2:1:1)` | 0.0835 | 0.2847 | 0.8431 | 3.34 pp |
| `Vote_2HGB_RF_SplineLR (2:2:1:1)` | 0.0835 | 0.2852 | 0.8426 | 3.37 pp |
| `Vote_HGB_RF_SplineLR (3:1:1)` | 0.0836 | 0.2854 | 0.8417 | 3.33 pp |
| `HGB_atual (ref Ciclo 7)` | 0.0836 | 0.2867 | 0.8415 | 3.64 pp |
| `Vote_2HGB_RF_PolyLR (3:2:1:1) + cal_sigmoid` | 0.0837 | 0.2851 | 0.8425 | 3.44 pp |
| `Vote_HGB_SplineLR (2:1) + cal_sigmoid` | 0.0837 | 0.2854 | 0.8417 | 3.38 pp |
| `Vote_HGB_ET_SplineLR (3:1:1)` | 0.0838 | 0.2858 | 0.8415 | 3.35 pp |
| `HGB_l2_d4_leaves12` | 0.0838 | 0.2870 | 0.8395 | 3.54 pp |
| `HGB_l2_d3` | 0.0840 | 0.2863 | 0.8415 | 3.44 pp |
| `SplineLogReg` | 0.0843 | 0.2870 | 0.8403 | 3.45 pp |
