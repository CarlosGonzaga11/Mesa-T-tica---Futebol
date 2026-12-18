# Relatório de Evolução Automática de ML (xG Tático — Copa 2022)

- **Dataset:** `copa_2022_tatico.csv` (1494 finalizações | taxa real de gols: `13.05%`)
- **Validação:** `StratifiedKFold` (5 folds, out-of-fold sem data leakage)
- **Critério de seleção:** menor **Brier Score** (ganho mínimo `>= 0.0002`), desempate por **Log Loss** e **ROC-AUC**
- **Rodadas executadas:** 20 (tempo total: 35.9s)
- **Early stopping acionado:** Fase FE = `Não` | Fase Modelos = `Sim`

## 1. Modelo Vencedor
- **Vencedor:** `HGB_lr0.03_d3 + cal_sigmoid`
- **Arquivo salvo:** `melhor_modelo_xg.joblib` (15 features)

## 2. Comparação Direta: Baseline vs. Modelo Vencedor vs. StatsBomb xG Oficial

| Modelo | Brier Score (↓) | Log Loss (↓) | ROC-AUC (↑) | xG médio (%) | MAE vs StatsBomb |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline (12 features, RF ref) | 0.0900 | 0.3105 | 0.8114 | 13.14% | 5.30 pp |
| **Vencedor (`HGB_lr0.03_d3 + cal_sigmoid`)** | **0.0860** | **0.2970** | **0.8214** | **13.01%** | **5.17 pp** |
| StatsBomb xG Oficial | 0.0829 | 0.2836 | 0.8440 | 12.58% | 0.00 pp |

- **Ganho sobre o baseline:** Brier `-0.0040` | Log Loss `-0.0135` | ROC-AUC `+0.0100`
- **Distância para o StatsBomb oficial:** Brier `+0.0031` | Log Loss `+0.0134` | ROC-AUC `-0.0226`

## 3. Feature Engineering Automática

### Features Aceitas (melhoraram a CV)
- **`angulo_abertura_gol`** (`ΔBrier = -0.0011`): Ângulo geométrico de abertura entre as duas traves (rad)
- **`eh_cabeca_outro`** (`ΔBrier = -0.0005`): Indicador de finalização de cabeça / outra parte do corpo
- **`dist_x_cone`** (`ΔBrier = -0.0003`): Interação distância x adversários no cone de chute

### Features Descartadas
- `inv_dist_gol` (`ΔBrier = +0.0002`): Inverso da distância ao gol: 1 / (dist_gol + 1)
- `gk_ratio_dist` (`ΔBrier = -0.0002`): Razão posição do goleiro / distância do chute
- `pressao_x_def` (`ΔBrier = +0.0004`): Interação sob pressão x distância do defensor mais próximo
- `centralidade` (`ΔBrier = +0.0005`): Distância lateral ao eixo central do gol |y - 40|
- `angulo_rad` (`ΔBrier = +0.0008`): Ângulo para o gol convertido em radianos
- `eh_falta` (`ΔBrier = -0.0001`): Indicador de cobrança de falta direta

### Lista Final de Features Vencedoras
`x, y, dist_gol, angulo_gol, sob_pressao, pe_direito, pe_esquerdo, eh_penalti, def_mais_proximo, def_no_cone, gk_dist_gol, aliados_na_frente, angulo_abertura_gol, eh_cabeca_outro, dist_x_cone`

## 4. Artefatos Gerados
- `evolucao_log.csv` — histórico completo de todas as rodadas
- `melhor_modelo_xg.joblib` — modelo vencedor treinado + lista exata de features
- `relatorio_evolucao.md` — este relatório
