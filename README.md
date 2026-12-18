# ⚽ Mesa Tática IA — Previsão de xG Calibrada & Simulador Chute vs. Passe

Mesa tática interativa em HTML5 `<canvas>` (otimizada para desktop e tablet) integrada a um pipeline de Machine Learning treinado com dados reais do **StatsBomb Open Data** (**7.389 finalizações** de 294 jogos em 6 grandes competições).

O projeto combina:
- **Modelo de Expected Goals (xG) calibrado** que alcançou **Brier Score `0.0828`** na Copa do Mundo 2022 (superando a referência oficial do StatsBomb de `0.0829`, sem vazamento de dados).
- **Motor tático `CHUTE vs. PASSE`** com checagem de impedimento e estimativa de risco de interceptação do passe.
- **Visualizador interativo (`index.html`)** com replay animado, **Modo "E se?"**, **Drag-and-Drop de defensores/goleiro**, **Shot Map**, **Explicabilidade** e suporte opcional a **IA ao vivo via FastAPI**.

---

## 📈 Evolução do Modelo de Machine Learning

Avaliação rigorosa nos **1.494 chutes da Copa do Mundo 2022** (*5-fold StratifiedKFold out-of-fold*, sem vazamento de dados):

| Etapa / Modelo | Dataset de Treino | Brier Score (↓) | Log Loss (↓) | ROC-AUC (↑) |
| :--- | :--- | ---: | ---: | ---: |
| Baseline (`RandomForest`, 12 features) | Copa 2022 (1.494 chutes) | 0.0900 | 0.3105 | 0.8114 |
| Ciclo 4 / AutoML (`HGB_lr0.03_d3 + cal_sigmoid`, 15 features) | Copa 2022 (1.494 chutes) | 0.0860 | 0.2970 | 0.8214 |
| Ciclo 7 (`HGB_lr0.03_d4_leaves15_raw`, 15 features) | Expandido (7.389 chutes) | 0.0836 | 0.2867 | 0.8415 |
| **Ciclo 12 — Vencedor (`PolyLogReg`, 15 features)** | **Expandido (7.389 chutes)** | **0.0828** | **0.2839** | **0.8403** |
| *Referência: StatsBomb xG Oficial* | *Modelo proprietário* | *0.0829* | *0.2836* | *0.8440* |

> **Dataset expandido (`7.389` finalizações):** Copa do Mundo 2018 (`1.706`), Copa do Mundo 2022 (`1.494`), Euro 2024 (`1.340`), Euro 2020 (`1.289`), Copa América 2024 (`790`) e La Liga 2020/21 (`770`).

---

## 🧠 Motor Tático (`CHUTE vs. PASSE`)

### Feature Engineering (15 features vencedoras)
Além das 12 features base (`x`, `y`, `dist_gol`, `angulo_gol`, `sob_pressao`, `pe_direito`, `pe_esquerdo`, `eh_penalti`, `def_mais_proximo`, `def_no_cone`, `gk_dist_gol`, `aliados_na_frente`), a seleção automática validou **3 features adicionais**:
- `angulo_abertura_gol` — ângulo geométrico real de abertura entre as duas traves `(120, 36)` e `(120, 44)`.
- `eh_cabeca_outro` — indicador de finalização de cabeça ou outra parte do corpo.
- `dist_x_cone` — interação entre distância ao gol e quantidade de adversários no cone de chute.

### Simulação Contrafactual de Passe
Para cada lance com `shot_freeze_frame`:
1. **Checagem de impedimento:** calcula a linha do penúltimo adversário (contando o goleiro) e descarta aliados impedidos no campo de ataque (`x > 60`, `aliado_x > chutador_x`, `aliado_x > linha_impedimento + 0.3`).
2. **Espaço e linha de passe:** verifica se o aliado está livre de marcação (`raio > 5.0 m`) e sem adversário interceptando o segmento de passe (`margem > 2.0 m`).
3. **Risco de interceptação (`prob_passe_ok`):** estima a chance do passe chegar limpo (`45%` a `98%`) com base na distância do passe (`dist_passe`) e na menor distância de um marcador à trajetória.
4. **xG ajustado e decisão:** calcula `prob_gol_se_passe_ajustado = prob_gol_se_passe * prob_passe_ok` e `delta_passe_chute = prob_gol_se_passe_ajustado - prob_gol_ia`. Recomenda **`PASSE`** quando `delta_passe_chute >= +3.0 pp`; caso contrário, **`CHUTE`**.

---

## 🖥️ Recursos da Mesa Tática (`index.html`)

- **Replay animado em `<canvas>` 900×600:** trajetória da bola, cone de chute, anel de pressão, `freeze_frame` completo, partículas de gol e tooltip com nome/papel ao passar o mouse ou tocar.
- **Modo "E se?" interativo:** clique em qualquer aliado azul no campo para simular o passe, visualizar o novo cone de chute, defensores bloqueando o ângulo e (com a API local ligada) o xG ao vivo do `PolyLogReg`.
- **Drag-and-Drop de defensores e goleiro:** arraste zagueiros ou o goleiro no campo para testar reposicionamentos com recálculo geométrico instantâneo (e xG simulado ao vivo via FastAPI), com botão **Restaurar posições**.
- **Explicabilidade da IA:** 4 mini-barras dinâmicas explicando os fatores da decisão (corredor/cone, distância e ângulo, posição do goleiro e qualidade do passe).
- **🗺️ Shot Map interativo:** mapa de finalizações em meio-campo com tamanho proporcional ao xG, cores para gol/não gol, anel dourado para recomendações `PASSE`, tooltip e clique direto para abrir o lance.
- **📊 Modal de Estatísticas:** resumo dinâmico de gols reais, xG médio (IA vs. StatsBomb), MAE e tabela por competição.
- **Controles ao vivo & Tablet UX:** sliders em tempo real (`FREE_ALLY_RADIUS` e `PASS_LANE_MARGIN`), filtros por **Competição**, **Seleção**, **Apenas gols** e **Decisão IA**, ordenação inteligente e modo **Tela cheia** com meta tags PWA.

---

## 🚀 Como Rodar Localmente

### 1. Modo Offline (somente visualizador com os 64 lances curados)
Na raiz do projeto, inicie um servidor HTTP simples e abra no navegador:

```bash
python -m http.server 8000
```

Acesse: `http://localhost:8000`

### 2. Modo com IA ao Vivo (FastAPI para Modo "E se?" e Drag-and-Drop)
Instale as dependências e suba a API local na porta `8001`:

```bash
pip install -r requirements.txt
uvicorn api_xg:app --port 8001
```

Com a API rodando, recarregue `http://localhost:8000` — o visualizador detecta `/health` automaticamente e passa a calcular o xG em tempo real usando `melhor_modelo_xg.joblib`.

### 3. Reproduzir / Atualizar Dados e Modelos (opcional)
```bash
python baixar_mais_dados.py       # Coleta 7.389 chutes do StatsBomb Open Data
python experimento_ensemble.py    # Treina e valida o PolyLogReg (Brier 0.0828)
python exportar_multicomp.py      # Gera lances_ia.json (64 lances de 4 torneios)
```

---

## 📁 Estrutura de Arquivos

```text
.
├── index.html                  # Mesa tática interativa (Canvas, Shot Map, Modo "E se?", Drag-and-Drop)
├── api_xg.py                   # Backend FastAPI (/health e /prever_xg) para xG ao vivo
├── melhor_modelo_xg.joblib     # Modelo campeão PolyLogReg (15 features, Brier 0.0828)
├── lances_ia.json              # Curadoria multi-competição (64 lances: Copa 22, Euro 24, Copa América 24, Copa 18)
├── baixar_mais_dados.py        # Extração paralela de chutes do StatsBomb Open Data
├── gerar_copa_e_treinar.py     # Pipeline original da Copa 2022 + integração com modelo vencedor
├── exportar_multicomp.py       # Exportador multi-competição (8 CHUTE + 8 PASSE por torneio)
├── auto_evoluir_ml.py          # Seleção automática de features, modelos e calibração (Copa 2022)
├── evoluir_com_mais_dados.py   # Treino/avaliação com dataset expandido (Ciclo 7)
├── experimento_ensemble.py     # Experimento de features, ensembles e PolyLogReg (Ciclo 12)
├── relatorio_evolucao.md       # Relatório de Feature Engineering e AutoML
├── relatorio_ciclo7.md         # Relatório do dataset expandido (7.389 chutes)
├── relatorio_ciclo12.md        # Relatório do modelo campeão PolyLogReg (Brier 0.0828)
├── requirements.txt            # Dependências Python
└── .gitignore                  # Regras de arquivos ignorados pelo Git
```

---

*Dados fornecidos gratuitamente pelo [StatsBomb Open Data](https://github.com/statsbomb/open-data).*
