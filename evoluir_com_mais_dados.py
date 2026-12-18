import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

DATASET_CSV = "dataset_expandido_xg.csv"
MODEL_PATH = "melhor_modelo_xg.joblib"
REPORT_PATH = "relatorio_ciclo7.md"

N_SPLITS = 5
RANDOM_STATE = 42

# Referências do Ciclo anterior (somente Copa 2022) e StatsBomb xG oficial
ANTIGO_COPA22 = {
    "brier_score": 0.0860,
    "log_loss": 0.2970,
    "roc_auc": 0.8214,
}

FEATURES_15 = [
    "x",
    "y",
    "dist_gol",
    "angulo_gol",
    "sob_pressao",
    "pe_direito",
    "pe_esquerdo",
    "eh_penalti",
    "def_mais_proximo",
    "def_no_cone",
    "gk_dist_gol",
    "aliados_na_frente",
    "angulo_abertura_gol",
    "eh_cabeca_outro",
    "dist_x_cone",
]


def avaliar_copa22_sem_vazamento(
    estimator,
    df_c22: pd.DataFrame,
    df_ext: pd.DataFrame,
    cv: StratifiedKFold,
    usar_copa_no_treino: bool = True,
) -> dict:
    """
    Avalia rigorosamente nos 1.494 chutes da Copa 2022 sem vazamento de dados:
    - usar_copa_no_treino=True: cada fold treina em (4/5 da Copa 2022 + 100% dos dados externos) e valida no 1/5 restante da Copa 2022.
    - usar_copa_no_treino=False: treina 100% nos dados externos e testa zero-shot nos 1.494 chutes da Copa 2022.
    """
    X_c22 = df_c22[FEATURES_15]
    y_c22 = df_c22["sucesso"].astype(int).to_numpy()
    sb_c22 = np.clip(df_c22["xg_statsbomb"].astype(float).to_numpy() / 100.0, 1e-6, 1.0 - 1e-6)

    X_ext = df_ext[FEATURES_15]
    y_ext = df_ext["sucesso"].astype(int).to_numpy()

    if usar_copa_no_treino:
        oof = np.zeros(len(y_c22), dtype=float)
        for tr_idx, va_idx in cv.split(X_c22, y_c22):
            X_tr = pd.concat([X_ext, X_c22.iloc[tr_idx]], ignore_index=True)
            y_tr = np.concatenate([y_ext, y_c22[tr_idx]])
            est = clone(estimator)
            est.fit(X_tr, y_tr)
            oof[va_idx] = est.predict_proba(X_c22.iloc[va_idx])[:, 1]
        probs = oof
    else:
        est = clone(estimator)
        est.fit(X_ext, y_ext)
        probs = est.predict_proba(X_c22)[:, 1]

    probs_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return {
        "brier_score": float(brier_score_loss(y_c22, probs)),
        "log_loss": float(log_loss(y_c22, probs_clip)),
        "roc_auc": float(roc_auc_score(y_c22, probs)),
        "xg_medio_pct": float(probs.mean() * 100.0),
        "mae_vs_sb_pp": float(np.mean(np.abs(probs - sb_c22)) * 100.0),
    }


def main():
    t0 = time.time()
    print(f"Carregando '{DATASET_CSV}'...")
    df = pd.read_csv(DATASET_CSV)
    df = df.dropna(subset=FEATURES_15 + ["sucesso", "xg_statsbomb"]).reset_index(drop=True)

    df_c22 = df[df["origem_comp"] == "Copa_2022"].reset_index(drop=True)
    df_ext = df[df["origem_comp"] != "Copa_2022"].reset_index(drop=True)

    y_c22 = df_c22["sucesso"].astype(int).to_numpy()
    sb_c22 = np.clip(df_c22["xg_statsbomb"].astype(float).to_numpy() / 100.0, 1e-6, 1.0 - 1e-6)
    sb_metrics = {
        "brier_score": float(brier_score_loss(y_c22, sb_c22)),
        "log_loss": float(log_loss(y_c22, sb_c22)),
        "roc_auc": float(roc_auc_score(y_c22, sb_c22)),
        "xg_medio_pct": float(sb_c22.mean() * 100.0),
    }

    print(
        f"Dataset expandido pronto: {len(df)} chutes totais "
        f"(Copa_2022={len(df_c22)} | Externos={len(df_ext)})"
    )
    print(
        f"StatsBomb xG oficial na Copa 2022 -> Brier: {sb_metrics['brier_score']:.4f} | "
        f"LogLoss: {sb_metrics['log_loss']:.4f} | AUC: {sb_metrics['roc_auc']:.4f}"
    )

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    candidatos = [
        (
            "HGB_lr0.03_d3 + cal_sigmoid",
            CalibratedClassifierCV(
                estimator=HistGradientBoostingClassifier(
                    learning_rate=0.03, max_depth=3, min_samples_leaf=20, max_iter=200, random_state=RANDOM_STATE
                ),
                method="sigmoid",
                cv=3,
            ),
        ),
        (
            "HGB_lr0.03_d4 + cal_sigmoid",
            CalibratedClassifierCV(
                estimator=HistGradientBoostingClassifier(
                    learning_rate=0.03, max_depth=4, min_samples_leaf=25, max_iter=250, random_state=RANDOM_STATE
                ),
                method="sigmoid",
                cv=3,
            ),
        ),
        (
            "HGB_lr0.03_d4_leaves15 + cal_sigmoid",
            CalibratedClassifierCV(
                estimator=HistGradientBoostingClassifier(
                    learning_rate=0.03, max_depth=4, max_leaf_nodes=15, min_samples_leaf=25, max_iter=250, random_state=RANDOM_STATE
                ),
                method="sigmoid",
                cv=3,
            ),
        ),
        (
            "HGB_lr0.03_d3_raw (sem cal)",
            HistGradientBoostingClassifier(
                learning_rate=0.03, max_depth=3, min_samples_leaf=20, max_iter=200, random_state=RANDOM_STATE
            ),
        ),
        (
            "HGB_lr0.03_d4_leaves15_raw (sem cal)",
            HistGradientBoostingClassifier(
                learning_rate=0.03, max_depth=4, max_leaf_nodes=15, min_samples_leaf=25, max_iter=250, random_state=RANDOM_STATE
            ),
        ),
    ]

    print("\n=== AVALIAÇÃO NA COPA 2022 (5-FOLD CV AUGMENTED COM DADOS EXTERNOS — SEM VAZAMENTO) ===")
    resultados = []
    for nome, est in candidatos:
        res_cv = avaliar_copa22_sem_vazamento(est, df_c22, df_ext, cv, usar_copa_no_treino=True)
        res_zero = avaliar_copa22_sem_vazamento(est, df_c22, df_ext, cv, usar_copa_no_treino=False)
        resultados.append((nome, est, res_cv, res_zero))
        print(
            f"  - {nome:38s} | CV+Ext: Brier={res_cv['brier_score']:.4f}, LogLoss={res_cv['log_loss']:.4f}, AUC={res_cv['roc_auc']:.4f} "
            f"| ZeroShot: Brier={res_zero['brier_score']:.4f}, AUC={res_zero['roc_auc']:.4f}"
        )

    resultados.sort(key=lambda item: (item[2]["brier_score"], item[2]["log_loss"], -item[2]["roc_auc"]))
    melhor_nome, melhor_est, melhor_cv, melhor_zero = resultados[0]

    venceu_anterior = melhor_cv["brier_score"] < ANTIGO_COPA22["brier_score"]

    if venceu_anterior:
        modelo_final = clone(melhor_est)
        modelo_final.fit(df[FEATURES_15], df["sucesso"].astype(int).to_numpy())
        artefato = {
            "modelo": modelo_final,
            "nome_modelo": f"{melhor_nome} (Dataset Expandido: {len(df)} chutes)",
            "features": FEATURES_15,
            "metricas_cv": melhor_cv,
            "metricas_zero_shot_copa22": melhor_zero,
            "benchmark_statsbomb": sb_metrics,
            "origem_treino": df["origem_comp"].value_counts().to_dict(),
        }
        joblib.dump(artefato, MODEL_PATH)
        status_save = f"SIM — salvo em `{MODEL_PATH}` (treinado nos {len(df)} chutes)"
    else:
        status_save = f"NÃO — mantido o `{MODEL_PATH}` anterior (Brier {ANTIGO_COPA22['brier_score']:.4f})"

    contagens = df["origem_comp"].value_counts()
    linhas_md = [
        "# Relatório Ciclo 7 — Expansão do Dataset (StatsBomb Open Data)",
        "",
        f"- **Dataset expandido:** `{DATASET_CSV}` (**{len(df)}** finalizações de **{df['match_id'].nunique()}** jogos)",
        f"- **Validação na Copa 2022 ({len(df_c22)} chutes):** 5-fold `StratifiedKFold` sem vazamento (cada fold treina em 4/5 da Copa 2022 + 100% dos {len(df_ext)} chutes externos) e teste *zero-shot* (treinando apenas nos dados externos).",
        f"- **Tempo de treino/avaliação:** {time.time() - t0:.1f}s",
        "",
        "## 1. Composição do Dataset Expandido",
        "",
        "| Competição (`origem_comp`) | Chutes |",
        "| :--- | ---: |",
    ]
    for comp_nome, qtd in contagens.items():
        linhas_md.append(f"| {comp_nome} | {qtd} |")

    linhas_md.extend([
        "",
        "## 2. Comparação Direta na Copa 2022 (1.494 chutes)",
        "",
        "| Modelo | Brier Score (↓) | Log Loss (↓) | ROC-AUC (↑) | xG médio (%) | MAE vs StatsBomb |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Modelo anterior (só Copa 2022) | {ANTIGO_COPA22['brier_score']:.4f} | {ANTIGO_COPA22['log_loss']:.4f} | {ANTIGO_COPA22['roc_auc']:.4f} | 13.01% | 5.17 pp |",
        f"| **Novo vencedor CV+Externos (`{melhor_nome}`)** | **{melhor_cv['brier_score']:.4f}** | **{melhor_cv['log_loss']:.4f}** | **{melhor_cv['roc_auc']:.4f}** | **{melhor_cv['xg_medio_pct']:.2f}%** | **{melhor_cv['mae_vs_sb_pp']:.2f} pp** |",
        f"| Novo vencedor Zero-Shot (só externos) | {melhor_zero['brier_score']:.4f} | {melhor_zero['log_loss']:.4f} | {melhor_zero['roc_auc']:.4f} | {melhor_zero['xg_medio_pct']:.2f}% | {melhor_zero['mae_vs_sb_pp']:.2f} pp |",
        f"| StatsBomb xG Oficial | {sb_metrics['brier_score']:.4f} | {sb_metrics['log_loss']:.4f} | {sb_metrics['roc_auc']:.4f} | {sb_metrics['xg_medio_pct']:.2f}% | 0.00 pp |",
        "",
        f"- **Ganho vs. modelo anterior:** Brier `{melhor_cv['brier_score'] - ANTIGO_COPA22['brier_score']:+.4f}` | Log Loss `{melhor_cv['log_loss'] - ANTIGO_COPA22['log_loss']:+.4f}` | ROC-AUC `{melhor_cv['roc_auc'] - ANTIGO_COPA22['roc_auc']:+.4f}`",
        f"- **Distância restante para StatsBomb oficial:** Brier `{melhor_cv['brier_score'] - sb_metrics['brier_score']:+.4f}` | Log Loss `{melhor_cv['log_loss'] - sb_metrics['log_loss']:+.4f}` | ROC-AUC `{melhor_cv['roc_auc'] - sb_metrics['roc_auc']:+.4f}`",
        f"- **Atualizou `melhor_modelo_xg.joblib`?** {status_save}",
        "",
        "## 3. Todos os Candidatos Avaliados (CV+Externos na Copa 2022)",
        "",
        "| Candidato | Brier (↓) | Log Loss (↓) | ROC-AUC (↑) | Zero-Shot Brier |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for nome, _, r_cv, r_z in resultados:
        linhas_md.append(
            f"| `{nome}` | {r_cv['brier_score']:.4f} | {r_cv['log_loss']:.4f} | {r_cv['roc_auc']:.4f} | {r_z['brier_score']:.4f} |"
        )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_md) + "\n")

    print(f"\nRelatório salvo em '{REPORT_PATH}'.")
    print(f"Vencedor: {melhor_nome} -> Brier={melhor_cv['brier_score']:.4f} | LogLoss={melhor_cv['log_loss']:.4f} | AUC={melhor_cv['roc_auc']:.4f}")
    print(f"Atualizou '{MODEL_PATH}'? {status_save}")


if __name__ == "__main__":
    main()
