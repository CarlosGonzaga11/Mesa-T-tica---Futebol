import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")

DATASET_CSV = "dataset_expandido_xg.csv"
MODEL_PATH = "melhor_modelo_xg.joblib"
REPORT_PATH = "relatorio_ciclo12.md"

N_SPLITS = 5
RANDOM_STATE = 42
BRIER_ATUAL = 0.0836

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


def adicionar_features_extras(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Cria features geométricas/táticas adicionais para teste controlado."""
    df_new = df.copy()
    dist = df_new["dist_gol"].astype(float)
    cone = df_new["def_no_cone"].astype(float)
    ang_ab = df_new["angulo_abertura_gol"].astype(float)
    gk = df_new["gk_dist_gol"].astype(float)
    press = df_new["sob_pressao"].astype(float)

    df_new["angulo_x_sem_cone"] = ang_ab / (1.0 + cone)
    df_new["razao_def_cone_dist"] = cone / (dist + 1.0)
    df_new["pressao_e_perto_gol"] = press / (dist + 1.0)
    df_new["gk_pos_relativa"] = gk / (dist + 0.5)
    df_new["log_dist_gol"] = np.log1p(dist)

    extras = [
        ("angulo_x_sem_cone", "Ângulo de abertura descontado pelos defensores no cone: angulo_abertura / (1 + def_no_cone)"),
        ("razao_def_cone_dist", "Densidade de defensores no cone por metro: def_no_cone / (dist_gol + 1)"),
        ("pressao_e_perto_gol", "Pressão ponderada pela proximidade ao gol: sob_pressao / (dist_gol + 1)"),
        ("gk_pos_relativa", "Posição relativa do goleiro frente à distância do chute: gk_dist_gol / (dist_gol + 0.5)"),
        ("log_dist_gol", "Logaritmo da distância ao gol: log(1 + dist_gol)"),
    ]
    return df_new, extras


def avaliar_copa22(
    estimator,
    df_c22: pd.DataFrame,
    df_ext: pd.DataFrame,
    feature_cols: list[str],
    cv: StratifiedKFold,
    usar_copa_no_treino: bool = True,
) -> dict:
    """Mesmo protocolo rigoroso sem vazamento do Ciclo 7 (avaliação nos 1.494 chutes da Copa 2022)."""
    X_c22 = df_c22[feature_cols]
    y_c22 = df_c22["sucesso"].astype(int).to_numpy()
    sb_c22 = np.clip(df_c22["xg_statsbomb"].astype(float).to_numpy() / 100.0, 1e-6, 1.0 - 1e-6)

    X_ext = df_ext[feature_cols]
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
    df_raw = pd.read_csv(DATASET_CSV)
    df_raw = df_raw.dropna(subset=FEATURES_15 + ["sucesso", "xg_statsbomb"]).reset_index(drop=True)
    df, extras_meta = adicionar_features_extras(df_raw)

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

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    print(
        f"Dataset: {len(df)} chutes (Copa_2022={len(df_c22)} | Externos={len(df_ext)}) | "
        f"StatsBomb Brier={sb_metrics['brier_score']:.4f} | Atual={BRIER_ATUAL:.4f}"
    )

    # =========================================================================
    # FASE 1: TESTE DE NOVAS FEATURES GEOMÉTRICAS/TÁTICAS NO HGB ATUAL
    # =========================================================================
    hgb_atual = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_depth=4,
        max_leaf_nodes=15,
        min_samples_leaf=25,
        max_iter=250,
        random_state=RANDOM_STATE,
    )

    print("\n[Fase 1] Testando novas features geométricas/táticas sobre HGB atual...")
    base_res = avaliar_copa22(hgb_atual, df_c22, df_ext, FEATURES_15, cv)
    print(f"  Baseline (15 features): Brier={base_res['brier_score']:.4f} | LogLoss={base_res['log_loss']:.4f} | AUC={base_res['roc_auc']:.4f}")

    fe_resultados = []
    for feat_nome, feat_desc in extras_meta:
        r = avaliar_copa22(hgb_atual, df_c22, df_ext, FEATURES_15 + [feat_nome], cv)
        delta = r["brier_score"] - base_res["brier_score"]
        fe_resultados.append((feat_nome, feat_desc, r, delta))
        print(f"  + {feat_nome:22s}: Brier={r['brier_score']:.4f} (Δ={delta:+.4f}) | LogLoss={r['log_loss']:.4f} | AUC={r['roc_auc']:.4f}")

    # =========================================================================
    # FASE 2: MODELOS AJUSTADOS E ENSEMBLES (100% COMPATÍVEIS COM FEATURES_15)
    # =========================================================================
    hgb_l2 = HistGradientBoostingClassifier(
        learning_rate=0.025,
        max_depth=4,
        max_leaf_nodes=12,
        min_samples_leaf=30,
        l2_regularization=2.0,
        max_iter=300,
        random_state=RANDOM_STATE,
    )
    hgb_d3_l2 = HistGradientBoostingClassifier(
        learning_rate=0.025,
        max_depth=3,
        min_samples_leaf=25,
        l2_regularization=1.5,
        max_iter=300,
        random_state=RANDOM_STATE,
    )
    spline_lr = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3),
        LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE),
    )
    poly_lr = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE),
    )
    rf_mod = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=8, random_state=RANDOM_STATE, n_jobs=-1
    )
    et_mod = ExtraTreesClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=8, random_state=RANDOM_STATE, n_jobs=-1
    )

    candidatos = [
        ("HGB_atual (ref Ciclo 7)", hgb_atual),
        ("HGB_l2_d4_leaves12", hgb_l2),
        ("HGB_l2_d3", hgb_d3_l2),
        ("SplineLogReg", spline_lr),
        ("PolyLogReg", poly_lr),
        (
            "Vote_HGB_SplineLR (2:1)",
            VotingClassifier(
                estimators=[("hgb", clone(hgb_l2)), ("slr", clone(spline_lr))],
                voting="soft",
                weights=[2, 1],
            ),
        ),
        (
            "Vote_HGB_RF_SplineLR (3:1:1)",
            VotingClassifier(
                estimators=[("hgb", clone(hgb_l2)), ("rf", clone(rf_mod)), ("slr", clone(spline_lr))],
                voting="soft",
                weights=[3, 1, 1],
            ),
        ),
        (
            "Vote_HGB_ET_SplineLR (3:1:1)",
            VotingClassifier(
                estimators=[("hgb", clone(hgb_l2)), ("et", clone(et_mod)), ("slr", clone(spline_lr))],
                voting="soft",
                weights=[3, 1, 1],
            ),
        ),
        (
            "Vote_2HGB_RF_SplineLR (2:2:1:1)",
            VotingClassifier(
                estimators=[
                    ("hgb1", clone(hgb_atual)),
                    ("hgb2", clone(hgb_l2)),
                    ("rf", clone(rf_mod)),
                    ("slr", clone(spline_lr)),
                ],
                voting="soft",
                weights=[2, 2, 1, 1],
            ),
        ),
        (
            "Vote_2HGB_RF_PolyLR (3:2:1:1)",
            VotingClassifier(
                estimators=[
                    ("hgb1", clone(hgb_l2)),
                    ("hgb2", clone(hgb_d3_l2)),
                    ("rf", clone(rf_mod)),
                    ("plr", clone(poly_lr)),
                ],
                voting="soft",
                weights=[3, 2, 1, 1],
            ),
        ),
    ]

    print("\n[Fase 2] Avaliando modelos ajustados e ensembles (5-fold CV+Externos na Copa 2022)...")
    resultados = []
    for nome, est in candidatos:
        res_cv = avaliar_copa22(est, df_c22, df_ext, FEATURES_15, cv, usar_copa_no_treino=True)
        resultados.append((nome, est, res_cv))
        print(
            f"  - {nome:34s} | Brier={res_cv['brier_score']:.4f} | "
            f"LogLoss={res_cv['log_loss']:.4f} | AUC={res_cv['roc_auc']:.4f} | MAE={res_cv['mae_vs_sb_pp']:.2f} pp"
        )

    # =========================================================================
    # FASE 3: CALIBRAÇÃO PÓS-ENSEMBLE (SIGMOID) NOS 2 MELHORES ENSEMBLES
    # =========================================================================
    top_ensembles = sorted(
        [r for r in resultados if r[0].startswith("Vote_")],
        key=lambda item: (item[2]["brier_score"], item[2]["log_loss"], -item[2]["roc_auc"]),
    )[:2]

    print("\n[Fase 3] Testando calibração sigmoid pós-ensemble nos 2 melhores ensembles...")
    for nome_ens, est_ens, _ in top_ensembles:
        cal_ens = CalibratedClassifierCV(estimator=clone(est_ens), method="sigmoid", cv=3)
        nome_cal = f"{nome_ens} + cal_sigmoid"
        res_cal = avaliar_copa22(cal_ens, df_c22, df_ext, FEATURES_15, cv, usar_copa_no_treino=True)
        resultados.append((nome_cal, cal_ens, res_cal))
        print(
            f"  - {nome_cal:48s} | Brier={res_cal['brier_score']:.4f} | "
            f"LogLoss={res_cal['log_loss']:.4f} | AUC={res_cal['roc_auc']:.4f}"
        )

    resultados.sort(key=lambda item: (item[2]["brier_score"], item[2]["log_loss"], -item[2]["roc_auc"]))
    melhor_nome, melhor_est, melhor_cv = resultados[0]
    melhor_zero = avaliar_copa22(melhor_est, df_c22, df_ext, FEATURES_15, cv, usar_copa_no_treino=False)

    venceu = melhor_cv["brier_score"] < BRIER_ATUAL
    if venceu:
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
        status_save = f"SIM — salvo em `{MODEL_PATH}` (100% compatível com as 15 features)"
    else:
        status_save = f"NÃO — mantido o `{MODEL_PATH}` do Ciclo 7 (Brier {BRIER_ATUAL:.4f})"

    linhas_md = [
        "# Relatório Ciclo 12 — Experimento de Features & Ensembles (xG Tático)",
        "",
        f"- **Dataset:** `{DATASET_CSV}` ({len(df)} finalizações | Copa 2022 = {len(df_c22)} | Externos = {len(df_ext)})",
        f"- **Protocolo:** mesmo 5-fold `StratifiedKFold` sem vazamento do Ciclo 7 (avaliação final nos 1.494 chutes da Copa 2022)",
        f"- **Tempo total:** {time.time() - t0:.1f}s",
        "",
        "## 1. Comparação Direta na Copa 2022 (1.494 chutes)",
        "",
        "| Modelo | Brier Score (↓) | Log Loss (↓) | ROC-AUC (↑) | xG médio (%) | MAE vs StatsBomb |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Ciclo 7 (`HGB_lr0.03_d4_leaves15_raw`) | {base_res['brier_score']:.4f} | {base_res['log_loss']:.4f} | {base_res['roc_auc']:.4f} | {base_res['xg_medio_pct']:.2f}% | {base_res['mae_vs_sb_pp']:.2f} pp |",
        f"| **Vencedor Ciclo 12 (`{melhor_nome}`)** | **{melhor_cv['brier_score']:.4f}** | **{melhor_cv['log_loss']:.4f}** | **{melhor_cv['roc_auc']:.4f}** | **{melhor_cv['xg_medio_pct']:.2f}%** | **{melhor_cv['mae_vs_sb_pp']:.2f} pp** |",
        f"| Vencedor Ciclo 12 Zero-Shot (só externos) | {melhor_zero['brier_score']:.4f} | {melhor_zero['log_loss']:.4f} | {melhor_zero['roc_auc']:.4f} | {melhor_zero['xg_medio_pct']:.2f}% | {melhor_zero['mae_vs_sb_pp']:.2f} pp |",
        f"| StatsBomb xG Oficial | {sb_metrics['brier_score']:.4f} | {sb_metrics['log_loss']:.4f} | {sb_metrics['roc_auc']:.4f} | {sb_metrics['xg_medio_pct']:.2f}% | 0.00 pp |",
        "",
        f"- **Ganho vs. Ciclo 7:** Brier `{melhor_cv['brier_score'] - base_res['brier_score']:+.4f}` | Log Loss `{melhor_cv['log_loss'] - base_res['log_loss']:+.4f}` | ROC-AUC `{melhor_cv['roc_auc'] - base_res['roc_auc']:+.4f}`",
        f"- **Distância para o StatsBomb oficial:** Brier `{melhor_cv['brier_score'] - sb_metrics['brier_score']:+.4f}` | Log Loss `{melhor_cv['log_loss'] - sb_metrics['log_loss']:+.4f}` | ROC-AUC `{melhor_cv['roc_auc'] - sb_metrics['roc_auc']:+.4f}`",
        f"- **Atualizou `melhor_modelo_xg.joblib`?** {status_save}",
        "",
        "## 2. Teste de Novas Features Geométricas/Táticas (sobre HGB atual)",
        "",
        "| Feature testada | Brier (↓) | Δ Brier | Log Loss (↓) | ROC-AUC (↑) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for fn, _, r, db in fe_resultados:
        linhas_md.append(f"| `{fn}` | {r['brier_score']:.4f} | {db:+.4f} | {r['log_loss']:.4f} | {r['roc_auc']:.4f} |")

    linhas_md.extend([
        "",
        "## 3. Ranking de Modelos & Ensembles (5-fold CV+Externos na Copa 2022)",
        "",
        "| Candidato | Brier (↓) | Log Loss (↓) | ROC-AUC (↑) | MAE vs StatsBomb |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for nome, _, r in resultados:
        linhas_md.append(
            f"| `{nome}` | {r['brier_score']:.4f} | {r['log_loss']:.4f} | {r['roc_auc']:.4f} | {r['mae_vs_sb_pp']:.2f} pp |"
        )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_md) + "\n")

    print(f"\nRelatório salvo em '{REPORT_PATH}'.")
    print(f"Vencedor: {melhor_nome} -> Brier={melhor_cv['brier_score']:.4f} | LogLoss={melhor_cv['log_loss']:.4f} | AUC={melhor_cv['roc_auc']:.4f}")
    print(f"Atualizou '{MODEL_PATH}'? {status_save}")


if __name__ == "__main__":
    main()
