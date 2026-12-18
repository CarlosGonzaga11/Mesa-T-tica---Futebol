import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

CSV_PATH = "copa_2022_tatico.csv"
LOG_PATH = "evolucao_log.csv"
MODEL_PATH = "melhor_modelo_xg.joblib"
REPORT_PATH = "relatorio_evolucao.md"

MIN_BRIER_GAIN = 0.0002
MAX_NO_GAIN_FE = 5
MAX_NO_GAIN_MODEL = 5
N_SPLITS = 5
RANDOM_STATE = 42

BASE_FEATURES = [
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
]


def construir_features_candidatas(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Cria features candidatas fisicamente/taticamente interpretáveis para xG."""
    df_fe = df.copy()

    # Ângulo real de abertura entre as duas traves (120, 36) e (120, 44) em radianos
    dx = np.maximum(120.0 - df_fe["x"].astype(float), 0.1)
    dy1 = 36.0 - df_fe["y"].astype(float)
    dy2 = 44.0 - df_fe["y"].astype(float)
    a1 = np.arctan2(dy1, dx)
    a2 = np.arctan2(dy2, dx)
    df_fe["angulo_abertura_gol"] = np.abs(a2 - a1)

    df_fe["angulo_rad"] = np.radians(df_fe["angulo_gol"].astype(float))
    df_fe["dist_x_cone"] = df_fe["dist_gol"].astype(float) * df_fe["def_no_cone"].astype(float)
    df_fe["gk_ratio_dist"] = df_fe["gk_dist_gol"].astype(float) / (df_fe["dist_gol"].astype(float) + 0.1)
    df_fe["pressao_x_def"] = df_fe["sob_pressao"].astype(float) * df_fe["def_mais_proximo"].astype(float)
    df_fe["centralidade"] = np.abs(df_fe["y"].astype(float) - 40.0)
    df_fe["eh_cabeca_outro"] = (
        (df_fe["pe_direito"] == 0) & (df_fe["pe_esquerdo"] == 0)
    ).astype(int)
    df_fe["inv_dist_gol"] = 1.0 / (df_fe["dist_gol"].astype(float) + 1.0)
    df_fe["eh_falta"] = (df_fe["tipo_chute"].astype(str) == "Free Kick").astype(int)

    candidatas = [
        ("angulo_abertura_gol", "Ângulo geométrico de abertura entre as duas traves (rad)"),
        ("inv_dist_gol", "Inverso da distância ao gol: 1 / (dist_gol + 1)"),
        ("eh_cabeca_outro", "Indicador de finalização de cabeça / outra parte do corpo"),
        ("dist_x_cone", "Interação distância x adversários no cone de chute"),
        ("gk_ratio_dist", "Razão posição do goleiro / distância do chute"),
        ("pressao_x_def", "Interação sob pressão x distância do defensor mais próximo"),
        ("centralidade", "Distância lateral ao eixo central do gol |y - 40|"),
        ("angulo_rad", "Ângulo para o gol convertido em radianos"),
        ("eh_falta", "Indicador de cobrança de falta direta"),
    ]
    return df_fe, candidatas


def avaliar_oof(estimator, X: pd.DataFrame, y: np.ndarray, sb_probs: np.ndarray, cv: StratifiedKFold) -> dict:
    """Avalia um estimador via StratifiedKFold retornando métricas out-of-fold sem leakage."""
    oof = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in cv.split(X, y):
        est = clone(estimator)
        est.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = est.predict_proba(X.iloc[va_idx])[:, 1]

    oof_clipped = np.clip(oof, 1e-6, 1.0 - 1e-6)
    return {
        "brier_score": float(brier_score_loss(y, oof)),
        "log_loss": float(log_loss(y, oof_clipped)),
        "roc_auc": float(roc_auc_score(y, oof)),
        "xg_medio_pct": float(oof.mean() * 100.0),
        "mae_vs_sb_pp": float(np.mean(np.abs(oof - sb_probs)) * 100.0),
    }


def eh_melhoria_real(novo: dict, atual: dict, min_brier_gain: float = MIN_BRIER_GAIN) -> bool:
    """Critério principal: Brier Score com ganho mínimo; desempate por Log Loss e ROC-AUC."""
    ganho_brier = atual["brier_score"] - novo["brier_score"]
    if ganho_brier >= min_brier_gain:
        return True
    if abs(ganho_brier) < 1e-6:
        ganho_ll = atual["log_loss"] - novo["log_loss"]
        if ganho_ll >= 0.0005:
            return True
        if abs(ganho_ll) < 1e-6 and (novo["roc_auc"] - atual["roc_auc"]) >= 0.001:
            return True
    return False


def main():
    t0 = time.time()
    print(f"Carregando '{CSV_PATH}'...")
    df_raw = pd.read_csv(CSV_PATH)
    df_raw = df_raw.dropna(subset=BASE_FEATURES + ["sucesso", "xg_statsbomb"]).reset_index(drop=True)

    df, features_candidatas = construir_features_candidatas(df_raw)
    y = df["sucesso"].astype(int).to_numpy()
    sb_probs = np.clip(df["xg_statsbomb"].astype(float).to_numpy() / 100.0, 1e-6, 1.0 - 1e-6)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    sb_metrics = {
        "brier_score": float(brier_score_loss(y, sb_probs)),
        "log_loss": float(log_loss(y, sb_probs)),
        "roc_auc": float(roc_auc_score(y, sb_probs)),
        "xg_medio_pct": float(sb_probs.mean() * 100.0),
    }
    taxa_real_gols = float(y.mean() * 100.0)

    print(
        f"Dataset pronto: {len(df)} lances | Taxa real de gols: {taxa_real_gols:.2f}% | "
        f"Benchmark StatsBomb -> Brier: {sb_metrics['brier_score']:.4f}, "
        f"LogLoss: {sb_metrics['log_loss']:.4f}, AUC: {sb_metrics['roc_auc']:.4f}"
    )

    logs = []
    rodada = 0

    # =========================================================================
    # FASE 1: FEATURE ENGINEERING INCREMENTAL (SELEÇÃO GULOSA COM EARLY STOP)
    # =========================================================================
    fe_estimator = RandomForestClassifier(
        n_estimators=150, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
    )

    features_ativas = list(BASE_FEATURES)
    rodada += 1
    baseline_fe = avaliar_oof(fe_estimator, df[features_ativas], y, sb_probs, cv)
    melhor_fe = dict(baseline_fe)
    logs.append({
        "rodada": rodada,
        "fase": "feature_engineering",
        "experimento": "baseline_12_features (RF_ref)",
        "num_features": len(features_ativas),
        **baseline_fe,
        "melhorou": True,
        "observacao": "Referência inicial",
    })
    print(
        f"\n[Fase 1 - FE] Baseline ({len(features_ativas)} features): "
        f"Brier={melhor_fe['brier_score']:.4f} | LogLoss={melhor_fe['log_loss']:.4f} | AUC={melhor_fe['roc_auc']:.4f}"
    )

    fe_aceitas = []
    fe_descartadas = []
    sem_ganho_fe = 0
    fe_parou_cedo = False

    for feat_nome, feat_desc in features_candidatas:
        if sem_ganho_fe >= MAX_NO_GAIN_FE:
            fe_parou_cedo = True
            print(f"  [Early Stop FE] {MAX_NO_GAIN_FE} features seguidas sem ganho >= {MIN_BRIER_GAIN:.4f}. Encerrando Fase 1.")
            break

        rodada += 1
        teste_cols = features_ativas + [feat_nome]
        res = avaliar_oof(fe_estimator, df[teste_cols], y, sb_probs, cv)
        delta_brier = res["brier_score"] - melhor_fe["brier_score"]

        if eh_melhoria_real(res, melhor_fe):
            features_ativas.append(feat_nome)
            melhor_fe = dict(res)
            sem_ganho_fe = 0
            fe_aceitas.append((feat_nome, feat_desc, delta_brier))
            status = "ACEITA"
            obs = f"Mantida (ΔBrier={delta_brier:+.4f})"
        else:
            sem_ganho_fe += 1
            fe_descartadas.append((feat_nome, feat_desc, delta_brier))
            status = "DESCARTADA"
            obs = f"Descartada (ΔBrier={delta_brier:+.4f})"

        logs.append({
            "rodada": rodada,
            "fase": "feature_engineering",
            "experimento": f"+ {feat_nome}",
            "num_features": len(teste_cols),
            **res,
            "melhorou": status == "ACEITA",
            "observacao": obs,
        })
        print(
            f"  [FE {rodada:02d}] +{feat_nome:20s} -> Brier={res['brier_score']:.4f} "
            f"(Δ={delta_brier:+.4f}) | LogLoss={res['log_loss']:.4f} | AUC={res['roc_auc']:.4f} [{status}]"
        )

    # =========================================================================
    # FASE 2: SELEÇÃO DE MODELOS ENXUTA (COM EARLY STOP)
    # =========================================================================
    X_sel = df[features_ativas]
    candidatos_modelos = [
        (
            "LogReg_C1.0",
            make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ),
        (
            "LogReg_C0.3",
            make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000, random_state=RANDOM_STATE)),
        ),
        (
            "RF_d6_leaf5",
            RandomForestClassifier(
                n_estimators=250, max_depth=6, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
            ),
        ),
        (
            "RF_d8_leaf5",
            RandomForestClassifier(
                n_estimators=250, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
            ),
        ),
        (
            "RF_d8_leaf10",
            RandomForestClassifier(
                n_estimators=250, max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1
            ),
        ),
        (
            "HGB_lr0.03_d3",
            HistGradientBoostingClassifier(
                learning_rate=0.03, max_depth=3, min_samples_leaf=20, max_iter=200, random_state=RANDOM_STATE
            ),
        ),
        (
            "HGB_lr0.05_d4",
            HistGradientBoostingClassifier(
                learning_rate=0.05, max_depth=4, min_samples_leaf=15, max_iter=200, random_state=RANDOM_STATE
            ),
        ),
        (
            "HGB_lr0.05_d6",
            HistGradientBoostingClassifier(
                learning_rate=0.05, max_depth=6, min_samples_leaf=20, max_iter=200, random_state=RANDOM_STATE
            ),
        ),
    ]

    print(f"\n[Fase 2 - Modelos] Avaliando candidatos com {len(features_ativas)} features vencedoras...")
    resultados_modelos = []
    melhor_global = None
    melhor_nome = None
    melhor_estimator = None
    sem_ganho_model = 0
    model_parou_cedo = False

    for nome, est in candidatos_modelos:
        if sem_ganho_model >= MAX_NO_GAIN_MODEL:
            model_parou_cedo = True
            print(f"  [Early Stop Modelos] {MAX_NO_GAIN_MODEL} rodadas seguidas sem ganho >= {MIN_BRIER_GAIN:.4f}. Encerrando busca base.")
            break

        rodada += 1
        res = avaliar_oof(est, X_sel, y, sb_probs, cv)
        melhorou = melhor_global is None or eh_melhoria_real(res, melhor_global)
        if melhorou:
            melhor_global = dict(res)
            melhor_nome = nome
            melhor_estimator = est
            sem_ganho_model = 0
            obs = "Novo melhor modelo"
        else:
            sem_ganho_model += 1
            obs = f"ΔBrier={res['brier_score'] - melhor_global['brier_score']:+.4f} vs líder"

        resultados_modelos.append((nome, est, res))
        logs.append({
            "rodada": rodada,
            "fase": "modelos_base",
            "experimento": nome,
            "num_features": len(features_ativas),
            **res,
            "melhorou": melhorou,
            "observacao": obs,
        })
        print(
            f"  [Mod {rodada:02d}] {nome:16s} -> Brier={res['brier_score']:.4f} | "
            f"LogLoss={res['log_loss']:.4f} | AUC={res['roc_auc']:.4f}"
            f"{'  <-- LÍDER' if melhorou else ''}"
        )

    # =========================================================================
    # FASE 3: CALIBRAÇÃO (SIGMOID vs ISOTONIC) NOS TOP 2 MODELOS BASE
    # =========================================================================
    top_2_base = sorted(
        resultados_modelos, key=lambda item: (item[2]["brier_score"], item[2]["log_loss"], -item[2]["roc_auc"])
    )[:2]

    print("\n[Fase 3 - Calibração] Testando sigmoid vs isotonic nos 2 melhores modelos base...")
    for nome_base, est_base, _ in top_2_base:
        for metodo in ("sigmoid", "isotonic"):
            rodada += 1
            cal_est = CalibratedClassifierCV(estimator=clone(est_base), method=metodo, cv=3)
            nome_cal = f"{nome_base} + cal_{metodo}"
            res = avaliar_oof(cal_est, X_sel, y, sb_probs, cv)
            melhorou = eh_melhoria_real(res, melhor_global)
            if melhorou:
                melhor_global = dict(res)
                melhor_nome = nome_cal
                melhor_estimator = cal_est
                obs = "Novo melhor modelo (calibrado)"
            else:
                obs = f"ΔBrier={res['brier_score'] - melhor_global['brier_score']:+.4f} vs líder"

            logs.append({
                "rodada": rodada,
                "fase": "calibracao",
                "experimento": nome_cal,
                "num_features": len(features_ativas),
                **res,
                "melhorou": melhorou,
                "observacao": obs,
            })
            print(
                f"  [Cal {rodada:02d}] {nome_cal:28s} -> Brier={res['brier_score']:.4f} | "
                f"LogLoss={res['log_loss']:.4f} | AUC={res['roc_auc']:.4f}"
                f"{'  <-- LÍDER' if melhorou else ''}"
            )

    # =========================================================================
    # SALVAMENTO: LOG CSV, MODELO JOBLIB E RELATÓRIO MARKDOWN
    # =========================================================================
    log_df = pd.DataFrame(logs)
    log_df.to_csv(LOG_PATH, index=False, encoding="utf-8-sig")

    modelo_final = clone(melhor_estimator)
    modelo_final.fit(X_sel, y)
    artefato = {
        "modelo": modelo_final,
        "nome_modelo": melhor_nome,
        "features": features_ativas,
        "metricas_cv": melhor_global,
        "benchmark_statsbomb": sb_metrics,
        "taxa_real_gols_pct": taxa_real_gols,
    }
    joblib.dump(artefato, MODEL_PATH)

    duracao = time.time() - t0
    linhas_md = [
        "# Relatório de Evolução Automática de ML (xG Tático — Copa 2022)",
        "",
        f"- **Dataset:** `{CSV_PATH}` ({len(df)} finalizações | taxa real de gols: `{taxa_real_gols:.2f}%`)",
        f"- **Validação:** `StratifiedKFold` ({N_SPLITS} folds, out-of-fold sem data leakage)",
        f"- **Critério de seleção:** menor **Brier Score** (ganho mínimo `>= {MIN_BRIER_GAIN:.4f}`), desempate por **Log Loss** e **ROC-AUC**",
        f"- **Rodadas executadas:** {rodada} (tempo total: {duracao:.1f}s)",
        f"- **Early stopping acionado:** Fase FE = `{'Sim' if fe_parou_cedo else 'Não'}` | Fase Modelos = `{'Sim' if model_parou_cedo else 'Não'}`",
        "",
        "## 1. Modelo Vencedor",
        f"- **Vencedor:** `{melhor_nome}`",
        f"- **Arquivo salvo:** `{MODEL_PATH}` ({len(features_ativas)} features)",
        "",
        "## 2. Comparação Direta: Baseline vs. Modelo Vencedor vs. StatsBomb xG Oficial",
        "",
        "| Modelo | Brier Score (↓) | Log Loss (↓) | ROC-AUC (↑) | xG médio (%) | MAE vs StatsBomb |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Baseline (12 features, RF ref) | {baseline_fe['brier_score']:.4f} | {baseline_fe['log_loss']:.4f} | {baseline_fe['roc_auc']:.4f} | {baseline_fe['xg_medio_pct']:.2f}% | {baseline_fe['mae_vs_sb_pp']:.2f} pp |",
        f"| **Vencedor (`{melhor_nome}`)** | **{melhor_global['brier_score']:.4f}** | **{melhor_global['log_loss']:.4f}** | **{melhor_global['roc_auc']:.4f}** | **{melhor_global['xg_medio_pct']:.2f}%** | **{melhor_global['mae_vs_sb_pp']:.2f} pp** |",
        f"| StatsBomb xG Oficial | {sb_metrics['brier_score']:.4f} | {sb_metrics['log_loss']:.4f} | {sb_metrics['roc_auc']:.4f} | {sb_metrics['xg_medio_pct']:.2f}% | 0.00 pp |",
        "",
        f"- **Ganho sobre o baseline:** Brier `{melhor_global['brier_score'] - baseline_fe['brier_score']:+.4f}` | Log Loss `{melhor_global['log_loss'] - baseline_fe['log_loss']:+.4f}` | ROC-AUC `{melhor_global['roc_auc'] - baseline_fe['roc_auc']:+.4f}`",
        f"- **Distância para o StatsBomb oficial:** Brier `{melhor_global['brier_score'] - sb_metrics['brier_score']:+.4f}` | Log Loss `{melhor_global['log_loss'] - sb_metrics['log_loss']:+.4f}` | ROC-AUC `{melhor_global['roc_auc'] - sb_metrics['roc_auc']:+.4f}`",
        "",
        "## 3. Feature Engineering Automática",
        "",
        "### Features Aceitas (melhoraram a CV)",
    ]

    if fe_aceitas:
        for fn, fdesc, db in fe_aceitas:
            linhas_md.append(f"- **`{fn}`** (`ΔBrier = {db:+.4f}`): {fdesc}")
    else:
        linhas_md.append("- Nenhuma feature candidata superou o ganho mínimo sobre o conjunto base.")

    linhas_md.append("")
    linhas_md.append("### Features Descartadas")
    if fe_descartadas:
        for fn, fdesc, db in fe_descartadas:
            linhas_md.append(f"- `{fn}` (`ΔBrier = {db:+.4f}`): {fdesc}")
    else:
        linhas_md.append("- Nenhuma feature descartada.")

    linhas_md.extend([
        "",
        "### Lista Final de Features Vencedoras",
        f"`{', '.join(features_ativas)}`",
        "",
        "## 4. Artefatos Gerados",
        f"- `{LOG_PATH}` — histórico completo de todas as rodadas",
        f"- `{MODEL_PATH}` — modelo vencedor treinado + lista exata de features",
        f"- `{REPORT_PATH}` — este relatório",
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_md) + "\n")

    print(f"\nConcluído em {duracao:.1f}s!")
    print(f"Modelo vencedor: {melhor_nome} (Brier={melhor_global['brier_score']:.4f}, LogLoss={melhor_global['log_loss']:.4f}, AUC={melhor_global['roc_auc']:.4f})")
    print(f"Arquivos gerados: '{LOG_PATH}', '{MODEL_PATH}', '{REPORT_PATH}'")


if __name__ == "__main__":
    main()
