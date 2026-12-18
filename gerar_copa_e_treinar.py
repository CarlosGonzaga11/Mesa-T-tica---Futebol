import os
import joblib
import numpy as np
import pandas as pd
from statsbombpy import sb
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

COMP_ID = 43     # Copa do Mundo
SEASON_ID = 106  # 2022
GOL_X, GOL_Y = 120.0, 40.0
TRAVE_SUP_Y = 36.0
TRAVE_INF_Y = 44.0
MODEL_JOBLIB = "melhor_modelo_xg.joblib"


def calcular_angulo_abertura_gol(x, y):
    """Ângulo geométrico de abertura entre as duas traves (em radianos)."""
    dx = max(GOL_X - float(x), 0.1)
    a1 = np.arctan2(TRAVE_SUP_Y - float(y), dx)
    a2 = np.arctan2(TRAVE_INF_Y - float(y), dx)
    return float(abs(a2 - a1))

def ponto_no_triangulo(px, py, ax, ay, bx, by, cx, cy):
    """Verifica se um defensor (p) está dentro do cone de chute (a=chutador, b/c=traves)."""
    def sinal(x1, y1, x2, y2, x3, y3):
        return (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3)

    d1 = sinal(px, py, ax, ay, bx, by)
    d2 = sinal(px, py, bx, by, cx, cy)
    d3 = sinal(px, py, cx, cy, ax, ay)

    tem_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    tem_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (tem_neg and tem_pos)


def distancia_ponto_segmento(px, py, ax, ay, bx, by):
    """Distância mínima de um ponto (p) ao segmento de reta a->b."""
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq == 0:
        return float(np.hypot(px - ax, py - ay))
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    return float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)))


def estimar_prob_passe_ok(dist_passe, dist_min_linha):
    """Estima probabilidade (0.45 a 0.98) do passe chegar limpo considerando distância e risco de interceptação."""
    penalidade_dist = 0.012 * max(0.0, float(dist_passe) - 4.0)
    penalidade_linha = 0.22 * float(np.exp(-0.55 * max(0.0, float(dist_min_linha) - 2.0)))
    return float(np.clip(0.98 - penalidade_dist - penalidade_linha, 0.45, 0.98))


def encontrar_melhor_aliado_livre(x, y, freeze_frame, raio_livre=5.0, margem_linha=2.0):
    """Retorna o melhor aliado livre em posição legal (sem impedimento, sem marcador <= raio_livre nem interceptação <= margem_linha)."""
    if not isinstance(freeze_frame, list) or not freeze_frame:
        return None

    aliados = [p for p in freeze_frame if p.get("aliado") is True]
    adversarios = [p for p in freeze_frame if p.get("aliado") is False]

    # Linha de impedimento: x do penúltimo defensor adversário (contando o goleiro)
    xs_adv = sorted((float(o["x"]) for o in adversarios), reverse=True)
    if len(xs_adv) >= 2:
        linha_impedimento = xs_adv[1]
    elif len(xs_adv) == 1:
        linha_impedimento = xs_adv[0]
    else:
        linha_impedimento = GOL_X

    melhor = None
    melhor_score = float("inf")
    melhor_dist_passe = 0.0
    melhor_dist_linha = 25.0

    for ally in aliados:
        ax, ay = float(ally["x"]), float(ally["y"])

        # Checagem de impedimento
        if ax > 60.0 and ax > x and ax > linha_impedimento + 0.3:
            continue

        livre = True
        dist_min_linha = 25.0
        for opp in adversarios:
            ox, oy = float(opp["x"]), float(opp["y"])
            if float(np.hypot(ox - ax, oy - ay)) <= raio_livre:
                livre = False
                break
            d_linha = distancia_ponto_segmento(ox, oy, x, y, ax, ay)
            if d_linha < dist_min_linha:
                dist_min_linha = d_linha
            if d_linha <= margem_linha:
                livre = False
                break

        if livre:
            dist_gol = float(np.hypot(GOL_X - ax, GOL_Y - ay))
            score = dist_gol + abs(ay - GOL_Y) * 0.25
            if score < melhor_score:
                melhor_score = score
                melhor = ally
                melhor_dist_passe = float(np.hypot(ax - x, ay - y))
                melhor_dist_linha = dist_min_linha

    if melhor is None:
        return None

    return {
        **melhor,
        "dist_passe": round(melhor_dist_passe, 1),
        "dist_min_linha": round(melhor_dist_linha, 2),
    }


def extrair_features_aliado(row, melhor):
    """Calcula as features táticas do modelo como se o chute saísse da posição do aliado livre."""
    freeze_frame = row.get("freeze_frame", [])
    sx, sy = float(row["x"]), float(row["y"])
    ax, ay = float(melhor["x"]), float(melhor["y"])
    dist_gol = float(np.hypot(GOL_X - ax, GOL_Y - ay))
    angulo_gol = float(np.degrees(np.arctan2(GOL_Y - ay, GOL_X - ax)))

    dist_defs = []
    def_no_cone = 0
    gk_dist_gol = 3.0
    aliados_na_frente = 1 if sx > ax else 0

    for p in freeze_frame:
        if p.get("aliado") and float(p["x"]) == ax and float(p["y"]) == ay and p.get("nome") == melhor.get("nome"):
            continue
        px, py = float(p["x"]), float(p["y"])
        if p.get("aliado"):
            if px > ax:
                aliados_na_frente += 1
        else:
            if p.get("goleiro"):
                gk_dist_gol = float(np.hypot(GOL_X - px, GOL_Y - py))
            else:
                dist_defs.append(float(np.hypot(px - ax, py - ay)))

            if ponto_no_triangulo(px, py, ax, ay, GOL_X, TRAVE_SUP_Y, GOL_X, TRAVE_INF_Y):
                def_no_cone += 1

    def_mais_proximo = min(dist_defs) if dist_defs else 25.0
    dist_gol_r = round(dist_gol, 2)

    return {
        "x": round(ax, 2),
        "y": round(ay, 2),
        "dist_gol": dist_gol_r,
        "angulo_gol": round(angulo_gol, 2),
        "sob_pressao": 0,
        "pe_direito": 1,
        "pe_esquerdo": 0,
        "eh_penalti": 0,
        "def_mais_proximo": round(def_mais_proximo, 2),
        "def_no_cone": int(def_no_cone),
        "gk_dist_gol": round(gk_dist_gol, 2),
        "aliados_na_frente": int(aliados_na_frente),
        "angulo_abertura_gol": calcular_angulo_abertura_gol(ax, ay),
        "eh_cabeca_outro": 0,
        "dist_x_cone": dist_gol_r * int(def_no_cone)
    }


def simular_passe_para_aliado(row, modelo, feature_cols):
    """Simula a probabilidade de gol se o chute saísse da posição do melhor aliado livre."""
    freeze_frame = row.get("freeze_frame", [])
    sx, sy = float(row["x"]), float(row["y"])
    melhor = encontrar_melhor_aliado_livre(sx, sy, freeze_frame)

    if melhor is None:
        return {
            "melhor_aliado_nome": None,
            "prob_gol_se_passe": None,
            "prob_passe_ok": None,
            "dist_passe": None,
            "delta_passe_chute": None,
            "recomendacao_ia": "CHUTE"
        }

    X_sim = pd.DataFrame([extrair_features_aliado(row, melhor)])[feature_cols]
    prob_passe_bruto = float(modelo.predict_proba(X_sim)[0, 1] * 100)
    prob_ok = estimar_prob_passe_ok(melhor["dist_passe"], melhor["dist_min_linha"])
    prob_passe_ajustado = round(prob_passe_bruto * prob_ok, 1)
    delta = round(prob_passe_ajustado - float(row["prob_gol_ia"]), 1)
    recomendacao = "PASSE" if delta >= 3.0 else "CHUTE"

    return {
        "melhor_aliado_nome": melhor.get("nome") or "Aliado",
        "prob_gol_se_passe": prob_passe_ajustado,
        "prob_passe_ok": round(prob_ok * 100, 1),
        "dist_passe": melhor["dist_passe"],
        "delta_passe_chute": delta,
        "recomendacao_ia": recomendacao
    }

def extrair_features_taticas(x, y, freeze_frame):
    """Transforma a posição de aliados, inimigos e goleiro em números para a IA."""
    def_mais_proximo = 25.0  # valor padrão caso não haja freeze frame
    def_no_cone = 0
    gk_dist_gol = 3.0
    aliados_na_frente = 0
    jogadores_json = []

    if isinstance(freeze_frame, list) and len(freeze_frame) > 0:
        dist_defs = []
        for p in freeze_frame:
            p_loc = p.get("location")
            if not isinstance(p_loc, list) or len(p_loc) < 2:
                continue

            px, py = float(p_loc[0]), float(p_loc[1])
            eh_aliado = bool(p.get("teammate", False))
            eh_goleiro = p.get("position", {}).get("name") == "Goalkeeper"

            jogadores_json.append({
                "x": round(px, 2),
                "y": round(py, 2),
                "aliado": eh_aliado,
                "goleiro": eh_goleiro,
                "nome": p.get("player", {}).get("name", "")
            })

            if eh_aliado:
                if px > x:
                    aliados_na_frente += 1
            else:
                if eh_goleiro:
                    gk_dist_gol = float(np.hypot(GOL_X - px, GOL_Y - py))
                else:
                    dist_defs.append(float(np.hypot(px - x, py - y)))

                # Verifica se o defensor ou goleiro está na frente da bola (no cone do gol)
                if ponto_no_triangulo(px, py, x, y, GOL_X, TRAVE_SUP_Y, GOL_X, TRAVE_INF_Y):
                    def_no_cone += 1

        if dist_defs:
            def_mais_proximo = min(dist_defs)

    return {
        "def_mais_proximo": round(def_mais_proximo, 2),
        "def_no_cone": int(def_no_cone),
        "gk_dist_gol": round(gk_dist_gol, 2),
        "aliados_na_frente": int(aliados_na_frente),
        "jogadores_json": jogadores_json
    }

print("Baixando lista de jogos da Copa do Mundo 2022...")
jogos = sb.matches(competition_id=COMP_ID, season_id=SEASON_ID)
print(f"Total de jogos encontrados: {len(jogos)}")

registros = []

for i, (_, jogo) in enumerate(jogos.iterrows()):
    match_id = jogo["match_id"]
    print(f"[{i+1}/{len(jogos)}] Processando: {jogo['home_team']} vs {jogo['away_team']}...")
    try:
        eventos = sb.events(match_id=match_id)
    except Exception:
        continue

    chutes = eventos[eventos["type"] == "Shot"]
    for _, row in chutes.iterrows():
        loc = row.get("location")
        if not isinstance(loc, list) or len(loc) < 2:
            continue

        x, y = float(loc[0]), float(loc[1])
        sob_pressao = 1 if row.get("under_pressure") is True else 0
        dist_gol = float(np.hypot(GOL_X - x, GOL_Y - y))
        angulo_gol = float(np.degrees(np.arctan2(GOL_Y - y, GOL_X - x)))

        parte = row.get("shot_body_part", "Unknown")
        tipo_chute = str(row.get("shot_type", "Open Play") or "Open Play")
        eh_penalti = 1 if tipo_chute == "Penalty" else 0
        sb_xg_raw = row.get("shot_statsbomb_xg")
        xg_statsbomb = round(float(sb_xg_raw) * 100, 1) if pd.notna(sb_xg_raw) else None
        resultado = row.get("shot_outcome", "Unknown")
        sucesso = 1 if resultado == "Goal" else 0
        end_loc = row.get("shot_end_location")
        end_x = float(end_loc[0]) if isinstance(end_loc, list) and len(end_loc) >= 2 else x
        end_y = float(end_loc[1]) if isinstance(end_loc, list) and len(end_loc) >= 2 else y

        tatica = extrair_features_taticas(x, y, row.get("shot_freeze_frame"))

        registros.append({
            "match_id": int(match_id),
            "jogo": f"{jogo['home_team']} vs {jogo['away_team']}",
            "minuto": int(row.get("minute", 0)),
            "time": str(row.get("team", "")),
            "jogador": str(row.get("player", "")),
            "tipo_chute": tipo_chute,
            "eh_penalti": eh_penalti,
            "x": round(x, 2),
            "y": round(y, 2),
            "end_x": round(end_x, 2),
            "end_y": round(end_y, 2),
            "dist_gol": round(dist_gol, 2),
            "angulo_gol": round(angulo_gol, 2),
            "sob_pressao": sob_pressao,
            "pe_direito": 1 if parte == "Right Foot" else 0,
            "pe_esquerdo": 1 if parte == "Left Foot" else 0,
            "def_mais_proximo": tatica["def_mais_proximo"],
            "def_no_cone": tatica["def_no_cone"],
            "gk_dist_gol": tatica["gk_dist_gol"],
            "aliados_na_frente": tatica["aliados_na_frente"],
            "xg_statsbomb": xg_statsbomb,
            "resultado": str(resultado),
            "sucesso": sucesso,
            "freeze_frame": tatica["jogadores_json"]
        })

df = pd.DataFrame(registros)
df.drop(columns=["freeze_frame"]).to_csv("copa_2022_tatico.csv", index=False, encoding="utf-8-sig")
print(f"\nDataset tático salvo: {len(df)} finalizações em 'copa_2022_tatico.csv'")

# Calcula as 3 features vencedoras do auto_evoluir_ml.py para o chutador
df["angulo_abertura_gol"] = [calcular_angulo_abertura_gol(x, y) for x, y in zip(df["x"], df["y"])]
df["eh_cabeca_outro"] = ((df["pe_direito"] == 0) & (df["pe_esquerdo"] == 0)).astype(int)
df["dist_x_cone"] = df["dist_gol"].astype(float) * df["def_no_cone"].astype(float)

# Carrega o modelo vencedor (melhor_modelo_xg.joblib) ou usa Random Forest calibrado como fallback
if os.path.exists(MODEL_JOBLIB):
    artefato = joblib.load(MODEL_JOBLIB)
    modelo_xg = artefato["modelo"]
    features = list(artefato["features"])
    nome_modelo = artefato.get("nome_modelo", MODEL_JOBLIB)
    metricas_cv = artefato.get("metricas_cv", {})
    print(f"\n=== MODELO VENCEDOR CARREGADO ({MODEL_JOBLIB}) ===")
    print(f"Modelo: {nome_modelo} | Features ({len(features)}): {', '.join(features)}")
    if metricas_cv:
        print(
            f"CV 5-fold -> Brier: {metricas_cv.get('brier_score', 0):.4f} | "
            f"LogLoss: {metricas_cv.get('log_loss', 0):.4f} | "
            f"AUC: {metricas_cv.get('roc_auc', 0):.4f} | "
            f"MAE vs StatsBomb: {metricas_cv.get('mae_vs_sb_pp', 0):.2f} pp"
        )
else:
    features = [
        "x", "y", "dist_gol", "angulo_gol", "sob_pressao",
        "pe_direito", "pe_esquerdo", "eh_penalti",
        "def_mais_proximo", "def_no_cone", "gk_dist_gol", "aliados_na_frente",
        "angulo_abertura_gol", "eh_cabeca_outro", "dist_x_cone"
    ]

    sub = df.dropna(subset=features + ["sucesso", "xg_statsbomb"])
    X, y = sub[features], sub["sucesso"]
    sb_xg_all = sub["xg_statsbomb"] / 100.0
    X_train, X_test, y_train, y_test, _, sb_test = train_test_split(
        X, y, sb_xg_all, test_size=0.2, random_state=42, stratify=y
    )

    rf_base = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    modelo_xg = CalibratedClassifierCV(estimator=rf_base, method="sigmoid", cv=5)
    modelo_xg.fit(X_train, y_train)

    probs_teste = modelo_xg.predict_proba(X_test)[:, 1]
    sb_clipped = np.clip(sb_test, 1e-6, 1 - 1e-6)
    mae_pp = float(np.mean(np.abs(probs_teste - sb_test)) * 100)

    print("\n=== AVALIAÇÃO COMPARATIVA NO TESTE (FALLBACK RF CALIBRADO vs STATSBOMB xG) ===")
    print(f"{'Métrica':20s} | {'Nossa IA':>10s} | {'StatsBomb xG':>12s}")
    print("-" * 48)
    print(f"{'ROC-AUC (↑)':20s} | {roc_auc_score(y_test, probs_teste):10.3f} | {roc_auc_score(y_test, sb_test):12.3f}")
    print(f"{'Log Loss (↓)':20s} | {log_loss(y_test, probs_teste):10.3f} | {log_loss(y_test, sb_clipped):12.3f}")
    print(f"{'Brier Score (↓)':20s} | {brier_score_loss(y_test, probs_teste):10.3f} | {brier_score_loss(y_test, sb_test):12.3f}")
    print(f"{'xG médio (%)':20s} | {probs_teste.mean() * 100:9.2f}% | {sb_test.mean() * 100:11.2f}%")
    print(f"Taxa real de gols no teste: {y_test.mean() * 100:.2f}%")
    print(f"Diferença média absoluta |IA - StatsBomb|: {mae_pp:.2f} pp")

    print("\n=== O QUE MAIS PESOU NA DECISÃO DA IA ===")
    importancias_medias = np.mean(
        [cc.estimator.feature_importances_ for cc in modelo_xg.calibrated_classifiers_],
        axis=0
    )
    importancias = sorted(zip(features, importancias_medias), key=lambda item: item[1], reverse=True)
    for nome, peso in importancias:
        print(f"  - {nome:18s}: {peso * 100:5.1f}%")

# Simula CHUTE vs. PASSE em todas as finalizações com freeze_frame preenchido (em lote para alta velocidade)
df["prob_gol_ia"] = (modelo_xg.predict_proba(df[features])[:, 1] * 100).round(1)
df["diff_xg"] = (df["prob_gol_ia"] - df["xg_statsbomb"]).round(1)

com_freeze = df[df["freeze_frame"].map(len) > 0].copy()
indices_com_aliado = []
nomes_aliado = []
dists_passe = []
probs_ok_lista = []
features_aliado = []

for row_idx, row in com_freeze.iterrows():
    melhor = encontrar_melhor_aliado_livre(float(row["x"]), float(row["y"]), row["freeze_frame"])
    if melhor is not None:
        indices_com_aliado.append(row_idx)
        nomes_aliado.append(melhor.get("nome") or "Aliado")
        dists_passe.append(melhor["dist_passe"])
        probs_ok_lista.append(estimar_prob_passe_ok(melhor["dist_passe"], melhor["dist_min_linha"]))
        features_aliado.append(extrair_features_aliado(row, melhor))

com_freeze["melhor_aliado_nome"] = None
com_freeze["prob_gol_se_passe"] = np.nan
com_freeze["prob_passe_ok"] = np.nan
com_freeze["dist_passe"] = np.nan
com_freeze["delta_passe_chute"] = np.nan
com_freeze["recomendacao_ia"] = "CHUTE"

if features_aliado:
    X_sim_lote = pd.DataFrame(features_aliado)[features]
    probs_passe_brutas = modelo_xg.predict_proba(X_sim_lote)[:, 1] * 100.0
    for row_idx, nome_aliado, dist_p, prob_ok, prob_bruta in zip(
        indices_com_aliado, nomes_aliado, dists_passe, probs_ok_lista, probs_passe_brutas
    ):
        prob_ajustada = round(float(prob_bruta) * float(prob_ok), 1)
        delta = round(prob_ajustada - float(com_freeze.at[row_idx, "prob_gol_ia"]), 1)
        com_freeze.at[row_idx, "melhor_aliado_nome"] = nome_aliado
        com_freeze.at[row_idx, "prob_gol_se_passe"] = prob_ajustada
        com_freeze.at[row_idx, "prob_passe_ok"] = round(float(prob_ok) * 100.0, 1)
        com_freeze.at[row_idx, "dist_passe"] = float(dist_p)
        com_freeze.at[row_idx, "delta_passe_chute"] = delta
        com_freeze.at[row_idx, "recomendacao_ia"] = "PASSE" if delta >= 3.0 else "CHUTE"

total_passes_copa = int((com_freeze["recomendacao_ia"] == "PASSE").sum())

# Curadoria mista sem duplicatas por (match_id, minuto, jogador):
# 15 maiores prob_gol_ia (CHUTE) + 15 maiores delta_passe_chute onde recomendacao_ia == "PASSE"
dedup_cols = ["match_id", "minuto", "jogador"]
top_chutes = (
    com_freeze.sort_values("prob_gol_ia", ascending=False)
    .drop_duplicates(subset=dedup_cols)
    .head(15)
)
chaves_chutes = set(zip(top_chutes["match_id"], top_chutes["minuto"], top_chutes["jogador"]))

top_passes = (
    com_freeze[
        (com_freeze["recomendacao_ia"] == "PASSE")
        & (com_freeze["delta_passe_chute"] > 0)
        & (~com_freeze.apply(lambda r: (r["match_id"], r["minuto"], r["jogador"]) in chaves_chutes, axis=1))
    ]
    .sort_values("delta_passe_chute", ascending=False)
    .drop_duplicates(subset=dedup_cols)
    .head(15)
)

curadoria = pd.concat([top_chutes, top_passes], ignore_index=True)
qtd_passe = int((curadoria["recomendacao_ia"] == "PASSE").sum())
print(f"\n=== SIMULAÇÃO CHUTE vs. PASSE (COPA COMPLETA COM FREEZE FRAME: {len(com_freeze)} LANCES) ===")
print(f"Total na Copa com recomendação PASSE: {total_passes_copa}")
print(f"Curadoria exportada ({len(curadoria)} lances): PASSE = {qtd_passe} | CHUTE = {len(curadoria) - qtd_passe}")

curadoria.to_json("lances_ia.json", orient="records", force_ascii=False, indent=2)
print("\n'lances_ia.json' atualizado com sucesso (curadoria mista CHUTE + PASSE)!")