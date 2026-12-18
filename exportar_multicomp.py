import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import joblib
import numpy as np
import pandas as pd
from statsbombpy import sb

warnings.filterwarnings("ignore")

GOL_X, GOL_Y = 120.0, 40.0
TRAVE_SUP_Y = 36.0
TRAVE_INF_Y = 44.0

MODEL_JOBLIB = "melhor_modelo_xg.joblib"
OUTPUT_JSON = "lances_ia.json"
MAX_WORKERS = 6
TOP_CHUTES_POR_COMP = 8
TOP_PASSES_POR_COMP = 8

COMPETICOES_EXPORT = [
    (43, 106, "Copa 2022"),
    (55, 282, "Euro 2024"),
    (223, 282, "Copa América 2024"),
    (43, 3, "Copa 2018"),
]


def calcular_angulo_abertura_gol(x, y):
    dx = max(GOL_X - float(x), 0.1)
    a1 = np.arctan2(TRAVE_SUP_Y - float(y), dx)
    a2 = np.arctan2(TRAVE_INF_Y - float(y), dx)
    return float(abs(a2 - a1))


def ponto_no_triangulo(px, py, ax, ay, bx, by, cx, cy):
    def sinal(x1, y1, x2, y2, x3, y3):
        return (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3)

    d1 = sinal(px, py, ax, ay, bx, by)
    d2 = sinal(px, py, bx, by, cx, cy)
    d3 = sinal(px, py, cx, cy, ax, ay)
    tem_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    tem_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (tem_neg and tem_pos)


def distancia_ponto_segmento(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq == 0:
        return float(np.hypot(px - ax, py - ay))
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    return float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)))


def estimar_prob_passe_ok(dist_passe, dist_min_linha):
    penalidade_dist = 0.012 * max(0.0, float(dist_passe) - 4.0)
    penalidade_linha = 0.22 * float(np.exp(-0.55 * max(0.0, float(dist_min_linha) - 2.0)))
    return float(np.clip(0.98 - penalidade_dist - penalidade_linha, 0.45, 0.98))


def encontrar_melhor_aliado_livre(x, y, freeze_frame, raio_livre=5.0, margem_linha=2.0):
    if not isinstance(freeze_frame, list) or not freeze_frame:
        return None

    aliados = [p for p in freeze_frame if p.get("aliado") is True]
    adversarios = [p for p in freeze_frame if p.get("aliado") is False]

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
        "dist_x_cone": dist_gol_r * int(def_no_cone),
    }


def extrair_features_taticas(x, y, freeze_frame):
    def_mais_proximo = 25.0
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
                "nome": p.get("player", {}).get("name", ""),
            })

            if eh_aliado:
                if px > x:
                    aliados_na_frente += 1
            else:
                if eh_goleiro:
                    gk_dist_gol = float(np.hypot(GOL_X - px, GOL_Y - py))
                else:
                    dist_defs.append(float(np.hypot(px - x, py - y)))

                if ponto_no_triangulo(px, py, x, y, GOL_X, TRAVE_SUP_Y, GOL_X, TRAVE_INF_Y):
                    def_no_cone += 1

        if dist_defs:
            def_mais_proximo = min(dist_defs)

    return {
        "def_mais_proximo": round(def_mais_proximo, 2),
        "def_no_cone": int(def_no_cone),
        "gk_dist_gol": round(gk_dist_gol, 2),
        "aliados_na_frente": int(aliados_na_frente),
        "jogadores_json": jogadores_json,
    }


def processar_jogo(match_id: int, jogo_nome: str, comp_label: str) -> list[dict]:
    try:
        eventos = sb.events(match_id=match_id)
    except Exception:
        return []

    if "type" not in eventos.columns:
        return []

    chutes = eventos[eventos["type"] == "Shot"]
    linhas = []
    for _, row in chutes.iterrows():
        loc = row.get("location")
        if not isinstance(loc, list) or len(loc) < 2:
            continue

        ff_raw = row.get("shot_freeze_frame")
        if not isinstance(ff_raw, list) or len(ff_raw) == 0:
            continue

        x, y = float(loc[0]), float(loc[1])
        sob_pressao = 1 if row.get("under_pressure") is True else 0
        dist_gol = round(float(np.hypot(GOL_X - x, GOL_Y - y)), 2)
        angulo_gol = round(float(np.degrees(np.arctan2(GOL_Y - y, GOL_X - x))), 2)

        parte = row.get("shot_body_part", "Unknown")
        pe_direito = 1 if parte == "Right Foot" else 0
        pe_esquerdo = 1 if parte == "Left Foot" else 0
        eh_cabeca_outro = 1 if (pe_direito == 0 and pe_esquerdo == 0) else 0

        tipo_chute = str(row.get("shot_type", "Open Play") or "Open Play")
        eh_penalti = 1 if tipo_chute == "Penalty" else 0

        sb_xg_raw = row.get("shot_statsbomb_xg")
        xg_statsbomb = round(float(sb_xg_raw) * 100, 1) if pd.notna(sb_xg_raw) else None

        resultado = str(row.get("shot_outcome", "Unknown"))
        sucesso = 1 if resultado == "Goal" else 0

        end_loc = row.get("shot_end_location")
        end_x = float(end_loc[0]) if isinstance(end_loc, list) and len(end_loc) >= 2 else x
        end_y = float(end_loc[1]) if isinstance(end_loc, list) and len(end_loc) >= 2 else y

        tatica = extrair_features_taticas(x, y, ff_raw)
        if not tatica["jogadores_json"]:
            continue

        linhas.append({
            "competicao": comp_label,
            "match_id": int(match_id),
            "jogo": jogo_nome,
            "minuto": int(row.get("minute", 0)),
            "time": str(row.get("team", "")),
            "jogador": str(row.get("player", "")),
            "tipo_chute": tipo_chute,
            "eh_penalti": eh_penalti,
            "x": round(x, 2),
            "y": round(y, 2),
            "end_x": round(end_x, 2),
            "end_y": round(end_y, 2),
            "dist_gol": dist_gol,
            "angulo_gol": angulo_gol,
            "sob_pressao": sob_pressao,
            "pe_direito": pe_direito,
            "pe_esquerdo": pe_esquerdo,
            "def_mais_proximo": tatica["def_mais_proximo"],
            "def_no_cone": tatica["def_no_cone"],
            "gk_dist_gol": tatica["gk_dist_gol"],
            "aliados_na_frente": tatica["aliados_na_frente"],
            "angulo_abertura_gol": calcular_angulo_abertura_gol(x, y),
            "eh_cabeca_outro": eh_cabeca_outro,
            "dist_x_cone": round(dist_gol * tatica["def_no_cone"], 2),
            "xg_statsbomb": xg_statsbomb,
            "resultado": resultado,
            "sucesso": sucesso,
            "freeze_frame": tatica["jogadores_json"],
        })

    return linhas


def main():
    t0 = time.time()
    artefato = joblib.load(MODEL_JOBLIB)
    modelo_xg = artefato["modelo"]
    features = list(artefato["features"])
    print(f"Modelo carregado: {artefato.get('nome_modelo', MODEL_JOBLIB)} ({len(features)} features)")

    curadorias = []

    for comp_id, season_id, comp_label in COMPETICOES_EXPORT:
        jogos = sb.matches(competition_id=comp_id, season_id=season_id)
        tarefas = [
            (int(j["match_id"]), f"{j['home_team']} vs {j['away_team']}")
            for _, j in jogos.iterrows()
        ]
        print(f"\n[{comp_label}] Coletando lances com freeze_frame de {len(tarefas)} jogos...")
        registros = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futuros = {
                executor.submit(processar_jogo, mid, nome, comp_label): mid
                for mid, nome in tarefas
            }
            for fut in as_completed(futuros):
                res = fut.result()
                if res:
                    registros.extend(res)

        if not registros:
            print(f"  [{comp_label}] Nenhum lance encontrado.")
            continue

        df_comp = pd.DataFrame(registros)
        df_comp["prob_gol_ia"] = (modelo_xg.predict_proba(df_comp[features])[:, 1] * 100).round(1)
        df_comp["diff_xg"] = (df_comp["prob_gol_ia"] - df_comp["xg_statsbomb"]).round(1)

        indices_com_aliado = []
        nomes_aliado = []
        dists_passe = []
        probs_ok_lista = []
        features_aliado = []

        for row_idx, row in df_comp.iterrows():
            melhor = encontrar_melhor_aliado_livre(float(row["x"]), float(row["y"]), row["freeze_frame"])
            if melhor is not None:
                indices_com_aliado.append(row_idx)
                nomes_aliado.append(melhor.get("nome") or "Aliado")
                dists_passe.append(melhor["dist_passe"])
                probs_ok_lista.append(estimar_prob_passe_ok(melhor["dist_passe"], melhor["dist_min_linha"]))
                features_aliado.append(extrair_features_aliado(row, melhor))

        df_comp["melhor_aliado_nome"] = None
        df_comp["prob_gol_se_passe"] = np.nan
        df_comp["prob_passe_ok"] = np.nan
        df_comp["dist_passe"] = np.nan
        df_comp["delta_passe_chute"] = np.nan
        df_comp["recomendacao_ia"] = "CHUTE"

        if features_aliado:
            X_sim_lote = pd.DataFrame(features_aliado)[features]
            probs_brutas = modelo_xg.predict_proba(X_sim_lote)[:, 1] * 100.0
            for row_idx, nome_aliado, dist_p, prob_ok, prob_bruta in zip(
                indices_com_aliado, nomes_aliado, dists_passe, probs_ok_lista, probs_brutas
            ):
                prob_ajustada = round(float(prob_bruta) * float(prob_ok), 1)
                delta = round(prob_ajustada - float(df_comp.at[row_idx, "prob_gol_ia"]), 1)
                df_comp.at[row_idx, "melhor_aliado_nome"] = nome_aliado
                df_comp.at[row_idx, "prob_gol_se_passe"] = prob_ajustada
                df_comp.at[row_idx, "prob_passe_ok"] = round(float(prob_ok) * 100.0, 1)
                df_comp.at[row_idx, "dist_passe"] = float(dist_p)
                df_comp.at[row_idx, "delta_passe_chute"] = delta
                df_comp.at[row_idx, "recomendacao_ia"] = "PASSE" if delta >= 3.0 else "CHUTE"

        dedup_cols = ["match_id", "minuto", "jogador"]
        top_chutes = (
            df_comp.sort_values("prob_gol_ia", ascending=False)
            .drop_duplicates(subset=dedup_cols)
            .head(TOP_CHUTES_POR_COMP)
        )
        chaves_chutes = set(zip(top_chutes["match_id"], top_chutes["minuto"], top_chutes["jogador"]))

        top_passes = (
            df_comp[
                (df_comp["recomendacao_ia"] == "PASSE")
                & (df_comp["delta_passe_chute"] > 0)
                & (~df_comp.apply(lambda r: (r["match_id"], r["minuto"], r["jogador"]) in chaves_chutes, axis=1))
            ]
            .sort_values("delta_passe_chute", ascending=False)
            .drop_duplicates(subset=dedup_cols)
            .head(TOP_PASSES_POR_COMP)
        )

        bloco = pd.concat([top_chutes, top_passes], ignore_index=True)
        curadorias.append(bloco)
        total_pass_comp = int((df_comp["recomendacao_ia"] == "PASSE").sum())
        print(
            f"  [{comp_label}] {len(df_comp)} chutes com freeze_frame | Total PASSE no torneio: {total_pass_comp} | "
            f"Exportados: {len(bloco)} ({len(top_chutes)} CHUTE + {len(top_passes)} PASSE)"
        )

    final_df = pd.concat(curadorias, ignore_index=True)
    final_df.to_json(OUTPUT_JSON, orient="records", force_ascii=False, indent=2)

    print(f"\nConcluído em {time.time() - t0:.1f}s! '{OUTPUT_JSON}' salvo com {len(final_df)} lances.")
    print("\nResumo por competição:")
    for comp_nome, grupo in final_df.groupby("competicao", sort=False):
        n_passe = int((grupo["recomendacao_ia"] == "PASSE").sum())
        n_chute = len(grupo) - n_passe
        print(f"  - {comp_nome:18s}: {len(grupo):2d} lances ({n_chute} CHUTE + {n_passe} PASSE)")

    passes_fora = final_df[
        (final_df["competicao"] != "Copa 2022") & (final_df["recomendacao_ia"] == "PASSE")
    ].sort_values("delta_passe_chute", ascending=False)
    print("\nTop 3 PASSE fora da Copa 2022:")
    for _, r in passes_fora.head(3).iterrows():
        print(
            f"  - [{r['competicao']}] {r['jogo']} ({r['minuto']}'): {r['jogador']} ({r['prob_gol_ia']}%) "
            f"-> {r['melhor_aliado_nome']} ({r['prob_gol_se_passe']}%, +{r['delta_passe_chute']} pp | "
            f"Passe: {r['prob_passe_ok']}% ok, {r['dist_passe']}m)"
        )


if __name__ == "__main__":
    main()
