import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from statsbombpy import sb

warnings.filterwarnings("ignore")

GOL_X, GOL_Y = 120.0, 40.0
TRAVE_SUP_Y = 36.0
TRAVE_INF_Y = 44.0

COPA_2022_CSV = "copa_2022_tatico.csv"
OUTPUT_CSV = "dataset_expandido_xg.csv"
MAX_JOGOS_NOVOS = 230
MAX_WORKERS = 6

# Competições prioritárias do StatsBomb Open Data (recentes, masculinas, com shot_freeze_frame)
COMPETICOES_ALVO = [
    (43, 3, "Copa_2018"),
    (55, 43, "Euro_2020"),
    (55, 282, "Euro_2024"),
    (223, 282, "Copa_America_2024"),
    (11, 90, "La_Liga_20_21"),
]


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


def calcular_angulo_abertura_gol(x, y):
    """Ângulo geométrico de abertura entre as duas traves (em radianos)."""
    dx = max(GOL_X - float(x), 0.1)
    a1 = np.arctan2(TRAVE_SUP_Y - float(y), dx)
    a2 = np.arctan2(TRAVE_INF_Y - float(y), dx)
    return float(abs(a2 - a1))


def extrair_features_taticas(x, y, freeze_frame):
    """Extrai métricas numéricas do shot_freeze_frame com a mesma lógica de gerar_copa_e_treinar.py."""
    def_mais_proximo = 25.0
    def_no_cone = 0
    gk_dist_gol = 3.0
    aliados_na_frente = 0

    if isinstance(freeze_frame, list) and len(freeze_frame) > 0:
        dist_defs = []
        for p in freeze_frame:
            p_loc = p.get("location")
            if not isinstance(p_loc, list) or len(p_loc) < 2:
                continue

            px, py = float(p_loc[0]), float(p_loc[1])
            eh_aliado = bool(p.get("teammate", False))
            eh_goleiro = p.get("position", {}).get("name") == "Goalkeeper"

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
    }


def processar_jogo(match_id: int, jogo_nome: str, origem_comp: str) -> list[dict]:
    """Baixa apenas os eventos de chute (Shot) de um jogo e extrai todas as features."""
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

        tatica = extrair_features_taticas(x, y, row.get("shot_freeze_frame"))
        angulo_abertura = calcular_angulo_abertura_gol(x, y)
        dist_x_cone = round(dist_gol * tatica["def_no_cone"], 2)

        linhas.append({
            "origem_comp": origem_comp,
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
            "angulo_abertura_gol": angulo_abertura,
            "eh_cabeca_outro": eh_cabeca_outro,
            "dist_x_cone": dist_x_cone,
            "xg_statsbomb": xg_statsbomb,
            "resultado": resultado,
            "sucesso": sucesso,
        })

    return linhas


def carregar_base_copa_2022() -> pd.DataFrame:
    """Carrega copa_2022_tatico.csv já existente e adiciona as 3 features engenheiradas e origem_comp."""
    df_c22 = pd.read_csv(COPA_2022_CSV)
    df_c22.insert(0, "origem_comp", "Copa_2022")
    df_c22["angulo_abertura_gol"] = [
        calcular_angulo_abertura_gol(x, y) for x, y in zip(df_c22["x"], df_c22["y"])
    ]
    df_c22["eh_cabeca_outro"] = (
        (df_c22["pe_direito"] == 0) & (df_c22["pe_esquerdo"] == 0)
    ).astype(int)
    df_c22["dist_x_cone"] = (
        df_c22["dist_gol"].astype(float) * df_c22["def_no_cone"].astype(float)
    ).round(2)

    colunas_ordem = [
        "origem_comp", "match_id", "jogo", "minuto", "time", "jogador",
        "tipo_chute", "eh_penalti", "x", "y", "end_x", "end_y",
        "dist_gol", "angulo_gol", "sob_pressao", "pe_direito", "pe_esquerdo",
        "def_mais_proximo", "def_no_cone", "gk_dist_gol", "aliados_na_frente",
        "angulo_abertura_gol", "eh_cabeca_outro", "dist_x_cone",
        "xg_statsbomb", "resultado", "sucesso",
    ]
    return df_c22[colunas_ordem]


def main():
    t0 = time.time()
    print("Consultando competições disponíveis no StatsBomb Open Data...")
    comps = sb.competitions()
    pares_disponiveis = set(zip(comps["competition_id"], comps["season_id"]))
    print(f"Total de combinações (competição, temporada) gratuitas: {len(pares_disponiveis)}")

    # Inicializa ou retoma incrementalmente o CSV expandido
    if os.path.exists(OUTPUT_CSV):
        df_existente = pd.read_csv(OUTPUT_CSV)
        match_ids_ja_baixados = set(df_existente["match_id"].astype(int).unique())
        print(f"Retomando '{OUTPUT_CSV}' existente: {len(df_existente)} chutes ({len(match_ids_ja_baixados)} jogos).")
    else:
        df_c22 = carregar_base_copa_2022()
        df_c22.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
        match_ids_ja_baixados = set(df_c22["match_id"].astype(int).unique())
        print(f"Base inicial salva em '{OUTPUT_CSV}' com Copa_2022: {len(df_c22)} chutes ({len(match_ids_ja_baixados)} jogos).")

    jogos_novos_baixados = 0

    for comp_id, season_id, origem in COMPETICOES_ALVO:
        if jogos_novos_baixados >= MAX_JOGOS_NOVOS:
            break
        if (comp_id, season_id) not in pares_disponiveis:
            print(f"[Pulando] {origem} ({comp_id}/{season_id}) não disponível em sb.competitions().")
            continue

        jogos = sb.matches(competition_id=comp_id, season_id=season_id)
        pendentes = [
            (int(j["match_id"]), f"{j['home_team']} vs {j['away_team']}")
            for _, j in jogos.iterrows()
            if int(j["match_id"]) not in match_ids_ja_baixados
        ]
        restante = MAX_JOGOS_NOVOS - jogos_novos_baixados
        pendentes = pendentes[:restante]

        if not pendentes:
            print(f"[{origem}] Todos os jogos já estavam no CSV.")
            continue

        print(f"\n[{origem}] Baixando chutes de {len(pendentes)} jogos (workers={MAX_WORKERS})...")
        registros_comp = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futuros = {
                executor.submit(processar_jogo, mid, nome, origem): mid
                for mid, nome in pendentes
            }
            concluidos = 0
            for fut in as_completed(futuros):
                concluidos += 1
                res = fut.result()
                if res:
                    registros_comp.extend(res)
                if concluidos % 20 == 0 or concluidos == len(pendentes):
                    print(f"  [{origem}] {concluidos}/{len(pendentes)} jogos processados ({len(registros_comp)} chutes)")

        if registros_comp:
            df_lote = pd.DataFrame(registros_comp)
            df_lote.to_csv(OUTPUT_CSV, mode="a", header=False, index=False, encoding="utf-8-sig")
            match_ids_ja_baixados.update(mid for mid, _ in pendentes)
            jogos_novos_baixados += len(pendentes)
            print(f"  [{origem}] Salvo incrementalmente (+{len(df_lote)} chutes).")

    df_final = pd.read_csv(OUTPUT_CSV)
    print(f"\nConcluído em {time.time() - t0:.1f}s!")
    print(f"Total em '{OUTPUT_CSV}': {len(df_final)} chutes de {df_final['match_id'].nunique()} jogos.")
    print("\nDistribuição por competição (origem_comp):")
    for comp_nome, qtd in df_final["origem_comp"].value_counts().items():
        print(f"  - {comp_nome:20s}: {qtd:5d} chutes")


if __name__ == "__main__":
    main()
