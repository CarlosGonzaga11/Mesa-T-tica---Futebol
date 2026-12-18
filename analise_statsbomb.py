import numpy as np
import pandas as pd
from statsbombpy import sb

# 1. Lista as competições gratuitas disponíveis no StatsBomb Open Data
print("Buscando competições gratuitas...")
competicoes = sb.competitions()

# Exemplo: Copa do Mundo 2022 (competition_id=43, season_id=106)
# Você pode trocar pelos IDs de outras ligas impressas abaixo se preferir
print(competicoes[["competition_id", "competition_name", "season_id", "season_name"]].head(10))

COMP_ID = 43
SEASON_ID = 106

print(f"\nCarregando jogos da competição {COMP_ID} / temporada {SEASON_ID}...")
jogos = sb.matches(competition_id=COMP_ID, season_id=SEASON_ID)

# Pega o primeiro jogo da lista (na Copa 2022, costuma incluir a final se filtrar ou o último)
match_id = jogos.iloc[-1]["match_id"]
time_casa = jogos.iloc[-1]["home_team"]
time_fora = jogos.iloc[-1]["away_team"]
print(f"Analisando jogo: {time_casa} vs {time_fora} (match_id={match_id})")

# 2. Baixa todos os eventos desse jogo
eventos = sb.events(match_id=match_id)

# 3. Filtra apenas Passes e Finalizações (Shots)
lances = eventos[eventos["type"].isin(["Pass", "Shot"])].copy()

registros = []

# No StatsBomb, o campo tem tamanho 120 x 80 (o gol adversário fica em x=120, y=40)
GOL_X, GOL_Y = 120.0, 40.0

for _, row in lances.iterrows():
    loc = row.get("location")
    if not isinstance(loc, list) or len(loc) < 2:
        continue

    x, y = loc[0], loc[1]
    tipo = row["type"]
    sob_pressao = 1 if row.get("under_pressure") is True else 0

    # Calcula distância e ângulo até o centro do gol
    dist_gol = np.hypot(GOL_X - x, GOL_Y - y)
    angulo_gol = np.degrees(np.arctan2(GOL_Y - y, GOL_X - x))

    if tipo == "Shot":
        parte_corpo = row.get("shot_body_part", "Unknown")
        resultado = row.get("shot_outcome", "Unknown")
        xg = row.get("shot_statsbomb_xg", 0.0)
        sucesso = 1 if resultado == "Goal" else 0
    else:  # Pass
        parte_corpo = row.get("pass_body_part", "Unknown")
        resultado = "Complete" if pd.isna(row.get("pass_outcome")) else row.get("pass_outcome")
        xg = 0.0
        sucesso = 1 if resultado == "Complete" else 0

    # Traduz rapidamente o pé/parte do corpo
    if parte_corpo == "Right Foot":
        pe = "Destro (Direito)"
    elif parte_corpo == "Left Foot":
        pe = "Canhoto (Esquerdo)"
    elif parte_corpo == "Head":
        pe = "Cabeça"
    else:
        pe = str(parte_corpo)

    registros.append({
        "minuto": row.get("minute", 0),
        "time": row.get("team", ""),
        "jogador": row.get("player", ""),
        "tipo": tipo,
        "x": round(x, 2),
        "y": round(y, 2),
        "dist_gol": round(dist_gol, 2),
        "angulo_gol": round(angulo_gol, 2),
        "parte_corpo": pe,
        "sob_pressao": sob_pressao,
        "xg_statsbomb": round(xg, 4),
        "resultado": resultado,
        "sucesso": sucesso
    })

df = pd.DataFrame(registros)

# 4. Resumo rápido no terminal
print("\n--- RESUMO DO JOGO ---")
print(f"Total de passes e chutes extraídos: {len(df)}")
print("\nFinalizações por pé utilizado:")
shots = df[df["tipo"] == "Shot"]
print(shots["parte_corpo"].value_counts())

print("\nExemplo de 5 lances prontos para IA:")
print(shots[["minuto", "jogador", "x", "y", "dist_gol", "parte_corpo", "sob_pressao", "xg_statsbomb", "resultado"]].head(5))

# 5. Salva o dataset para treinar modelos depois
arquivo_saida = "dados_treino.csv"
df.to_csv(arquivo_saida, index=False, encoding="utf-8-sig")
print(f"\nDataset salvo com sucesso em '{arquivo_saida}'!")