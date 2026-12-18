import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Carrega o dataset gerado
df = pd.read_csv("dados_treino.csv")

# Transforma a coluna 'parte_corpo' em números (0/1) para a IA entender
df["pe_direito"] = (df["parte_corpo"] == "Destro (Direito)").astype(int)
df["pe_esquerdo"] = (df["parte_corpo"] == "Canhoto (Esquerdo)").astype(int)

features = ["x", "y", "dist_gol", "angulo_gol", "sob_pressao", "pe_direito", "pe_esquerdo"]

def treinar_e_avaliar(tipo_lance):
    subset = df[df["tipo"] == tipo_lance].dropna(subset=features + ["sucesso"])
    print(f"\n=== MODELO: {tipo_lance.upper()} ({len(subset)} lances) ===")

    if len(subset) < 15:
        print("Poucos dados nesse jogo para treinar bem. (Depois dá para juntar vários jogos!)")
        return None

    X = subset[features]
    y = subset["sucesso"]

    # Se só tiver 1 classe (ex: nenhum gol), não dá para treinar classificador
    if y.nunique() < 2:
        print("Todos os lances tiveram o mesmo resultado. Junte mais jogos para treinar este modelo.")
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)

    preds = modelo.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Acurácia no teste: {acc * 100:.1f}%")

    # Mostra quais fatores mais pesaram na decisão da IA
    importancias = sorted(zip(features, modelo.feature_importances_), key=lambda x: x[1], reverse=True)
    print("Fatores mais importantes:")
    for nome, imp in importancias[:4]:
        print(f"  - {nome}: {imp * 100:.1f}%")

    return modelo

modelo_passe = treinar_e_avaliar("Pass")
modelo_chute = treinar_e_avaliar("Shot")

# 2. Simulação tática: comparar destro vs canhoto / livre vs pressionado
def simular_cenario(modelo, nome_modelo, cenario_dict, label):
    if modelo is None:
        return
    entrada = pd.DataFrame([cenario_dict])
    prob = modelo.predict_proba(entrada)[0][1] * 100
    print(f"[{nome_modelo}] {label}: {prob:.1f}% de chance de sucesso")

if modelo_passe is not None:
    print("\n--- SIMULAÇÃO DE DECISÃO (MEIO-CAMPO, x=75, y=40) ---")
    base_x, base_y = 75.0, 40.0
    dist = np.hypot(120.0 - base_x, 40.0 - base_y)
    ang = np.degrees(np.arctan2(40.0 - base_y, 120.0 - base_x))

    simular_cenario(modelo_passe, "Passe", {
        "x": base_x, "y": base_y, "dist_gol": dist, "angulo_gol": ang,
        "sob_pressao": 0, "pe_direito": 1, "pe_esquerdo": 0
    }, "Destro Livre")

    simular_cenario(modelo_passe, "Passe", {
        "x": base_x, "y": base_y, "dist_gol": dist, "angulo_gol": ang,
        "sob_pressao": 1, "pe_direito": 1, "pe_esquerdo": 0
    }, "Destro Sob Pressão")

    simular_cenario(modelo_passe, "Passe", {
        "x": base_x, "y": base_y, "dist_gol": dist, "angulo_gol": ang,
        "sob_pressao": 0, "pe_direito": 0, "pe_esquerdo": 1
    }, "Canhoto Livre")

    simular_cenario(modelo_passe, "Passe", {
        "x": base_x, "y": base_y, "dist_gol": dist, "angulo_gol": ang,
        "sob_pressao": 1, "pe_direito": 0, "pe_esquerdo": 1
    }, "Canhoto Sob Pressão")