from typing import Any, Optional
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

GOL_X, GOL_Y = 120.0, 40.0
TRAVE_SUP_Y = 36.0
TRAVE_INF_Y = 44.0
MODEL_JOBLIB = "melhor_modelo_xg.joblib"

# Carrega o modelo campeão uma única vez na inicialização
artefato = joblib.load(MODEL_JOBLIB)
modelo_xg = artefato["modelo"]
FEATURES = list(artefato["features"])
brier_cv = artefato.get("metricas_cv", {}).get("brier_score")
MODELO_LABEL = f"PolyLogReg (Brier {brier_cv:.4f})" if brier_cv is not None else artefato.get("nome_modelo", "PolyLogReg")

app = FastAPI(title="API xG Tático ao Vivo", version="1.0.0")

# CORS liberado para localhost e file:// (Origin: null)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PreverXgRequest(BaseModel):
    x: Optional[float] = None
    y: Optional[float] = None
    shooter_x: Optional[float] = None
    shooter_y: Optional[float] = None
    ally_nome: Optional[str] = None
    sob_pressao: int = 0
    pe_direito: int = 1
    pe_esquerdo: int = 0
    eh_penalti: int = 0
    freeze_frame: list[dict[str, Any]] = Field(default_factory=list)
    features: Optional[dict[str, float]] = None


def calcular_angulo_abertura_gol(x: float, y: float) -> float:
    dx = max(GOL_X - float(x), 0.1)
    a1 = np.arctan2(TRAVE_SUP_Y - float(y), dx)
    a2 = np.arctan2(TRAVE_INF_Y - float(y), dx)
    return float(abs(a2 - a1))


def ponto_no_triangulo(px, py, ax, ay, bx, by, cx, cy) -> bool:
    def sinal(x1, y1, x2, y2, x3, y3):
        return (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3)

    d1 = sinal(px, py, ax, ay, bx, by)
    d2 = sinal(px, py, bx, by, cx, cy)
    d3 = sinal(px, py, cx, cy, ax, ay)
    tem_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    tem_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (tem_neg and tem_pos)


def distancia_ponto_segmento(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq == 0:
        return float(np.hypot(px - ax, py - ay))
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    return float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)))


def estimar_prob_passe_ok(dist_passe: float, dist_min_linha: float) -> float:
    penalidade_dist = 0.012 * max(0.0, float(dist_passe) - 4.0)
    penalidade_linha = 0.22 * float(np.exp(-0.55 * max(0.0, float(dist_min_linha) - 2.0)))
    return float(np.clip(0.98 - penalidade_dist - penalidade_linha, 0.45, 0.98))


def montar_features_do_payload(req: PreverXgRequest) -> tuple[dict[str, float], Optional[float], Optional[float]]:
    if req.features:
        feats = {col: float(req.features[col]) for col in FEATURES}
        return feats, None, None

    ax = float(req.x if req.x is not None else 108.0)
    ay = float(req.y if req.y is not None else 40.0)
    dist_gol = round(float(np.hypot(GOL_X - ax, GOL_Y - ay)), 2)
    angulo_gol = round(float(np.degrees(np.arctan2(GOL_Y - ay, GOL_X - ax))), 2)

    dist_defs = []
    def_no_cone = 0
    gk_dist_gol = 3.0
    aliados_na_frente = 1 if (req.shooter_x is not None and float(req.shooter_x) > ax) else 0
    dist_min_linha = 25.0

    for p in req.freeze_frame:
        px, py = float(p.get("x", 0.0)), float(p.get("y", 0.0))
        if p.get("aliado") and px == ax and py == ay and (not req.ally_nome or p.get("nome") == req.ally_nome):
            continue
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

            if req.shooter_x is not None and req.shooter_y is not None:
                d_linha = distancia_ponto_segmento(px, py, float(req.shooter_x), float(req.shooter_y), ax, ay)
                if d_linha < dist_min_linha:
                    dist_min_linha = d_linha

    def_mais_proximo = round(min(dist_defs), 2) if dist_defs else 25.0
    eh_cabeca_outro = 1 if (req.pe_direito == 0 and req.pe_esquerdo == 0) else 0

    feats = {
        "x": round(ax, 2),
        "y": round(ay, 2),
        "dist_gol": dist_gol,
        "angulo_gol": angulo_gol,
        "sob_pressao": int(req.sob_pressao),
        "pe_direito": int(req.pe_direito),
        "pe_esquerdo": int(req.pe_esquerdo),
        "eh_penalti": int(req.eh_penalti),
        "def_mais_proximo": def_mais_proximo,
        "def_no_cone": int(def_no_cone),
        "gk_dist_gol": round(gk_dist_gol, 2),
        "aliados_na_frente": int(aliados_na_frente),
        "angulo_abertura_gol": calcular_angulo_abertura_gol(ax, ay),
        "eh_cabeca_outro": eh_cabeca_outro,
        "dist_x_cone": dist_gol * int(def_no_cone),
    }

    dist_passe = None
    prob_ok = None
    if req.shooter_x is not None and req.shooter_y is not None:
        dist_passe = round(float(np.hypot(ax - float(req.shooter_x), ay - float(req.shooter_y))), 1)
        prob_ok = estimar_prob_passe_ok(dist_passe, dist_min_linha)

    return feats, dist_passe, prob_ok


@app.get("/health")
def health():
    return {
        "status": "ok",
        "modelo": MODELO_LABEL,
        "num_features": len(FEATURES),
    }


@app.post("/prever_xg")
def prever_xg(req: PreverXgRequest):
    feats, dist_passe, prob_ok = montar_features_do_payload(req)
    X_in = pd.DataFrame([feats])[FEATURES]
    prob_gol = round(float(modelo_xg.predict_proba(X_in)[0, 1] * 100.0), 1)

    resp = {
        "prob_gol": prob_gol,
        "modelo": MODELO_LABEL,
    }
    if prob_ok is not None and dist_passe is not None:
        resp["prob_passe_ok"] = round(prob_ok * 100.0, 1)
        resp["dist_passe"] = dist_passe
        resp["prob_gol_ajustado"] = round(prob_gol * prob_ok, 1)
    return resp
