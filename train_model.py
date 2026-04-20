"""
train_model.py
==============
Entrena el clasificador gasto/ingreso y expone las funciones
de predicción para que otros scripts puedan importarlas.

Funciones exportables:
    normalizar(texto)
    segmentar(texto)
    predecir_multitransaccion(modelo, embedder, texto)

Uso para entrenar:
    python train_model.py

Uso como módulo desde otro fichero:
    from train_model import predecir_multitransaccion, segmentar
"""

import os
import sys
import pickle
import re
import random

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import extraer_importe


# ══════════════════════════════════════════════════════════════
# NORMALIZACIÓN
# ══════════════════════════════════════════════════════════════

def normalizar(texto: str) -> str:
    texto = texto.lower()
    texto = re.sub(r'[€$£]', ' euros ', texto)
    texto = re.sub(r'\d+', ' __NUM__ ', texto)
    texto = re.sub(r'[^\w\s]', ' ', texto)
    return texto


# ══════════════════════════════════════════════════════════════
# SEGMENTADOR MULTI-TRANSACCIÓN
# Solo separa por "y/pero/aunque" cuando van seguidos de un
# verbo de transacción, para no cortar "mil doscientos y cincuenta".
# ══════════════════════════════════════════════════════════════

_VERBOS_TX = (
    r'(?:pagu[eé]|cobr[eé]|gast[eé]|recibi[oó]|ingres[eé]|pag[oó]|'
    r'me\s+(?:pagaron|cobraron|ingresaron|dieron|quitaron|cargaron|'
    r'abonaron|transfirieron|llegaron|entraron|cayeron|cobr[oó]|'
    r'cost[oó]|sali[oó])|'
    r'he\s+(?:pagado|cobrado|gastado|ingresado|abonado|desembolsado|recibido)|'
    r'hab[íi]a\s+(?:pagado|cobrado|gastado|ingresado|abonado|desembolsado|recibido)|'
    r'se\s+(?:fueron|me\s+fueron)|'
    r'desembolsé|aboné|solté|percibí|obtuve|tuve\s+que\s+pagar|perdí|he\s+perdido)'
)
_ADV_OPT = r'(?:ya\s+|también\s+|entonces\s+|solo\s+|antes\s+|después\s+|por\s+fin\s+)?'

_PATRON_SEPARADOR = re.compile(
    r'\b(?:'
    r'y\s+luego\b|luego\b|después\b|despues\b|entonces\b|'
    r'más\s+tarde\b|a\s+continuación\b|a\s+continuacion\b|'
    r'y\s+también\b|y\s+tambien\b|además\b|ademas\b|'
    r'y\s+encima\b|y\s+aparte\b|pero\s+también\b|pero\s+tambien\b|'
    r'sin\s+embargo\b|en\s+cambio\b|'
    r'por\s+(?:otro\s+lado|otra\s+parte)\b|'
    r'a\s+su\s+vez\b|'
    r'al\s+(?:principio|final|mismo\s+tiempo)\b|'
    r'(?:y|pero|aunque|mientras)\s+' + _ADV_OPT + r'(?=' + _VERBOS_TX + r')'
    r')',
    re.IGNORECASE,
)

_PATRON_VERBO = re.compile(_VERBOS_TX, re.IGNORECASE)

_PALABRAS_NUMERICAS = {
    'cero','uno','una','dos','tres','cuatro','cinco','seis','siete','ocho','nueve',
    'diez','once','doce','trece','catorce','quince','veinte','treinta','cuarenta',
    'cincuenta','sesenta','setenta','ochenta','noventa','cien','ciento',
    'doscientos','doscientas','trescientos','trescientas','cuatrocientos','cuatrocientas',
    'quinientos','quinientas','seiscientos','seiscientas','setecientos','setecientas',
    'ochocientos','ochocientas','novecientos','novecientas','mil','millon','millones',
}

_PATRON_ELIPSIS = re.compile(
    r'(?<!\w)(?:y|más|mas)\s+'
    r'(\d[\d.,]*'
    r'|(?:cero|uno?|una?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|'
    r'once|doce|trece|catorce|quince|veinte|treinta|cuarenta|cincuenta|'
    r'sesenta|setenta|ochenta|noventa|cien(?:to)?|'
    r'doscient[ao]s|trescient[ao]s|cuatrocient[ao]s|quinient[ao]s|'
    r'seiscient[ao]s|setecient[ao]s|ochocient[ao]s|novecient[ao]s|mil))',
    re.IGNORECASE,
)


def _token_antes_es_numerico(texto: str, pos: int) -> bool:
    antes  = texto[:pos].rstrip()
    ultimo = antes.split()[-1].lower().strip('.,') if antes.split() else ''
    return ultimo in _PALABRAS_NUMERICAS or ultimo.isdigit()


def _extraer_verbo_prefijo(texto: str) -> str:
    m = _PATRON_VERBO.search(texto)
    return texto[:m.end()].strip() if m else None


def _expandir_elipsis(segmento: str) -> list:
    """
    Expande elipsis verbal dentro de un segmento.
    "me cobraron 50 del gym y 20 del spotify"
    → ["me cobraron 50 del gym", "me cobraron 20 del spotify"]
    Solo actúa si hay exactamente UN verbo y el "y" no une palabras numéricas.
    """
    if len(list(_PATRON_VERBO.finditer(segmento))) != 1:
        return [segmento]
    splits = [m for m in _PATRON_ELIPSIS.finditer(segmento)
              if not _token_antes_es_numerico(segmento, m.start())]
    if not splits:
        return [segmento]
    prefijo = _extraer_verbo_prefijo(segmento)
    if not prefijo:
        return [segmento]
    partes, ultimo = [], 0
    for m in splits:
        parte = segmento[ultimo:m.start()].strip()
        if parte:
            partes.append(parte)
        ultimo = m.start(1)
    parte_final = segmento[ultimo:].strip()
    if parte_final:
        partes.append(parte_final)
    if len(partes) <= 1:
        return [segmento]
    resultado = [partes[0]]
    for p in partes[1:]:
        if not _PATRON_VERBO.search(p):
            resultado.append(f"{prefijo} {p}")
        else:
            resultado.append(p)
    return [r for r in resultado if len(r.split()) >= 2]


def segmentar(texto: str) -> list:
    """
    Segmentación en dos pasos:
    1. Separar por conectores explícitos (y luego, pero, aunque, etc.)
    2. Expandir elipsis verbal: "me cobraron X y Y" → dos transacciones
    """
    partes    = _PATRON_SEPARADOR.split(texto)
    segmentos = [p.strip() for p in partes if p and len(p.strip().split()) >= 2]
    if not segmentos:
        segmentos = [texto.strip()]
    resultado = []
    for seg in segmentos:
        resultado.extend(_expandir_elipsis(seg))
    return resultado if resultado else [texto.strip()]


# ══════════════════════════════════════════════════════════════
# PREDICCIÓN
# ══════════════════════════════════════════════════════════════

def _predecir_segmento(modelo, embedder, texto: str) -> dict:
    norm      = normalizar(texto)
    emb       = embedder.encode([norm])
    etiqueta  = modelo.predict(emb)[0]
    probs     = modelo.predict_proba(emb)[0]
    clases    = list(modelo.classes_)
    confianza = round(probs[clases.index(etiqueta)] * 100, 1)
    importe   = extraer_importe(texto)

    importe_con_signo = None
    if importe is not None:
        importe_con_signo = importe if etiqueta == "ingreso" else -importe

    return {
        "texto":             texto,
        "etiqueta":          etiqueta,
        "confianza":         confianza,
        "importe":           importe,
        "importe_con_signo": importe_con_signo,
    }


def predecir_multitransaccion(modelo, embedder, texto: str) -> list:
    """
    Detecta y clasifica todas las transacciones en un texto.
    Devuelve lista de dicts, uno por transacción encontrada.
    Cada dict: texto, etiqueta, confianza, importe, importe_con_signo.
    """
    return [_predecir_segmento(modelo, embedder, seg) for seg in segmentar(texto)]


def consolidar_transacciones(transacciones: list) -> dict:
    """
    Suma todos los importes con signo y determina si el resultado
    global es gasto o ingreso.

    - Ingresos suman (+), gastos restan (-)
    - Total positivo → ingreso neto
    - Total negativo → gasto neto
    - Sin importes → usa la etiqueta de mayor confianza

    Devuelve:
      total, etiqueta_neta, n_transacciones, n_con_importe, desglose
    """
    importes = [r["importe_con_signo"] for r in transacciones
                if r["importe_con_signo"] is not None]

    if importes:
        total = round(sum(importes), 2)
        etiqueta_neta = "ingreso" if total >= 0 else "gasto"
    else:
        total = None
        mejor = max(transacciones, key=lambda r: r["confianza"])
        etiqueta_neta = mejor["etiqueta"]

    return {
        "total":           total,
        "etiqueta_neta":   etiqueta_neta,
        "n_transacciones": len(transacciones),
        "n_con_importe":   len(importes),
        "desglose":        transacciones,
    }


# ══════════════════════════════════════════════════════════════
# FILTRO DE CALIDAD DEL DATASET
# ══════════════════════════════════════════════════════════════

VERBOS_ACCIONABLES = {
    "pagué","pagar","pagado","pagamos","gasté","gastado","gastamos",
    "cobrado","cobraron","cobró","cobrar","desembolsé","desembolsado",
    "aboné","abonado","solté","costó","costaron","salió","cargado",
    "cargaron","cargó","tuve","acabo","invertí",
    "cobré","recibí","recibido","ingresé","ingresaron","ingresado",
    "percibí","percibido","pagaron","transfirieron","transferido",
    "abonaron","abonó","cayeron","llegaron","llegó","obtuve",
    "devolvieron","devuelto","entraron",
}

def tiene_verbo_accionable(texto: str) -> bool:
    return bool(set(texto.lower().split()) & VERBOS_ACCIONABLES)

def es_frase_util(texto_norm: str) -> bool:
    return len(texto_norm.split()) >= 3 or tiene_verbo_accionable(texto_norm)


# ══════════════════════════════════════════════════════════════
# ENTRENAMIENTO — solo al ejecutar directamente
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":

    BASE         = os.path.dirname(os.path.abspath(__file__))
    DATASET_PATH = os.path.join(BASE, "data", "dataset_vosk.csv")
    MODEL_PATH   = os.path.join(BASE, "modelo.pkl")

    print("Cargando dataset...", end=" ", flush=True)
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["oracion", "etiqueta"])
    df = df[df["etiqueta"].isin(["gasto", "ingreso"])].copy()

    # ── Incorporar feedback pendiente ─────────────────────────
    FEEDBACK_PATH = os.path.join(BASE, "feedback_pendiente.csv")
    n_feedback = 0
    if os.path.exists(FEEDBACK_PATH):
        df_fb = pd.read_csv(FEEDBACK_PATH)
        df_fb = df_fb.dropna(subset=["oracion", "etiqueta"])
        df_fb = df_fb[df_fb["etiqueta"].isin(["gasto", "ingreso"])].copy()
        df_fb = df_fb.rename(columns={"oracion": "oracion"})

        if len(df_fb) > 0:
            # Solo las correcciones (correcto=False) y refuerzos (correcto=True)
            # Dar más peso a las correcciones repitiéndolas
            correcciones = df_fb[df_fb["correcto"] == False][["oracion", "etiqueta"]]
            refuerzos    = df_fb[df_fb["correcto"] == True][["oracion", "etiqueta"]]

            frames = [df[["oracion", "etiqueta"]]]
            if len(correcciones) > 0:
                # Repetir correcciones 5 veces para que tengan más peso
                frames.extend([correcciones] * 5)
                print(f"\n  Correcciones pendientes: {len(correcciones)} "
                      f"(repetidas x5)", end="")
            if len(refuerzos) > 0:
                frames.append(refuerzos)
                print(f"\n  Refuerzos pendientes: {len(refuerzos)}", end="")

            df = pd.concat(frames, ignore_index=True)
            n_feedback = len(df_fb)

            # Archivar el feedback procesado
            archivo_path = FEEDBACK_PATH.replace(
                "feedback_pendiente.csv",
                "feedback_aplicado.csv"
            )
            if os.path.exists(archivo_path):
                df_fb.to_csv(archivo_path, mode="a", header=False, index=False)
            else:
                df_fb.to_csv(archivo_path, index=False)

            # Limpiar el pendiente
            open(FEEDBACK_PATH, "w").write("oracion,etiqueta,importe,etiqueta_original,correcto\n")
            print(f"\n  Feedback archivado en feedback_aplicado.csv", end="")

    df["oracion_norm"] = df["oracion"].apply(normalizar)
    df = df[df["oracion_norm"].apply(es_frase_util)].copy()
    print(f"listo.  {len(df)} filas"
          + (f" (+{n_feedback} feedback)" if n_feedback else "")
          + f" — {df['etiqueta'].value_counts().to_dict()}")

    X_texto = df["oracion_norm"].tolist()
    y       = df["etiqueta"].tolist()

    print("Cargando embedder...", end=" ", flush=True)
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    print("listo.")

    print("Generando embeddings...", end=" ", flush=True)
    X_emb = embedder.encode(X_texto, show_progress_bar=False, batch_size=128)
    print("listo.")

    X_train, X_test, y_train, y_test = train_test_split(
        X_emb, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Entrenando clasificador...", end=" ", flush=True)
    modelo = CalibratedClassifierCV(LinearSVC(C=5, max_iter=3000), cv=3)
    modelo.fit(X_train, y_train)
    print("listo.")

    print("\nReporte (test 20%):")
    print(classification_report(modelo.predict(X_test), y_test))

    print("Validación cruzada (5-fold, muestra 3000):")
    idx = list(range(len(X_emb)))
    random.seed(42); random.shuffle(idx)
    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(modelo, X_emb[idx[:3000]], [y[i] for i in idx[:3000]], cv=cv, scoring="f1_macro")
    acc    = cross_val_score(modelo, X_emb[idx[:3000]], [y[i] for i in idx[:3000]], cv=cv, scoring="accuracy")
    print(f"  F1  medio : {scores.mean():.3f} ± {scores.std():.3f}")
    print(f"  Acc medio : {acc.mean():.3f} ± {acc.std():.3f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump((modelo, embedder), f)
    print(f"\nModelo guardado en '{MODEL_PATH}'")