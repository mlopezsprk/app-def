"""
server/main.py
==============
FastAPI + Vosk + pipeline de clasificación.
Corre dentro del contenedor Docker.

Endpoints:
    POST /analizar   <- recibe audio WAV, devuelve transcripción + clasificación
    GET  /health     <- healthcheck para saber si el servidor está listo
"""

import os
import sys
import json
import wave
import pickle
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from vosk import Model, KaldiRecognizer

sys.path.insert(0, "/app")
from pipeline import extraer_importe  # pipeline.py montado como volumen en /app

BASE = Path("/app")

app = FastAPI(title="Clasificador gasto/ingreso", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Carga diferida: solo una vez al arrancar ───────────────────
_vosk_model   = None
_clasificador = None
_embedder     = None


def get_vosk():
    global _vosk_model
    if _vosk_model is None:
        model_path = BASE / "vosk-model"
        if not model_path.exists():
            raise RuntimeError(f"Modelo Vosk no encontrado en {model_path}")
        print("Cargando modelo Vosk...", flush=True)
        _vosk_model = Model(str(model_path))
        print("Vosk listo.", flush=True)
    return _vosk_model


def get_clasificador():
    global _clasificador, _embedder
    if _clasificador is None:
        pkl_path = BASE / "modelo.pkl"
        if not pkl_path.exists():
            raise RuntimeError(f"modelo.pkl no encontrado en {pkl_path}")
        print("Cargando modelo de clasificación...", flush=True)
        with open(pkl_path, "rb") as f:
            _clasificador, _embedder = pickle.load(f)
        print("Clasificador listo.", flush=True)
    return _clasificador, _embedder


# ── Normalización (idéntica a train_model.py) ─────────────────
import re

def normalizar(texto: str) -> str:
    texto = texto.lower()
    texto = re.sub(r'[€$£]', ' euros ', texto)
    texto = re.sub(r'\d+', ' __NUM__ ', texto)
    texto = re.sub(r'[^\w\s]', ' ', texto)
    return texto


# ── Segmentador (idéntico a train_model.py) ─────────────────────────────────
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
_PATRON_SEP = re.compile(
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
    'doscientos','doscientas','trescientos','trescientas','cuatrocientos',
    'quinientos','seiscientos','setecientos','ochocientos','novecientos','mil',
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

def _tok_numerico(texto, pos):
    antes = texto[:pos].rstrip()
    t = antes.split()[-1].lower().strip('.,') if antes.split() else ''
    return t in _PALABRAS_NUMERICAS or t.isdigit()

def _prefijo_verbo(texto):
    m = _PATRON_VERBO.search(texto)
    return texto[:m.end()].strip() if m else None

def _expandir_elipsis(seg):
    if len(list(_PATRON_VERBO.finditer(seg))) != 1:
        return [seg]
    splits = [m for m in _PATRON_ELIPSIS.finditer(seg) if not _tok_numerico(seg, m.start())]
    if not splits:
        return [seg]
    pref = _prefijo_verbo(seg)
    if not pref:
        return [seg]
    partes, ultimo = [], 0
    for m in splits:
        p = seg[ultimo:m.start()].strip()
        if p: partes.append(p)
        ultimo = m.start(1)
    pf = seg[ultimo:].strip()
    if pf: partes.append(pf)
    if len(partes) <= 1:
        return [seg]
    res = [partes[0]]
    for p in partes[1:]:
        res.append(p if _PATRON_VERBO.search(p) else f"{pref} {p}")
    return [r for r in res if len(r.split()) >= 2]

def segmentar(texto: str) -> list:
    partes    = _PATRON_SEP.split(texto)
    segmentos = [p.strip() for p in partes if p and len(p.strip().split()) >= 2]
    if not segmentos:
        segmentos = [texto.strip()]
    resultado = []
    for seg in segmentos:
        resultado.extend(_expandir_elipsis(seg))
    return resultado if resultado else [texto.strip()]
def clasificar_segmento(texto: str) -> dict:
    clf, emb = get_clasificador()
    norm      = normalizar(texto)
    embedding = emb.encode([norm])
    etiqueta  = clf.predict(embedding)[0]
    probs     = clf.predict_proba(embedding)[0]
    clases    = list(clf.classes_)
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


# ── Transcripción con Vosk ─────────────────────────────────────

def transcribir_wav(ruta_wav: str) -> str:
    vosk = get_vosk()
    with wave.open(ruta_wav, "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise HTTPException(
                status_code=400,
                detail="El audio debe ser WAV mono 16-bit. "
                       "Asegúrate de que el cliente graba en ese formato."
            )
        sample_rate = wf.getframerate()
        rec = KaldiRecognizer(vosk, sample_rate)
        rec.SetWords(True)

        resultados = []
        while True:
            data = wf.readframes(4000)
            if not data:
                break
            if rec.AcceptWaveform(data):
                r = json.loads(rec.Result())
                if r.get("text"):
                    resultados.append(r["text"])

        # Capturar el último fragmento parcial
        final = json.loads(rec.FinalResult())
        if final.get("text"):
            resultados.append(final["text"])

    return " ".join(resultados).strip()


# ── Endpoints ─────────────────────────────────────────────────

@app.get("/health")
def health():
    """Healthcheck — devuelve ok cuando el servidor está listo."""
    return {"status": "ok"}


@app.post("/analizar")
async def analizar(audio: UploadFile = File(...)):
    """
    Recibe un fichero de audio WAV (mono, 16-bit, cualquier sample rate).
    Devuelve la transcripción y la clasificación de cada transacción detectada.

    Respuesta:
    {
        "transcripcion": "me pagaron cien euros y luego gasté cincuenta",
        "transacciones": [
            {
                "texto": "me pagaron cien euros",
                "etiqueta": "ingreso",
                "confianza": 94.1,
                "importe": 100.0,
                "importe_con_signo": 100.0
            },
            ...
        ]
    }
    """
    if not audio.filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Solo se aceptan ficheros WAV.")

    contenido = await audio.read()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(contenido)
        ruta_tmp = tmp.name

    try:
        transcripcion = transcribir_wav(ruta_tmp)
    finally:
        os.unlink(ruta_tmp)

    if not transcripcion:
        return {"transcripcion": "", "transacciones": [], "consolidado": None}

    segmentos     = segmentar(transcripcion)
    transacciones = [clasificar_segmento(seg) for seg in segmentos]

    # Consolidar: sumar importes y determinar etiqueta neta
    importes = [r["importe_con_signo"] for r in transacciones
                if r["importe_con_signo"] is not None]
    if importes:
        total = round(sum(importes), 2)
        etiqueta_neta = "ingreso" if total >= 0 else "gasto"
    else:
        total = None
        mejor = max(transacciones, key=lambda r: r["confianza"])
        etiqueta_neta = mejor["etiqueta"]

    consolidado = {
        "total":           total,
        "etiqueta_neta":   etiqueta_neta,
        "n_transacciones": len(transacciones),
        "n_con_importe":   len(importes),
    }

    return {
        "transcripcion": transcripcion,
        "transacciones": transacciones,
        "consolidado":   consolidado,
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)

# ══════════════════════════════════════════════════════════════
# FEEDBACK — guarda en disco, NO reentrena en caliente
# ══════════════════════════════════════════════════════════════

import csv as _csv
from pydantic import BaseModel
from typing import Optional

FEEDBACK_PATH = BASE / "feedback_pendiente.csv"

class FeedbackItem(BaseModel):
    texto:             str
    etiqueta:          str        # etiqueta correcta según el usuario
    importe:           Optional[float] = None
    etiqueta_original: Optional[str]   = None
    correcto:          bool


@app.post("/feedback")
async def recibir_feedback(item: FeedbackItem):
    """
    Guarda el feedback en feedback_pendiente.csv (montado como volumen).
    NO reentrena en caliente — el reentrenamiento real se hace con
    train_model.py desde la máquina host cuando el usuario lo decida.
    """
    escribir_cabecera = not FEEDBACK_PATH.exists()

    with open(FEEDBACK_PATH, "a", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(
            f, fieldnames=["oracion", "etiqueta", "importe",
                           "etiqueta_original", "correcto"]
        )
        if escribir_cabecera:
            writer.writeheader()
        writer.writerow({
            "oracion":           item.texto,
            "etiqueta":          item.etiqueta,
            "importe":           item.importe if item.importe is not None else "",
            "etiqueta_original": item.etiqueta_original or "",
            "correcto":          item.correcto,
        })

    # Contar cuántos feedbacks hay pendientes para informar al usuario
    n_pendientes = sum(1 for _ in open(FEEDBACK_PATH, encoding="utf-8")) - 1

    return {
        "status":       "guardado",
        "n_pendientes": n_pendientes,
        "mensaje":      "Ejecuta train_model.py para aplicar las correcciones.",
    }


@app.get("/feedback/count")
async def feedback_count():
    """Devuelve cuántos feedbacks hay pendientes de aplicar."""
    if not FEEDBACK_PATH.exists():
        return {"n_pendientes": 0}
    n = sum(1 for _ in open(FEEDBACK_PATH, encoding="utf-8")) - 1
    return {"n_pendientes": max(0, n)}


# ══════════════════════════════════════════════════════════════
# CSV — añade al dataset en disco, NO reentrena en caliente
# ══════════════════════════════════════════════════════════════

@app.post("/entrenar_csv")
async def entrenar_csv(csv: UploadFile = File(...)):
    """
    Recibe un CSV con columnas 'oracion' y 'etiqueta' y lo añade
    al dataset_vosk.csv en disco.
    El reentrenamiento real se hace con train_model.py.
    """
    import io as _io

    contenido = await csv.read()
    texto_csv = contenido.decode("utf-8")

    reader     = _csv.DictReader(_io.StringIO(texto_csv))
    filas      = list(reader)
    fieldnames = reader.fieldnames or []

    if "oracion" not in fieldnames or "etiqueta" not in fieldnames:
        raise HTTPException(
            400,
            f"El CSV debe tener columnas 'oracion' y 'etiqueta'. "
            f"Encontradas: {fieldnames}"
        )

    filas_validas = [
        f for f in filas
        if f.get("etiqueta", "").strip() in ("gasto", "ingreso")
        and f.get("oracion", "").strip()
    ]

    if not filas_validas:
        raise HTTPException(400, "No hay filas válidas (gasto/ingreso) en el CSV.")

    dataset_path = BASE / "dataset_vosk.csv"
    existentes   = set()
    n_anterior   = 0

    if dataset_path.exists():
        with open(dataset_path, newline="", encoding="utf-8") as f:
            for row in _csv.DictReader(f):
                existentes.add(row.get("oracion", "").lower().strip())
                n_anterior += 1

    nuevas = [
        f for f in filas_validas
        if f["oracion"].lower().strip() not in existentes
    ]
    n_nuevas = len(nuevas)

    if n_nuevas > 0:
        escribir_cabecera = not dataset_path.exists()
        with open(dataset_path, "a", newline="", encoding="utf-8") as f:
            writer = _csv.DictWriter(f, fieldnames=["oracion", "etiqueta"])
            if escribir_cabecera:
                writer.writeheader()
            for fila in nuevas:
                writer.writerow({
                    "oracion":  fila["oracion"].strip(),
                    "etiqueta": fila["etiqueta"].strip(),
                })

    print(f"CSV recibido: {n_nuevas} frases nuevas añadidas al dataset.", flush=True)

    return {
        "status":    "guardado",
        "n_nuevas":  n_nuevas,
        "n_total":   n_anterior + n_nuevas,
        "mensaje":   "Ejecuta train_model.py para reentrenar con los nuevos datos.",
    }