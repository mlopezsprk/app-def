"""
Entrenamiento interactivo con feedback humano
=============================================
Flujo:
  1. Entrena el modelo con dataset_vosk.csv
  2. Bucle de testing por CLI:
       - Introduces una frase (puede contener varias transacciones)
       - El modelo predice etiqueta E importe
       - Confirmas si la etiqueta es correcta (s/n)
       - Si hay importe, confirmas si es correcto (s/n)
       - Las correcciones se acumulan y reentrenan cada 5
  3. 'guardar' persiste modelo.pkl y dataset actualizado

Uso:
    python train_interactive.py
"""

import os
import sys
import pickle
import re
import random

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import extraer_importe
from train_model import (
    normalizar, segmentar, predecir_multitransaccion,
    es_frase_util, VERBOS_ACCIONABLES,
)

BASE         = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE, "data", "dataset_vosk.csv")
MODEL_PATH   = os.path.join(BASE, "modelo.pkl")


# ══════════════════════════════════════════════════════════════
# ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════

def entrenar_modelo(X_emb, y):
    modelo = CalibratedClassifierCV(LinearSVC(C=5, max_iter=3000), cv=3)
    modelo.fit(X_emb, y)
    return modelo


def reentrenar(modelo_actual, embedder, X_emb_cache, y_cache,
               nuevas_frases, nuevas_etiquetas):
    print("\n  Reentrenando...", end=" ", flush=True)
    nuevos_emb = embedder.encode(
        [normalizar(f) for f in nuevas_frases],
        show_progress_bar=False
    )
    X_nuevo      = np.vstack([X_emb_cache, nuevos_emb])
    y_nuevo      = y_cache + nuevas_etiquetas
    nuevo_modelo = entrenar_modelo(X_nuevo, y_nuevo)
    print("listo.\n")
    return nuevo_modelo, X_nuevo, y_nuevo


# ══════════════════════════════════════════════════════════════
# HELPERS CLI
# ══════════════════════════════════════════════════════════════

def pedir_input(prompt, opciones=None):
    while True:
        try:
            r = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if opciones is None or r in opciones:
            return r
        print(f"  Responde con: {'/'.join(opciones)}")


def pedir_importe(prompt):
    """Pide un importe numérico. Devuelve float o None si se omite con Enter."""
    while True:
        try:
            r = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if r == "":
            return None
        try:
            return float(r.replace(",", "."))
        except ValueError:
            print("  Introduce un número (ej: 50  o  12.50) o pulsa Enter para omitir.")


def fmt_importe(importe_con_signo):
    if importe_con_signo is None:
        return "no detectado"
    signo = "+" if importe_con_signo > 0 else ""
    return f"{signo}{importe_con_signo:.2f}€"


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 58)
    print("  Entrenamiento interactivo con feedback humano")
    print("=" * 58)

    if not os.path.exists(DATASET_PATH):
        print(f"\nError: no se encontró {DATASET_PATH}")
        sys.exit(1)

    print(f"\nCargando dataset...", end=" ", flush=True)
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["oracion", "etiqueta"])
    df = df[df["etiqueta"].isin(["gasto", "ingreso"])].copy()
    df["oracion_norm"] = df["oracion"].apply(normalizar)
    df = df[df["oracion_norm"].apply(es_frase_util)].copy()
    print(f"listo. {len(df)} frases")

    X_texto = df["oracion_norm"].tolist()
    y       = df["etiqueta"].tolist()

    print("Cargando embedder...", end=" ", flush=True)
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    print("listo.")

    print("Generando embeddings...", end=" ", flush=True)
    X_emb = embedder.encode(X_texto, show_progress_bar=False, batch_size=128)
    print("listo.")

    print("Entrenando modelo inicial...", end=" ", flush=True)
    modelo = entrenar_modelo(X_emb, y)
    print("listo.\n")

    buffer_frases    = []
    buffer_etiquetas = []
    nuevas_total_f   = []
    nuevas_total_e   = []
    sesion = {
        "correctas_etiq":   0,
        "incorrectas_etiq": 0,
        "correctos_imp":    0,
        "incorrectos_imp":  0,
        "reentrenamientos": 0,
    }

    print("=" * 58)
    print("  MODO TESTING  |  'guardar' · 'stats' · 'salir'")
    print("=" * 58)

    while True:
        try:
            texto = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break

        if not texto:
            continue

        # ── Comandos ──────────────────────────────────────────
        if texto.lower() == "salir":
            print("Saliendo sin guardar.")
            break

        if texto.lower() == "stats":
            total_e = sesion["correctas_etiq"] + sesion["incorrectas_etiq"]
            total_i = sesion["correctos_imp"]  + sesion["incorrectos_imp"]
            if total_e:
                print(f"\n  Etiquetas : {sesion['correctas_etiq']}/{total_e}"
                      f"  ({sesion['correctas_etiq']/total_e*100:.1f}%)")
            else:
                print("\n  Etiquetas : sin datos")
            if total_i:
                print(f"  Importes  : {sesion['correctos_imp']}/{total_i}"
                      f"  ({sesion['correctos_imp']/total_i*100:.1f}%)")
            else:
                print("  Importes  : sin datos")
            continue

        if texto.lower() == "guardar":
            if buffer_frases:
                modelo, X_emb, y = reentrenar(
                    modelo, embedder, X_emb, y,
                    buffer_frases, buffer_etiquetas
                )
                nuevas_total_f.extend(buffer_frases)
                nuevas_total_e.extend(buffer_etiquetas)
                buffer_frases.clear()
                buffer_etiquetas.clear()
                sesion["reentrenamientos"] += 1

            with open(MODEL_PATH, "wb") as f:
                pickle.dump((modelo, embedder), f)
            print(f"\n  ✓ Modelo guardado en '{MODEL_PATH}'")

            if nuevas_total_f:
                df_nuevas = pd.DataFrame({
                    "oracion":  nuevas_total_f,
                    "etiqueta": nuevas_total_e,
                })
                df_actualizado = pd.concat(
                    [df[["oracion", "etiqueta"]], df_nuevas],
                    ignore_index=True
                )
                df_actualizado.to_csv(DATASET_PATH, index=False)
                print(f"  ✓ Dataset guardado ({len(df_nuevas)} frases nuevas)")

            total_e = sesion["correctas_etiq"] + sesion["incorrectas_etiq"]
            total_i = sesion["correctos_imp"]  + sesion["incorrectos_imp"]
            if total_e:
                print(f"\n  Etiquetas : {sesion['correctas_etiq']}/{total_e}"
                      f"  ({sesion['correctas_etiq']/total_e*100:.1f}%)")
            if total_i:
                print(f"  Importes  : {sesion['correctos_imp']}/{total_i}"
                      f"  ({sesion['correctos_imp']/total_i*100:.1f}%)")
            break

        # ── Predicción ────────────────────────────────────────
        resultados = predecir_multitransaccion(modelo, embedder, texto)

        for idx_r, r in enumerate(resultados):
            icono = "💰" if r["etiqueta"] == "ingreso" else "💸"

            if len(resultados) > 1:
                print(f"\n  [{idx_r+1}/{len(resultados)}] \"{r['texto']}\"")

            print(f"\n  {icono}  {r['etiqueta'].upper():<10}  "
                  f"confianza: {r['confianza']:.1f}%")
            print(f"      importe: {fmt_importe(r['importe_con_signo'])}")

            # ── Verificar etiqueta ────────────────────────────
            resp_etiq = pedir_input("  ¿Etiqueta correcta? (s/n): ", {"s", "n"})
            if resp_etiq is None:
                return

            if resp_etiq == "s":
                sesion["correctas_etiq"] += 1
                etiqueta_final = r["etiqueta"]
                print("  👍 Etiqueta ok")
            else:
                sesion["incorrectas_etiq"] += 1
                etiqueta_final = pedir_input(
                    "  ¿Cuál era la correcta? (gasto/ingreso): ",
                    {"gasto", "ingreso"}
                )
                if etiqueta_final is None:
                    return
                print(f"  📝 Etiqueta anotada → {etiqueta_final}")

            buffer_frases.append(r["texto"])
            buffer_etiquetas.append(etiqueta_final)

            # ── Verificar importe ─────────────────────────────
            if r["importe"] is not None:
                resp_imp = pedir_input(
                    f"  ¿Importe correcto ({fmt_importe(r['importe_con_signo'])})? (s/n): ",
                    {"s", "n"}
                )
                if resp_imp is None:
                    return

                if resp_imp == "s":
                    sesion["correctos_imp"] += 1
                    print("  👍 Importe ok")
                else:
                    sesion["incorrectos_imp"] += 1
                    imp_correcto = pedir_importe(
                        "  Introduce el importe correcto (ej: 50  o  12.50)"
                        ", Enter para omitir: "
                    )
                    if imp_correcto is not None:
                        signo = "+" if etiqueta_final == "ingreso" else "-"
                        print(f"  📝 Importe anotado → {signo}{imp_correcto:.2f}€")
                        print("     (el importe usa regex en pipeline.py —"
                              " si falla sistemáticamente edita _PATRON_NUM_LETRAS)")
                    else:
                        print("  ↷ Importe omitido")
            else:
                # No se detectó importe — preguntar si había uno
                resp_hay = pedir_input(
                    "  No se detectó importe. ¿Había uno? (s/n): ",
                    {"s", "n"}
                )
                if resp_hay is None:
                    return

                if resp_hay == "s":
                    sesion["incorrectos_imp"] += 1
                    imp_correcto = pedir_importe(
                        "  ¿Cuánto era? (ej: 50  o  12.50), Enter para omitir: "
                    )
                    if imp_correcto is not None:
                        signo = "+" if etiqueta_final == "ingreso" else "-"
                        print(f"  📝 Importe anotado → {signo}{imp_correcto:.2f}€")
                        print("     (corrección pendiente en pipeline.py)")
                else:
                    sesion["correctos_imp"] += 1

        # ── Reentrenar cada 5 frases ──────────────────────────
        if len(buffer_frases) >= 5:
            modelo, X_emb, y = reentrenar(
                modelo, embedder, X_emb, y,
                buffer_frases, buffer_etiquetas
            )
            nuevas_total_f.extend(buffer_frases)
            nuevas_total_e.extend(buffer_etiquetas)
            buffer_frases.clear()
            buffer_etiquetas.clear()
            sesion["reentrenamientos"] += 1
            print(f"  (reentrenamientos: {sesion['reentrenamientos']})")


if __name__ == "__main__":
    main()