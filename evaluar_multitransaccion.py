"""
Evaluación del segmentador + clasificador multi-transacción
===========================================================
Prueba frases que contienen más de una transacción en el mismo
texto, tal como las genera Vosk en uso real.

Cada caso define:
  - texto    : la frase completa de entrada
  - esperado : lista de (etiqueta, importe_con_signo o None)
                uno por transacción esperada

Uso:
    python evaluar_multitransaccion.py

Debe estar en la misma carpeta que modelo.pkl, pipeline.py
y train_model.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pickle
from train_model import predecir_multitransaccion, segmentar


# ══════════════════════════════════════════════════════════════
# CASOS DE PRUEBA
# Cada caso: (texto, [(etiqueta, importe_con_signo_o_None), ...])
# importe_con_signo = None significa "no importa el importe,
# solo verificar la etiqueta"
# ══════════════════════════════════════════════════════════════

CASOS = [

    # ── Dos transacciones con conector temporal ───────────────
    (
        "me dieron cien y luego me quitaron cincuenta",
        [("ingreso", 100.0), ("gasto", -50.0)]
    ),
    (
        "cobré mil doscientos de nómina y luego pagué trescientos de alquiler",
        [("ingreso", 1200.0), ("gasto", -300.0)]
    ),
    (
        "gasté treinta en el super y luego cobré cincuenta por ayudar a un vecino",
        [("gasto", -30.0), ("ingreso", 50.0)]
    ),
    (
        "me ingresaron ochocientos de la beca y después pagué doscientos de libros",
        [("ingreso", 800.0), ("gasto", -200.0)]
    ),
    (
        "pagué cuarenta de gasolina y luego me devolvieron veinte",
        [("gasto", -40.0), ("ingreso", 20.0)]
    ),

    # ── Dos transacciones con "pero" ──────────────────────────
    (
        "he pagado cuarenta euros de la cena pero nos la hemos dividido entre ocho y he pagado cinco euros",
        [("gasto", -40.0), ("gasto", -5.0)]
    ),
    (
        "me ingresaron ochocientos pero después pagué doscientos de libros",
        [("ingreso", 800.0), ("gasto", -200.0)]
    ),
    (
        "cobré doscientos por el trabajo pero pagué cien de materiales",
        [("ingreso", 200.0), ("gasto", -100.0)]
    ),
    (
        "me llegaron dos mil de la herencia aunque ya había gastado quinientos",
        [("ingreso", 2000.0), ("gasto", -500.0)]
    ),

    # ── Tres transacciones ────────────────────────────────────
    (
        "cobré cien y luego pagué cincuenta y después cobré veinte",
        [("ingreso", 100.0), ("gasto", -50.0), ("ingreso", 20.0)]
    ),
    (
        "me dieron mil de nómina luego pagué trescientos de alquiler y luego gasté cien en comida",
        [("ingreso", 1000.0), ("gasto", -300.0), ("gasto", -100.0)]
    ),

    # ── Decimales con múltiples transacciones ─────────────────
    (
        "pagué veinte con cincuenta de café y luego cobré ciento cinco con veinticinco por el encargo",
        [("gasto", -20.5), ("ingreso", 105.25)]
    ),
    (
        "me cobraron doce con cincuenta de comisión pero después me abonaron cuatro con noventa y cinco de cashback",
        [("gasto", -12.5), ("ingreso", 4.95)]
    ),

    # ── Frases que NO deben partirse (transacción única) ──────
    (
        "cobré mil doscientos y cincuenta euros de nómina",
        [("ingreso", 1250.0)]
    ),
    (
        "me pagaron trescientos euros",
        [("ingreso", 300.0)]
    ),
    (
        "gasté mil doscientos y cincuenta en el ordenador",
        [("gasto", -1250.0)]
    ),

    # ── Sin importe explícito en algún segmento ───────────────
    (
        "me pagaron la nómina y luego pagué el alquiler",
        [("ingreso", None), ("gasto", None)]
    ),
    (
        "cobré algo y luego gasté una pasta",
        [("ingreso", None), ("gasto", None)]
    ),

    # ── Conectores al inicio (no deben partir en segmento vacío)
    (
        "además cobré cincuenta euros por el trabajo",
        [("ingreso", 50.0)]
    ),
    (
        "luego me cobraron treinta euros de comisión",
        [("gasto", -30.0)]
    ),

    # ── Casos con ruido Vosk ──────────────────────────────────
    (
        "me pagaro cien y luego me cobraro cincuenta",
        [("ingreso", 100.0), ("gasto", -50.0)]
    ),
    (
        "cobrei doscientos por el trabajo pero pague cien de materiales",
        [("ingreso", 200.0), ("gasto", -100.0)]
    ),
]


# ══════════════════════════════════════════════════════════════
# EVALUACIÓN
# ══════════════════════════════════════════════════════════════

def evaluar_caso(resultados: list, esperado: list) -> tuple:
    """
    Compara resultados del modelo con lo esperado.
    Devuelve (ok_segmentacion, ok_etiquetas, ok_importes, detalle_errores).
    """
    errores = []

    # 1. Número de transacciones detectadas
    ok_seg = len(resultados) == len(esperado)
    if not ok_seg:
        errores.append(
            f"segmentos: esperado {len(esperado)}, obtenido {len(resultados)}"
        )

    # 2. Etiqueta e importe por segmento
    ok_etiq   = True
    ok_import = True

    for i, (r, (etiq_esp, imp_esp)) in enumerate(
        zip(resultados, esperado), 1
    ):
        if r["etiqueta"] != etiq_esp:
            ok_etiq = False
            errores.append(
                f"seg{i} etiqueta: esperado={etiq_esp} obtenido={r['etiqueta']} "
                f"({r['confianza']:.1f}%)"
            )

        if imp_esp is not None:
            obt = r["importe_con_signo"]
            if obt is None or abs(obt - imp_esp) >= 0.02:
                ok_import = False
                errores.append(
                    f"seg{i} importe: esperado={imp_esp} obtenido={obt}"
                )

    return ok_seg, ok_etiq, ok_import, errores


def main():
    modelo_path = os.path.join(os.path.dirname(__file__), "modelo.pkl")
    if not os.path.exists(modelo_path):
        print(f"No se encontró modelo.pkl en {os.path.dirname(__file__)}")
        return

    with open(modelo_path, "rb") as f:
        modelo, embedder = pickle.load(f)

    print("=" * 68)
    print("  EVALUACIÓN MULTI-TRANSACCIÓN")
    print(f"  {len(CASOS)} casos de prueba")
    print("=" * 68)

    total          = len(CASOS)
    ok_total       = 0
    ok_seg_total   = 0
    ok_etiq_total  = 0
    ok_imp_total   = 0
    fallos         = []

    for i, (texto, esperado) in enumerate(CASOS, 1):
        resultados = predecir_multitransaccion(modelo, embedder, texto)
        ok_seg, ok_etiq, ok_imp, errores = evaluar_caso(resultados, esperado)

        caso_ok = ok_seg and ok_etiq and ok_imp
        if caso_ok:
            ok_total += 1
        if ok_seg:
            ok_seg_total += 1
        if ok_etiq:
            ok_etiq_total += 1
        if ok_imp:
            ok_imp_total += 1

        marca = "✓" if caso_ok else "✗"
        print(f"\n  {marca} #{i:02d}  \"{texto[:62]}\"")

        for r in resultados:
            icono = "💰" if r["etiqueta"] == "ingreso" else "💸"
            imp   = (
                f"{'+' if r['importe_con_signo'] > 0 else ''}"
                f"{r['importe_con_signo']:.2f}€"
                if r["importe_con_signo"] is not None else "n/d"
            )
            print(f"       {icono} {r['etiqueta']:<10} {r['confianza']:>5.1f}%  "
                  f"{imp:>10}  \"{r['texto'][:40]}\"")

        if errores:
            for e in errores:
                print(f"       ! {e}")
            fallos.append((i, texto, errores))

    # ── Resumen ────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("  RESUMEN")
    print("=" * 68)
    print(f"  Casos totales              : {total}")
    print(f"  Casos completamente ok     : {ok_total} / {total}  "
          f"({ok_total/total*100:.1f}%)")
    print(f"  Segmentación correcta      : {ok_seg_total} / {total}  "
          f"({ok_seg_total/total*100:.1f}%)")
    print(f"  Etiquetas correctas        : {ok_etiq_total} / {total}  "
          f"({ok_etiq_total/total*100:.1f}%)")
    print(f"  Importes correctos         : {ok_imp_total} / {total}  "
          f"({ok_imp_total/total*100:.1f}%)")

    if fallos:
        print(f"\n  Casos con fallos ({len(fallos)}):")
        for num, texto, errores in fallos:
            print(f"    #{num:02d} \"{texto[:55]}\"")
            for e in errores:
                print(f"         {e}")

    print("=" * 68)


if __name__ == "__main__":
    main()
