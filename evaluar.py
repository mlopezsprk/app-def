"""
Evaluación del modelo con frases por categoría de dificultad.
Muestra etiqueta, confianza e importe con signo por cada frase.

Uso:
    python evaluar.py
"""

import os
import sys
import pickle
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_model import predecir_multitransaccion, normalizar


FRASES = {
    "facil": [
        ("me pagaron cien euros",                                     "ingreso"),
        ("he pagado cincuenta euros",                                 "gasto"),
        ("cobré mil ochocientos euros de nómina",                     "ingreso"),
        ("gasté doscientos euros en ropa",                            "gasto"),
        ("me ingresaron quinientos euros de la beca",                 "ingreso"),
        ("pagué noventa euros al dentista",                           "gasto"),
        ("me abonaron cuatrocientos euros de bonus",                  "ingreso"),
        ("solté ochocientos euros en el seguro",                      "gasto"),
        ("recibí ciento cincuenta euros de regalo",                   "ingreso"),
        ("me cargaron treinta euros de mantenimiento",                "gasto"),
    ],
    "media": [
        ("me entraron doscientos euros del alquiler",                 "ingreso"),
        ("se me fueron cien euros en el supermercado",                "gasto"),
        ("me llegó un bizum de cincuenta euros de carlos",            "ingreso"),
        ("se fueron trescientos euros en la revisión del coche",      "gasto"),
        ("me han transferido ciento ochenta euros por el trabajo",    "ingreso"),
        ("me salió por sesenta euros el corte de pelo",               "gasto"),
        ("me devolvieron ciento veinte euros de hacienda",            "ingreso"),
        ("me han cargado quince euros de netflix",                    "gasto"),
        ("cobré cincuenta euros vendiendo ropa en vinted",            "ingreso"),
        ("se me fueron veinte euros en el taxi",                      "gasto"),
    ],
    "dificil": [
        ("me han pasado pasta",                                       "ingreso"),
        ("me quitaron dinero",                                        "gasto"),
        ("me han metido en cuenta algo de dinero",                    "ingreso"),
        ("me han descontado la cuota",                                "gasto"),
        ("me cayó algo de la lotería",                                "ingreso"),
        ("se me fue una pasta en el viaje",                           "gasto"),
        ("me han abonado lo pendiente",                               "ingreso"),
        ("me retiraron fondos",                                       "gasto"),
        ("percibí algo por el trabajo",                               "ingreso"),
        ("gasté más de lo que tenía",                                 "gasto"),
    ],
    "ruido": [
        ("me pagaro cien",                                            "ingreso"),
        ("me cobraro cincuenta",                                      "gasto"),
        ("me entro pasta",                                            "ingreso"),
        ("me han quitao veinte",                                      "gasto"),
        ("me han dao cien",                                           "ingreso"),
        ("gaste una pasta",                                           "gasto"),
        ("me han metio dinero",                                       "ingreso"),
        ("solte pasta en el gym",                                     "gasto"),
        ("percibi algo",                                              "ingreso"),
        ("me han cargao la cuota",                                    "gasto"),
    ],
}

VERBOS_GASTO   = ["pague", "me cobraron", "gaste", "se me fueron"]
VERBOS_INGRESO = ["me pagaron", "me ingresaron", "me dieron"]
CANTIDADES     = ["cien", "doscientos", "trescientos", "mil"]

random.seed(42)
FRASES["synthetic"] = (
    [(f"{random.choice(VERBOS_GASTO)} {random.choice(CANTIDADES)}", "gasto")
     for _ in range(10)] +
    [(f"{random.choice(VERBOS_INGRESO)} {random.choice(CANTIDADES)}", "ingreso")
     for _ in range(10)]
)


def evaluar_bloque(modelo, embedder, frases):
    correctos    = 0
    confianzas_ok   = []
    confianzas_fail = []
    errores      = []
    importes_det = 0

    print(f"\n  {'OK':>3} {'ESPERADO':>10} {'PREDICHO':>10} {'CONF':>6}  {'IMPORTE':>12}  FRASE")
    print("  " + "─" * 76)

    for frase, esperado in frases:
        # Usamos solo el primer segmento para frases simples
        r         = predecir_multitransaccion(modelo, embedder, frase)[0]
        predicho  = r["etiqueta"]
        confianza = r["confianza"]

        imp = (f"{'+' if r['importe_con_signo'] > 0 else ''}{r['importe_con_signo']:.2f}€"
               if r["importe_con_signo"] is not None else "n/d")
        if r["importe_con_signo"] is not None:
            importes_det += 1

        ok = predicho == esperado
        if ok:
            correctos += 1
            confianzas_ok.append(confianza)
        else:
            confianzas_fail.append(confianza)
            errores.append((frase, esperado, predicho, confianza))

        marca = "✓" if ok else "✗"
        print(f"  {marca:>3} {esperado:>10} {predicho:>10} {confianza:>5.1f}%  {imp:>12}  {frase[:40]}")

    total      = len(frases)
    precision  = correctos / total * 100
    conf_ok    = sum(confianzas_ok)   / len(confianzas_ok)   if confianzas_ok   else 0.0
    conf_fail  = sum(confianzas_fail) / len(confianzas_fail) if confianzas_fail else 0.0

    print(f"\n  Precisión: {precision:.1f}%  |  Confianza (✓): {conf_ok:.1f}%  |  "
          f"Importes detectados: {importes_det}/{total}")
    if errores:
        print(f"  Errores ({len(errores)}):")
        for e in errores[:5]:
            print(f"    ✗ esp={e[1]:<10} pred={e[2]:<10} {e[3]:.1f}%  \"{e[0]}\"")

    return precision, conf_ok, conf_fail, errores


def main():
    modelo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo.pkl")
    with open(modelo_path, "rb") as f:
        modelo, embedder = pickle.load(f)

    print("\n" + "=" * 72)
    print("  EVALUACIÓN DEL MODELO — clasificación + importe con signo")
    print("=" * 72)

    resultados = {}
    for categoria, frases in FRASES.items():
        print(f"\n{'─'*72}")
        print(f"  [{categoria.upper()}]  ({len(frases)} frases)")
        print(f"{'─'*72}")
        prec, conf_ok, conf_fail, errores = evaluar_bloque(modelo, embedder, frases)
        resultados[categoria] = {"precision": prec, "conf_ok": conf_ok, "errores": errores}

    total_prec = sum(r["precision"] for r in resultados.values()) / len(resultados)
    total_conf = sum(r["conf_ok"]   for r in resultados.values()) / len(resultados)
    total_err  = sum(len(r["errores"]) for r in resultados.values())

    print("\n" + "=" * 72)
    print("  RESUMEN GLOBAL")
    print("=" * 72)
    print(f"  {'Categoría':<14} {'Precisión':>10} {'Conf (✓)':>10} {'Errores':>8}")
    print(f"  {'─'*14} {'─'*10} {'─'*10} {'─'*8}")
    for cat, r in resultados.items():
        print(f"  {cat:<14} {r['precision']:>9.1f}% {r['conf_ok']:>9.1f}% {len(r['errores']):>8}")
    print(f"  {'─'*14} {'─'*10} {'─'*10} {'─'*8}")
    print(f"  {'GLOBAL':<14} {total_prec:>9.1f}% {total_conf:>9.1f}% {total_err:>8}")
    print("=" * 72)


if __name__ == "__main__":
    main()
