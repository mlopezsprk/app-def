"""
Pipeline unificado: clasificación + extracción de importe
==========================================================
Dado el texto de una transcripción Vosk, devuelve:
  - etiqueta:  'gasto' o 'ingreso'
  - confianza: porcentaje de certeza del clasificador
  - importe:   float con el valor extraído (o None si no hay)
  - signo:     importe positivo (ingreso) o negativo (gasto)

Uso como script interactivo:
    python pipeline.py

Uso como módulo desde otro código:
    from pipeline import Pipeline
    p = Pipeline("modelo.pkl")
    resultado = p.predecir("me han ingresado mil doscientos euros de la nómina")
    # {'etiqueta': 'ingreso', 'confianza': 94.2, 'importe': 1200.0, 'importe_con_signo': +1200.0}

Requisitos:
    pip install sentence-transformers scikit-learn pandas
"""

import os
import pickle
import re


# ════════════════════════════════════════════════════════════
# BLOQUE 1 — NORMALIZACIÓN (idéntica al train_model.py)
# ════════════════════════════════════════════════════════════

def normalizar(texto: str) -> str:
    texto = texto.lower()
    texto = re.sub(r'[€$£]', ' euros ', texto)
    texto = re.sub(r'\d+', ' __NUM__ ', texto)
    texto = re.sub(r'[^\w\s]', ' ', texto)
    return texto


# ════════════════════════════════════════════════════════════
# BLOQUE 2 — EXTRACTOR DE IMPORTE
# Regex sobre texto Vosk: los números siempre llegan en palabras.
# No es un modelo ML porque Vosk tiene una gramática de salida
# predecible — el regex cubre el 95%+ sin necesitar entrenamiento.
# ════════════════════════════════════════════════════════════

# Tabla de conversión palabra → valor numérico
_UNIDADES = {
    "cero": 0, "un": 1, "uno": 1, "una": 1,
    "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9,
    "diez": 10, "once": 11, "doce": 12, "trece": 13,
    "catorce": 14, "quince": 15,
    "dieciséis": 16, "dieciseis": 16,
    "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
    "veinte": 20,
    "veintiún": 21, "veintiuno": 21, "veintidós": 22, "veintidos": 22,
    "veintitrés": 23, "veintitres": 23, "veinticuatro": 24,
    "veinticinco": 25, "veintiséis": 26, "veintiseis": 26,
    "veintisiete": 27, "veintiocho": 28, "veintinueve": 29,
}
_DECENAS = {
    "treinta": 30, "cuarenta": 40, "cincuenta": 50,
    "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90,
}
_CENTENAS = {
    "cien": 100, "ciento": 100,
    "doscientos": 200, "doscientas": 200,
    "trescientos": 300, "trescientas": 300,
    "cuatrocientos": 400, "cuatrocientas": 400,
    "quinientos": 500, "quinientas": 500,
    "seiscientos": 600, "seiscientas": 600,
    "setecientos": 700, "setecientas": 700,
    "ochocientos": 800, "ochocientas": 800,
    "novecientos": 900, "novecientas": 900,
}
_IGNORAR = {"y", "con", "euros", "euro", "dólares", "dólar",
            "dolares", "dolar", "libras", "libra", "pesos", "peso"}

# Patrón que detecta una secuencia de palabras numéricas en español
_PATRON_NUM_LETRAS = re.compile(
    r'\b(?:'
    r'(?:cien(?:to)?|doscient[ao]s|trescient[ao]s|cuatrocient[ao]s|'
    r'quinient[ao]s|seiscient[ao]s|setecient[ao]s|ochocient[ao]s|novecient[ao]s)'
    r'|(?:veinti(?:ún|uno|una|dós|dos|trés|tres|cuatro|cinco|séis|seis|siete|ocho|nueve))'
    r'|(?:cero|un[ao]?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|'
    r'diez|once|doce|trece|catorce|quince|diecis[eé]is|diecisiete|dieciocho|diecinueve|veinte|'
    r'treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa)'
    r'|mil(?:es)?|mill[oó]n(?:es)?'
    r')'
    r'(?:\s+(?:y\s+)?(?:'
    r'(?:cien(?:to)?|doscient[ao]s|trescient[ao]s|cuatrocient[ao]s|'
    r'quinient[ao]s|seiscient[ao]s|setecient[ao]s|ochocient[ao]s|novecient[ao]s)'
    r'|(?:veinti(?:ún|uno|una|dós|dos|trés|tres|cuatro|cinco|séis|seis|siete|ocho|nueve))'
    r'|(?:cero|un[ao]?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|'
    r'diez|once|doce|trece|catorce|quince|diecis[eé]is|diecisiete|dieciocho|diecinueve|veinte|'
    r'treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa)'
    r'|mil(?:es)?|mill[oó]n(?:es)?'
    r'))*'
    r'(?:\s+(?:con\s+)?(?:'
    r'(?:cero|un[ao]?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|'
    r'diez|once|doce|trece|catorce|quince|diecis[eé]is|diecisiete|dieciocho|diecinueve|veinte|'
    r'treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|'
    r'veinti(?:ún|uno|una|dós|dos|trés|tres|cuatro|cinco|séis|seis|siete|ocho|nueve))'
    r')(?:\s+(?:y\s+)?(?:'
    r'(?:cero|un[ao]?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|'
    r'diez|once|doce|trece|catorce|quince|diecis[eé]is|diecisiete|dieciocho|diecinueve|veinte|'
    r'treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa)'
    r'))*)?'
    r'(?:\s+(?:euros?|dólares?|dolares?|libras?|pesos?))?',
    re.IGNORECASE,
)


_MONEDAS_SET = {"euro", "euros", "dólar", "dólares", "dolares", "dolar",
                "libra", "libras", "peso", "pesos"}
_NUMERICAS_SET = {
    "cero", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho",
    "nueve", "diez", "once", "doce", "trece", "catorce", "quince",
    "veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta",
    "ochenta", "noventa", "cien", "ciento", "mil", "millón", "millon",
}


def _un_es_numero(tokens: list, i: int, token_externo: str = None) -> bool:
    """
    Decide si el token 'un/una/uno' en posición i es número o artículo.
    Es número solo si va seguido de: moneda, palabra numérica, o 'con'.
    token_externo: token que sigue al span completo en la frase original,
                   para casos donde 'un' es el último token del span.
    """
    siguiente_interno = tokens[i + 1] if i + 1 < len(tokens) else None
    siguiente = siguiente_interno or token_externo

    if siguiente is None:
        # Suelto al final sin contexto → número ('me deben uno')
        return True
    return siguiente in _MONEDAS_SET or siguiente in _NUMERICAS_SET or siguiente == "con"


def _filtrar_articulos(tokens: list, token_externo: str = None) -> list:
    """
    Elimina 'un/una' cuando actúan como artículos determinantes, no como números.
    token_externo: primer token después del span en la frase original.
    """
    resultado = []
    for i, t in enumerate(tokens):
        if t in ("un", "una", "uno"):
            if _un_es_numero(tokens, i, token_externo):
                resultado.append(t)
            # si es artículo, no se añade
        else:
            resultado.append(t)
    return resultado


def _palabras_a_entero(tokens: list) -> float:
    """
    Convierte una lista de tokens numéricos a su valor entero.
    Maneja miles, millones, centenas, decenas y unidades.
    """
    total = 0.0
    parcial = 0.0
    for t in tokens:
        if t in _IGNORAR or t == "con":
            continue
        if t in ("mil", "miles"):
            parcial = parcial if parcial > 0 else 1
            total  += parcial * 1000
            parcial = 0.0
        elif t in ("millón", "millon", "millones"):
            parcial = parcial if parcial > 0 else 1
            total  += parcial * 1_000_000
            parcial = 0.0
        elif t in _CENTENAS:
            parcial += _CENTENAS[t]
        elif t in _DECENAS:
            parcial += _DECENAS[t]
        elif t in _UNIDADES:
            parcial += _UNIDADES[t]
        else:
            limpio = t.replace(".", "").replace(",", ".")
            try:
                parcial += float(limpio)
            except ValueError:
                pass
    return total + parcial


def _span_a_numero(span: str) -> float | None:
    """
    Convierte el span detectado (texto en palabras) a float.
    Maneja decimales expresados con 'con':
      "doce con cincuenta"              -> 12.50
      "ciento cinco con veinticinco"    -> 105.25
      "mil doscientos con setenta y cinco" -> 1200.75
    """
    tokens = _filtrar_articulos(span.strip().lower().split(), token_externo=None)

    if "con" in tokens:
        idx            = tokens.index("con")
        tokens_entero  = [t for t in tokens[:idx]      if t not in _IGNORAR]
        tokens_decimal = [t for t in tokens[idx + 1:]  if t not in _IGNORAR]

        parte_entera = _palabras_a_entero(tokens_entero)  if tokens_entero  else 0.0
        centimos_raw = _palabras_a_entero(tokens_decimal) if tokens_decimal else 0.0

        # Los céntimos son siempre dos dígitos decimales:
        # 50 -> 0.50 | 25 -> 0.25 | 5 -> 0.05
        if centimos_raw >= 10:
            parte_decimal = centimos_raw / 100
        else:
            parte_decimal = centimos_raw / 100  # 5 -> 0.05, nunca 0.5

        resultado = parte_entera + parte_decimal
    else:
        tokens_limpios = [t for t in tokens if t not in _IGNORAR]
        resultado = _palabras_a_entero(tokens_limpios)

    return round(resultado, 2) if resultado > 0 else None


def extraer_importe(texto: str) -> float | None:
    """
    Extrae el importe de una transcripción Vosk.
    Busca primero dígitos (por si acaso llegan), luego palabras numéricas.
    Devuelve el importe como float o None si no encuentra ninguno.
    """
    texto_lower = texto.lower()

    # 1. Dígitos con símbolo o palabra de moneda
    m = re.search(
        r'(\d[\d.,]*)\s*(?:€|euros?|dólares?|dolares?|libras?|pesos?)?',
        texto_lower
    )
    if m:
        limpio = m.group(1).replace(".", "").replace(",", ".")
        try:
            return round(float(limpio), 2)
        except ValueError:
            pass

    # 2. Palabras numéricas en español
    match = _PATRON_NUM_LETRAS.search(texto_lower)
    if match:
        span = match.group(0)
        # Obtener el token que sigue al span en la frase original (contexto externo)
        pos_fin = match.end()
        resto = texto_lower[pos_fin:].strip().split()
        token_externo = resto[0] if resto else None

        tokens_span = span.strip().lower().split()
        tokens_filtrados = _filtrar_articulos(tokens_span, token_externo)
        tokens_utiles = [t for t in tokens_filtrados if t not in _IGNORAR]
        if not tokens_utiles:
            return None
        return _span_a_numero(" ".join(tokens_filtrados))

    return None


# ════════════════════════════════════════════════════════════
# BLOQUE 3 — PIPELINE UNIFICADO
# ════════════════════════════════════════════════════════════

class Pipeline:
    """
    Combina el clasificador ML con el extractor de importe.
    Un único objeto para hacer las dos tareas en una llamada.
    """

    def __init__(self, modelo_path: str = None):
        if modelo_path is None:
            modelo_path = os.path.join(os.path.dirname(__file__), "modelo.pkl")

        if not os.path.exists(modelo_path):
            raise FileNotFoundError(f"No se encontró el modelo: {modelo_path}")

        with open(modelo_path, "rb") as f:
            self.modelo, self.embedder = pickle.load(f)

    def predecir(self, texto: str) -> dict:
        """
        Clasifica el texto y extrae el importe en una sola llamada.

        Retorna:
            etiqueta          : 'gasto' o 'ingreso'
            confianza         : float, porcentaje de certeza (0-100)
            importe           : float o None — valor absoluto detectado
            importe_con_signo : float o None — negativo si gasto, positivo si ingreso
        """
        # Clasificación
        norm     = normalizar(texto)
        emb      = self.embedder.encode([norm])
        etiqueta = self.modelo.predict(emb)[0]
        probs    = self.modelo.predict_proba(emb)[0]
        clases   = list(self.modelo.classes_)
        confianza = round(probs[clases.index(etiqueta)] * 100, 1)

        # Extracción de importe
        importe = extraer_importe(texto)
        if importe is not None:
            importe_con_signo = importe if etiqueta == "ingreso" else -importe
        else:
            importe_con_signo = None

        return {
            "etiqueta":          etiqueta,
            "confianza":         confianza,
            "importe":           importe,
            "importe_con_signo": importe_con_signo,
        }


# ════════════════════════════════════════════════════════════
# BLOQUE 4 — CLI INTERACTIVO
# ════════════════════════════════════════════════════════════

def main():
    modelo_path = os.path.join(os.path.dirname(__file__), "modelo.pkl")

    if not os.path.exists(modelo_path):
        print("No se encontró modelo.pkl")
        return

    p = Pipeline(modelo_path)

    print("=" * 55)
    print("  Pipeline gasto/ingreso + importe  (Vosk-ready)")
    print("  Escribe 'salir' para terminar.")
    print("=" * 55)

    while True:
        try:
            texto = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break

        if not texto:
            continue
        if texto.lower() in {"salir", "exit", "quit"}:
            print("Hasta luego.")
            break

        r     = p.predecir(texto)
        icono = "💸" if r["etiqueta"] == "gasto" else "💰"

        print(f"\n  {icono}  {r['etiqueta'].upper():<10}  confianza: {r['confianza']:.1f}%")

        if r["importe_con_signo"] is not None:
            signo = "+" if r["importe_con_signo"] > 0 else ""
            print(f"  {'':4}importe:   {signo}{r['importe_con_signo']:,.2f} €")
        else:
            print(f"  {'':4}importe:   no detectado")


if __name__ == "__main__":
    main()
